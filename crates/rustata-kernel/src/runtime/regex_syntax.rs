//! Rewrites a Stata regular expression for the `regex` crate.
//!
//! `regexm()` and `regexr()` read a pattern by the rules of Boost and see bytes; the `ustrregex*()`
//! functions read it by the rules of ICU and see characters. The `regex` crate has rules of its
//! own: in a bracket expression it takes `[` for a nested set and `&&`, `--` and `~~` for set
//! operations. So every bracket expression is read here by the rules of its dialect and written out
//! again with each member spelled as a code (`\x5B`).

use crate::session::SessionError;
use rustata_mata::stdlib::icu_replacement;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Dialect {
    Boost,
    Icu,
}

/// Why a pattern has no translation.
#[derive(Debug, PartialEq, Eq)]
enum Fault {
    /// Stata rejects the pattern, too.
    Invalid,
    /// Stata knows the feature, the bounded engine does not.
    Unsupported(String),
}

/// Compile a pattern of `regexm()` or `regexr()`; `None` if Stata rejects it. `lines` is for texts
/// with line ends: there `.` matches them, `^` begins and `$` ends each line.
pub fn compile_bytes(
    pattern: &str,
    lines: bool,
) -> Result<Option<regex::bytes::Regex>, SessionError> {
    compile(pattern, Dialect::Boost, |text| {
        regex::bytes::RegexBuilder::new(text)
            .unicode(false)
            .multi_line(lines)
            .crlf(lines)
            .dot_matches_new_line(lines)
            .build()
    })
}

/// Compile a pattern of the `ustrregex*()` functions; `None` if Stata rejects it.
pub fn compile_unicode(pattern: &str, nocase: bool) -> Result<Option<regex::Regex>, SessionError> {
    compile(pattern, Dialect::Icu, |text| {
        // `crlf`: a `.` stops at a carriage return, too.
        regex::RegexBuilder::new(text)
            .case_insensitive(nocase)
            .crlf(true)
            .build()
    })
}

fn compile<R>(
    pattern: &str,
    dialect: Dialect,
    build: impl FnOnce(&str) -> Result<R, regex::Error>,
) -> Result<Option<R>, SessionError> {
    match translate(pattern, dialect).map(|text| build(&text)) {
        Ok(Ok(re)) => Ok(Some(re)),
        Ok(Err(regex::Error::CompiledTooBig(_))) => Err(SessionError::not_implemented(format!(
            "regular expression `{pattern}` is too large for the bounded regex engine"
        ))),
        Ok(Err(_)) | Err(Fault::Invalid) => Ok(None),
        Err(Fault::Unsupported(what)) => Err(SessionError::not_implemented(what)),
    }
}

/// `pattern` in the syntax of the `regex` crate.
fn translate(pattern: &str, dialect: Dialect) -> Result<String, Fault> {
    let text = match dialect {
        Dialect::Boost => pattern.bytes().map(u32::from).collect(),
        Dialect::Icu => pattern.chars().map(u32::from).collect(),
    };
    let mut t = Translator {
        text,
        pos: 0,
        boost: dialect == Dialect::Boost,
        before: Before::Nothing,
        spaced: false,
        scopes: Vec::new(),
        closed_up: 0,
        literal: None,
        out: String::with_capacity(pattern.len() + 16),
    };
    t.pattern()?;
    Ok(t.out)
}

struct Translator {
    text: Vec<u32>,
    pos: usize,
    boost: bool,
    before: Before,
    /// Whether `(?x)` holds: blanks and comments count for nothing.
    spaced: bool,
    /// `spaced` in front of each group and ICU set that is still open.
    scopes: Vec<bool>,
    /// Up to here `drop_spacing()` has taken blanks and comments out.
    closed_up: usize,
    /// The last literal member of an ICU set other than a plain `&` or `-`.
    literal: Option<u32>,
    out: String,
}

/// What stands before the current place outside of sets, as far as a repetition may follow it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Before {
    /// Nothing that can be repeated: the start of a branch, an anchor, a complete repetition.
    Nothing,
    Atom,
    /// A repetition; `?` and `+` can still change it.
    Repetition,
}

/// The last item of an ICU set, as far as it decides what a `-` or `&` behind it means.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Last {
    Start,
    /// A character, a range, or a class such as `\d`.
    Member,
    /// A nested bracket expression or `\p{..}`.
    Set,
    Operator,
}

fn unsupported<T>(what: &str, text: &str) -> Result<T, Fault> {
    Err(Fault::Unsupported(format!(
        "regular-expression {what} `{text}` is not supported by the bounded regex engine"
    )))
}

fn is_blank(c: char) -> bool {
    matches!(c, '\t'..='\r' | ' ')
}

impl Translator {
    /// The character `ahead` places further on; NUL behind the end.
    fn at(&self, ahead: usize) -> char {
        let code = self.text.get(self.pos + ahead).copied();
        code.and_then(char::from_u32).unwrap_or('\0')
    }

    fn take(&mut self) -> Result<u32, Fault> {
        let code = *self.text.get(self.pos).ok_or(Fault::Invalid)?;
        self.pos += 1;
        Ok(code)
    }

    fn starts_with(&self, what: &str) -> bool {
        what.chars().enumerate().all(|(i, c)| self.at(i) == c)
    }

    /// Write one literal character so that no syntax can see it.
    fn push(&mut self, code: u32) {
        match char::from_u32(code) {
            Some(c) if c.is_ascii_alphanumeric() => self.out.push(c),
            _ if code < 256 => self.out.push_str(&format!("\\x{code:02X}")),
            _ => self.out.push_str(&format!("\\x{{{code:X}}}")),
        }
    }

    fn pattern(&mut self) -> Result<(), Fault> {
        loop {
            self.drop_spacing();
            if self.pos == self.text.len() {
                return Ok(());
            }
            let c = self.at(0);
            let before = std::mem::replace(&mut self.before, Before::Atom);
            match c {
                '\\' => self.escape_outside_sets()?,
                '[' if self.boost
                    && (self.starts_with("[[:<:]]") || self.starts_with("[[:>:]]")) =>
                {
                    self.out.push('\\');
                    self.out.push(self.at(3));
                    self.pos += 7;
                    self.before = Before::Nothing;
                }
                '[' if self.boost => self.boost_set()?,
                '[' => self.icu_set()?,
                '(' => {
                    let groups = ["(?=", "(?!", "(?<=", "(?<!", "(?>", "(?#", "(?'", "(?|"];
                    if let Some(group) = groups.into_iter().find(|p| self.starts_with(p)) {
                        return unsupported("group", group);
                    }
                    self.before = Before::Nothing;
                    self.open_group()?;
                }
                ')' => {
                    self.spaced = self.scopes.pop().unwrap_or(self.spaced);
                    self.copy(1);
                }
                '*' | '+' | '?' => self.repetition(before, 1)?,
                '{' => match self.count() {
                    Some(length) => self.repetition(before, length)?,
                    None => self.brace()?,
                },
                '}' => self.brace()?,
                c if c.is_ascii() => {
                    if c == '|' || (self.boost && matches!(c, '^' | '$')) {
                        self.before = Before::Nothing;
                    }
                    self.copy(1);
                }
                _ => {
                    let code = self.take()?;
                    self.push(code);
                }
            }
        }
    }

    /// `(`, `(?:`, `(?i)` and the like. A flag holds to the end of its group, or of the group around.
    fn open_group(&mut self) -> Result<(), Fault> {
        let mut length = 1;
        let mut flags = String::new();
        if self.at(1) == '?' {
            let letters = (2..).map(|i| self.at(i));
            flags.extend(letters.take_while(|c| c.is_ascii_alphabetic() || *c == '-'));
            length = 2 + flags.len();
            if is_blank(self.at(length)) || self.at(length) == '#' {
                return Err(Fault::Invalid);
            }
        }
        if flags.is_empty() || self.at(length) != ')' {
            self.open_scope()?;
        } else {
            length += 1;
        }
        let (on, off) = flags.split_once('-').unwrap_or((&flags, ""));
        self.spaced = (self.spaced || on.contains('x')) && !off.contains('x');
        self.copy(length);
        Ok(())
    }

    /// ICU takes 99 groups and sets within each other.
    fn open_scope(&mut self) -> Result<(), Fault> {
        self.scopes.push(self.spaced);
        if !self.boost && self.scopes.len() > 99 {
            return Err(Fault::Invalid);
        }
        Ok(())
    }

    /// Step over blanks and comments that count for nothing. Boost has them only between two items. ICU
    /// never sees them, so there the characters behind them close up, as far as the mode is sure to
    /// hold: not past `)` or the head of a group, nor past a backslash, behind which a blank counts.
    fn drop_spacing(&mut self) {
        if !self.spaced || self.pos < self.closed_up {
            return;
        }
        let mut kept = Vec::new();
        // Whether `kept` is the beginning of a group head such as `(?i-x:`.
        let mut head = false;
        loop {
            // The `#` of `(?#..)` begins no comment of this kind.
            self.skip_spacing(!head || kept.len() != 2);
            let Some(&code) = self.text.get(self.pos).filter(|_| !self.boost) else {
                break;
            };
            match self.at(0) {
                '\\' | ')' | '#' => break,
                '(' if !kept.is_empty() => break,
                ':' if head => break,
                '?' if kept == [u32::from('(')] => head = true,
                c => head &= c.is_ascii_alphabetic() || c == '-',
            }
            kept.push(code);
            self.pos += 1;
        }
        self.closed_up = self.pos;
        self.pos -= kept.len();
        self.text[self.pos..self.closed_up].copy_from_slice(&kept);
    }

    /// Step over blanks and, if `comments`, over comments.
    fn skip_spacing(&mut self, comments: bool) {
        let boost = self.boost;
        let line_end = |c| match c {
            '\n' | '\r' => true,
            '\u{c}' => boost,
            _ => !boost && matches!(c, '\u{85}' | '\u{2028}'),
        };
        loop {
            match self.at(0) {
                '#' if comments => {
                    while self.pos < self.text.len() && !line_end(self.at(0)) {
                        self.pos += 1;
                    }
                    if boost && self.before == Before::Repetition {
                        self.before = Before::Nothing;
                    }
                }
                c if is_blank(c) => self.pos += 1,
                '\u{85}' | '\u{200e}' | '\u{200f}' | '\u{2028}' | '\u{2029}' if !boost => {
                    self.pos += 1
                }
                _ => return,
            }
        }
    }

    /// Copy characters that mean the same in the `regex` crate.
    fn copy(&mut self, length: usize) {
        for _ in 0..length {
            self.out.push(self.at(0));
            self.pos += 1;
        }
    }

    fn repetition(&mut self, before: Before, length: usize) -> Result<(), Fault> {
        self.before = match (before, self.at(0)) {
            (Before::Atom, _) => Before::Repetition,
            (Before::Repetition, '?') if self.boost && self.at(1) == '+' => {
                return unsupported("repetition", "?+");
            }
            (Before::Repetition, '?') => Before::Nothing,
            (Before::Repetition, '+') => return unsupported("repetition", "++"),
            _ => return Err(Fault::Invalid),
        };
        let end = self.pos + length;
        let mut is_upper = false;
        while self.pos < end {
            let is_negative = length > 1 && self.at(0) == '-';
            if self.boost && is_upper && (is_negative || self.at(0).is_ascii_digit()) {
                self.pos += usize::from(is_negative);
                let digits = (0..).map(|i| self.at(i)).take_while(char::is_ascii_digit);
                let digits: String = digits.collect();
                // No text is that long, and a negative upper limit is none.
                let most = if is_negative { 0 } else { i64::from(i32::MAX) };
                if !digits.parse::<i64>().is_ok_and(|limit| limit > most) {
                    self.out.push_str(&digits);
                }
                self.pos += digits.len();
            } else if is_blank(self.at(0)) || length > 1 && self.at(0) == '+' {
                self.pos += 1;
            } else {
                is_upper = self.at(0) == ',';
                self.copy(1);
            }
        }
        Ok(())
    }

    /// The length of the repetition `{n}`, `{n,}` or `{n,m}` at `pos`. Boost allows blanks in it, a
    /// `+` before a number and a `-` before the second one.
    fn count(&self) -> Option<usize> {
        let skip = |from: usize, what: fn(char) -> bool| {
            let is_end = |&i: &usize| !what(self.at(i));
            (from..).find(is_end).unwrap_or(from)
        };
        let blanks = |from| match self.boost {
            true => skip(from, is_blank),
            false => from,
        };
        let digits = |from| skip(from, |c| c.is_ascii_digit());
        let sign = |from: usize, signs: &[char]| {
            let is_signed = self.boost && signs.contains(&self.at(from));
            from + usize::from(is_signed && self.at(from + 1).is_ascii_digit())
        };
        let least = sign(blanks(1), &['+']);
        let mut end = blanks(digits(least));
        if self.at(end) == ',' {
            end = blanks(digits(sign(blanks(end + 1), &['+', '-'])));
        }
        (self.at(least).is_ascii_digit() && self.at(end) == '}').then_some(end + 1)
    }

    /// A brace that belongs to no repetition: a character in Boost, an error in ICU.
    fn brace(&mut self) -> Result<(), Fault> {
        if !self.boost {
            return Err(Fault::Invalid);
        }
        let code = self.take()?;
        self.push(code);
        Ok(())
    }

    fn escape_outside_sets(&mut self) -> Result<(), Fault> {
        let letter = self.at(1);
        match letter {
            '1'..='9' => return unsupported("backreference", &format!("\\{letter}")),
            'k' if matches!(self.at(2), '<' | '{' | '\'') => {
                return unsupported("named backreference", "\\k");
            }
            'k' => return Err(Fault::Invalid),
            'G' | 'K' | 'N' | 'Q' | 'R' | 'X' | 'Z' => {
                return unsupported("escape", &format!("\\{letter}"));
            }
            'C' | 'E' | 'g' | 'p' | 'P' if self.boost => {
                return unsupported("escape", &format!("\\{letter}"));
            }
            'p' | 'P' => return self.property(),
            'A' | 'b' | 'B' | 'z' => {
                self.before = Before::Nothing;
                self.copy(2);
                return Ok(());
            }
            '<' | '>' if self.boost => {
                self.before = Before::Nothing;
                self.copy(2);
                return Ok(());
            }
            // The start and the end of the whole text.
            '`' | '\'' if self.boost => {
                self.before = Before::Nothing;
                self.out.push_str(if letter == '`' { "\\A" } else { "\\z" });
            }
            _ => {
                if self.boost
                    && let Some(class) = boost_shorthand(letter)
                {
                    let caret = if letter.is_ascii_uppercase() { "^" } else { "" };
                    self.out.push_str(&format!("[{caret}{class}]"));
                } else if !self.boost
                    && let Some(class) = icu_shorthand(letter)
                {
                    self.out.push_str(class);
                } else {
                    self.pos += 1;
                    let code = self.escaped()?;
                    self.push(code);
                    return Ok(());
                }
            }
        }
        self.pos += 2;
        Ok(())
    }

    /// The literal character of an escape; `pos` is behind the backslash.
    fn escaped(&mut self) -> Result<u32, Fault> {
        let code = self.take()?;
        Ok(match char::from_u32(code).unwrap_or('\0') {
            'a' => 7,
            'b' if self.boost => 8,
            'e' => 27,
            'f' => 12,
            'n' => 10,
            'r' => 13,
            't' => 9,
            'v' => 11,
            'c' => self.take()? % 32,
            'x' if self.at(0) == '{' => {
                self.pos += 1;
                let code = self.number(16, if self.boost { usize::MAX } else { 6 })?;
                if self.take()? != u32::from('}') {
                    return Err(Fault::Invalid);
                }
                code
            }
            'x' => self.number(16, 2)?,
            'u' | 'U' if !self.boost => {
                let (start, digits) = (self.pos, if code == u32::from('u') { 4 } else { 8 });
                let code = self.number(16, digits)?;
                if self.pos < start + digits {
                    return Err(Fault::Invalid);
                }
                code
            }
            '0' if self.boost && !self.at(0).is_digit(8) => 0,
            '0' => self.number(8, 3)?,
            '1'..='9' if self.boost => return Err(Fault::Invalid),
            'N' => return unsupported("escape", "\\N"),
            'Q' if !self.boost => return unsupported("escape", "\\Q"),
            _ => code,
        })
    }

    /// A number of one to `most` digits. An octal one ends in ICU before it passes 255. In Boost it has
    /// to stay below 128, and so has one in braces. Blanks, a `+` and a `0x` count as digits of a
    /// hexadecimal one there.
    fn number(&mut self, radix: u32, most: usize) -> Result<u32, Fault> {
        let end = self.pos.saturating_add(most);
        if self.boost && radix == 16 {
            while self.pos < end && is_blank(self.at(0)) {
                self.pos += 1;
            }
            self.pos += usize::from(self.pos < end && self.at(0) == '+');
            if self.pos + 1 < end && self.at(0) == '0' && matches!(self.at(1), 'x' | 'X') {
                self.pos += 2;
            }
        }
        let start = self.pos;
        let mut value = 0u32;
        while let Some(digit) = self.at(0).to_digit(radix) {
            let next = value.saturating_mul(radix).saturating_add(digit);
            if self.pos == end || (!self.boost && radix == 8 && next > 255) {
                break;
            }
            value = next;
            self.pos += 1;
        }
        let limit = match self.boost {
            true if radix == 8 || most > 2 => 128,
            true => 256,
            false => 0x11_0000,
        };
        if self.pos == start || value >= limit {
            return Err(Fault::Invalid);
        }
        Ok(value)
    }

    /// `\p{name}` or `\P{name}` of ICU, copied as it is.
    fn property(&mut self) -> Result<(), Fault> {
        self.copy(2);
        self.drop_spacing();
        let rest = &self.text[self.pos..];
        let end = rest.iter().position(|&c| c == u32::from('}'));
        let end = end.filter(|_| self.at(0) == '{').ok_or(Fault::Invalid)?;
        self.copy(end + 1);
        Ok(())
    }

    /// The name in `[:name:]`, `[.name.]` or `[=name=]`; `pos` is at the opening bracket. A name has
    /// at least one character and ends at the next `mark`, which a bracket must follow.
    fn name(&self, mark: char) -> Option<String> {
        let start = self.pos + 2;
        let rest = self.text.get(start + 1..)?;
        let end = start + 1 + rest.iter().position(|&c| c == u32::from(mark))?;
        if self.text.get(end + 1) != Some(&u32::from(']')) {
            return None;
        }
        let name = self.text[start..end].iter().copied();
        name.map(char::from_u32).collect()
    }

    /// Open a set in `out` and step over its `[` or `[^`; the place where its members begin.
    fn open_set(&mut self) -> usize {
        self.out.push('[');
        self.pos += 1;
        if !self.boost {
            self.drop_spacing();
        }
        if self.at(0) == '^' {
            self.out.push('^');
            self.pos += 1;
        }
        self.pos
    }

    /// A bracket expression by the rules of Boost.
    fn boost_set(&mut self) -> Result<(), Fault> {
        let start = self.open_set();
        // Boost joins the negated classes of a set: `[\D\S]` holds what is neither.
        let mut negated = String::new();
        loop {
            match self.at(0) {
                ']' if self.pos > start => {
                    self.pos += 1;
                    if !negated.is_empty() {
                        self.out.push_str(&format!("[^{negated}]"));
                    }
                    self.out.push(']');
                    return Ok(());
                }
                '[' if self.at(1) == ':' => {
                    let name = self.name(':').ok_or(Fault::Invalid)?.to_ascii_lowercase();
                    self.pos += name.len() + 4;
                    match name.strip_prefix('^') {
                        Some(name) => negated += boost_class(name).ok_or(Fault::Invalid)?,
                        None => self.out += boost_class(&name).ok_or(Fault::Invalid)?,
                    }
                }
                '[' if self.at(1) == '=' => {
                    let name = self.name('=').ok_or(Fault::Invalid)?;
                    return unsupported("equivalence class", &format!("[={name}=]"));
                }
                // In a set, `\v` is the character 11 but `\V` the negated class.
                '\\' if self.at(1) != 'v' && boost_shorthand(self.at(1)).is_some() => {
                    let class = boost_shorthand(self.at(1)).unwrap_or_default();
                    if self.at(1).is_ascii_uppercase() {
                        negated += class;
                    } else {
                        self.out += class;
                    }
                    self.pos += 2;
                }
                _ => {
                    let first = self.pos == start;
                    let low = self.boost_literal(first)?;
                    self.push(low);
                    if self.at(0) == '-' && self.at(1) != ']' {
                        self.pos += 1;
                        let high = self.boost_literal(first)?;
                        // Behind a range, a dash is only allowed as the last member.
                        if low > high || (self.at(0) == '-' && self.at(1) != ']') {
                            return Err(Fault::Invalid);
                        }
                        self.out.push('-');
                        self.push(high);
                    }
                }
            }
        }
    }

    fn boost_literal(&mut self, first: bool) -> Result<u32, Fault> {
        match self.at(0) {
            '-' if !first && self.at(1) != ']' => Err(Fault::Invalid),
            '\\' => {
                self.pos += 1;
                self.escaped()
            }
            '[' if self.at(1) == '.' => {
                let name = self.name('.').ok_or(Fault::Invalid)?;
                let mut chars = name.chars();
                match (chars.next(), chars.next()) {
                    (Some(c), None) => {
                        self.pos += 5;
                        Ok(u32::from(c))
                    }
                    _ => unsupported("collating element", &format!("[.{name}.]")),
                }
            }
            _ => self.take(),
        }
    }

    /// A bracket expression by the rules of ICU.
    fn icu_set(&mut self) -> Result<(), Fault> {
        if self.at(1) == ':'
            && let Some(name) = self.name(':').filter(|name| name != "^")
        {
            if name.contains(['{', '}']) {
                return Err(Fault::Invalid);
            }
            self.pos += name.chars().count() + 4;
            self.icu_class(&name);
            return Ok(());
        }
        self.open_scope()?;
        let start = self.open_set();
        // Where the union that the next operator works on begins in `out`.
        let mut operand = self.out.len();
        // Whether a set around the operation of a single `&` or `-` is open.
        let mut inner = false;
        let mut last = Last::Start;
        loop {
            self.drop_spacing();
            let c = self.at(0);
            let operator = matches!(c, '&' | '-') && last != Last::Operator;
            // `\d` and the like and a plain `&` or `-` join the right operand, the rest the result.
            let class = c == '\\' && self.class_letter(1);
            let double = operator && self.at(1) == c;
            if inner && (double || !class && !matches!(c, '&' | '-')) {
                self.out.push(']');
                inner = false;
            }
            match c {
                ']' if self.pos > start => {
                    if last == Last::Operator {
                        return Err(Fault::Invalid);
                    }
                    self.pos += 1;
                    self.scopes.pop();
                    self.out.push(']');
                    return Ok(());
                }
                '[' => {
                    self.icu_set()?;
                    last = Last::Set;
                }
                _ if double => {
                    if last == Last::Start {
                        return Err(Fault::Invalid);
                    }
                    self.out.extend([c, c]);
                    self.pos += 2;
                    operand = self.out.len();
                    last = Last::Operator;
                }
                // Between two sets a single `&` or `-` works, too, on all members so far.
                _ if operator && last == Last::Set && self.at(1) == '[' => {
                    if !std::mem::replace(&mut inner, true) {
                        self.out.insert(operand, '[');
                    }
                    self.out.extend([c, c]);
                    self.pos += 1;
                    self.icu_set()?;
                }
                '\\' if matches!(self.at(1), 'p' | 'P') => {
                    self.property()?;
                    last = Last::Set;
                }
                '\\' if icu_shorthand(self.at(1)).is_some() => {
                    self.out
                        .push_str(icu_shorthand(self.at(1)).unwrap_or_default());
                    self.pos += 2;
                    last = Last::Member;
                }
                _ => {
                    let low = self.icu_literal()?;
                    self.push(low);
                    if last == Last::Operator || !matches!(c, '&' | '-') {
                        self.literal = Some(low);
                    }
                    self.drop_spacing();
                    if self.at(0) == '-' && !matches!(self.at(1), '-' | '[' | ']') {
                        self.pos += 1;
                        let escaped = self.at(0) == '\\';
                        if escaped && matches!(self.at(1), 'd' | 'D' | 's' | 'S' | 'w' | 'W') {
                            return Err(Fault::Invalid);
                        }
                        // The letter of any other class is the end itself.
                        self.pos += usize::from(escaped && self.class_letter(1));
                        let high = self.icu_literal()?;
                        // Behind a plain `&`, the range begins at the literal before it, which can
                        // even belong to an earlier set.
                        let low = self.literal.filter(|&low| low <= high);
                        self.push(low.ok_or(Fault::Invalid)?);
                        self.out.push('-');
                        self.push(high);
                    }
                    last = Last::Member;
                }
            }
        }
    }

    /// Whether a backslash in front of the character `ahead` makes it a class of ICU.
    fn class_letter(&self, ahead: usize) -> bool {
        matches!(self.at(ahead), 'p' | 'P') || icu_shorthand(self.at(ahead)).is_some()
    }

    fn icu_literal(&mut self) -> Result<u32, Fault> {
        if self.at(0) == '\\' {
            self.pos += 1;
            return self.escaped();
        }
        self.take()
    }

    /// `[:name:]`: the POSIX names stand for Unicode properties, any other name is one itself.
    fn icu_class(&mut self, name: &str) {
        let (caret, name) = match name.strip_prefix('^') {
            Some(rest) => ("^", rest),
            None => ("", name),
        };
        let other = format!("\\p{{{name}}}");
        let members = match name.to_ascii_lowercase().as_str() {
            "alnum" => "\\p{Alphabetic}\\p{Nd}",
            "alpha" => "\\p{Alphabetic}",
            "ascii" => "\\x00-\\x7F",
            "blank" => "\\t\\p{Zs}",
            "cntrl" => "\\p{Cc}",
            "digit" => "\\p{Nd}",
            "graph" => "[^\\p{White_Space}\\p{Cc}\\p{Cn}]",
            "lower" => "\\p{Lowercase}",
            "print" => "[^\\p{Cc}\\p{Cn}\\p{Zl}\\p{Zp}]",
            "punct" => "\\p{P}",
            "space" => "\\p{White_Space}",
            "upper" => "\\p{Uppercase}",
            "word" => "\\w",
            "xdigit" => "\\p{Nd}\\p{Hex_Digit}",
            _ => &other,
        };
        self.out.push_str(&format!("[{caret}{members}]"));
    }
}

/// The text that takes the place of a match of a pattern of ICU.
#[derive(Debug, Clone)]
pub enum Template {
    /// Texts, and the group that comes behind each of them.
    Pieces(Vec<(String, Option<usize>)>),
    /// The result is empty, unless nothing matches.
    Nothing,
}

/// Reads `text`, which takes the place of a match of `re`.
pub fn template(re: &regex::Regex, text: &str) -> Result<Template, SessionError> {
    let pieces: Vec<(String, Option<usize>)> = if text.contains(['$', '\\']) {
        let codes: Vec<u32> = text.chars().map(u32::from).collect();
        let named = |name: &str| re.capture_names().position(|other| other == Some(name));
        let pieces = icu_replacement(&codes, re.captures_len() - 1, named);
        let pieces = pieces.map_err(|err| SessionError::not_implemented(err.to_string()))?;
        let Some(pieces) = pieces else {
            // The `regex` crate does not count a last group that cannot take part.
            if ["{0}", "{0,0}"]
                .iter()
                .any(|none| re.as_str().contains(none))
            {
                let message = "replacement text: a group that is repeated 0 times is not supported";
                return Err(SessionError::not_implemented(message));
            }
            return Ok(Template::Nothing);
        };
        let to_text = |codes: Vec<u32>| codes.into_iter().filter_map(char::from_u32).collect();
        let pieces = pieces.into_iter();
        pieces
            .map(|(codes, group)| (to_text(codes), group))
            .collect()
    } else {
        vec![(text.to_string(), None)]
    };
    Ok(Template::Pieces(pieces))
}

/// `text` with the first match of a pattern of ICU, or `all` of them, replaced by `template`.
pub fn replace(
    re: &regex::Regex,
    text: &str,
    template: &str,
    all: bool,
) -> Result<String, SessionError> {
    let template = self::template(re, template)?;
    let mut out = Vec::with_capacity(text.len());
    replace_by(re, text, &template, all, &mut out);
    Ok(String::from_utf8(out).unwrap_or_default())
}

/// As [`replace`], appended to `out`. Unlike in the `regex` crate, an empty match counts right
/// behind another match, too.
pub fn replace_by(
    re: &regex::Regex,
    text: &str,
    template: &Template,
    all: bool,
    out: &mut Vec<u8>,
) {
    let Template::Pieces(pieces) = template else {
        if !re.is_match(text) {
            out.extend_from_slice(text.as_bytes());
        }
        return;
    };
    let has_groups = pieces.len() > 1;
    let (mut copied, mut from) = (0, 0);
    while from <= text.len() {
        let groups = has_groups.then(|| re.captures_at(text, from)).flatten();
        let found = match &groups {
            Some(groups) => groups.get(0),
            None => re.find_at(text, from).filter(|_| !has_groups),
        };
        let Some(found) = found else { break };
        out.extend_from_slice(&text.as_bytes()[copied..found.start()]);
        for (piece, group) in pieces {
            out.extend_from_slice(piece.as_bytes());
            let group = group.and_then(|group| groups.as_ref()?.get(group));
            out.extend_from_slice(group.map_or("", |group| group.as_str()).as_bytes());
        }
        copied = found.end();
        if !all {
            break;
        }
        from = copied;
        if found.is_empty() {
            from += text[copied..].chars().next().map_or(1, char::len_utf8);
        }
    }
    out.extend_from_slice(&text.as_bytes()[copied..]);
}

/// The members of a named class of Boost.
fn boost_class(name: &str) -> Option<&'static str> {
    Some(match name {
        "alnum" => "[:alnum:]",
        "alpha" => "[:alpha:]",
        "blank" => "\\t\\x0B\\x20",
        "cntrl" => "[:cntrl:]",
        "d" | "digit" => "[:digit:]",
        "graph" => "[:graph:]",
        "h" => "\\t\\x20",
        "l" | "lower" => "[:lower:]",
        "print" => "[:print:]",
        "punct" => "[:punct:]",
        "s" | "space" => "[:space:]",
        "u" | "upper" => "[:upper:]",
        "v" => "\\n-\\r",
        "w" | "word" => "[:word:]",
        "xdigit" => "[:xdigit:]",
        _ => return None,
    })
}

/// The class behind a Boost escape such as `\d`; a capital letter means everything else.
fn boost_shorthand(letter: char) -> Option<&'static str> {
    Some(match letter.to_ascii_lowercase() {
        'd' => "[:digit:]",
        'h' => "\\t\\x20",
        'l' => "[:lower:]",
        's' => "[:space:]",
        'u' => "[:upper:]",
        'v' => "\\n-\\r",
        'w' => "[:word:]",
        _ => return None,
    })
}

/// The set behind an ICU escape such as `\d`, as one item of a bracket expression.
fn icu_shorthand(letter: char) -> Option<&'static str> {
    Some(match letter {
        'd' => "\\d",
        'D' => "\\D",
        's' => "\\s",
        'S' => "\\S",
        'w' => "\\w",
        'W' => "\\W",
        'h' => "[\\t\\p{Zs}]",
        'H' => "[^\\t\\p{Zs}]",
        'v' => "[\\n-\\r\\x85\\x{2028}\\x{2029}]",
        'V' => "[^\\n-\\r\\x85\\x{2028}\\x{2029}]",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsupported_features_are_refused() {
        for pattern in [
            "a(?=b)",
            "(?<!x)y",
            "(?<=a)b",
            "(?!x)",
            r"(a)\1",
            r"(a)(b)\2",
            r"(?<n>a)\k<n>",
            r"[a]\1",
            r"[]]\1",
            r"[^]](?=x)",
            r"[[:digit:]](?=x)",
            r"\\\1",
            r"\Qa\E",
            "a++b",
            "(?x)a (?#n) b",
            "(?x)(?#n)\n:a)",
            "(?x)[a #(\n ] (?#n)",
        ] {
            assert_eq!(
                compile_bytes(pattern, false).unwrap_err().rc(),
                199,
                "{pattern}"
            );
            assert_eq!(
                compile_unicode(pattern, false).unwrap_err().rc(),
                199,
                "{pattern}"
            );
        }
        for pattern in [
            r"\\1",
            r"([0-9]+)-x",
            "[(?=]",
            r"\(?\=",
            r"[\\1]",
            "[]a](?:b)",
            "[^](?=]",
            "[[:alpha:](?=]x",
            r"a\(?!b\)",
            "(?i)abc",
            "(?:ab)+",
        ] {
            assert!(
                compile_bytes(pattern, false).unwrap().is_some(),
                "{pattern}"
            );
            assert!(
                compile_unicode(pattern, false).unwrap().is_some(),
                "{pattern}"
            );
        }
    }
}
