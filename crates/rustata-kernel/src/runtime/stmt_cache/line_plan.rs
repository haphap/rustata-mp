//! Lines of a loop that are read once: `local`, `scalar`, the headers `if`, `else` and `while`, and
//! the same two in front of a command (`if exp command`).
//!
//! A line is expanded and parsed anew on every pass, although only the contents of its macros differ.
//! Here it is parsed once, with a stand-in for each reference, and a pass puts the contents into the
//! parsed expression. That is the same expression as long as each content is one operand (a number,
//! a name, or text inside a string literal), so anything else (`` `x' `` holding `a + b`, or nothing
//! at all) leaves the pass to the general way, before anything has happened. The values are computed
//! by the same [`eval_expr`] either way.

use crate::dataset::StataNum;
use crate::estimation::postest::contains_matrix_scalar_func;
use crate::runtime::control_flow::{
    holds_as_condition, leading_word, opens_if_block, split_condition,
};
use crate::runtime::expr::{BinaryOp, Expr, UnaryOp, eval_expr, parse_expr, stata_value_to_scalar};
use crate::runtime::macros::{
    closes_compound_quote, contains_any, escapes_behind, global_name_len, hold_no_reference,
    is_local_macro_name, is_macro_name_byte, split_function_name,
};
use crate::runtime::source::is_valid_stata_name;
use crate::runtime::stmt_cache::CachedStmtSlot;
use crate::runtime::stmt_cache::command_plan::Items;
use crate::runtime::{
    DisplayTarget, SmallPrefixes, expression_text, increment_local, macro_literal_value,
    peel_prefixes, split_command_word,
};
use crate::session::{SessionError, StataMissing, StataScalar, StataSession};

/// How often the general way runs a line before it is read here: reading costs as much as several
/// passes save.
const RUNS_BEFORE: u8 = 3;

/// After this many passes in a row that the general way had to run, a line is no longer tried here.
const MAX_MISSES: u8 = 8;

/// The bytes that a text may take up while it waits for the next call of its program. Room for a
/// longer one is given back: a session can hold thousands of lines that each saw a long macro once.
const KEPT_BYTES: usize = 256;

/// Give back the room of a long `text` whose contents are no longer needed.
pub(crate) fn forget_text(text: &mut String) {
    if text.capacity() > KEPT_BYTES {
        *text = String::new();
    }
}

/// A piece of a line: text as typed, or a macro.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Piece {
    /// A backtick in it opens a compound quote.
    Text(String),
    Macro(Reference),
}

/// A reference to a macro by its name alone.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Reference {
    name: String,
    form: Form,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Form {
    /// `` `name' ``
    Local,
    /// `$name`
    Global,
    /// `${name}`
    Braced,
}

impl Reference {
    /// The reference at the start of `text`, a backtick or `$`.
    fn read(text: &str) -> Option<Self> {
        let (form, name) = match text.as_bytes() {
            [b'`', ..] => (Form::Local, &text[1..]),
            [_, b'{', ..] => (Form::Braced, &text[2..]),
            _ => (Form::Global, &text[1..]),
        };
        let (len, close) = match form {
            Form::Local => {
                let name = name.bytes().take_while(|b| is_macro_name_byte(*b));
                (name.count(), "'")
            }
            Form::Global => (global_name_len(name), ""),
            Form::Braced => (global_name_len(name), "}"),
        };
        let (name, rest) = name.split_at(len);
        // Stata itself supplies `$S_DATE` and the like.
        let is_system = form != Form::Local && name.starts_with("S_");
        (len > 0 && rest.starts_with(close) && !is_system).then(|| Self {
            name: name.to_string(),
            form,
        })
    }

    /// How many bytes it takes in the line.
    fn typed_len(&self) -> usize {
        let around = match self.form {
            Form::Local => 2,
            Form::Global => 1,
            Form::Braced => 3,
        };
        self.name.len() + around
    }

    fn value<'a>(&self, session: &'a StataSession) -> &'a str {
        let value = match self.form {
            Form::Local => session.local_macro(&self.name),
            Form::Global | Form::Braced => session.global_macro(&self.name),
        };
        value.unwrap_or_default()
    }

    /// Whether it holds one of the `wanted` characters.
    fn has<const N: usize>(&self, session: &StataSession, wanted: [u8; N]) -> bool {
        contains_any(self.value(session), wanted)
    }

    /// Whether its contents can be all of a string literal ([`is_literal`]).
    fn is_literal(&self, session: &StataSession, compound: bool) -> bool {
        let text = self.value(session);
        hold_no_reference(text) && is_literal(text, compound)
    }

    /// Whether it holds text that needs no more expansion, and nothing that looks like a weight or
    /// an element.
    fn is_plain(&self, session: &StataSession) -> bool {
        !self.has(session, *b"`$[")
    }
}

/// The pieces of `text`, `None` where it holds a reference by more than a name, or a backslash that
/// may escape one.
pub(super) fn pieces(text: &str) -> Option<Vec<Piece>> {
    let mut out = Vec::new();
    let (mut start, mut at) = (0, 0);
    while let Some(next) = text[at..].find(['`', '$']) {
        at += next;
        if text[..at].ends_with('\\') {
            return None;
        }
        if text[at..].starts_with("`\"") {
            at += 2;
            continue;
        }
        let reference = Reference::read(&text[at..])?;
        if start < at {
            out.push(Piece::Text(text[start..at].to_string()));
        }
        at += reference.typed_len();
        start = at;
        out.push(Piece::Macro(reference));
    }
    if start < text.len() {
        out.push(Piece::Text(text[start..].to_string()));
    }
    Some(out)
}

/// Append `pieces` with the contents of their macros to `out`, unless one of them needs more than to
/// be copied.
pub(super) fn fill_text(session: &StataSession, pieces: &[Piece], out: &mut String) -> Option<()> {
    for (i, piece) in pieces.iter().enumerate() {
        match piece {
            Piece::Text(text) => out.push_str(text),
            Piece::Macro(reference) => {
                let value = reference.value(session);
                // A backslash at the end may escape what comes next.
                let may_escape = || match pieces.get(i + 1) {
                    None => false,
                    Some(Piece::Text(text)) => text.starts_with('`'),
                    Some(Piece::Macro(_)) => true,
                };
                if !hold_no_reference(value) || escapes_behind(value) > 0 && may_escape() {
                    return None;
                }
                out.push_str(value);
            }
        }
    }
    Some(())
}

/// Whether a macro of `pieces` holds a brace, which can open a block in a line of a stream.
pub(super) fn holds_brace(session: &StataSession, pieces: &[Piece]) -> bool {
    pieces.iter().any(|piece| match piece {
        Piece::Text(_) => false,
        Piece::Macro(reference) => reference.has(session, *b"{"),
    })
}

/// Text with macros in it.
#[derive(Debug)]
pub(crate) struct Filled(Vec<Piece>);

impl Filled {
    /// `text`, if it has macros and they are plain references.
    pub(crate) fn new(text: &str) -> Option<Self> {
        let pieces = pieces(text)?;
        let has_macro = pieces.iter().any(|piece| !matches!(piece, Piece::Text(_)));
        has_macro.then_some(Self(pieces))
    }

    /// The text with the contents of its macros, unless one of them needs more than to be copied.
    pub(crate) fn text(&self, session: &StataSession) -> Option<String> {
        let mut text = String::new();
        fill_text(session, &self.0, &mut text)?;
        Some(text)
    }
}

/// What a pass puts into an expression, and where: the number of the expression, and those of the
/// operands on the way down.
#[derive(Debug)]
struct Slot {
    exp: usize,
    path: Vec<usize>,
    value: SlotValue,
}

#[derive(Debug)]
enum SlotValue {
    /// The number in this macro, which may have a sign if `signed`, or the name if `named`.
    Operand {
        reference: Reference,
        signed: bool,
        named: bool,
    },
    /// The text of a string literal, which may be in `compound` quotes.
    Text { pieces: Vec<Piece>, compound: bool },
}

/// Whether `text`, which the macros of a string literal have made, is all of that literal, and
/// nothing in it is looked for in a whole line: a matrix, a date or a block.
fn is_literal(text: &str, compound: bool) -> bool {
    is_inside(text, compound) && !contains_any(text, *b"[({")
}

/// Whether `text` stays between the quotes of a string literal.
fn is_inside(text: &str, compound: bool) -> bool {
    if compound {
        // One quote behind the backtick, or before the apostrophe, belongs to the pair around it.
        !text.starts_with('\'') && !closes_compound_quote(text)
    } else {
        !contains_any(text, *b"\"")
    }
}

/// [`is_literal`] in a command, where braces are looked for before: parentheses are only those of a
/// matrix, as dates in quotes are left alone.
fn is_literal_of_command(text: &str, compound: bool) -> bool {
    is_inside(text, compound) && !contains_any(text, *b"[`") && !contains_matrix_scalar_func(text)
}

/// The expressions of a command with macros in them.
#[derive(Debug)]
pub(super) struct Template {
    exps: Vec<Expr>,
    slots: Vec<Slot>,
    /// What the text of a string literal has to be.
    is_literal: fn(&str, bool) -> bool,
    /// They have a function, which may be a running sum.
    has_call: bool,
    /// The only one compares the text of one macro with `""`, and holds if that is empty, or if it is not.
    holds_if_empty: Option<bool>,
}

/// The operands of `exp`.
fn operands(exp: &mut Expr) -> Vec<&mut Expr> {
    match exp {
        Expr::Subscript { index, .. } => vec![index],
        Expr::Call { args, .. } => args.iter_mut().collect(),
        Expr::Unary { expr, .. } => vec![expr],
        Expr::Binary { left, right, .. } => vec![left, right],
        Expr::Num(_) | Expr::Str(_) | Expr::Ident(_) | Expr::TsVar { .. } | Expr::Coef(_) => {
            Vec::new()
        }
    }
}

/// The operand of `exp` at the end of `path`.
fn operand<'a>(mut exp: &'a mut Expr, path: &[usize]) -> &'a mut Expr {
    for &at in path {
        exp = match exp {
            Expr::Subscript { index, .. } => index,
            Expr::Call { args, .. } => &mut args[at],
            Expr::Unary { expr, .. } => expr,
            Expr::Binary { left, right, .. } => match at {
                0 => left,
                _ => right,
            },
            _ => unreachable!("the path of an operand"),
        };
    }
    exp
}

/// Whether `matches` holds for `exp` or one of its operands.
fn any_operand(exp: &mut Expr, matches: fn(&Expr) -> bool) -> bool {
    matches(exp)
        || operands(exp)
            .into_iter()
            .any(|exp| any_operand(exp, matches))
}

/// Whether `exp` may be `c(noisily)`, which `quietly` and `noisily` in front of a line change: a plan
/// computes its values before them.
fn depends_on_prefix(exp: &Expr) -> bool {
    match exp {
        Expr::Call { name, args } if name == "c" => {
            !matches!(args.as_slice(), [Expr::Ident(setting)] if setting != "noisily")
        }
        _ => false,
    }
}

/// The paths of the operands of `exp` that equal `wanted`.
fn find_operands(exp: &mut Expr, wanted: &Expr, at: &mut Vec<usize>, found: &mut Vec<Vec<usize>>) {
    if exp == wanted {
        found.push(at.clone());
    }
    for (i, operand) in operands(exp).into_iter().enumerate() {
        at.push(i);
        find_operands(operand, wanted, at, found);
        at.pop();
    }
}

/// The text of an expression in parts, with stand-ins for its macros.
struct Probe {
    parts: Vec<String>,
    /// The number of its part, and what belongs there, for each stand-in.
    slots: Vec<(usize, SlotValue)>,
}

/// A string literal up to where it was read.
struct Literal {
    pieces: Vec<Piece>,
    compound: bool,
}

impl Probe {
    /// `None` where the contents of a macro may join the text beside it. If `are_items`, a blank
    /// ends an expression.
    fn of(pieces: &[Piece], are_items: bool) -> Option<Self> {
        let mut probe = Self {
            parts: Vec::new(),
            slots: Vec::new(),
        };
        // The string literal that is open.
        let mut literal: Option<Literal> = None;
        for (i, piece) in pieces.iter().enumerate() {
            match (piece, &mut literal) {
                (Piece::Macro(_), Some(literal)) => literal.pieces.push(piece.clone()),
                (Piece::Macro(reference), None) => {
                    let (before, after) = (i.checked_sub(1).map(|i| &pieces[i]), pieces.get(i + 1));
                    let is_item =
                        are_items && ends_in_blank(before, true) && ends_in_blank(after, false);
                    if !(is_item || stands_alone(before, true) && stands_alone(after, false)) {
                        return None;
                    }
                    let operand = SlotValue::Operand {
                        reference: reference.clone(),
                        signed: false,
                        named: false,
                    };
                    probe.push_slot(stand_in(probe.slots.len()).to_string(), operand);
                }
                (Piece::Text(text), _) => probe.push_text(text, &mut literal)?,
            }
        }
        literal.is_none().then_some(probe)
    }

    fn push_slot(&mut self, stand_in: String, value: SlotValue) {
        self.slots.push((self.parts.len(), value));
        self.parts.push(stand_in);
    }

    /// Add `text`, whose quotes open and close `literal`. `None` with one pair of compound quotes
    /// inside another.
    fn push_text(&mut self, mut text: &str, literal: &mut Option<Literal>) -> Option<()> {
        loop {
            let quote = match literal {
                None => text.find('"').map(|at| match text[..at].ends_with('`') {
                    true => (at - 1, "`\""),
                    false => (at, "\""),
                }),
                Some(Literal {
                    compound: false, ..
                }) => text.find('"').map(|at| (at, "\"")),
                Some(_) => text.find("\"'").map(|at| (at, "\"'")),
            };
            let (inside, rest) = text.split_at(quote.map_or(text.len(), |(at, _)| at));
            match literal {
                None => self.parts.push(inside.to_string()),
                Some(Literal { compound: true, .. }) if inside.contains('`') => return None,
                Some(_) if inside.is_empty() => {}
                Some(literal) => literal.pieces.push(Piece::Text(inside.to_string())),
            }
            let Some((_, quote)) = quote else {
                return Some(());
            };
            match literal.take() {
                None => {
                    *literal = Some(Literal {
                        pieces: Vec::new(),
                        compound: quote.len() == 2,
                    });
                }
                Some(literal) => self.push_literal(literal),
            }
            self.parts.push(quote.to_string());
            text = &rest[quote.len()..];
        }
    }

    /// Add what stands between the quotes of a string literal.
    fn push_literal(&mut self, Literal { pieces, compound }: Literal) {
        match pieces.as_slice() {
            [] => {}
            [Piece::Text(text)] => self.parts.push(text.clone()),
            _ => {
                let stand_in = text_stand_in(self.slots.len());
                self.push_slot(stand_in, SlotValue::Text { pieces, compound });
            }
        }
    }

    /// The text with `sample` in slot `i`.
    fn with_sample(&self, i: usize, sample: &str) -> String {
        let mut parts: Vec<&str> = self.parts.iter().map(String::as_str).collect();
        parts[self.slots[i].0] = sample;
        parts.concat()
    }
}

/// The number that stands for slot `i`.
fn stand_in(i: usize) -> u32 {
    7_340_033 + u32::try_from(i).unwrap_or(0) * 2
}

/// The text that stands for slot `i` in a string literal.
fn text_stand_in(i: usize) -> String {
    format!("zq{i}qz")
}

impl Template {
    /// Read `text`, an expression as typed whose value is computed before the prefixes of its line,
    /// if `accepts` takes it with its stand-ins.
    fn read(text: &str, accepts: impl Fn(&str) -> bool) -> Option<Self> {
        let probe = Probe::of(&pieces(text)?, false)?;
        if !accepts(&probe.parts.concat()) {
            return None;
        }
        let split = |text: &str| Some((vec![parse_expr(text).ok()?], ()));
        let (mut template, ()) = Self::of_probe(&probe, false, split)?;
        template.is_literal = is_literal;
        (!template.depends_on_prefix()).then_some(template)
    }

    /// Read the expressions that `split` finds in `text`, the rest of a command as typed, together
    /// with whatever else it finds. If they `are_items` of `display`, blanks are between them, and
    /// no macro may hold a name: some are no expression there (`_n`, `as`).
    pub(super) fn read_all<T: PartialEq>(
        text: &str,
        are_items: bool,
        split: impl Fn(&str) -> Option<(Vec<Expr>, T)>,
    ) -> Option<(Self, T)> {
        Self::of_probe(&Probe::of(&pieces(text)?, are_items)?, are_items, split)
    }

    fn of_probe<T: PartialEq>(
        probe: &Probe,
        are_items: bool,
        split: impl Fn(&str) -> Option<(Vec<Expr>, T)>,
    ) -> Option<(Self, T)> {
        let text = probe.parts.concat();
        // The coefficients and matrices in a line are replaced before the command runs.
        let has_reference = ["_b[", "_se[", "_coef[", ")["]
            .iter()
            .any(|reference| text.contains(reference));
        if has_reference || contains_matrix_scalar_func(&text) {
            return None;
        }
        let (mut exps, others) = split(&text)?;
        let is_coefficient = |exp: &Expr| matches!(exp, Expr::Coef(_));
        if exps.iter_mut().any(|exp| any_operand(exp, is_coefficient)) {
            return None;
        }
        let mut slots = Vec::new();
        for (i, (_, value)) in probe.slots.iter().enumerate() {
            let wanted = match value {
                SlotValue::Operand { .. } => number(f64::from(stand_in(i))),
                SlotValue::Text { .. } => Expr::Str(text_stand_in(i)),
            };
            let mut found = Vec::new();
            for (at, exp) in exps.iter_mut().enumerate() {
                let mut paths = Vec::new();
                find_operands(exp, &wanted, &mut Vec::new(), &mut paths);
                found.extend(paths.into_iter().map(|path| (at, path)));
            }
            let [(at, path)] = <[(usize, Vec<usize>); 1]>::try_from(found).ok()?;
            // Contents of every kind have to parse to the same expressions around them: a function
            // may keep the text of its argument, and a sign binds less than a power (`-2^2`).
            let reads = |sample: &str, value: Expr| {
                let mut wanted = exps.clone();
                *operand(&mut wanted[at], &path) = value;
                split(&probe.with_sample(i, sample))
                    .is_some_and(|(exps, rest)| exps == wanted && rest == others)
            };
            let value = match value {
                SlotValue::Operand { reference, .. } => {
                    let is_read = |sample: &&str| {
                        read_operand(sample, false, false).is_some_and(|value| reads(sample, value))
                    };
                    if !["12", ".25", "1.5e-07", ".", ".b"].iter().all(is_read) {
                        return None;
                    }
                    SlotValue::Operand {
                        reference: reference.clone(),
                        signed: reads("-12", negative(number(12.0))),
                        named: !are_items && reads("zq_a", Expr::Ident("zq_a".to_string())),
                    }
                }
                SlotValue::Text { pieces, compound } => {
                    let is_read = |sample: &&str| reads(sample, Expr::Str((*sample).to_string()));
                    let quoted = ["\"", "a \"b\" \"\""];
                    let quoted = quoted.iter().filter(|_| *compound);
                    let mut samples = ["", "a  b", " if = = , in 1", r"a\b\"].iter().chain(quoted);
                    if !samples.all(is_read) {
                        return None;
                    }
                    SlotValue::Text {
                        pieces: pieces.clone(),
                        compound: *compound,
                    }
                }
            };
            slots.push(Slot {
                exp: at,
                path,
                value,
            });
        }
        let has_call = |exp| any_operand(exp, |exp| matches!(exp, Expr::Call { .. }));
        let template = Self {
            has_call: exps.iter_mut().any(has_call),
            holds_if_empty: match exps.as_slice() {
                [exp] => Self::holds_if_empty(exp, &slots),
                _ => None,
            },
            exps,
            slots,
            is_literal: is_literal_of_command,
        };
        Some((template, others))
    }

    /// Whether one of the expressions may be `c(noisily)`.
    pub(super) fn depends_on_prefix(&mut self) -> bool {
        let mut exps = self.exps.iter_mut();
        exps.any(|exp| any_operand(exp, depends_on_prefix))
    }

    fn holds_if_empty(exp: &Expr, slots: &[Slot]) -> Option<bool> {
        let (Expr::Binary { op, left, right }, [Slot { path, value, .. }]) = (exp, slots) else {
            return None;
        };
        let other = match path.as_slice() {
            [0] => right,
            [1] => left,
            _ => return None,
        };
        let is_macro = matches!(value, SlotValue::Text { pieces, .. }
            if matches!(pieces.as_slice(), [Piece::Macro(_)]));
        let is_empty = matches!(other.as_ref(), Expr::Str(text) if text.is_empty());
        match op {
            BinaryOp::Eq if is_macro && is_empty => Some(true),
            BinaryOp::Ne if is_macro && is_empty => Some(false),
            _ => None,
        }
    }

    /// The value of such a comparison, without a copy of the text: a loop over the words of a list
    /// asks for it on every pass. `None` where the text has to be looked at.
    fn compared_with_empty(&self, session: &StataSession) -> Option<StataScalar> {
        let holds_if_empty = self.holds_if_empty?;
        let SlotValue::Text { pieces, compound } = &self.slots.first()?.value else {
            return None;
        };
        let [Piece::Macro(reference)] = pieces.as_slice() else {
            return None;
        };
        let text = reference.value(session);
        // Any other first character may stand for a byte that text cannot hold.
        let is_empty = match text.as_bytes() {
            [] => true,
            [b' '..=b'~', ..] => false,
            _ => return None,
        };
        let is_plain = reference.is_literal(session, *compound);
        is_plain.then(|| StataScalar::Float(f64::from(u8::from(is_empty == holds_if_empty))))
    }

    /// Whether `is_it` takes every macro.
    fn all_macros(&self, is_it: impl Fn(&Reference) -> bool) -> bool {
        self.slots.iter().all(|slot| match &slot.value {
            SlotValue::Operand { reference, .. } => is_it(reference),
            SlotValue::Text { pieces, .. } => pieces.iter().all(|piece| match piece {
                Piece::Text(_) => true,
                Piece::Macro(reference) => is_it(reference),
            }),
        })
    }

    /// Whether each macro is empty, an operand, or text that its string literal keeps inside: then
    /// what stands around the expression in its line means what it does as typed.
    fn fits(&self, session: &StataSession) -> bool {
        self.slots.iter().all(|slot| match &slot.value {
            SlotValue::Operand {
                reference,
                signed,
                named,
            } => {
                let value = reference.value(session);
                value.is_empty() || read_operand(value, *signed, *named).is_some()
            }
            SlotValue::Text { pieces, compound } => {
                if let [Piece::Macro(reference)] = pieces.as_slice() {
                    return reference.is_literal(session, *compound);
                }
                let mut text = String::new();
                fill_text(session, pieces, &mut text).is_some() && is_literal(&text, *compound)
            }
        })
    }

    /// Give back the long texts that the macros held.
    pub(super) fn forget(&mut self) {
        for Slot { exp, path, .. } in &self.slots {
            if let Expr::Str(text) = operand(&mut self.exps[*exp], path) {
                forget_text(text);
            }
        }
    }

    /// Put the contents of the macros into the expressions, or return `None` where the general way
    /// has to find them.
    pub(super) fn fill(&mut self, session: &StataSession) -> Option<()> {
        for Slot { exp, path, value } in &self.slots {
            let operand = operand(&mut self.exps[*exp], path);
            match value {
                SlotValue::Operand {
                    reference,
                    signed,
                    named,
                } => *operand = read_operand(reference.value(session), *signed, *named)?,
                SlotValue::Text { pieces, compound } => {
                    let mut text = match std::mem::replace(operand, Expr::Str(String::new())) {
                        Expr::Str(text) => text,
                        _ => String::new(),
                    };
                    text.clear();
                    fill_text(session, pieces, &mut text)?;
                    if !(self.is_literal)(&text, *compound) {
                        return None;
                    }
                    *operand = Expr::Str(text);
                }
            }
        }
        if self.has_call {
            crate::runtime::expr_ext::reset_running_sums();
        }
        Some(())
    }

    /// The expressions after [`Self::fill`].
    pub(super) fn exps(&self) -> &[Expr] {
        &self.exps
    }

    /// The value of the first expression now, or `None` where the general way has to find it.
    fn value(&mut self, session: &StataSession) -> Option<Result<StataScalar, SessionError>> {
        if let Some(value) = self.compared_with_empty(session) {
            return Some(Ok(value));
        }
        self.fill(session)?;
        Some(eval_expr(&self.exps[0], session, None).map(stata_value_to_scalar))
    }

    /// Whether the condition holds now, as a `made`.
    fn holds<T>(
        &mut self,
        session: &StataSession,
        made: impl FnOnce(bool) -> T,
    ) -> Option<Result<T, SessionError>> {
        let value = self.value(session)?;
        Some(value.and_then(|value| holds_as_condition(&value).map(made)))
    }
}

/// Whether a reference beside `piece` is an operand of its own: nothing but blanks between it and an
/// operator, a parenthesis, a comma or the end of the expression.
fn stands_alone(piece: Option<&Piece>, is_before: bool) -> bool {
    let text = match piece {
        None => return true,
        Some(Piece::Macro(_)) => return false,
        Some(Piece::Text(text)) => text.trim_ascii(),
    };
    let next = if is_before {
        text.bytes().next_back()
    } else {
        text.bytes().next()
    };
    let is_operator = |b: u8| b"+-*/^=<>&|,".contains(&b);
    match next {
        // The blanks around an expression.
        None => true,
        Some(b) if is_before => is_operator(b) || b"(![~".contains(&b),
        Some(b) => is_operator(b) || b")]!~".contains(&b),
    }
}

/// Whether nothing, or a blank, is between a reference and `piece` beside it.
fn ends_in_blank(piece: Option<&Piece>, is_before: bool) -> bool {
    match piece {
        None => true,
        Some(Piece::Macro(_)) => false,
        Some(Piece::Text(text)) if is_before => text.ends_with([' ', '\t']),
        Some(Piece::Text(text)) => text.starts_with([' ', '\t']),
    }
}

fn number(value: f64) -> Expr {
    Expr::Num(StataNum::from_f64(value))
}

fn negative(number: Expr) -> Expr {
    Expr::Unary {
        op: UnaryOp::Neg,
        expr: Box::new(number),
    }
}

/// `text`, the contents of a macro, as an operand: what [`parse_expr`] makes of it.
fn read_operand(text: &str, signed: bool, named: bool) -> Option<Expr> {
    let bytes = text.as_bytes();
    match bytes {
        [b'-', ..] => {
            let number = signed.then(|| read_operand(&text[1..], false, false))??;
            return Some(negative(number));
        }
        [b'.'] | [b'.', b'a'..=b'z'] => {
            return Some(Expr::Num(StataNum::Missing(StataMissing::parse_tag(text)?)));
        }
        [b'a'..=b'z' | b'A'..=b'Z' | b'_', ..] => {
            let is_name_byte = |b: &u8| b.is_ascii_alphanumeric() || *b == b'_';
            let is_name = named && bytes.len() <= 32 && bytes.iter().all(is_name_byte);
            // `scalar x = if` has a qualifier without an expression, and `assert` looks for `using`.
            let is_name = is_name && !matches!(text, "if" | "in" | "using");
            return is_name.then(|| Expr::Ident(text.to_string()));
        }
        _ => {}
    }
    if (1..=15).contains(&bytes.len()) && bytes.iter().all(u8::is_ascii_digit) {
        let digits = bytes.iter();
        let value = digits.fold(0u64, |value, b| value * 10 + u64::from(b - b'0'));
        return Some(number(value as f64));
    }
    // Digits with a point and an exponent, as Stata writes a number to a macro.
    let is_digits = |text: &str| !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit());
    let (mantissa, exponent) = text.split_once('e').unwrap_or((text, "0"));
    let (whole, decimals) = mantissa.split_once('.').unwrap_or((mantissa, "0"));
    let exponent = exponent.strip_prefix(['+', '-']).unwrap_or(exponent);
    let is_number =
        (whole.is_empty() || is_digits(whole)) && is_digits(decimals) && is_digits(exponent);
    is_number.then(|| text.parse().ok().map(number)).flatten()
}

/// Whether `rest`, which follows a word, begins with a macro: its contents may belong to the word.
pub(super) fn is_glued_to_macro(rest: &str) -> bool {
    rest.starts_with(['`', '$']) && !rest.starts_with("`\"")
}

/// The name of what a command writes: as typed, or with macros in it.
#[derive(Debug)]
pub(super) struct Name(Vec<Piece>);

impl Name {
    /// Split the name off `text`, up to the first character that no name has.
    pub(super) fn split(text: &str) -> Option<(Self, &str)> {
        let bytes = text.as_bytes();
        let mut end = 0;
        while end < bytes.len() {
            if bytes[end] == b'`' {
                end += text[end..].find('\'')? + 1;
            } else if is_macro_name_byte(bytes[end]) {
                end += 1;
            } else {
                break;
            }
        }
        let (name, rest) = text.split_at(end);
        Some((Self(pieces(name)?), rest))
    }

    /// Whether it can be a name that `is_name` takes.
    pub(super) fn may_be(&self, is_name: fn(&str) -> bool) -> bool {
        match self.0.as_slice() {
            [] => false,
            [Piece::Text(name)] => is_name(name) && !ends_in_space(name),
            _ => true,
        }
    }

    /// Write the name to `out`, unless it needs more than to be copied.
    pub(super) fn fill(&self, session: &StataSession, out: &mut String) -> Option<()> {
        out.clear();
        fill_text(session, &self.0, out)
    }

    /// Hand the name to `run`, if it is one that `is_name` takes.
    fn with<T>(
        &self,
        session: &mut StataSession,
        is_name: fn(&str) -> bool,
        run: impl FnOnce(&mut StataSession, &str) -> Option<T>,
    ) -> Option<T> {
        if let [Piece::Text(name)] = self.0.as_slice() {
            return run(session, name);
        }
        let mut name = String::new();
        fill_text(session, &self.0, &mut name)?;
        if !is_name(&name) || ends_in_space(&name) {
            return None;
        }
        run(session, &name)
    }
}

/// A space beyond ASCII, which is part of a name but for the end of a line.
fn ends_in_space(name: &str) -> bool {
    name.ends_with(char::is_whitespace)
}

/// A name of a scalar in ASCII.
fn is_scalar_name(name: &str) -> bool {
    name.is_ascii() && is_valid_stata_name(name)
}

/// A command that is read once.
#[derive(Debug)]
enum LineKind {
    /// `local name text`
    Text { name: Name, text: Vec<Piece> },
    /// `local name = exp`
    Value { name: Name, exp: Template },
    /// `local ++name` and `local --name`
    Step { name: String, by: f64 },
    /// `scalar name = exp`
    Scalar { name: Name, exp: Template },
    /// `local name : display items`
    Display { name: Name, items: Items },
}

impl LineKind {
    /// Read `body`, a command as typed without its prefixes.
    fn read(body: &str) -> Option<Self> {
        let (word, rest) = split_command_word(body);
        // A no-break space belongs to the name.
        let rest = rest.strip_prefix([' ', '\t'])?.trim_ascii();
        if is_local(word) {
            Self::read_local(rest)
        } else {
            Self::read_scalar(rest)
        }
    }

    fn read_local(rest: &str) -> Option<Self> {
        for (sign, by) in [("++", 1.0), ("--", -1.0)] {
            if let Some(name) = rest.strip_prefix(sign) {
                let name = name.trim();
                return is_local_macro_name(name).then(|| Self::Step {
                    name: name.to_string(),
                    by,
                });
            }
        }
        let (name, tail) = Name::split(rest)?;
        if !name.may_be(is_local_macro_name) {
            return None;
        }
        if let Some(exp) = tail.trim_ascii_start().strip_prefix('=') {
            let exp = Template::read(exp, |_| true)?;
            return Some(Self::Value { name, exp });
        }
        if let Some(function) = tail.trim_start().strip_prefix(':') {
            let (word, items) = split_function_name(function);
            let is_glued = is_glued_to_macro(&function.trim_start()[word.len()..]);
            let is_display = word.len() >= 2 && "display".starts_with(word) && !is_glued;
            let items = is_display.then(|| Items::read(items, DisplayTarget::Macro))??;
            return Some(Self::Display { name, items });
        }
        if !(tail.is_empty() || tail.starts_with([' ', '\t'])) {
            return None;
        }
        let text = pieces(tail)?;
        Some(Self::Text { name, text })
    }

    fn read_scalar(rest: &str) -> Option<Self> {
        let (target, exp) = rest.split_once('=')?;
        let target = match target.trim_ascii().split_once([' ', '\t']) {
            Some((word, name)) if word.len() > 1 && "define".starts_with(word) => name,
            Some(_) => return None,
            None => target,
        };
        let (name, rest) = Name::split(target.trim_ascii())?;
        if !rest.is_empty() || !name.may_be(is_scalar_name) {
            return None;
        }
        // The value may be that of a row: `scalar name = exp in 5`.
        let exp = Template::read(exp, |exp| !has_qualifier(exp))?;
        Some(Self::Scalar { name, exp })
    }

    /// Run the command, or return `None`, with nothing done, where the general way has to run it.
    fn run(&mut self, session: &mut StataSession) -> Option<Result<(), SessionError>> {
        match self {
            Self::Text { name, text } => {
                let mut value = String::new();
                fill_text(session, text, &mut value)?;
                let value = value.trim();
                // An expression, a function, or something that is replaced before the command runs.
                if value.starts_with(['=', ':'])
                    || value.contains('[')
                    || contains_matrix_scalar_func(value)
                {
                    return None;
                }
                name.with(session, is_local_macro_name, |session, name| {
                    if value.starts_with(['"', '`']) {
                        let value = macro_literal_value(value);
                        return Some(value.map(|value| session.set_local_macro(name, value)));
                    }
                    session.put_local_macro(name, value);
                    Some(Ok(()))
                })
            }
            Self::Value { name, exp } => {
                name.with(session, is_local_macro_name, |session, name| {
                    let value = exp.value(session)?;
                    Some(value.map(|value| {
                        let value = expression_text(session, &value);
                        session.put_local_macro(name, &value);
                    }))
                })
            }
            Self::Display { name, items } => {
                name.with(session, is_local_macro_name, |session, name| {
                    items.fill(session)?;
                    let shown = items.show(session);
                    Some(shown.map(|shown| session.set_local_macro(name, shown.text)))
                })
            }
            Self::Step { name, by } => Some(increment_local(session, name, *by)),
            Self::Scalar { name, exp } => name.with(session, is_scalar_name, |session, name| {
                let value = exp.value(session)?;
                Some(value.map(|value| session.set_scalar(name, value)))
            }),
        }
    }
}

/// Whether the word `if` or `in` stands in `text`.
fn has_qualifier(text: &str) -> bool {
    text.split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .any(|word| matches!(word, "if" | "in"))
}

fn is_local(word: &str) -> bool {
    matches!(word, "loc" | "loca" | "local")
}

/// A `local` or `scalar` of a loop.
#[derive(Debug)]
pub(super) struct LinePlan {
    pub(super) prefixes: SmallPrefixes,
    kind: Option<LineKind>,
    /// The passes in a row that the general way ran.
    misses: u8,
}

impl LinePlan {
    /// A plan for `line`, if it can have one.
    pub(super) fn new(line: &str) -> Option<Self> {
        let (prefixes, body) = peel_prefixes(line);
        let (word, _) = split_command_word(body);
        let has_plan = is_local(word) || matches!(word, "sca" | "scal" | "scala" | "scalar");
        has_plan.then_some(Self {
            prefixes,
            kind: None,
            misses: 0,
        })
    }

    /// Run `line`, or return `None`, with nothing done, where the general way has to run it.
    pub(super) fn run(
        &mut self,
        session: &mut StataSession,
        line: &str,
    ) -> Option<Result<(), SessionError>> {
        if self.kind.is_none() && self.misses == RUNS_BEFORE {
            self.kind = LineKind::read(peel_prefixes(line.trim()).1.trim());
            self.misses = if self.kind.is_some() { 0 } else { MAX_MISSES };
        }
        let done = self.kind.as_mut().and_then(|kind| kind.run(session));
        self.misses = match done {
            Some(_) => 0,
            None => self.misses.saturating_add(1),
        };
        done
    }

    /// Whether the general way is to run the line from now on.
    pub(super) fn is_spent(&self) -> bool {
        self.misses >= MAX_MISSES
    }

    /// Give back the long texts of a run.
    pub(super) fn forget(&mut self) {
        match &mut self.kind {
            Some(LineKind::Value { exp, .. } | LineKind::Scalar { exp, .. }) => exp.forget(),
            Some(LineKind::Display { items, .. }) => items.forget(),
            _ => {}
        }
    }
}

/// Whether `word` starts a line that [`BranchPlan`] can run.
fn is_branch(word: &str) -> bool {
    word == "else" || word == "if" || word.starts_with("if(")
}

/// A one-line `if exp command`, `else command` or `else if exp command`.
#[derive(Debug)]
pub(super) struct BranchPlan {
    pub(super) prefixes: SmallPrefixes,
    pub(super) branch: Option<Branch>,
    /// The passes in a row that the general way ran.
    misses: u8,
}

/// Such a line, read once.
#[derive(Debug)]
pub(super) struct Branch {
    is_else: bool,
    condition: Option<Template>,
    /// The macros of the line.
    macros: Vec<Reference>,
    /// The line has a subscript, which may hold one of them.
    has_subscript: bool,
    /// The command as typed, and what is remembered of it.
    pub(super) command: String,
    pub(super) cache: CachedStmtSlot,
}

/// What the line does on this pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Taken {
    /// Nothing: an `else` behind a condition that held.
    Passed,
    /// Its condition holds, or not.
    If(bool),
    /// An `else` runs its command.
    Else,
}

/// Whether each bracket in `text` holds the subscript of a variable: `x[_n - 1]`, but no weight, no
/// coefficient, and no element of a matrix, all of which are looked for in the whole line.
fn has_only_subscripts(text: &str) -> bool {
    let mut parts = text.split('[');
    let mut before = parts.next().unwrap_or_default();
    for part in parts {
        let name_at = before.trim_end_matches(|c: char| c.is_ascii_alphanumeric() || c == '_');
        let name = &before[name_at.len()..];
        let Some((subscript, rest)) = part.split_once(']') else {
            return false;
        };
        let is_subscript = !subscript.trim().is_empty() && !subscript.contains([',', '"', ':']);
        if name.is_empty() || matches!(name, "_b" | "_coef" | "_se") || !is_subscript {
            return false;
        }
        before = rest;
    }
    true
}

/// `text` as typed with a number for each macro, byte for byte.
fn with_numbers(text: &str) -> Option<String> {
    let mut masked = String::with_capacity(text.len());
    for piece in pieces(text)? {
        match piece {
            Piece::Text(text) => masked.push_str(&text),
            Piece::Macro(reference) => masked.push_str(&"7".repeat(reference.typed_len())),
        }
    }
    Some(masked)
}

/// [`split_condition`] of `text` as typed, whose macros are operands.
fn split_typed_condition(text: &str) -> Option<(&str, &str)> {
    let masked = with_numbers(text)?;
    let (exp, command) = split_condition(&masked)?;
    let place = |part: &str| part.as_ptr() as usize - masked.as_ptr() as usize;
    let (exp_at, command_at) = (place(exp), place(command));
    Some((&text[exp_at..exp_at + exp.len()], &text[command_at..]))
}

impl Branch {
    /// Read `body`, the line as typed without its prefixes.
    fn read(body: &str) -> Option<Self> {
        if body.contains(['{', '}']) || !has_only_subscripts(body) {
            return None;
        }
        let (is_else, line) = match body.strip_prefix("else") {
            Some(rest) if rest.starts_with([' ', '\t']) => (true, rest.trim()),
            _ => (false, body),
        };
        let condition = match line.strip_prefix("if") {
            Some(rest) if rest.starts_with([' ', '\t', '(']) => Some(rest.trim()),
            _ if is_else && !leading_word(line).0.eq_ignore_ascii_case("if") => None,
            _ => return None,
        };
        let parts = pieces(body)?;
        let (condition, command) = match condition {
            None => (None, line),
            Some(text) => {
                let (exp, command) = split_typed_condition(text)?;
                let condition = Template::read(exp, |exp| split_condition(exp).is_none())?;
                (Some(condition), command)
            }
        };
        // Its word may be another `if`.
        let (word, rest) = split_command_word(command);
        let is_word = word.starts_with(|c: char| c.is_ascii_alphabetic());
        if !is_word || word.contains(['`', '$']) || is_glued_to_macro(rest) {
            return None;
        }
        let macros = parts.into_iter().filter_map(|piece| match piece {
            Piece::Macro(reference) => Some(reference),
            Piece::Text(_) => None,
        });
        Some(Self {
            is_else,
            condition,
            macros: macros.collect(),
            has_subscript: body.contains('['),
            command: command.to_string(),
            cache: CachedStmtSlot::uncompiled(),
        })
    }

    /// What the line does now, or `None`, with nothing done, where the general way has to find out.
    /// If it `is_line` of a stream, a macro of it may hold the brace of a block.
    fn test(
        &mut self,
        session: &StataSession,
        is_line: bool,
    ) -> Option<Result<Taken, SessionError>> {
        // The macros of a command that does not run are expanded, too.
        let is_plain = |reference: &Reference| {
            reference.is_plain(session)
                && !(self.has_subscript && reference.has(session, *b"],"))
                && !(is_line && reference.has(session, *b"{"))
        };
        if !self.macros.iter().all(is_plain) {
            return None;
        }
        if self.is_else && session.else_skip() {
            return Some(Ok(Taken::Passed));
        }
        let Some(condition) = &mut self.condition else {
            return Some(Ok(Taken::Else));
        };
        condition.holds(session, Taken::If)
    }
}

impl BranchPlan {
    /// A plan for `line`, if it can have one.
    pub(super) fn new(line: &str) -> Option<Self> {
        let (prefixes, body) = peel_prefixes(line);
        is_branch(split_command_word(body).0).then_some(Self {
            prefixes,
            branch: None,
            misses: 0,
        })
    }

    /// What `line` does now, or `None`, with nothing done, where the general way has to run it.
    pub(super) fn test(
        &mut self,
        session: &StataSession,
        line: &str,
        is_line: bool,
    ) -> Option<Result<Taken, SessionError>> {
        if self.branch.is_none() && self.misses == RUNS_BEFORE {
            self.branch = Branch::read(peel_prefixes(line.trim()).1.trim());
            self.misses = if self.branch.is_some() { 0 } else { MAX_MISSES };
        }
        let branch = self.branch.as_mut();
        let taken = branch.and_then(|branch| branch.test(session, is_line));
        self.misses = match taken {
            Some(_) => 0,
            None => self.misses.saturating_add(1),
        };
        taken
    }

    /// Whether the general way is to run the line from now on.
    pub(super) fn is_spent(&self) -> bool {
        self.misses >= MAX_MISSES
    }

    /// Drop what depends on the data and the settings of a run, and its long texts.
    pub(super) fn forget(&mut self) {
        if let Some(branch) = &mut self.branch {
            branch.cache.forget();
            if let Some(condition) = &mut branch.condition {
                condition.forget();
            }
        }
    }
}

/// The header of a block that is read once.
#[derive(Debug, Default)]
pub(crate) struct HeaderPlan {
    kind: Option<HeaderKind>,
    /// The passes in a row that the general way ran.
    misses: u8,
}

#[derive(Debug)]
enum HeaderKind {
    Else,
    If {
        exp: Template,
        is_else: bool,
        /// How many bytes at the end of the header are prefixes: `if exp quietly {`.
        behind: usize,
    },
    While(Template),
}

/// What the header of a block says on this pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Header {
    Else,
    /// `else if` behind a condition that held.
    Passed,
    /// An `if`, and how many bytes at the end of the header are prefixes.
    If {
        holds: bool,
        behind: usize,
    },
    While(bool),
}

impl HeaderKind {
    /// Read `header`, the text before the `{` without its prefixes.
    fn read(header: &str) -> Option<Self> {
        let (word, tail) = leading_word(header);
        let (is_else, word, tail) = match word {
            "else" if tail.trim().is_empty() => return Some(Self::Else),
            "else" => {
                let (word, tail) = leading_word(tail);
                (true, word, tail)
            }
            _ => (false, word, tail),
        };
        let exp = tail.trim();
        // An operator at the end is ignored, and text behind the condition is another header.
        if exp.is_empty() || exp.ends_with(['|', '&']) {
            return None;
        }
        let is_condition = |exp: &str| split_condition(exp).is_none();
        match (is_else, word) {
            (_, "if") => {
                // `if x [1] {` opens no block, but is an error, which a `capture` can take.
                if !opens_if_block(&with_numbers(exp)?) {
                    return None;
                }
                let prefixes = split_typed_condition(exp).filter(|(_, behind)| {
                    !behind.contains(['`', '$']) && peel_prefixes(behind).1.trim().is_empty()
                });
                let (exp, behind) = prefixes.unwrap_or((exp, ""));
                Some(Self::If {
                    exp: Template::read(exp, is_condition)?,
                    is_else,
                    behind: behind.len(),
                })
            }
            (false, "while") => Some(Self::While(Template::read(exp, is_condition)?)),
            _ => None,
        }
    }
}

impl HeaderPlan {
    /// [`Self::test`] for a line of a stream that ends in the brace behind `header`.
    pub(crate) fn test_line(
        &mut self,
        header: &str,
        session: &StataSession,
    ) -> Option<Result<Header, SessionError>> {
        self.test_header(header, false, true, session)
    }

    /// Test `header`, or return `None`, with nothing done, where the general way has to do it. Only a
    /// `while` has a plan if `only_while`.
    pub(crate) fn test(
        &mut self,
        header: &str,
        only_while: bool,
        session: &StataSession,
    ) -> Option<Result<Header, SessionError>> {
        self.test_header(header, only_while, false, session)
    }

    fn test_header(
        &mut self,
        header: &str,
        only_while: bool,
        is_line: bool,
        session: &StataSession,
    ) -> Option<Result<Header, SessionError>> {
        if self.misses >= MAX_MISSES {
            return None;
        }
        if self.kind.is_none() && self.misses == RUNS_BEFORE {
            let kind = HeaderKind::read(header);
            self.kind = kind.filter(|kind| !only_while || matches!(kind, HeaderKind::While(_)));
            self.misses = if self.kind.is_some() { 0 } else { MAX_MISSES };
        }
        let tested = match &mut self.kind {
            None => None,
            Some(HeaderKind::Else) => Some(Ok(Header::Else)),
            // The macros of a condition that is not read are expanded, too. In a line one of them can
            // end a string literal, so that the brace stands inside the next one and opens nothing.
            Some(HeaderKind::If {
                exp, is_else: true, ..
            }) if session.else_skip() => {
                let passes = if is_line {
                    exp.fits(session)
                } else {
                    exp.all_macros(|reference| reference.is_plain(session))
                };
                passes.then_some(Ok(Header::Passed))
            }
            // Below version 8 no prefix may stand behind the condition.
            Some(HeaderKind::If { behind: 1.., .. }) if session.version_num() < 8.0 => None,
            Some(HeaderKind::If { exp, behind, .. }) => {
                let behind = *behind;
                exp.holds(session, |holds| Header::If { holds, behind })
            }
            Some(HeaderKind::While(exp)) => exp.holds(session, Header::While),
        };
        self.misses = match tested {
            Some(_) => 0,
            None => self.misses.saturating_add(1),
        };
        tested
    }

    /// Give back the long texts of a run.
    pub(crate) fn forget(&mut self) {
        if let Some(HeaderKind::If { exp, .. } | HeaderKind::While(exp)) = &mut self.kind {
            exp.forget();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session() -> StataSession {
        StataSession::new(std::env::temp_dir())
    }

    fn text(text: &str) -> Piece {
        Piece::Text(text.to_string())
    }

    fn macro_piece(name: &str, form: Form) -> Piece {
        let name = name.to_string();
        Piece::Macro(Reference { name, form })
    }

    #[test]
    fn a_line_splits_into_text_and_plain_references() {
        assert_eq!(
            pieces("a`x'b `y'"),
            Some(vec![
                text("a"),
                macro_piece("x", Form::Local),
                text("b "),
                macro_piece("y", Form::Local)
            ])
        );
        assert_eq!(
            pieces("`\"$x_1'\"' ${y}z$é"),
            Some(vec![
                text("`\""),
                macro_piece("x_1", Form::Global),
                text("'\"' "),
                macro_piece("y", Form::Braced),
                text("z"),
                macro_piece("é", Form::Global)
            ])
        );
        assert_eq!(
            pieces(r"`x' \\ \a"),
            Some(vec![macro_piece("x", Form::Local), text(r" \\ \a")])
        );
        assert_eq!(pieces(""), Some(Vec::new()));
        for line in [
            "`x`i''",
            "`=1+1'",
            "`:word 1 of a'",
            "`x",
            r"\`x'",
            r"a\$x",
            r"\\`x'",
            "\\`\"a\"'",
            "$1",
            "$",
            "$`x'",
            "${x",
            "${ x }",
            "${x$y}",
            "$S_DATE",
        ] {
            assert_eq!(pieces(line), None, "{line}");
        }
    }

    /// The contents that a macro of the tests has.
    const CONTENTS: [&str; 24] = [
        "3",
        "0",
        "-3",
        "-.5",
        "007",
        ".25",
        "2.5",
        "1.5e-07",
        "-2.0e+10",
        "123456789012345678",
        ".",
        ".b",
        "-.",
        "1 + 2",
        "a",
        "_n",
        "if",
        "in",
        "e",
        "1e",
        "0x1F",
        "",
        "(4)",
        "\"text\"",
    ];

    #[test]
    fn a_filled_expression_is_what_the_parser_makes_of_the_expanded_one() {
        let mut session = session();
        let mut filled = 0;
        for line in [
            "`x'",
            " `x' + 1 ",
            "1-`x'",
            "`x'^2",
            "2^`x'",
            "-`x'^2",
            "!`x'",
            "(`x')*3 - `y'",
            "`x' == `y' & `y' < 4",
            "min(`x', `y', 2)",
            "abs(-`x')",
            "cond(`x' > 1, `y', -1)",
            "mod(`x',7)/`y'",
        ] {
            let mut plan = Template::read(line, |_| true).unwrap_or_else(|| panic!("{line}"));
            for x in CONTENTS {
                for y in ["2", "-7", "b"] {
                    session.set_local_macro("x", x);
                    session.set_local_macro("y", y);
                    if plan.value(&session).is_none() {
                        continue;
                    }
                    filled += 1;
                    let expanded = line.replace("`x'", x).replace("`y'", y);
                    assert_eq!(
                        parse_expr(&expanded).as_ref(),
                        Ok(&plan.exps[0]),
                        "{expanded}"
                    );
                }
            }
        }
        assert!(filled > 300, "{filled}");
    }

    #[test]
    fn a_reference_that_is_not_one_operand_has_no_plan() {
        for line in [
            "x`x'",
            "`x'y",
            "`x'`y'",
            "`x' `y'",
            "`x'(2)",
            "v[`x'",
            "_b[`x']",
            "e(b)[1,`x']",
            "1.`x'",
            "`x'.g",
            "\"`x'",
            "`x' + $1",
            "$x`y'",
            "`\"`x'",
            "`\"a `\"`x'\"' b\"'",
        ] {
            assert!(Template::read(line, |_| true).is_none(), "{line}");
        }
    }

    #[test]
    fn a_comparison_with_nothing_is_what_the_expression_says() {
        let mut session = session();
        for line in [
            "\"`x'\" != \"\"",
            "\"`x'\" == \"\"",
            "\"\" == \"`x'\"",
            "`\"`x'\"' != \"\"",
            "`\"\"' != `\"`x'\"'",
        ] {
            let mut plan = Template::read(line, |_| true).unwrap_or_else(|| panic!("{line}"));
            assert!(plan.holds_if_empty.is_some(), "{line}");
            for x in ["", " ", "a", "0", "a \"b\"", "\"", "'", "é", "\u{1}", "a\\"] {
                session.set_local_macro("x", x);
                let quick = plan.compared_with_empty(&session);
                let holds = parse_expr(&line.replace("`x'", x))
                    .map(|exp| eval_expr(&exp, &session, None).map(stata_value_to_scalar));
                if let Some(quick) = quick {
                    assert_eq!(holds, Ok(Ok(quick)), "{line} {x}");
                } else {
                    assert!(plan.value(&session).is_none_or(|value| Ok(value) == holds));
                }
            }
        }
        for line in [
            "\"`x'\" == \"a\"",
            "\"a`x'\" == \"\"",
            "\"`x'\" < \"\"",
            "!(\"`x'\" == \"\")",
        ] {
            let plan = Template::read(line, |_| true).unwrap_or_else(|| panic!("{line}"));
            assert_eq!(plan.holds_if_empty, None, "{line}");
        }
    }

    #[test]
    fn text_of_a_local_loses_the_quotes_around_it() {
        let mut session = session();
        session.set_local_macro("x", "a \"b\"");
        for (line, text) in [
            ("local t `\"`x'\"'", "a \"b\""),
            ("local t `\"`x' \"c\"\"' ", "a \"b\" \"c\""),
            ("local t \"`x'\"", "a \"b\""),
            ("local t c `\"`x'\"'", "c `\"a \"b\"\"'"),
        ] {
            let mut kind = LineKind::read(line).unwrap_or_else(|| panic!("{line}"));
            assert_eq!(kind.run(&mut session), Some(Ok(())), "{line}");
            assert_eq!(session.local_macro("t"), Some(text), "{line}");
        }
        let mut kind = LineKind::read("local t `\"`x'\"' c").unwrap();
        assert!(kind.run(&mut session).is_some_and(|result| result.is_err()));
    }

    #[test]
    fn an_if_that_opens_no_block_has_no_plan() {
        for (header, opens) in [
            ("if x[`a'] > 1", true),
            ("if x[`a'] quietly", true),
            ("else if (`a' == 1) | abs(`b') > x[1]", true),
            ("if \"`a' [1]\" == \"\"", true),
            ("if x [`a']", false),
            ("if x [1] > `a'", false),
            ("else if 1 + x [1]", false),
            ("if abs (`a')", false),
        ] {
            assert_eq!(HeaderKind::read(header).is_some(), opens, "{header}");
        }
        let mut session = session();
        for condition in ["x [1]", "x [`a']", "abs (`a')"] {
            // The brace that is left over is an error behind the second loop.
            let run = |session: &mut StataSession, passes: usize| {
                session.run_script(&format!(
                    "clear\nset obs 2\ngenerate x = 1\nlocal a 1\nglobal n 0\n\
                    forvalues i = 1/{passes} {{\ncapture if {condition} {{\nglobal n = $n + 1\n}}\n}}\n"
                ))
            };
            for passes in [1, 9] {
                assert!(run(&mut session, passes).is_err(), "{condition} {passes}");
                assert_eq!(session.global_macro("n"), Some(&*passes.to_string()));
            }
        }
    }

    #[test]
    fn text_in_quotes_takes_all_but_quotes_and_brackets() {
        let mut session = session();
        let mut plan = Template::read("\"`x'\" == \"a`y'\"", |_| true).unwrap();
        let mut value = |x: &str, y: &str| {
            session.set_local_macro("x", x);
            session.set_local_macro("y", y);
            plan.value(&session).map(Result::unwrap)
        };
        assert_eq!(value("a b", " b"), Some(StataScalar::Float(1.0)));
        assert_eq!(value("", ""), Some(StataScalar::Float(0.0)));
        assert_eq!(value("a if x", " if x"), Some(StataScalar::Float(1.0)));
        for x in ["\"", "v[1]", "td(1jan2000)", "{"] {
            assert_eq!(value(x, ""), None, "{x}");
        }
    }

    #[test]
    fn text_in_compound_quotes_takes_quotes_but_none_that_ends_it() {
        let mut session = session();
        for (line, wrap) in [
            ("`\"`x'\"' == `\"a$y\"'", ""),
            ("`\"p`x'q\"' == `\"pa${y}q\"'", "pq"),
        ] {
            let mut plan = Template::read(line, |_| true).unwrap_or_else(|| panic!("{line}"));
            let mut value = |x: &str, y: &str| {
                session.set_local_macro("x", x);
                session.set_global_macro("y", y);
                let value = plan.value(&session)?.unwrap();
                let expanded = line.replace("`x'", x).replace("$y", y).replace("${y}", y);
                assert_eq!(
                    parse_expr(&expanded).as_ref(),
                    Ok(&plan.exps[0]),
                    "{expanded}"
                );
                Some(value == StataScalar::Float(1.0))
            };
            assert_eq!(value("a b", " b"), Some(true));
            assert_eq!(value("a \"b\" \"", " \"b\" \""), Some(true));
            assert_eq!(value("", ""), Some(false));
            assert_eq!(value("a'", "'"), Some(true));
            for x in ["\"'", "a\"' b", "v[1]", "td(1jan2000)", "{", "`\"a\"'"] {
                assert_eq!(value(x, ""), None, "{x}");
            }
            // An apostrophe right behind the quote that opens the literal.
            assert_eq!(value("'a", "").is_none(), wrap.is_empty());
        }
    }

    #[test]
    fn a_line_is_read_after_some_passes_and_given_up_after_misses() {
        let mut session = session();
        let line = "quietly local y = `x' + 1";
        let mut plan = LinePlan::new(line).unwrap();
        session.set_local_macro("x", "1");
        for _ in 0..RUNS_BEFORE {
            assert!(plan.run(&mut session, line).is_none());
        }
        assert!(plan.run(&mut session, line).is_some());
        assert_eq!(session.local_macro("y"), Some("2"));
        session.set_local_macro("x", "1 +");
        for _ in 0..MAX_MISSES {
            assert!(!plan.is_spent());
            assert!(plan.run(&mut session, line).is_none());
        }
        assert!(plan.is_spent());
        assert_eq!(session.local_macro("y"), Some("2"));
    }

    #[test]
    fn a_failing_expression_leaves_the_macro_alone() {
        let mut session = session();
        let line = "local y = `x' + \"a\"";
        session.set_local_macro("x", "1");
        session.set_local_macro("y", "before");
        let mut plan = LinePlan::new(line).unwrap();
        for _ in 0..RUNS_BEFORE {
            plan.run(&mut session, line);
        }
        let failed = plan.run(&mut session, line).unwrap().unwrap_err();
        assert_eq!(failed.rc(), 109);
        assert_eq!(session.local_macro("y"), Some("before"));
    }

    #[test]
    fn a_one_line_if_splits_where_the_expanded_one_does() {
        let mut session = session();
        let mut tested = 0;
        for line in [
            "if `x' display `y'",
            "if `x' == 1 & `y' < 3 local z `x' if `y'",
            "if (`x' > 1) | `y' scalar z = `y'",
            "if(`x')  display 1",
            "if `x' >= -`y' continue, break",
            "if !`x' exit `y'",
            "if \"`x' a\" == \"a `y'\" local y `x' `y'",
            "else if `x' display `y' `x'",
            "if v[`x'] == 1 replace w = v[`x'] in `y'",
            "if v[`x' - 1] > `y' & w[_N] < 2 local z = v[_n + `x']",
        ] {
            let mut branch = Branch::read(line).unwrap_or_else(|| panic!("{line}"));
            assert_eq!(branch.is_else, line.starts_with("else"));
            for x in CONTENTS {
                for y in ["2", "-7", "b"] {
                    session.set_local_macro("x", x);
                    session.set_local_macro("y", y);
                    if branch.test(&session, false).is_none() {
                        continue;
                    }
                    tested += 1;
                    let expand = |text: &str| text.replace("`x'", x).replace("`y'", y);
                    let expanded = expand(line);
                    let behind = &expanded[expanded.find("if").unwrap() + 2..];
                    let (exp, command) = split_condition(behind.trim()).unwrap();
                    assert_eq!(command, expand(&branch.command), "{expanded}");
                    let plan = &branch.condition.as_ref().unwrap().exps[0];
                    assert_eq!(parse_expr(exp).as_ref(), Ok(plan), "{expanded}");
                }
            }
        }
        assert!(tested > 200, "{tested}");
    }

    #[test]
    fn a_macro_that_would_make_a_subscript_an_element_is_left_alone() {
        let mut session = session();
        let mut branch = Branch::read("if 1 display v[`x']").unwrap();
        for (x, is_plain) in [("2", true), ("1,2", false), ("1] + w[1", false), ("", true)] {
            session.set_local_macro("x", x);
            assert_eq!(branch.test(&session, false).is_some(), is_plain, "{x}");
        }
        // Without a subscript, a comma has no such meaning.
        let mut branch = Branch::read("if 1 display `x'").unwrap();
        session.set_local_macro("x", "1,2");
        assert!(branch.test(&session, false).is_some());
    }

    #[test]
    fn an_else_runs_only_behind_a_condition_that_failed() {
        let mut session = session();
        session.set_local_macro("x", "1");
        for (line, behind_true, behind_false) in [
            ("else display `x'", Taken::Passed, Taken::Else),
            ("else if `x' display 1", Taken::Passed, Taken::If(true)),
            ("else if !`x' display 1", Taken::Passed, Taken::If(false)),
            ("if `x' display 1", Taken::If(true), Taken::If(true)),
        ] {
            let mut branch = Branch::read(line).unwrap_or_else(|| panic!("{line}"));
            for (skip, wanted) in [(true, behind_true), (false, behind_false)] {
                session.set_else_skip(skip);
                let taken = branch.test(&session, false).unwrap().unwrap();
                assert_eq!(taken, wanted, "{line}");
            }
        }
    }

    #[test]
    fn a_condition_that_nobody_reads_is_expanded_all_the_same() {
        let mut session = session();
        for header in ["else if `x' > 0", "else if \"a `x'\" == \"b\""] {
            let mut plan = HeaderPlan {
                kind: HeaderKind::read(header),
                misses: 0,
            };
            session.set_else_skip(true);
            for (x, is_plain) in [("3", true), ("", true), ("`++k'", false), ("$k", false)] {
                session.set_local_macro("x", x);
                let tested = plan.test(header, false, &session);
                assert_eq!(tested.is_some(), is_plain, "{header}, {x}");
                assert!(tested.is_none_or(|tested| tested == Ok(Header::Passed)));
            }
        }
    }

    #[test]
    fn a_name_that_ends_in_a_space_beyond_ascii_is_left_to_the_general_way() {
        let mut session = session();
        session.set_local_macro("kept", "3");
        let mut plan = LineKind::read("local `x' 4").unwrap();
        for (x, runs) in [("kept", true), ("kept\u{a0}", false)] {
            session.set_local_macro("x", x);
            assert_eq!(plan.run(&mut session).is_some(), runs, "{x:?}");
        }
        assert!(LineKind::read("local kept\u{a0} 4").is_none());
    }

    #[test]
    fn a_line_that_is_not_a_plain_if_or_else_has_no_plan() {
        for line in [
            "if 1",
            "if (1)display 2",
            "if A[1,2] display 2",
            "if 1 display A[1, 2]",
            "if 1 display A[`x' , 2]",
            "if _b[x] > 1 display 2",
            "if 1 display _se[x]",
            "if e(b)[1] display 2",
            "if 1 display [eq]x",
            "if 1 count []",
            "if 1 display x[]",
            "if x[1 display 2",
            "if x[y[1]] display 2",
            "if x`x'[1] display 2",
            "if x > 1 count [fw = x]",
            "if $x$y display 2",
            "if 1 $x 2",
            "if 1 `x' 2",
            "if 1 `x'display 2",
            "if `x' `y' display 2",
            "if 1 \"a\"",
            "if 1 {",
            "IF 1 display 2",
            "ifx 1 display 2",
            "else",
            "else `x'",
            "else IF 1 display 2",
            "else {",
        ] {
            assert!(Branch::read(line).is_none(), "{line}");
        }
    }

    #[test]
    fn a_macro_that_is_more_than_text_leaves_a_branch_to_the_general_way() {
        let mut session = session();
        let mut branch = Branch::read("if 0 display `x'").unwrap();
        for (x, is_plain) in [
            ("1 + 1", true),
            ("", true),
            ("`=1/0'", false),
            ("$y", false),
            ("v[2]", false),
        ] {
            session.set_local_macro("x", x);
            assert_eq!(branch.test(&session, false).is_some(), is_plain, "{x}");
        }
    }
}
