//! Regular expressions over many rows.
//!
//! `regexm()` is a search and a note: `regexs()` may ask later what a row has matched, also in the
//! same command, where `if regexm(...)` was evaluated for all rows first. A command over many rows
//! searches the rows in chunks, on several threads, and keeps the texts that matched. What a group
//! of the pattern has matched is looked up when somebody asks for it, which most commands never do.
//!
//! [`Regexes::bind`] is the way in: it searches for all `regexm()` of an expression, in the order
//! in which the row evaluator would come to them, and lets the expression be compiled with the
//! results in their places. Whatever is not covered is left to the row evaluator, before anything
//! was noted.

use std::borrow::Cow;
use std::cell::{OnceCell, RefCell};
use std::ops::Range;
use std::sync::Arc;

use super::{BoundStrExpr, BoundStrNum, Piece, before_nul};
use crate::commands::RowSelection;
use crate::dataset::StataNum;
use crate::parallel::CHUNK_SIZE;
#[cfg(not(target_arch = "wasm32"))]
use crate::parallel::{PARALLEL_EXPR_THRESHOLD, try_run_in_pool};
use crate::runtime::expr::{BoundEvalCtx, BoundNumExpr, Expr, draws};
use crate::runtime::expr_ext::{pattern_of, record_pass, recorded_group};
use crate::runtime::regex_syntax::{self, Template};
use crate::session::StataSession;

/// Fewer rows are left to the row evaluator.
const FEW_ROWS: usize = 64;

/// The bytes of the texts of a chunk that are kept until somebody asks for a group. With longer
/// ones, the groups are looked up at once, which takes less memory.
const KEPT_BYTES: usize = 128 * CHUNK_SIZE;

// ===========================================================================
// Patterns
// ===========================================================================

/// A compiled pattern with room for the places of its groups. A clone has buffers of its own, so
/// that threads do not wait for each other.
#[derive(Debug, Clone)]
pub(crate) enum Engine {
    Bytes(regex::bytes::Regex, regex::bytes::CaptureLocations),
    /// Searches in valid UTF-8 only.
    Text(regex::Regex, regex::CaptureLocations),
}

fn as_text(text: &[u8]) -> &str {
    std::str::from_utf8(text).unwrap_or_default()
}

impl Engine {
    pub(crate) fn of_bytes(re: &regex::bytes::Regex) -> Self {
        Self::Bytes(re.clone(), re.capture_locations())
    }

    pub(crate) fn of_text(re: &regex::Regex) -> Self {
        Self::Text(re.clone(), re.capture_locations())
    }

    fn is_match(&self, text: &[u8]) -> bool {
        match self {
            Self::Bytes(re, _) => re.is_match(text),
            Self::Text(re, _) => re.is_match(as_text(text)),
        }
    }

    fn find(&self, text: &[u8]) -> Option<Range<usize>> {
        match self {
            Self::Bytes(re, _) => re.find(text).map(|found| found.range()),
            Self::Text(re, _) => re.find(as_text(text)).map(|found| found.range()),
        }
    }

    /// The number of groups; the whole match is one.
    fn groups(&self) -> usize {
        match self {
            Self::Bytes(_, places) => places.len(),
            Self::Text(_, places) => places.len(),
        }
    }

    /// Searches `text` for the places of all groups.
    fn read(&mut self, text: &[u8]) -> bool {
        match self {
            Self::Bytes(re, places) => re.captures_read(places, text).is_some(),
            Self::Text(re, places) => re.captures_read(places, as_text(text)).is_some(),
        }
    }

    /// Where group `n` is, after [`Self::read`].
    fn place(&self, n: usize) -> Option<Range<usize>> {
        let place = match self {
            Self::Bytes(_, places) => places.get(n),
            Self::Text(_, places) => places.get(n),
        };
        place.map(|(start, end)| start..end)
    }
}

/// The pattern of a function, which can depend on whether a text has line ends.
#[derive(Debug, Clone)]
pub(crate) struct Pattern {
    pub(crate) plain: Engine,
    /// For a text with line ends, if they matter to the pattern.
    pub(crate) lines: Option<Engine>,
}

impl Pattern {
    /// The pattern `args[1]`, a text that is the same in all rows, for the function `name`.
    fn compile(
        name: &str,
        args: &[Expr],
        nocase_at: usize,
        session: &StataSession,
    ) -> Option<Self> {
        let BoundStrExpr::Const(pattern) = BoundStrExpr::compile(args.get(1)?, session, None)?
        else {
            return None;
        };
        let nocase = match args.get(nocase_at) {
            None => false,
            Some(arg) => match BoundNumExpr::compile(arg, session, None, false)? {
                BoundNumExpr::Const(nocase) => nocase != StataNum::Finite(0.0),
                _ => return None,
            },
        };
        pattern_of(&pattern, name.starts_with('u'), nocase)
    }

    fn engine(&self, text: &[u8]) -> &Engine {
        match &self.lines {
            Some(lines) if text.contains(&b'\n') || text.contains(&b'\r') => lines,
            _ => &self.plain,
        }
    }

    fn engine_mut(&mut self, text: &[u8]) -> &mut Engine {
        match &mut self.lines {
            Some(lines) if text.contains(&b'\n') || text.contains(&b'\r') => lines,
            _ => &mut self.plain,
        }
    }

    /// `text` as the pattern sees it.
    fn seen<'t>(&self, text: &'t [u8]) -> Cow<'t, [u8]> {
        match self.plain {
            Engine::Bytes(..) => Cow::Borrowed(text),
            Engine::Text(..) => match String::from_utf8_lossy(text) {
                Cow::Borrowed(text) => Cow::Borrowed(text.as_bytes()),
                Cow::Owned(text) => Cow::Owned(text.into_bytes()),
            },
        }
    }
}

// ===========================================================================
// What a command has matched
// ===========================================================================

/// The rows of a command in ascending order; there is at least one.
#[derive(Debug, Clone)]
enum Rows {
    Range(Range<usize>),
    List(Arc<Vec<usize>>),
}

impl Rows {
    fn of(selection: &RowSelection) -> Self {
        match selection {
            RowSelection::All(n) => Self::Range(0..*n),
            RowSelection::Range(start, end) => Self::Range(*start..*end),
            _ => {
                let mut rows = Vec::with_capacity(selection.count());
                selection.for_each_row(|row| rows.push(row));
                Self::List(Arc::new(rows))
            }
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Range(rows) => rows.len(),
            Self::List(rows) => rows.len(),
        }
    }

    fn at(&self, place: usize) -> usize {
        match self {
            Self::Range(rows) => rows.start + place,
            Self::List(rows) => rows[place],
        }
    }

    fn first(&self) -> usize {
        self.at(0)
    }

    fn last(&self) -> usize {
        self.at(self.len() - 1)
    }

    /// `of(places)` for the places of each chunk of rows, on several threads if there are many.
    fn chunks<T: Send>(
        &self,
        threads: usize,
        of: impl Fn(Range<usize>) -> T + Send + Sync,
    ) -> Vec<T> {
        let len = self.len();
        let of = |chunk: usize| of(chunk * CHUNK_SIZE..((chunk + 1) * CHUNK_SIZE).min(len));
        let chunks = len.div_ceil(CHUNK_SIZE);
        #[cfg(not(target_arch = "wasm32"))]
        if threads > 1 && len >= PARALLEL_EXPR_THRESHOLD {
            use rayon::prelude::*;
            let done = try_run_in_pool(threads, || (0..chunks).into_par_iter().map(&of).collect());
            if let Some(done) = done {
                return done;
            }
        }
        #[cfg(target_arch = "wasm32")]
        let _ = threads;
        (0..chunks).map(of).collect()
    }
}

/// Texts one after the other.
#[derive(Debug, Default)]
struct Packed {
    bytes: Vec<u8>,
    ends: Vec<usize>,
}

impl Packed {
    fn push(&mut self, text: &[u8]) {
        self.bytes.extend_from_slice(text);
        self.ends.push(self.bytes.len());
    }

    fn iter(&self) -> impl Iterator<Item = &[u8]> {
        let starts = std::iter::once(0).chain(self.ends.iter().copied());
        starts
            .zip(&self.ends)
            .map(|(start, &end)| &self.bytes[start..end])
    }
}

/// What the rows of a chunk that matched are kept as.
#[derive(Debug)]
enum Kept {
    Texts(Packed),
    /// The text of each group, or `None` for one that took no part.
    Groups(Packed, Vec<bool>),
}

#[derive(Debug)]
struct Part {
    /// For each row of the chunk whether it matched.
    found: Vec<bool>,
    kept: Kept,
}

impl Part {
    fn search(
        pattern: &Pattern,
        subject: &BoundStrExpr,
        ctx: &BoundEvalCtx<'_>,
        rows: impl ExactSizeIterator<Item = usize>,
    ) -> Self {
        let mut pattern = pattern.clone();
        let mut stack = Vec::new();
        let mut found = Vec::with_capacity(rows.len());
        let mut kept = Kept::Texts(Packed::default());
        for row in rows {
            stack.clear();
            let text = subject.eval(ctx, row, &mut stack);
            let text = pattern.seen(text.bytes(&stack));
            let matched = pattern.engine(&text).is_match(&text);
            found.push(matched);
            if !matched {
                continue;
            }
            match &mut kept {
                Kept::Texts(texts) => {
                    texts.push(&text);
                    if texts.bytes.len() > KEPT_BYTES {
                        let (mut groups, mut took_part) = (Packed::default(), Vec::new());
                        for text in texts.iter() {
                            push_groups(&mut pattern, text, &mut groups, &mut took_part);
                        }
                        kept = Kept::Groups(groups, took_part);
                    }
                }
                Kept::Groups(groups, took_part) => {
                    push_groups(&mut pattern, &text, groups, took_part);
                }
            }
        }
        Self { found, kept }
    }
}

/// The groups in the match of `text`, which there is.
fn push_groups(pattern: &mut Pattern, text: &[u8], groups: &mut Packed, took_part: &mut Vec<bool>) {
    let engine = pattern.engine_mut(text);
    let matched = engine.read(text);
    debug_assert!(matched, "the text matched before");
    for n in 0..engine.groups() {
        let place = engine.place(n);
        took_part.push(place.is_some());
        groups.push(&lossy(&text[place.unwrap_or_default()]));
    }
}

/// A group is a text of characters, also where the bytes around it were cut through.
fn lossy(text: &[u8]) -> Cow<'_, [u8]> {
    match String::from_utf8_lossy(text) {
        Cow::Borrowed(text) => Cow::Borrowed(text.as_bytes()),
        Cow::Owned(text) => Cow::Owned(text.into_bytes()),
    }
}

/// What `regexm()` found in the rows of a command.
#[derive(Debug)]
pub(crate) struct Pass {
    rows: Rows,
    pattern: Pattern,
    /// One for each [`CHUNK_SIZE`] of the rows.
    parts: Vec<Part>,
}

impl Pass {
    fn search(
        pattern: Pattern,
        subject: &BoundStrExpr,
        ctx: &BoundEvalCtx<'_>,
        rows: Rows,
        threads: usize,
    ) -> Self {
        let parts = rows.chunks(threads, |places| {
            let rows = places.map(|place| rows.at(place));
            Part::search(&pattern, subject, ctx, rows)
        });
        Self {
            rows,
            pattern,
            parts,
        }
    }

    pub(crate) fn first_row(&self) -> usize {
        self.rows.first()
    }

    pub(crate) fn last_row(&self) -> usize {
        self.rows.last()
    }

    fn flags(&self) -> RowFlags {
        let first = self.first_row();
        let mut on = vec![false; self.last_row() + 1 - first];
        let found = self.parts.iter().flat_map(|part| &part.found);
        match &self.rows {
            Rows::Range(_) => on
                .iter_mut()
                .zip(found)
                .for_each(|(on, &found)| *on = found),
            Rows::List(rows) => {
                for (&row, &found) in rows.iter().zip(found) {
                    on[row - first] = found;
                }
            }
        }
        RowFlags { first, on }
    }

    /// What group `n` has matched in each row, or nothing where the pattern does not match.
    /// `elsewhere` is the text of the rows that were not searched. `None` if the texts are too
    /// long all together.
    pub(crate) fn group(&self, n: usize, threads: usize, elsewhere: Vec<u8>) -> Option<RowTexts> {
        let parts = self.rows.chunks(threads, |places| {
            let part = &self.parts[places.start / CHUNK_SIZE];
            let mut pattern = self.pattern.clone();
            let mut texts = Packed::default();
            match &part.kept {
                Kept::Texts(kept) => {
                    let mut kept = kept.iter();
                    for &found in &part.found {
                        let text = if found { kept.next() } else { None };
                        let text = text.unwrap_or_default();
                        let engine = pattern.engine_mut(text);
                        let place = match n {
                            _ if !found || n >= engine.groups() => None,
                            0 => engine.find(text),
                            _ => engine.read(text).then(|| engine.place(n)).flatten(),
                        };
                        texts.push(&lossy(&text[place.unwrap_or_default()]));
                    }
                }
                Kept::Groups(groups, _) => {
                    let count = pattern.plain.groups();
                    let of_group = |start| {
                        if start == 0 {
                            0
                        } else {
                            groups.ends[start - 1]
                        }
                    };
                    let mut matches = 0;
                    for &found in &part.found {
                        let at = matches * count + n;
                        let text = match found && n < count {
                            true => &groups.bytes[of_group(at)..groups.ends[at]],
                            false => &[],
                        };
                        texts.push(text);
                        matches += usize::from(found);
                    }
                }
            }
            texts
        });
        let mut texts = RowTexts::new(self.first_row(), self.last_row(), elsewhere);
        texts
            .bytes
            .reserve(parts.iter().map(|part| part.bytes.len()).sum());
        for (chunk, part) in parts.iter().enumerate() {
            let base = texts.bytes.len();
            u32::try_from(base + part.bytes.len()).ok()?;
            texts.bytes.extend_from_slice(&part.bytes);
            let mut start = 0;
            for (place, &end) in part.ends.iter().enumerate() {
                let row = self.rows.at(chunk * CHUNK_SIZE + place);
                texts.places[row - texts.first] = ((base + start) as u32, (end - start) as u32);
                start = end;
            }
        }
        Some(texts)
    }

    /// Calls `each` with every row and its groups, which are none if it did not match.
    pub(crate) fn for_each(&self, mut each: impl FnMut(usize, &[Option<String>])) {
        for chunk in 0..self.parts.len() {
            self.for_each_of(chunk, 0, &mut each);
        }
    }

    /// The groups of the last row.
    pub(crate) fn last_groups(&self) -> Vec<Option<String>> {
        let chunk = self.parts.len() - 1;
        let rows = self.parts[chunk].found.len();
        let mut last = Vec::new();
        self.for_each_of(chunk, rows - 1, &mut |_, groups| last = groups.to_vec());
        last
    }

    /// The rows of a chunk behind the first `skipped`.
    fn for_each_of(
        &self,
        chunk: usize,
        skipped: usize,
        each: &mut impl FnMut(usize, &[Option<String>]),
    ) {
        let part = &self.parts[chunk];
        let mut pattern = self.pattern.clone();
        let count = pattern.plain.groups();
        let mut matches = part.found[..skipped].iter().filter(|found| **found).count();
        let mut kept = match &part.kept {
            Kept::Texts(texts) => Some(texts.iter().skip(matches)),
            Kept::Groups(..) => None,
        };
        let owned = |text: &[u8]| String::from_utf8_lossy(text).into_owned();
        for (place, &found) in part.found.iter().enumerate().skip(skipped) {
            let row = self.rows.at(chunk * CHUNK_SIZE + place);
            if !found {
                each(row, &[]);
                continue;
            }
            let groups: Vec<Option<String>> = match (&part.kept, &mut kept) {
                (Kept::Groups(groups, took_part), _) => {
                    let first = matches * count;
                    let texts = groups.iter().zip(took_part).skip(first).take(count);
                    texts
                        .map(|(text, &took_part)| took_part.then(|| owned(text)))
                        .collect()
                }
                (Kept::Texts(_), kept) => {
                    let text = kept.as_mut().and_then(Iterator::next).unwrap_or_default();
                    let engine = pattern.engine_mut(text);
                    engine.read(text);
                    let places = (0..count).map(|n| engine.place(n));
                    places
                        .map(|place| place.map(|place| owned(&text[place])))
                        .collect()
                }
            };
            each(row, &groups);
            matches += 1;
        }
    }
}

/// Whether `regexm()` matched, for the rows from `first` on.
#[derive(Debug)]
pub(crate) struct RowFlags {
    first: usize,
    on: Vec<bool>,
}

impl RowFlags {
    #[inline]
    pub(super) fn at(&self, row: usize) -> bool {
        let place = row.checked_sub(self.first);
        place.is_some_and(|place| self.on.get(place).copied().unwrap_or(false))
    }
}

/// What `regexs()` gives, for the rows from `first` on.
#[derive(Debug)]
pub(crate) struct RowTexts {
    first: usize,
    /// The start and the length of each text in `bytes`; [`NOT_HERE`] for a row without one.
    places: Vec<(u32, u32)>,
    bytes: Vec<u8>,
    /// The text of all other rows.
    elsewhere: Vec<u8>,
}

const NOT_HERE: (u32, u32) = (u32::MAX, 0);

impl RowTexts {
    pub(crate) fn new(first: usize, last: usize, elsewhere: Vec<u8>) -> Self {
        Self {
            first,
            places: vec![NOT_HERE; last + 1 - first],
            bytes: Vec::new(),
            elsewhere,
        }
    }

    #[inline]
    pub(super) fn at(&self, row: usize) -> &[u8] {
        let place = row.checked_sub(self.first);
        match place.and_then(|place| self.places.get(place)) {
            None | Some(&NOT_HERE) => &self.elsewhere,
            Some(&(start, len)) => &self.bytes[start as usize..][..len as usize],
        }
    }

    /// Gives `row` its text. `None` if there is no room for it.
    pub(crate) fn put(&mut self, row: usize, text: &[u8]) -> Option<()> {
        let start = u32::try_from(self.bytes.len()).ok()?;
        u32::try_from(self.bytes.len() + text.len()).ok()?;
        self.bytes.extend_from_slice(text);
        self.places[row - self.first] = (start, text.len() as u32);
        Some(())
    }

    /// Takes the text of `row` away.
    pub(crate) fn forget(&mut self, row: usize) {
        self.places[row - self.first] = NOT_HERE;
    }
}

// ===========================================================================
// The expressions of a command
// ===========================================================================

/// A call that notes or reads what a row has matched.
#[derive(Debug, Clone, Copy)]
enum Call<'e> {
    Match(&'e str, &'e [Expr]),
    Group(&'e [Expr]),
}

/// The calls in `expr` in the order in which the row evaluator comes to them: operands from the
/// left, arguments from the right. False if there is one in a form that it refuses.
fn calls<'e>(expr: &'e Expr, found: &mut Vec<Call<'e>>) -> bool {
    match expr {
        Expr::Num(_) | Expr::Str(_) | Expr::Ident(_) | Expr::TsVar { .. } | Expr::Coef(_) => true,
        Expr::Subscript { index: inner, .. } | Expr::Unary { expr: inner, .. } => {
            calls(inner, found)
        }
        Expr::Binary { left, right, .. } => calls(left, found) && calls(right, found),
        Expr::Call { name, args } => {
            if !args.iter().rev().all(|arg| calls(arg, found)) {
                return false;
            }
            match (name.as_str(), args.len()) {
                ("regexm", 2) | ("ustrregexm", 2 | 3) => found.push(Call::Match(name, args)),
                ("regexs" | "ustrregexs", 1) => found.push(Call::Group(args)),
                _ => {
                    let names = ["regexm", "ustrregexm", "regexs", "ustrregexs"];
                    return !names.iter().any(|other| name.eq_ignore_ascii_case(other));
                }
            }
            true
        }
    }
}

/// Whether `expr` has a `regexm()` or a `regexs()` in it.
pub(crate) fn uses_matches(expr: &Expr) -> bool {
    let mut found = Vec::new();
    !calls(expr, &mut found) || !found.is_empty()
}

/// Whether `expr` has a `regexm()` in it.
pub(crate) fn searches(expr: &Expr) -> bool {
    let mut found = Vec::new();
    !calls(expr, &mut found) || found.iter().any(|call| matches!(call, Call::Match(..)))
}

/// What stands in the place of a call.
#[derive(Debug, Clone)]
enum Held {
    Flags(Arc<RowFlags>),
    Texts(BoundStrExpr),
}

thread_local! {
    /// The results for the expression that is being compiled, by the address of the arguments.
    static HELD: RefCell<Vec<(usize, Held)>> = const { RefCell::new(Vec::new()) };
}

/// The arguments of a call tell it from all others: there is at least one, and the expression
/// stays where it is while its results are held.
fn key(args: &[Expr]) -> usize {
    args.as_ptr() as usize
}

fn held(args: &[Expr]) -> Option<Held> {
    HELD.with_borrow(|held| {
        let found = held.iter().find(|(other, _)| *other == key(args));
        found.map(|(_, held)| held.clone())
    })
}

/// The `regexm()` with these arguments, if it was searched for.
pub(super) fn held_flags(args: &[Expr]) -> Option<BoundStrNum> {
    match held(args)? {
        Held::Flags(flags) => Some(BoundStrNum::Found(flags)),
        Held::Texts(_) => None,
    }
}

/// The `regexs()` with this argument, if it was looked up.
pub(super) fn held_texts(args: &[Expr]) -> Option<BoundStrExpr> {
    match held(args)? {
        Held::Texts(texts) => Some(texts),
        Held::Flags(_) => None,
    }
}

/// `work()` while `held` is what stands in the places of the calls.
fn with_held<T>(held: &[(usize, Held)], work: impl FnOnce() -> T) -> T {
    /// Puts back what was there before, also behind a panic.
    struct Before(Vec<(usize, Held)>);
    impl Drop for Before {
        fn drop(&mut self) {
            HELD.set(std::mem::take(&mut self.0));
        }
    }
    let _before = Before(HELD.replace(held.to_vec()));
    work()
}

struct Found {
    held: Vec<(usize, Held)>,
    /// Of the last `regexm()`, which decides what is noted for the rows.
    pass: Option<Arc<Pass>>,
}

/// The regular expressions in an expression that a command evaluates in some rows.
pub(crate) struct Regexes<'e> {
    calls: Vec<Call<'e>>,
    /// `None` if they are left to the row evaluator.
    rows: Option<Rows>,
    /// The column that `replace` changes: another row of it may be new already.
    forbid: Option<usize>,
    found: OnceCell<Option<Found>>,
}

impl<'e> Regexes<'e> {
    /// `selection` are all rows in which `expr` is evaluated. Nothing is found if a text comes from
    /// another row of the column `forbid`.
    pub(crate) fn new(expr: &'e Expr, selection: &RowSelection, forbid: Option<usize>) -> Self {
        let mut found = Vec::new();
        let is_covered = calls(expr, &mut found);
        let rows = is_covered && !found.is_empty() && selection.count() >= FEW_ROWS;
        Self {
            calls: found,
            rows: rows.then(|| Rows::of(selection)),
            forbid,
            found: OnceCell::new(),
        }
    }

    /// For an expression that has to be evaluated row by row if it has a `regexm()` in it.
    pub(crate) fn one_by_one() -> Self {
        Self {
            calls: Vec::new(),
            rows: None,
            forbid: None,
            found: OnceCell::new(),
        }
    }

    /// `compile()`, which finds the results of the regular expressions in their places. If it
    /// succeeds, the rows have noted what they have matched, as after the row evaluator.
    pub(crate) fn bind<T>(
        &self,
        session: &StataSession,
        compile: impl FnOnce() -> Option<T>,
    ) -> Option<T> {
        let Some(rows) = &self.rows else {
            return compile();
        };
        let found = self.found.get_or_init(|| self.find(session, rows)).as_ref();
        let found = found?;
        let compiled = with_held(&found.held, compile)?;
        if let Some(pass) = &found.pass {
            record_pass(session, pass);
        }
        Some(compiled)
    }

    fn find(&self, session: &StataSession, rows: &Rows) -> Option<Found> {
        let threads = session.processors();
        let ctx = BoundEvalCtx::from_session(session);
        let mut found = Found {
            held: Vec::new(),
            pass: None,
        };
        for (at, call) in self.calls.iter().enumerate() {
            let (args, held) = match *call {
                Call::Match(name, args) => {
                    let pattern = Pattern::compile(name, args, 2, session)?;
                    let subject = with_held(&found.held, || {
                        BoundStrExpr::compile(&args[0], session, self.forbid)
                    })?;
                    let pass = Pass::search(pattern, &subject, &ctx, rows.clone(), threads);
                    let flags = Arc::new(pass.flags());
                    found.pass = Some(Arc::new(pass));
                    (args, Held::Flags(flags))
                }
                Call::Group(args) => {
                    let number = match BoundNumExpr::compile(&args[0], session, None, false)? {
                        BoundNumExpr::Const(number) => number,
                        _ => return None,
                    };
                    let texts = match (number, &found.pass) {
                        (StataNum::Finite(n), pass) if (0.0..1e6).contains(&n) => {
                            let n = n.trunc() as usize;
                            let is_match = |call: &Call<'_>| matches!(call, Call::Match(..));
                            match pass {
                                // In a row, the last match is the one of this row.
                                Some(pass) => {
                                    let texts = pass.group(n, threads, Vec::new())?;
                                    BoundStrExpr::Group(Arc::new(texts))
                                }
                                // It reads what the row before has matched.
                                None if self.calls[at..].iter().any(is_match) => return None,
                                None => recorded_group(session, n, rows.first(), rows.last())?,
                            }
                        }
                        _ => BoundStrExpr::Const(Vec::new()),
                    };
                    (args, Held::Texts(texts))
                }
            };
            found.held.push((key(args), held));
        }
        Some(found)
    }
}

/// The condition `ast` with the results of its regular expressions for the rows `window`, if they
/// are `allowed`. `None` if it has none, or if they are left to the row evaluator.
pub(crate) fn condition(
    session: &StataSession,
    ast: &Expr,
    window: Range<usize>,
    allowed: Option<&[bool]>,
    forbid: Option<usize>,
) -> Option<BoundNumExpr> {
    if !uses_matches(ast) || draws(ast) {
        return None;
    }
    let rows = match allowed {
        None => RowSelection::Range(window.start, window.end),
        Some(allowed) => RowSelection::Vec(window.filter(|&row| allowed[row]).collect()),
    };
    let regexes = Regexes::new(ast, &rows, forbid);
    regexes.bind(session, || {
        BoundNumExpr::compile(ast, session, forbid, false)
    })
}

// ===========================================================================
// Replacing
// ===========================================================================

/// `regexr()`, `ustrregexrf()` and `ustrregexra()` with a pattern that is the same in all rows.
#[derive(Debug, Clone)]
pub(crate) struct Replaced {
    pattern: Pattern,
    pub(super) text: BoundStrExpr,
    by: By,
}

#[derive(Debug, Clone)]
pub(super) enum By {
    /// The first match becomes this text as it is.
    Plain(BoundStrExpr),
    /// The first match, or all of them, become a text with groups of the match in it.
    Template(Template, bool),
}

impl Replaced {
    /// `None` for what can fail: the row evaluator reports it.
    pub(super) fn compile(
        name: &str,
        args: &[Expr],
        session: &StataSession,
        forbid: Option<usize>,
    ) -> Option<Self> {
        let [text, _, by, rest @ ..] = args else {
            return None;
        };
        if rest.len() > usize::from(name != "regexr") {
            return None;
        }
        let pattern = Pattern::compile(name, args, 3, session)?;
        let by = BoundStrExpr::compile(by, session, forbid)?;
        let by = match (&pattern.plain, by) {
            (Engine::Bytes(..), by) => By::Plain(by),
            (Engine::Text(re, _), BoundStrExpr::Const(by)) => {
                let template = regex_syntax::template(re, &String::from_utf8_lossy(&by)).ok()?;
                By::Template(template, name == "ustrregexra")
            }
            _ => return None,
        };
        let text = BoundStrExpr::compile(text, session, forbid)?;
        Some(Self { pattern, text, by })
    }

    pub(super) fn eval<'a>(
        &'a self,
        ctx: &BoundEvalCtx<'a>,
        row: usize,
        stack: &mut Vec<u8>,
    ) -> Piece<'a> {
        let text = self.text.eval(ctx, row, stack);
        match &self.by {
            By::Plain(by) => {
                let text = text.part(before_nul(text.bytes(stack)));
                let seen = text.bytes(stack);
                let len = seen.len();
                let Some(found) = self.pattern.engine(seen).find(seen) else {
                    return text;
                };
                let by = by.eval(ctx, row, stack);
                let start = stack.len();
                text.part(0..found.start).push_to(stack);
                by.push_to(stack);
                text.part(found.end..len).push_to(stack);
                // A zero byte in the replacement ends the result, too.
                let end = start + before_nul(&stack[start..]).end;
                Piece::Stack(start, end)
            }
            By::Template(template, all) => {
                let Engine::Text(re, _) = &self.pattern.plain else {
                    return text;
                };
                let seen = String::from_utf8_lossy(text.bytes(stack)).into_owned();
                let start = stack.len();
                regex_syntax::replace_by(re, &seen, template, *all, stack);
                Piece::Stack(start, stack.len())
            }
        }
    }

    pub(super) fn for_each_col(&self, found: &mut dyn FnMut(usize, bool)) {
        self.text.for_each_col(found);
        if let By::Plain(by) = &self.by {
            by.for_each_col(found);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::StataValue;
    use crate::runtime::expr::{eval_expr, parse_expr};

    /// Texts with and without matches, line ends, broken UTF-8, a zero byte, and long ones.
    fn session() -> StataSession {
        let mut session = StataSession::new(std::env::temp_dir());
        session
            .run_script(
                "clear\nset obs 300\n\
                 generate byte k = mod(_n, 5)\n\
                 generate str20 s = char(97 + mod(_n, 4)) + string(mod(_n * 37, 120)) + char(97 + k)\n\
                 replace s = \"\" if mod(_n, 11) == 0\n\
                 replace s = \"Zürich 7é\" if mod(_n, 13) == 0\n\
                 replace s = \"b\" + char(233) + \"d1\" + char(195) if mod(_n, 17) == 0\n\
                 replace s = \"ab\" + char(10) + \"b12\" if mod(_n, 19) == 0\n\
                 replace s = \"b1\" + char(13) if mod(_n, 23) == 0\n\
                 generate str60 t = s + \"@\" + s + \".com\"\n\
                 generate strL big = 40 * t if mod(_n, 3) == 0\n\
                 mata: st_sstore(5, \"big\", \"ab1\" + char(0) + \"b12\")\n",
            )
            .expect("data");
        session
    }

    const NUMBERS: &[&str] = &[
        "regexm(s, \"([a-z]+)([0-9]+)\")",
        "regexm(s, \"^a\") + 2 * regexm(t, \"(b)|(c)\")",
        "regexm(t, \"^(.*)@(.*)$\") & k > 1",
        "regexm(s, \"b$\")",
        "regexm(s, \"^b\")",
        "regexm(big, \"b1\")",
        "regexm(big, \"(.*)@\")",
        "regexm(s, \"\")",
        "regexm(s[_n - 1], \"([0-9])\")",
        "regexm(regexs(1), \"(a|b)\")",
        "regexm(s, \"(\")",
        "regexm(s, a)",
        "regexm(s, s)",
        "ustrregexm(s, \"(\\w+)\\s?(\\d)\")",
        "ustrregexm(s, \"ZÜ\", 1)",
        "ustrregexm(s, \"ZÜ\", 0)",
        "ustrregexm(s, \"b\", .)",
        "ustrregexm(s, \"b\", k)",
        "ustrregexm(big, \"(?<n>é)\")",
        "real(regexs(2))",
        "regexm(s, \"([0-9]+)\") * real(regexs(1))",
        "real(regexs(1)) * regexm(s, \"([0-9]+)\")",
        "cond(regexm(s, \"(1)\"), regexm(s, \"(2)\"), regexm(s, \"(3)\"))",
        "regexs(1) == \"a\"",
        "strlen(ustrregexra(s, \"[0-9]\", \"\"))",
    ];

    const TEXTS: &[&str] = &[
        "regexs(0)",
        "regexs(1) + \"|\" + regexs(2)",
        "regexs(k)",
        "regexs(-1) + regexs(1.7) + regexs(.) + regexs(99)",
        "ustrregexs(1)",
        "regexr(s, \"[0-9]+\", \"#\")",
        "regexr(t, \"b$\", s)",
        "regexr(big, \"b\", big)",
        "regexr(s, \"(\", \"\")",
        "regexr(regexs(0), \"a\", regexs(1))",
        "ustrregexra(t, \"(\\w)(\\d)\", \"$2-$1\")",
        "ustrregexrf(s, \"é|b\", \"\\$x\")",
        "ustrregexra(s, \"x*\", \"-\")",
        "ustrregexra(s, \"b\", \"$7\")",
        "ustrregexra(s, \"B\", \"\", 1)",
        "ustrregexra(s, \"b\", s)",
        "cond(regexm(s, \"(a)\"), regexs(1), regexs(0))",
        "regexs(1) + string(regexm(s, \"([0-9])\")) + regexs(1)",
    ];

    /// What `source` gives in `rows`, and what `regexs()` gives in every row afterwards.
    type Seen = (Vec<String>, Vec<Vec<String>>, Vec<Option<String>>);

    fn shown(value: Result<StataValue, crate::session::SessionError>) -> String {
        match value {
            // A text that is not UTF-8 has a type of its own.
            Ok(value) => match value.as_bytes_if_string() {
                Some(text) => format!("{:?}", text.escape_ascii().to_string()),
                None => format!("{value:?}"),
            },
            Err(error) => format!("r({})", error.rc()),
        }
    }

    fn notes(session: &StataSession) -> (Vec<Vec<String>>, Vec<Option<String>>) {
        let groups = ["regexs(0)", "regexs(1)", "regexs(2)"].map(|group| {
            let group = parse_expr(group).expect("valid");
            let rows = 0..session.dataset().n_obs();
            rows.map(|row| shown(eval_expr(&group, session, Some(row))))
                .collect()
        });
        (groups.to_vec(), session.last_regex_captures())
    }

    fn one_by_one(session: &StataSession, expr: &Expr, rows: &RowSelection) -> Vec<String> {
        let mut values = Vec::new();
        rows.for_each_row(|row| values.push(shown(eval_expr(expr, session, Some(row)))));
        values
    }

    /// As [`one_by_one`], with what was searched for at once. `None` if that is not covered.
    fn at_once(session: &StataSession, expr: &Expr, rows: &RowSelection) -> Option<Vec<String>> {
        let regexes = Regexes::new(expr, rows, None);
        let ctx = BoundEvalCtx::from_session(session);
        let mut values = Vec::new();
        if super::super::is_string(expr, session) {
            let bound = regexes.bind(session, || BoundStrExpr::compile(expr, session, None))?;
            let mut stack = Vec::new();
            rows.for_each_row(|row| {
                stack.clear();
                let text = bound.eval(&ctx, row, &mut stack);
                let text = text.bytes(&stack).to_vec();
                values.push(shown(Ok(StataValue::StrBytes(text))));
            });
        } else {
            let bound = regexes.bind(session, || {
                BoundNumExpr::compile(expr, session, None, false)
            })?;
            rows.for_each_row(|row| {
                values.push(shown(Ok(StataValue::Numeric(bound.at(&ctx, row)))));
            });
        }
        Some(values)
    }

    #[test]
    fn many_rows_match_the_row_evaluator() {
        let rows = [
            RowSelection::All(300),
            RowSelection::Range(100, 200),
            RowSelection::Vec((0..300).step_by(2).collect()),
            RowSelection::Range(200, 280),
            RowSelection::Range(20, 30),
        ];
        // Groups of commands that follow each other in one statement.
        let mut sources: Vec<(&str, usize)> = Vec::new();
        for (i, number) in NUMBERS.iter().enumerate() {
            for (j, text) in TEXTS.iter().enumerate() {
                sources.push((number, (i + j) % 5));
                sources.push((text, (i * 2 + j) % 5));
            }
        }
        let parsed: Vec<(Expr, &str, usize)> = sources
            .iter()
            .map(|&(source, rows)| (parse_expr(source).expect("valid"), source, rows))
            .collect();
        let slow = session();
        let expected: Vec<Seen> = parsed
            .iter()
            .map(|(expr, _, which)| {
                let values = one_by_one(&slow, expr, &rows[*which]);
                let (groups, last) = notes(&slow);
                (values, groups, last)
            })
            .collect();
        let fast = session();
        let mut covered = 0;
        for ((expr, source, which), expected) in parsed.iter().zip(&expected) {
            let values = at_once(&fast, expr, &rows[*which]);
            covered += usize::from(values.is_some());
            let values = values.unwrap_or_else(|| one_by_one(&fast, expr, &rows[*which]));
            assert_eq!(values, expected.0, "{source} in {:?}", rows[*which]);
            let (groups, last) = notes(&fast);
            assert_eq!(
                groups, expected.1,
                "notes after {source} in {:?}",
                rows[*which]
            );
            assert_eq!(last, expected.2, "last match after {source}");
        }
        assert!(covered * 2 > parsed.len(), "{covered} of {}", parsed.len());
    }

    #[test]
    fn long_texts_keep_the_groups_instead() {
        let mut session = StataSession::new(std::env::temp_dir());
        session
            .run_script(
                "clear\nset obs 20000\ngenerate strL s = 200 * \"x\" + string(_n) + \"y\"\n",
            )
            .expect("data");
        let expr = parse_expr("regexm(s, \"x([0-9]+)(z)?y\")").expect("valid");
        let rows = RowSelection::All(20_000);
        assert!(at_once(&session, &expr, &rows).is_some());
        let group = parse_expr("regexs(1) + regexs(2)").expect("valid");
        for row in [0, 1, 16_383, 16_384, 19_998] {
            let value = shown(eval_expr(&group, &session, Some(row)));
            assert_eq!(value, shown(Ok(StataValue::Str((row + 1).to_string()))));
        }
        let regexes = Regexes::new(&expr, &rows, None);
        let found = regexes.find(&session, &Rows::of(&rows)).expect("covered");
        let pass = found.pass.expect("a search");
        assert!(matches!(pass.parts[0].kept, Kept::Groups(..)));
    }

    #[test]
    fn commands_search_all_rows_at_once() {
        let mut session = session();
        for line in [
            "generate a = regexm(s, \"b\")",
            "generate b = regexs(1) if regexm(s, \"([0-9]+)\")",
            "replace b = regexs(0) if regexm(s, \"(a)\")",
            "replace a = regexm(b, \"1\") if k > 1",
            "replace s = regexr(s, \"[0-9]\", \"\")",
            "generate c = ustrregexra(s, \"[a-c]\", \"-\")",
            "count if regexm(s, \"a\")",
            "assert regexm(t, \"@\")",
        ] {
            let before = crate::runtime::expr::EVAL_EXPR_CALLS.with(std::cell::Cell::get);
            session
                .run_script(line)
                .unwrap_or_else(|err| panic!("{line}: {err:?}"));
            let calls = crate::runtime::expr::EVAL_EXPR_CALLS.with(std::cell::Cell::get) - before;
            assert!(calls < 60, "{line}: {calls} evaluations of a row");
        }
    }
}
