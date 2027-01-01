//! What one regression leaves for the next: tables repeat the same fixed effects with another
//! outcome, more controls or other standard errors.
//!
//! There is a memory for one design, that of the last regression, and for the columns that were
//! residualized in it. Design and columns are recognised by their contents and never by a name or
//! by the state of the data, so nobody has to tell the memory what has changed.
//!
//! Every result has the bits that it would have without the memory. A solve that is direct
//! ([`Kind::Direct`]) can go without the columns that are known. Where columns are solved by
//! iterations, one of them can decide for all when a better preconditioner is built: there each
//! known column still has its say through its [`Trail`], and all of them are solved again when the
//! decisions of this regression are not those that the known columns were solved with.
//!
//! A look into the memory costs a few percent of a cheap regression, nearly all of it for the
//! digests of the columns. So a regression goes without them when several before it had no use for
//! what was there.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use crate::absorber::{Absorber, Kind, Part, SolveOpts, Split};
use crate::api::{AbsorbTerm, Ctx, EstResult, FactorValues, Family, Layout, Prep, Spec, Vce};
use crate::cg::Trail;
use crate::columns::Columns;
use crate::digest::{self, Digest};
use crate::error::RfError;
use crate::gather;
use crate::ols::Solved;
use crate::par::{self, Pool, held};
use crate::precond::{Place, alike};
use crate::session::{self, AbsorberKind, Session};
use crate::solve::log_phase;
use crate::stats::{self, ColStats};
use crate::timing::Instant;

/// With fewer observations a regression costs about as little as the look into the memory.
const LEAST_ROWS: usize = 10_000;

/// One regression with other fixed effects between two tables says little about the second table,
/// whose first regression is worth much more to it than the digests cost.
const MOST_IN_VAIN: u32 = 2;

/// Keys of columns that came before ([`digest::at_a_glance`]), at most.
const MOST_SEEN: usize = 256;

pub struct Memory {
    /// The design of the last regression, if there was one.
    last: Option<Box<Last>>,
    /// Regressions in a row up to the last one that had no column in common with those before in the
    /// same design. After [`MOST_IN_VAIN`] of them the next ones get no digests of their columns, and
    /// nobody can recognise these later, until a column comes a second time.
    in_vain: u32,
    kind: AbsorberKind,
}

impl Default for Memory {
    fn default() -> Memory {
        Memory::of_kind(AbsorberKind::Fast)
    }
}

struct Last {
    design: Digest,
    /// Of the variables of the standard errors.
    vce: Digest,
    session: Session,
    /// The input observation of each row, unless that is the order of the rows itself: with all
    /// observations in the sample, or with packed columns ([`Last::has_few`]).
    places: Option<Vec<u32>>,
    solutions: Solutions,
}

/// What a regression leaves.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Leaves {
    Nothing,
    /// The design. The memory of the block stays too, so that the next regression gets it: the pages
    /// of a fresh one take longer than most of the work on it.
    Design,
    Columns,
}

/// Residualized columns of the regressions with this design so far.
#[derive(Default)]
struct Solutions {
    /// Regressions so far. The number of one also names the block of its solve.
    now: u64,
    blocks: Vec<Block>,
    columns: Vec<Known>,
    /// The products of two columns by their names. With weights the last bits depend on which of the
    /// two comes first in the regression.
    products: HashMap<(Name, Name), f64>,
    /// The columns of the regressions so far, at a glance. The last ones if there are many.
    seen: Vec<Digest>,
}

/// The regression that solved a column, and the column's place in its block.
type Name = (u64, usize);

/// The columns that one regression solved, row-major.
struct Block {
    from: u64,
    /// The last regression that used one of them. 0 if nobody can find them ([`Leaves::Design`]).
    used: u64,
    values: Vec<f64>,
    width: usize,
}

/// What a solution depends on besides its column, the design and the columns next to it.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Way {
    split: Split,
    /// The bits of the tolerance and the most iterations, unless the solve is direct.
    until: Option<(u64, usize)>,
}

impl Way {
    /// That of a regression with `r` columns, if it can use known ones.
    fn new(absorber: &dyn Absorber, r: usize, o: &SolveOpts) -> Option<Way> {
        let until = match absorber.kind(r) {
            Kind::Direct => None,
            Kind::Iterates => Some((o.tol.to_bits(), o.maxiter)),
            Kind::Whole => return None,
        };
        Some(Way { split: absorber.split(r), until })
    }
}

/// One of these columns.
struct Known {
    digest: Digest,
    place: Place,
    way: Way,
    trail: Trail,
    name: Name,
    /// [`ColStats`] of the column before its solve.
    stats: [f64; 5],
    /// The sum of its squares after the solve.
    squares: f64,
}

/// Under which names a product is kept, when the column `a` comes before `b`.
fn pair(a: Name, b: Name, weighted: bool) -> (Name, Name) {
    if weighted { (a, b) } else { (a.min(b), a.max(b)) }
}

impl Solutions {
    /// The one of the last regression if there are several.
    fn find(&self, digest: &Digest, way: Way, place: Place) -> Option<usize> {
        self.columns.iter().rposition(|k| k.digest == *digest && k.way == way && alike(k.trail.used, k.place, place))
    }

    /// Leaves out what cannot have been in one solve with the last one of the columns `taken`.
    fn agree(&self, taken: &mut [Option<usize>]) {
        if let Some(last) = taken.iter().flatten().max().copied() {
            let fits = |k: &usize| self.columns[*k].trail.agrees(&self.columns[last].trail);
            taken.iter_mut().for_each(|k| *k = k.filter(fits));
        }
    }

    /// Drops other blocks than those of `taken`, as [`Solutions::shrink`] does. The numbers in
    /// `taken` are then the new ones of the same columns.
    fn make_room(&mut self, room: usize, taken: &mut [Option<usize>]) {
        let names: Vec<Option<Name>> = taken.iter().map(|k| k.map(|k| self.columns[k].name)).collect();
        for (from, _) in names.iter().flatten() {
            self.blocks.iter_mut().filter(|b| b.from == *from).for_each(|b| b.used = self.now);
        }
        // If this regression uses none, those that it first wanted to use may go like all others.
        self.shrink(room, names.iter().all(Option::is_none));
        for (k, name) in taken.iter_mut().zip(names) {
            *k = name.and_then(|name| self.columns.iter().position(|k| k.name == name));
        }
    }

    fn block(&self, name: Name) -> &Block {
        self.blocks.iter().find(|b| b.from == name.0).expect("a column stays no longer than its block")
    }

    /// The products and sums of squares of `columns`, whose names are `names` (`None`: solved just
    /// now). Only those that no regression before has computed are computed here.
    fn gram(&self, columns: &Columns, names: &[Option<Name>], squares: &[Option<f64>], w: Option<&[f64]>, pool: &Pool) -> (Vec<f64>, Vec<f64>) {
        let r = names.len();
        let known = |a: usize, b: usize| self.products.get(&pair(names[a]?, names[b]?, w.is_some())).copied();
        let mut new: BTreeSet<usize> = (0..r).filter(|&j| names[j].is_none()).collect();
        for b in 0..r {
            if (0..=b).any(|a| !new.contains(&a) && known(a, b).is_none()) {
                new.insert(b);
            }
        }
        let new: Vec<usize> = new.into_iter().collect();
        let (mut g, mut ss) = stats::gram_of(columns, &new, w, pool);
        for a in (0..r).filter(|a| !new.contains(a)) {
            ss[a] = squares[a].expect("a known column");
            for b in (a..r).filter(|b| !new.contains(b)) {
                let v = known(a, b).expect("looked up before");
                (g[a * r + b], g[b * r + a]) = (v, v);
            }
        }
        (g, ss)
    }

    /// Whether one of these columns came before, as far as a glance tells.
    fn has_seen(&self, glances: &[Digest]) -> bool {
        glances.iter().any(|g| self.seen.contains(g))
    }

    fn see(&mut self, glances: &[Digest]) {
        self.seen.extend(glances.iter().take(MOST_SEEN));
        self.seen.drain(..self.seen.len().saturating_sub(MOST_SEEN));
    }

    fn bytes(&self) -> usize {
        let values: usize = self.blocks.iter().map(|b| held(&b.values)).sum();
        let trails: usize = self.columns.iter().map(|k| k.trail.bytes()).sum();
        // One byte per place besides the entry, and an eighth of the places stays free.
        let products = self.products.capacity() * 8 / 7 * (size_of::<((Name, Name), f64)>() + 1);
        values + trails + products + held(&self.blocks) + held(&self.columns) + held(&self.seen)
    }

    /// Drops the blocks that were not used for the longest time until at most `room` bytes are held:
    /// all of them if need be, or only those that this regression does not use.
    fn shrink(&mut self, room: usize, all: bool) {
        while self.bytes() > room {
            let old = self.blocks.iter().enumerate().filter(|(_, b)| all || b.used < self.now).min_by_key(|(_, b)| b.used).map(|(i, _)| i);
            let Some(old) = old else { return };
            let gone = self.blocks.swap_remove(old).from;
            self.columns.retain(|k| k.name.0 != gone);
            self.products.retain(|(a, b), _| a.0 != gone && b.0 != gone);
            if self.blocks.is_empty() {
                // Nor the room in the lists.
                (self.blocks, self.columns, self.products) = (Vec::new(), Vec::new(), HashMap::new());
            }
        }
    }
}

/// A regression and what came from the one before.
pub struct Fit {
    pub est: EstResult,
    /// The input observations that are singletons (ascending). They are not in the sample.
    pub dropped: Vec<usize>,
    /// Whether the design was that of the regression before.
    pub known_design: bool,
    /// Columns that needed no solve.
    pub known_columns: usize,
}

impl Memory {
    /// With another solver than the usual one.
    pub fn of_kind(kind: AbsorberKind) -> Memory {
        Memory { last: None, in_vain: 0, kind }
    }

    /// OLS of the first of `cols` on the others, all over the observations of `p` (not yet without
    /// singletons). The memory then holds what it may, which is at most `limit` bytes. After an
    /// error it is empty.
    pub fn regress(&mut self, p: Prep, cols: &[&[f64]], s: &Spec, limit: usize, ctx: &Ctx) -> Result<Fit, RfError> {
        // Out of the memory for now, so whatever stops the regression leaves nothing half done.
        let last = self.last.take();
        session::validate(&p)?;
        if cols.is_empty() || cols.iter().any(|c| c.len() != p.n) {
            return Err(RfError::InvalidInput("regress: a column has another length than the data".into()));
        }
        let remembers = limit > 0 && p.n >= LEAST_ROWS && p.family == Family::Gaussian && !p.sep_fe;
        let prepare = |pool: &Pool| -> Result<(Box<Last>, bool), RfError> {
            let mut t = Instant::now();
            let [design, vce] = if remembers { digests(&p, ctx, pool) } else { [Digest::default(); 2] };
            log_phase(ctx, &mut t, "digest of the design");
            match last {
                Some(mut last) if remembers && last.design == design => {
                    last.solutions.blocks.retain(|b| b.used > 0);
                    last.session.adopt(&p, last.vce == vce, pool)?;
                    last.vce = vce;
                    Ok((last, true))
                }
                // The old one first gives its blocks back, or both would need memory at once.
                last => {
                    drop(last);
                    let session = session::prepare_in_pool(&p, ctx, self.kind, pool)?;
                    let mut last = Last { design, vce, session, places: None, solutions: Solutions::default() };
                    if last.session.n() < p.n && !last.has_few() {
                        last.places = Some(places(&last.session));
                    }
                    Ok((Box::new(last), false))
                }
            }
        };
        let (mut last, known_design) = par::with_pool(par::threads_for(ctx.threads, p.n), prepare)??;
        let leaves = if remembers {
            let glances: Vec<Digest> = cols.iter().map(|c| digest::at_a_glance(c)).collect();
            self.in_vain = if last.solutions.has_seen(&glances) { 0 } else { self.in_vain.saturating_add(1) };
            last.solutions.see(&glances);
            if self.in_vain <= MOST_IN_VAIN { Leaves::Columns } else { Leaves::Design }
        } else {
            Leaves::Nothing
        };
        let n = last.session.n();
        let (est, known_columns) = par::with_pool(par::threads_for(ctx.threads, n), |pool| last.ols(cols, s, limit, leaves, ctx, pool))??;
        let kept = last.session.keep();
        let dropped = if n == p.n { Vec::new() } else { (0..p.n).filter(|&i| !kept[i]).collect() };
        if remembers {
            // What only the solve needed goes before anybody asks how much is held.
            last.session.absorber.start_over();
            last.solutions.shrink(limit.saturating_sub(last.bytes_without_columns()), true);
            self.last = Some(last).filter(|last| last.bytes() <= limit);
        }
        Ok(Fit { est, dropped, known_design, known_columns })
    }

    /// Gives everything back. It still knows how many regressions had no use for it, so a loop that
    /// reads new data every time does not pay for a memory that never helps.
    pub fn forget(&mut self) {
        self.last = None;
    }

    /// Bytes held at the moment.
    pub fn bytes(&self) -> usize {
        self.last.as_ref().map_or(0, |last| last.bytes())
    }
}

impl Last {
    /// The regression, and how many of its columns were known. Those that it solves stay as `leaves`
    /// says, and may need `limit` bytes together with everything else.
    fn ols(&mut self, cols: &[&[f64]], s: &Spec, limit: usize, leaves: Leaves, ctx: &Ctx, pool: &Pool) -> Result<(EstResult, usize), RfError> {
        let r = cols.len();
        let mut t = Instant::now();
        let place = |at: usize| Place { at, of: r };
        if leaves != Leaves::Nothing {
            self.session.absorber.start_over();
        }
        let start = self.session.start_ols(s, leaves != Leaves::Nothing, ctx, pool)?;
        let opts = self.session.solve_opts(s);
        // A block that is larger than all the room there is can stay no longer than this regression.
        let fits = || self.bytes_without_columns() + r * self.session.n() * size_of::<f64>() <= limit;
        let worth_it = leaves == Leaves::Columns && (!self.solutions.columns.is_empty() || fits());
        let way = Way::new(&*self.session.absorber, r, &opts).filter(|_| worth_it);
        // Also in a regression without the memory, which has to give the same bits.
        let shared = self.session.n_input() >= LEAST_ROWS;
        let packed = if self.has_few() { gather::pack(self.session.kept_index(), cols, pool)? } else { Vec::new() };
        let packed: Vec<&[f64]> = packed.iter().map(Vec::as_slice).collect();
        let cols = if self.has_few() { &packed[..] } else { cols };
        log_phase(ctx, &mut t, "ols: pack");
        let digests = if way.is_some() { digest::of_columns(cols, pool) } else { Vec::new() };
        log_phase(ctx, &mut t, "digests of the columns");
        self.solutions.now += 1;
        let now = self.solutions.now;
        let mut taken: Vec<Option<usize>> = (0..r).map(|j| self.solutions.find(digests.get(j)?, way?, place(j))).collect();
        let all_known = taken.iter().all(Option::is_some);
        if opts.want_coefs {
            // The coefficients of the fixed effects are not kept, so whoever wants them solves
            // everything.
            taken.fill(None);
        }
        self.solutions.agree(&mut taken);

        let (fresh, values, of_fresh, info, trails) = loop {
            let fresh: Vec<usize> = (0..r).filter(|&j| taken[j].is_none()).collect();
            let needed = fresh.len() * self.session.n() * size_of::<f64>();
            let room = limit.saturating_sub(self.bytes_without_columns() + needed);
            self.solutions.make_room(room, &mut taken);
            let wanted: Vec<&[f64]> = fresh.iter().map(|&j| cols[j]).collect();
            let mut t = Instant::now();
            let mut values = gather::gather_rows(self.order(), &wanted, pool)?;
            ctx.check()?;
            log_phase(ctx, &mut t, "gather");
            let of_fresh = stats::col_stats(&values, fresh.len(), start.w.raw.as_deref(), pool);
            ctx.check()?;
            log_phase(ctx, &mut t, "ols: pass A");
            let part = Part { places: fresh.clone(), of: r, shared };
            let others: Vec<&Trail> = taken.iter().flatten().map(|&k| &self.solutions.columns[k].trail).collect();
            let (info, trails) = self.session.absorber.residualize_part(&mut values, &part, &others, &opts, pool, ctx)?;
            ctx.check()?;
            if let Some(trails) = trails {
                break (fresh, values, of_fresh, info, trails);
            }
            // With the new columns the solve of all would have changed to another preconditioner
            // than the known ones had. So they are not what they would be there.
            self.session.absorber.start_over();
            taken.fill(None);
        };

        let w = Arc::clone(&start.w);
        let w = w.wv.as_deref();
        let fresh_at = |j: usize| fresh.binary_search(&j).expect("a column is known or fresh");
        let found = |j: usize| taken[j].map(|k| &self.solutions.columns[k]);
        let stats: Vec<[f64; 5]> = (0..r).map(|j| found(j).map_or_else(|| of_fresh.column(fresh_at(j)), |k| k.stats)).collect();
        let columns = Columns::new(
            self.session.n(),
            (0..r).map(|j| match found(j) {
                Some(Known { name, .. }) => {
                    let block = self.solutions.block(*name);
                    (&block.values[..], block.width, name.1)
                }
                None => (&values[..], fresh.len(), fresh_at(j)),
            }),
        );
        let mut t = Instant::now();
        let mut names: Vec<Option<Name>> = (0..r).map(|j| found(j).map(|k| k.name)).collect();
        let squares: Vec<Option<f64>> = (0..r).map(|j| found(j).map(|k| k.squares)).collect();
        let gram = self.solutions.gram(&columns, &names, &squares, w, pool);
        log_phase(ctx, &mut t, "ols: pass B");
        let (g, squares) = gram.clone();
        let solved = Solved { columns, stats: ColStats::of_columns(&stats), gram, iterations: info.iterations, coefs: info.coefs };
        let est = self.session.finish_ols(start, solved, s, ctx, pool)?;

        let way = way.filter(|_| !fresh.is_empty() && !(opts.want_coefs && all_known));
        if let Some(way) = way {
            for ((at, &j), trail) in fresh.iter().enumerate().zip(trails) {
                names[j] = Some((now, at));
                self.solutions.columns.push(Known { digest: digests[j], place: place(j), way, trail, name: (now, at), stats: stats[j], squares: squares[j] });
            }
        }
        self.solutions.blocks.push(Block { from: now, used: if way.is_some() { now } else { 0 }, values, width: fresh.len() });
        for a in 0..r {
            for b in a..r {
                if let (Some(first), Some(second)) = (names[a], names[b]) {
                    self.solutions.products.insert(pair(first, second, w.is_some()), g[a * r + b]);
                }
            }
        }
        Ok((est, r - fresh.len()))
    }

    /// Whether so few rows of the data stay that the columns are first packed. Otherwise they are
    /// read as they are, from front to back, and the rows that go cost as much as the others. With 5
    /// or 10 columns the two ways take the same time when 40 to 50 percent of the rows stay, with 25
    /// or 60 columns when about 80 percent do.
    ///
    /// The digest of a column is that of the values which are then read. No two samples can be taken
    /// for each other: the digests of columns are only compared within one design, and the design,
    /// with all rows of its variables, says which rows stay.
    fn has_few(&self) -> bool {
        2 * self.session.n() < self.session.n_input()
    }

    /// Where each row lies in the columns.
    fn order(&self) -> &[u32] {
        self.places.as_deref().unwrap_or(self.session.row_order())
    }

    fn bytes_without_columns(&self) -> usize {
        size_of::<Last>() + self.session.bytes() + self.places.as_ref().map_or(0, held)
    }

    fn bytes(&self) -> usize {
        self.bytes_without_columns() + self.solutions.bytes()
    }
}

/// The input observation of each row.
fn places(session: &Session) -> Vec<u32> {
    let kept = session.kept_index();
    session.row_order().iter().map(|&k| kept[k as usize]).collect()
}

/// The digest of everything that the sample, the terms and the solver depend on, and that of what
/// only the standard errors need. The number of threads is part of it: large factors are up to
/// another library, and nobody has to rely on it that they have the same bits with every number.
fn digests(p: &Prep, ctx: &Ctx, pool: &Pool) -> [Digest; 2] {
    let factors: Vec<Digest> = p
        .factors
        .iter()
        .map(|f| match f {
            FactorValues::Num(v) => digest::of_numbers(v, pool),
            FactorValues::Str { bytes, offsets } => digest::of_strings(bytes, offsets, pool),
        })
        .collect();
    let slopes = digest::of_columns(&p.slope_vars, pool);
    let number = |tag: u64, v: usize| [tag, v as u64];
    // A list with its length in front, so that no two lists of lists run together.
    let list = |out: &mut Vec<Digest>, of: &[Digest], places: &[usize]| {
        out.push(number(1, places.len()));
        out.extend(places.iter().map(|&f| of[f]));
    };
    let mut design = vec![number(2, p.n), number(3, usize::from(p.drop_singletons)), number(4, p.weight_kind as usize), number(7, ctx.threads)];
    design.extend(p.weights.map(|w| digest::of_numbers(w, pool)));
    for AbsorbTerm { factors: f, intercept, slopes: s, save: _ } in &p.absorb {
        design.push(number(5, usize::from(*intercept)));
        list(&mut design, &factors, f);
        list(&mut design, &slopes, s);
    }
    let mut vce = Vec::new();
    p.vce.cluster_dims().iter().for_each(|dim| list(&mut vce, &factors, dim));
    if let Some(t) = p.vce.time_vars() {
        vce.extend([number(6, usize::from(t.panel.is_some())), factors[t.time]]);
        vce.extend(t.panel.map(|panel| factors[panel]));
    }
    [digest::join(5, &design), digest::join(6, &vce)]
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::absorber::SolveOpts;
    use crate::api::{NamedMat, WeightKind};
    use crate::rng::SplitMix64;
    use crate::session::Term;
    use crate::solve::{FeSolver, JointPolicy, SolverConfig};

    /// All numbers, with one bit pattern for every missing result.
    fn numbers(e: &EstResult) -> Vec<u64> {
        let matrices = e.matrices.iter().flat_map(|NamedMat { data, .. }| data);
        let vectors = e.resid.iter().chain(&e.d).chain(&e.groupvar).chain(&e.fe).flatten();
        let all = e.scalars.iter().map(|(_, v)| v).chain(matrices).chain(vectors);
        all.map(|v| if v.is_nan() { 1 } else { v.to_bits() }).chain(e.status.iter().map(|&s| u64::from(s))).collect()
    }

    struct Design {
        factors: Vec<Vec<f64>>,
        slope: Vec<f64>,
        weights: Vec<f64>,
        absorb: Vec<AbsorbTerm>,
        kind: WeightKind,
        vce: Vce,
    }

    impl Design {
        fn prep(&self) -> Prep<'_> {
            Prep {
                n: self.slope.len(),
                factors: self.factors.iter().map(|f| FactorValues::Num(f)).collect(),
                absorb: self.absorb.clone(),
                slope_vars: vec![&self.slope],
                weights: (self.kind != WeightKind::None).then_some(&self.weights[..]),
                weight_kind: self.kind,
                vce: self.vce.clone(),
                drop_singletons: true,
                family: Family::Gaussian,
                y_for_sep: None,
                sep_fe: false,
            }
        }

        /// Without any memory: with everything that a session offers to others, and once more with
        /// an empty memory that may keep nothing.
        fn alone(&self, kind: AbsorberKind, cols: &[&[f64]], s: &Spec, ctx: &Ctx) -> Result<(EstResult, Vec<usize>), RfError> {
            let mut session = Session::prepare_with(self.prep(), ctx, kind)?;
            let kept: Vec<Vec<f64>> = cols.iter().map(|c| session.kept_index().iter().map(|&i| c[i as usize]).collect()).collect();
            let kept: Vec<&[f64]> = kept.iter().map(Vec::as_slice).collect();
            let rows = session.gather(&kept, ctx)?;
            let est = session.ols(rows, &Layout::ols(cols.len() - 1), s, ctx)?;
            let dropped = (0..self.slope.len()).filter(|&i| !session.keep()[i]).collect();
            let mut memory = Memory::of_kind(kind);
            let fit = memory.regress(self.prep(), cols, s, 0, ctx)?;
            assert_eq!((numbers(&fit.est), &fit.dropped, memory.bytes()), (numbers(&est), &dropped, 0));
            Ok((est, dropped))
        }
    }

    /// Workers that change between a few firms, over years.
    fn design(rng: &mut SplitMix64, n: usize, terms: &str) -> (Design, Vec<Vec<f64>>) {
        let mut below = |k: usize| (rng.next_u64() % k as u64) as usize;
        let worker: Vec<f64> = (0..n).map(|_| below(n / 4) as f64).collect();
        let firm: Vec<f64> = worker.iter().map(|w| (*w % 97.0) * 20.0 + below(3) as f64).collect();
        let year: Vec<f64> = (0..n).map(|i| (i % 15) as f64).collect();
        let columns: Vec<Vec<f64>> = (0..8).map(|j| (0..n).map(|i| below(1000) as f64 / 7.0 + firm[i] % 5.0 * j as f64 + year[i]).collect()).collect();
        let weights = (0..n).map(|_| 1.0 + below(3) as f64).collect();
        let term = |factors: Vec<usize>, slopes: Vec<usize>| AbsorbTerm { factors, intercept: true, slopes, save: false };
        let absorb = match terms {
            "none" => vec![],
            "one" => vec![term(vec![1], vec![])],
            "two" => vec![term(vec![1], vec![]), term(vec![2], vec![])],
            "three" => vec![term(vec![0], vec![]), term(vec![1], vec![]), term(vec![2], vec![])],
            "pairs" => vec![term(vec![1, 2], vec![])],
            _ => vec![term(vec![1], vec![0]), term(vec![2], vec![])],
        };
        let slope = columns[7].clone();
        (Design { factors: vec![worker, firm, year], slope, weights, absorb, kind: WeightKind::None, vce: Vce::Cluster(vec![vec![1]]) }, columns)
    }

    #[test]
    fn a_table_of_regressions_has_the_bits_of_each_alone() {
        let (mut known, mut known_columns) = (0, 0);
        let designs = ["none", "one", "two", "three", "pairs", "slopes"].into_iter().enumerate();
        for (threads, (seed, terms)) in [1, 4].into_iter().flat_map(|threads| designs.clone().map(move |d| (threads, d))) {
            let mut rng = SplitMix64::new(seed as u64);
            let n = LEAST_ROWS + 900 * seed;
            let (mut design, mut columns) = design(&mut rng, n, terms);
            let mut memory = Memory::default();
            let mut list = vec![0, 1, 2, 3];
            let mut spec = Spec::default();
            for step in 0..16 {
                let mut below = |k: usize| (rng.next_u64() % k as u64) as usize;
                match step % 8 {
                    1 => list[0] = below(8),
                    2 => list.push(below(8)),
                    3 => design.vce = [Vce::Robust, Vce::Unadjusted, Vce::Cluster(vec![vec![2], vec![0]])][below(3)].clone(),
                    4 => list.swap(0, 2),
                    5 if step < 8 => columns[list[1]][below(n)] += 1.0,
                    5 => {
                        // As `sort` does: every column has the same numbers, in another order.
                        let (a, b) = (below(n), below(n));
                        let Design { factors, slope, weights, .. } = &mut design;
                        factors.iter_mut().chain(&mut columns).chain([slope, weights]).for_each(|v| v.swap(a, b));
                    }
                    6 if step < 8 => design.weights[below(n)] += 1.0,
                    6 => {
                        design.kind = WeightKind::Aweight;
                        list.truncate(1 + below(4));
                    }
                    7 => {
                        spec.want_resid = !spec.want_resid;
                        spec.want_fe = !spec.want_fe;
                        design.absorb.iter_mut().for_each(|t| t.save = spec.want_fe);
                    }
                    _ => spec.tol = 1e-8,
                }
                let ctx = Ctx::quiet(threads);
                let cols: Vec<&[f64]> = list.iter().map(|&j| columns[j].as_slice()).collect();
                let fit = memory.regress(design.prep(), &cols, &spec, usize::MAX, &ctx).unwrap();
                let (est, dropped) = design.alone(AbsorberKind::Fast, &cols, &spec, &ctx).unwrap();
                assert_eq!(numbers(&fit.est), numbers(&est), "{terms}, step {step}");
                assert_eq!((&fit.est.notes, &fit.est.macros, &fit.dropped), (&est.notes, &est.macros, &dropped), "{terms}, step {step}");
                known += usize::from(fit.known_design);
                known_columns += fit.known_columns;
            }
        }
        // New: the first of each table, the first with weights, and that with two rows exchanged
        // unless there is nothing absorbed.
        assert_eq!(known, 2 * (6 * (16 - 3) + 1));
        assert!(known_columns > 200, "{known_columns}");
    }

    /// Workers that move between neighbouring firms, so that what is smooth along the firms takes
    /// long, and every better preconditioner gets its turn. The more of them move further, the sooner
    /// all are done.
    fn chain(rng: &mut SplitMix64, n: usize, far: f64) -> (Design, Vec<Vec<f64>>) {
        let worker: Vec<f64> = (0..n).map(|i| (i / 5) as f64).collect();
        let near = |w: f64, step: u64| (w / 3.0).floor() + step as f64;
        let firm = worker.iter().map(|&w| if rng.next_f64() < far { (rng.next_u64() % 1300) as f64 } else { near(w, rng.next_u64() % 2) }).collect();
        let year: Vec<f64> = (0..n).map(|i| (i % 5) as f64).collect();
        let mut columns: Vec<Vec<f64>> = (0..5).map(|_| (0..n).map(|_| rng.next_f64()).collect()).collect();
        for wave in [3.0, 40.0, 400.0] {
            columns.push(worker.iter().map(|w| (w / 3.0 / wave).sin() + 1e-6 * rng.next_f64()).collect());
        }
        let absorb = (0..3).map(|f| AbsorbTerm { factors: vec![f], intercept: true, slopes: vec![], save: false }).collect();
        let weights = (0..n).map(|_| 1.0 + (rng.next_u64() % 3) as f64).collect();
        (Design { factors: vec![worker, firm, year], slope: columns[7].clone(), weights, absorb, kind: WeightKind::None, vce: Vce::Robust }, columns)
    }

    /// Among them the factors that otherwise need more data than a test has.
    #[test]
    fn a_table_has_the_bits_of_each_alone_with_every_kind_of_factor() {
        let blocks = SolverConfig { small_limit: 10, joint: JointPolicy::Off, ..SolverConfig::default() };
        let kinds = [
            ("joint", SolverConfig { small_limit: 10, ..SolverConfig::default() }),
            ("joint", SolverConfig { small_limit: 10, joint: JointPolicy::Always, ..blocks }),
            ("sparse-chol", blocks),
            // Assembled, but the exact factor does not come about.
            ("approx-chol", SolverConfig { sparse_chol: false, ..blocks }),
            // Never assembled, as it would have too many entries.
            ("approx-chol", SolverConfig { max_block_nnz: 100, ..blocks }),
            ("approx-chol", SolverConfig { max_assembly_work: 100, ..blocks }),
        ];
        for (c, (name, cfg)) in kinds.into_iter().enumerate() {
            let mut known_columns = 0;
            let text = Mutex::new(String::new());
            for (threads, far) in [(1, 0.0), (1, 0.1), (4, 0.02)] {
                let mut rng = SplitMix64::new(77 + c as u64);
                let (mut design, columns) = chain(&mut rng, 20_000, far);
                let kind = AbsorberKind::Tuned(cfg);
                let mut memory = Memory::of_kind(kind);
                let log = |s: &str| text.lock().unwrap().push_str(s);
                let ctx = Ctx { verbose: 2, log: &log, ..Ctx::quiet(threads) };
                let mut list: Vec<usize> = (0..5).map(|_| (rng.next_u64() % 8) as usize).collect();
                for step in 0..9 {
                    match step {
                        6 => design.kind = WeightKind::Aweight,
                        2 | 7 => list.push((rng.next_u64() % 8) as usize),
                        _ => list[(rng.next_u64() % 3) as usize] = (rng.next_u64() % 8) as usize,
                    }
                    let cols: Vec<&[f64]> = list.iter().map(|&j| &columns[j][..]).collect();
                    let fit = memory.regress(design.prep(), &cols, &Spec::default(), usize::MAX, &ctx).unwrap();
                    let (est, _) = design.alone(kind, &cols, &Spec::default(), &Ctx::quiet(threads)).unwrap();
                    assert_eq!(numbers(&fit.est), numbers(&est), "config {c}, step {step}: {list:?}");
                    known_columns += fit.known_columns;
                }
            }
            assert!(text.lock().unwrap().contains(name), "config {c} never got to {name}");
            assert!(known_columns > 10, "config {c}: {known_columns}");
        }
    }

    /// Samples of which few or many rows stay, and which differ in single rows.
    #[test]
    fn two_samples_are_never_taken_for_each_other() {
        let mut rng = SplitMix64::new(12);
        let n = 2 * LEAST_ROWS;
        let quiet = Ctx::quiet(2);
        for alone in [0.2, 0.45, 0.55, 0.97] {
            let mut below = |k: usize| (rng.next_u64() % k as u64) as usize;
            // Singletons at random places.
            let firm: Vec<f64> = (0..n).map(|i| if below(1000) < (alone * 1000.0) as usize { (n + i) as f64 } else { below(40) as f64 }).collect();
            let columns: Vec<Vec<f64>> = (0..4).map(|_| (0..n).map(|_| below(1000) as f64 / 7.0).collect()).collect();
            let absorb = vec![AbsorbTerm { factors: vec![0], intercept: true, slopes: vec![], save: false }];
            let mut design = Design { factors: vec![firm], slope: columns[3].clone(), weights: vec![1.0; n], absorb, kind: WeightKind::None, vce: Vce::Robust };
            let cols: Vec<&[f64]> = columns[..3].iter().map(Vec::as_slice).collect();
            let mut memory = Memory::default();
            let mut kept = BTreeSet::new();
            for step in 0..12 {
                // One row leaves the sample, or comes back to it. Its values stay as they are.
                let row = below(n);
                let firm = &mut design.factors[0];
                firm[row] = if firm[row] < n as f64 { (n + row) as f64 } else { 7.0 };
                for (known_design, known_columns) in [(false, 0), (true, 3)] {
                    let fit = memory.regress(design.prep(), &cols, &Spec::default(), usize::MAX, &quiet).unwrap();
                    let (est, dropped) = design.alone(AbsorberKind::Fast, &cols, &Spec::default(), &quiet).unwrap();
                    assert_eq!((fit.known_design, fit.known_columns), (known_design, known_columns), "{alone} {step}");
                    assert_eq!((numbers(&fit.est), &fit.dropped), (numbers(&est), &dropped), "{alone}, step {step}");
                    kept.insert(n - dropped.len());
                }
            }
            assert!(kept.len() > 1 && kept.iter().all(|k| (2 * k < n) == (alone > 0.5)), "{alone}: {kept:?}");
        }
    }

    #[test]
    fn columns_get_digests_only_while_they_come_again() {
        let mut rng = SplitMix64::new(8);
        let (mut design, columns) = design(&mut rng, LEAST_ROWS, "two");
        let quiet = Ctx::quiet(1);
        let mut memory = Memory::default();
        // Exchanging two rows gives another design each time, and other columns.
        let mut regress = |memory: &mut Memory, list: &[usize], other: bool| {
            design.factors[1].swap(3, usize::from(!other) * 3 + usize::from(other) * 4);
            let cols: Vec<&[f64]> = list.iter().map(|&j| &columns[j][..]).collect();
            let fit = memory.regress(design.prep(), &cols, &Spec::default(), usize::MAX, &quiet).unwrap();
            let solutions = &memory.last.as_ref().unwrap().solutions;
            assert_eq!(solutions.blocks.iter().map(|b| b.from).max(), Some(solutions.now));
            (fit.known_design, fit.known_columns, solutions.columns.len())
        };
        assert_eq!(regress(&mut memory, &[0, 1], true), (false, 0, 2));
        assert_eq!(regress(&mut memory, &[0, 1], true), (false, 0, 2));
        // Those two were of no use. Their successors get no digests.
        assert_eq!(regress(&mut memory, &[0, 1], true), (false, 0, 0));
        assert_eq!(regress(&mut memory, &[0, 1], true), (false, 0, 0));
        // Now a table begins.
        assert_eq!(regress(&mut memory, &[2, 1], false), (true, 0, 2));
        assert_eq!(regress(&mut memory, &[3, 1], false), (true, 1, 3));
        // The next design has hope again.
        assert_eq!(regress(&mut memory, &[3, 1], true), (false, 0, 2));
        assert_eq!(regress(&mut memory, &[4, 1], false), (true, 1, 3));
        // Other columns in the same design, three times in a row.
        assert_eq!(regress(&mut memory, &[5, 6], false), (true, 0, 5));
        assert_eq!(regress(&mut memory, &[7, 0], false), (true, 0, 7));
        assert_eq!(regress(&mut memory, &[2], false), (true, 0, 7));
        assert_eq!(regress(&mut memory, &[2, 0], false), (true, 1, 8));
        // Nor do the later ones in a loop that reads new data every time.
        let mut memory = Memory::default();
        for held in [2, 2, 0, 0] {
            assert_eq!(regress(&mut memory, &[0, 1], true), (false, 0, held));
            memory.forget();
            assert_eq!(memory.bytes(), 0);
        }
    }

    /// When known columns do not fit after all, everything is solved, and that needs their room.
    #[test]
    fn a_second_try_may_drop_what_the_first_wanted_to_use() {
        let block = |from: u64| Block { from, used: from, values: vec![0.0; 1000], width: 1 };
        let column = |from: u64| Known {
            digest: [from; 2],
            place: Place { at: 0, of: 1 },
            way: Way { split: (false, 0), until: None },
            trail: Trail::default(),
            name: (from, 0),
            stats: [0.0; 5],
            squares: 0.0,
        };
        let mut all = Solutions { now: 4, blocks: (1..4).map(block).collect(), columns: (1..4).map(column).collect(), ..Solutions::default() };
        let blocks = |all: &Solutions| all.blocks.iter().map(|b| b.from).collect::<BTreeSet<u64>>();
        let mut taken = [Some(0), None, Some(2)];
        all.make_room(0, &mut taken);
        assert_eq!((blocks(&all), all.columns.len()), (BTreeSet::from([1, 3]), 2));
        assert!(taken[0].is_some() && taken[1].is_none() && taken[2].is_some());
        let mut taken = [None; 3];
        all.make_room(0, &mut taken);
        assert_eq!((blocks(&all), all.columns.len(), all.bytes()), (BTreeSet::new(), 0, 0));
    }

    /// The small factor that a solve builds on its way stays for the next one, even if it was in vain.
    #[test]
    fn a_factor_built_in_vain_is_not_built_again() {
        let mut rng = SplitMix64::new(3);
        let n = 60_000;
        let quiet = Ctx::quiet(1);
        let mut term = |g: usize| {
            let codes: Vec<u32> = (0..n).map(|i| if i < g { i as u32 } else { (rng.next_u64() % g as u64) as u32 }).collect();
            Term { factors: vec![], codes, g, intercept: true, slopes: vec![], slope_vars: vec![], save: false }
        };
        let terms = [term(5000), term(2000)];
        let column: Vec<f64> = (0..n).map(|i| f64::from(terms[1].codes[i]) + (i % 7) as f64).collect();
        par::with_pool(1, |pool| {
            let mut solver = FeSolver::new(&terms, None, n, SolverConfig::default(), pool, &quiet).unwrap();
            solver.start_over();
            let before = solver.bytes();
            let opts = SolveOpts { tol: 1e-12, maxiter: 5000, want_coefs: false };
            assert_eq!(solver.kind(1), Kind::Iterates);
            let mut z = gather::gather_rows(solver.row_order(), &[&column], pool).unwrap();
            // A column that met something else at the first probe.
            let met = crate::cg::Met { k: 6, rho_hat: 0.999, remaining: 1e5, state: crate::cg::State { joint: true, ..Default::default() } };
            let other = Trail { probes: vec![met], steps: 100, ..Trail::default() };
            let part = Part { places: vec![0], of: 2, shared: true };
            let (_, trails) = solver.residualize_part(&mut z, &part, &[&other], &opts, pool, &quiet).unwrap();
            assert!(trails.is_none());
            solver.start_over();
            assert!(solver.bytes() >= before + 8 * 1999 * 1999, "{} and {before}", solver.bytes());
        })
        .unwrap();
    }

    /// Also beside columns with zeros and with extreme numbers.
    #[test]
    fn a_part_of_the_columns_gets_the_bits_that_all_get() {
        let mut rng = SplitMix64::new(4);
        let n = 60_000;
        let few: Vec<f64> = (0..n).map(|_| (rng.next_u64() % 30) as f64).collect();
        let firm: Vec<f64> = (0..n).map(|_| (rng.next_u64() % 9_000) as f64).collect();
        // Every firm has rows in few of these levels, so their matrix is sparse.
        let near: Vec<f64> = (0..n).map(|i| ((firm[i] / 15.0).floor() + (i % 2) as f64) % 600.0).collect();
        // Every firm has rows in many of these, which are too many for one call per column.
        let many: Vec<f64> = (0..n).map(|_| (rng.next_u64() % 400) as f64).collect();
        let slope: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
        let columns: Vec<Vec<f64>> = (0..14).map(|j| (0..n).map(|i| rng.next_f64() + few[i] * j as f64 + firm[i] % 11.0).collect()).collect();
        let mut columns = columns;
        columns[2].fill(0.0);
        columns[5].iter_mut().for_each(|v| *v *= 1e150);
        columns[9].iter_mut().for_each(|v| *v *= 1e-150);
        let quiet = Ctx::quiet(2);
        let mut kinds = Vec::new();
        for (second, slopes) in [(&few, vec![]), (&near, vec![]), (&few, vec![0]), (&many, vec![])] {
            let term = |f: usize, slopes: &[usize]| AbsorbTerm { factors: vec![f], intercept: true, slopes: slopes.to_vec(), save: false };
            let design = Design {
                factors: vec![firm.clone(), second.clone()],
                slope: slope.clone(),
                weights: vec![1.0; n],
                absorb: vec![term(0, &[]), term(1, &slopes)],
                kind: WeightKind::None,
                vce: Vce::Robust,
            };
            let mut session = Session::prepare(design.prep(), &quiet).unwrap();
            let kept: Vec<Vec<f64>> = columns.iter().map(|c| session.kept_index().iter().map(|&i| c[i as usize]).collect()).collect();
            let opts = SolveOpts { tol: 1e-8, maxiter: 100, want_coefs: false };
            // The solution of every column by its digits, with the regression size and place it had.
            let mut seen: Vec<Vec<(Place, Vec<f64>)>> = vec![Vec::new(); columns.len()];
            for of in [14, 13, 9, 6, 4, 3, 2, 1] {
                // Many columns: always worth an exact factor. Few: only where the solve is direct.
                session.absorber.start_over();
                if session.absorber.kind(of) != Kind::Direct {
                    continue;
                }
                let part_sizes: Vec<Vec<usize>> = vec![(0..of).collect(), vec![of - 1], (of / 2..of).collect(), (0..of).step_by(3).collect()];
                for places in part_sizes {
                    let views: Vec<&[f64]> = places.iter().map(|&j| &kept[j][..]).collect();
                    let mut z = session.gather(&views, &quiet).unwrap();
                    let part = Part { places: places.clone(), of, shared: true };
                    let (_, trails) = par::with_pool(2, |pool| {
                        session.absorber.start_over();
                        session.absorber.residualize_part(&mut z, &part, &[], &opts, pool, &quiet)
                    })
                    .unwrap()
                    .unwrap();
                    let used = trails.unwrap()[0].used;
                    for (at, &j) in places.iter().enumerate() {
                        let solved: Vec<f64> = z.iter().skip(at).step_by(places.len()).copied().collect();
                        let place = Place { at: j, of };
                        for (before, same) in &seen[j] {
                            if alike(used, *before, place) {
                                assert!(solved.iter().zip(same).all(|(a, b)| a.to_bits() == b.to_bits()), "column {j}: {before:?} and {place:?}");
                            }
                        }
                        seen[j].push((place, solved));
                    }
                    kinds.push(used);
                }
            }
        }
        assert!(kinds.iter().any(|k| k.alone) && kinds.iter().any(|k| k.together) && kinds.iter().any(|k| k.sparse), "{kinds:?}");
    }

    /// Columns that need iterations, solved for one regression and used for another one: the rest
    /// of that one has the bits of the whole, or the solver says that the known ones do not fit.
    #[test]
    fn known_columns_have_their_say_in_the_decisions_of_a_solve() {
        let mut rng = SplitMix64::new(31);
        // More than one part of the rows, so that their split matters.
        let n = 20_000;
        let quiet = Ctx::quiet(1);
        let worker: Vec<u32> = (0..n).map(|i| (i / 5) as u32).collect();
        // Workers move between neighbouring firms, so what is smooth along the firms takes long. The
        // more of them move further, the sooner all are done.
        let firms: Vec<Vec<u32>> = [0.0, 0.02, 0.1, 0.5]
            .iter()
            .map(|&far| {
                let mut firm = |w: u32| if rng.next_f64() < far { (rng.next_u64() % 1300) as u32 } else { w / 3 + (rng.next_u64() % 2) as u32 };
                worker.iter().map(|&w| firm(w)).collect()
            })
            .collect();
        let year: Vec<u32> = (0..n).map(|i| (i % 5) as u32).collect();
        let term = |codes: &[u32]| Term {
            factors: vec![],
            g: 1 + *codes.iter().max().unwrap() as usize,
            codes: codes.to_vec(),
            intercept: true,
            slopes: vec![],
            slope_vars: vec![],
            save: false,
        };
        let mut columns: Vec<Vec<f64>> = (0..5).map(|_| (0..n).map(|_| rng.next_f64()).collect()).collect();
        for wave in [3.0, 40.0, 400.0] {
            columns.push((0..n).map(|i| (f64::from(worker[i]) / 3.0 / wave).sin() + 1e-6 * rng.next_f64()).collect());
        }
        columns.push(vec![2.5; n]);
        columns.push(year.iter().map(|&y| f64::from(y)).collect());

        let basic = SolverConfig::default();
        let blocks = SolverConfig { small_limit: 10, joint: JointPolicy::Off, ..basic };
        let configs = [
            basic,
            SolverConfig { small_limit: 10, ..basic },
            blocks,
            SolverConfig { sparse_chol: false, ..blocks },
            SolverConfig { acc_bytes_max: 60_000, ..blocks },
        ];
        let opts = SolveOpts { tol: 1e-9, maxiter: 5000, want_coefs: false };
        let (mut fit, mut unfit, mut states) = (0, 0, BTreeSet::new());
        for (c, (cfg, firm)) in configs.iter().flat_map(|cfg| firms.iter().map(move |firm| (*cfg, firm))).enumerate() {
            let terms = [term(&worker), term(firm), term(&year)];
            par::with_pool(1, |pool| {
                let mut solver = FeSolver::new(&terms, None, n, cfg, pool, &quiet).unwrap();
                let order = solver.row_order().to_vec();
                let mut solve = |list: &[usize], fresh: &[usize], others: &[&Trail]| {
                    let wanted: Vec<&[f64]> = fresh.iter().map(|&at| &columns[list[at]][..]).collect();
                    let mut z = gather::gather_rows(&order, &wanted, pool).unwrap();
                    solver.start_over();
                    let (kind, split) = (solver.kind(list.len()), solver.split(list.len()));
                    let part = Part { places: fresh.to_vec(), of: list.len(), shared: true };
                    let (info, trails) = solver.residualize_part(&mut z, &part, others, &opts, pool, &quiet).unwrap();
                    let bits = |at: usize| -> Vec<u64> { z.iter().skip(at).step_by(fresh.len()).map(|v| v.to_bits()).collect() };
                    let solved: Option<Vec<(Trail, Vec<u64>)>> = trails.map(|t| t.into_iter().enumerate().map(|(at, t)| (t, bits(at))).collect());
                    (info.iterations, solved, kind, split)
                };
                for _ in 0..8 {
                    let mut list = || -> Vec<usize> { (0..1 + rng.next_u64() % 9).map(|_| (rng.next_u64() % 10) as usize).collect() };
                    let (before, now) = (list(), list());
                    let all = |list: &[usize]| (0..list.len()).collect::<Vec<usize>>();
                    let (_, first, kind_before, split_before) = solve(&before, &all(&before), &[]);
                    let (iterations, whole, kind, split) = solve(&now, &all(&now), &[]);
                    let (first, whole) = (first.unwrap(), whole.unwrap());
                    states.extend(whole.iter().flat_map(|(t, _)| t.probes.iter().map(|m| (c, m.state.small, m.state.large, m.state.joint))));
                    if (kind, split) != (kind_before, split_before) {
                        continue;
                    }
                    let known = |at: usize| {
                        let here = Place { at, of: now.len() };
                        (0..before.len()).find(|&b| before[b] == now[at] && alike(first[b].0.used, Place { at: b, of: before.len() }, here))
                    };
                    let fresh: Vec<usize> = (0..now.len()).filter(|&at| known(at).is_none()).collect();
                    let taken: Vec<(usize, usize)> = (0..now.len()).filter_map(|at| Some((at, known(at)?))).collect();
                    let others: Vec<&Trail> = taken.iter().map(|&(_, b)| &first[b].0).collect();
                    let (steps, rest, ..) = solve(&now, &fresh, &others);
                    match rest {
                        Some(rest) => {
                            assert_eq!(steps, iterations, "config {c}: {before:?} then {now:?}");
                            for (&at, solved) in fresh.iter().zip(&rest) {
                                assert!(*solved == whole[at], "config {c}: column {at} of {now:?} after {before:?}");
                            }
                            for (at, b) in taken {
                                assert!(first[b] == whole[at], "config {c}: known column {at} of {now:?} after {before:?}");
                                fit += 1;
                            }
                        }
                        None => {
                            assert!(taken.iter().any(|&(at, b)| first[b].0 != whole[at].0), "config {c}: {before:?} then {now:?}");
                            unfit += 1;
                        }
                    }
                }
            })
            .unwrap();
        }
        assert!(fit > 60 && unfit > 0, "{fit} known columns fit, {unfit} solves did not");
        // Every better preconditioner was built at some probe.
        assert!(states.iter().any(|s| s.1) && states.iter().any(|s| s.2) && states.iter().any(|s| s.3), "{states:?}");
    }

    #[test]
    fn a_full_memory_loses_the_columns_that_wait_longest() {
        let mut rng = SplitMix64::new(5);
        let (design, columns) = design(&mut rng, LEAST_ROWS, "two");
        let quiet = Ctx::quiet(1);
        let mut memory = Memory::default();
        let mut limit = usize::MAX;
        let mut known = |memory: &mut Memory, list: &[usize], limit: usize| {
            let cols: Vec<&[f64]> = list.iter().map(|&j| &columns[j][..]).collect();
            memory.regress(design.prep(), &cols, &Spec::default(), limit, &quiet).unwrap().known_columns
        };
        assert_eq!(known(&mut memory, &[0, 1, 2], limit), 0);
        assert_eq!(known(&mut memory, &[3, 1, 2], limit), 2);
        assert_eq!(known(&mut memory, &[4, 5, 0], limit), 1);
        assert_eq!(known(&mut memory, &[0, 1, 2, 3], limit), 4);
        // Room for one more column, but not for four. The block of 4 and 5 has waited longest.
        limit = memory.bytes() + 8 * LEAST_ROWS;
        assert_eq!(known(&mut memory, &[0, 1, 6, 7], limit), 2);
        assert!(memory.bytes() <= limit);
        assert_eq!(known(&mut memory, &[0, 1, 2, 3, 6, 7], limit), 6);
        assert_eq!(known(&mut memory, &[4, 0], limit), 1);
        // Without room for columns the design still stays.
        let held = memory.last.as_ref().unwrap().bytes_without_columns();
        assert_eq!(known(&mut memory, &[0, 1], held + 8000), 2);
        assert!((held..held + 8000).contains(&memory.bytes()));
    }

    #[test]
    fn only_the_design_of_a_regression_that_ended_well_stays() {
        let mut rng = SplitMix64::new(9);
        let (mut design, columns) = design(&mut rng, LEAST_ROWS, "three");
        let cols: Vec<&[f64]> = columns[..3].iter().map(Vec::as_slice).collect();
        let quiet = Ctx::quiet(1);
        let mut memory = Memory::default();
        let spec = Spec::default();
        let mut knows = |memory: &mut Memory, design: &Design, limit| memory.regress(design.prep(), &cols, &spec, limit, &quiet).unwrap().known_design;
        assert!(!knows(&mut memory, &design, usize::MAX));
        assert!(knows(&mut memory, &design, usize::MAX));
        let held = memory.bytes();
        assert!(held > 20 * LEAST_ROWS);
        // Too little room, then none.
        assert!(knows(&mut memory, &design, held / 2));
        assert_eq!(memory.bytes(), 0);
        assert!(!knows(&mut memory, &design, usize::MAX));
        assert!(!knows(&mut memory, &design, 0));
        assert_eq!(memory.bytes(), 0);
        assert!(!knows(&mut memory, &design, usize::MAX));

        // Stopped at every question whether to go on.
        for stop in 0.. {
            let asked = std::sync::atomic::AtomicUsize::new(0);
            let interrupt = || asked.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == stop;
            let ctx = Ctx { interrupt: &interrupt, ..Ctx::quiet(1) };
            match memory.regress(design.prep(), &cols, &spec, usize::MAX, &ctx) {
                Ok(fit) => {
                    assert!(stop > 5 && !fit.known_design);
                    break;
                }
                Err(e) => assert_eq!((e, memory.bytes()), (RfError::Interrupted, 0)),
            }
        }
        // Two factors that need more than one step.
        design.absorb.remove(1);
        design.factors[2] = (0..LEAST_ROWS).map(|i| (i % 1901) as f64).collect();
        let hurried = Spec { maxiter: 1, ..spec.clone() };
        assert!(memory.regress(design.prep(), &cols, &hurried, usize::MAX, &quiet).is_err());
        assert_eq!(memory.bytes(), 0);
        assert!(!knows(&mut memory, &design, usize::MAX));
        memory.forget();
        assert_eq!(memory.bytes(), 0);
    }
}
