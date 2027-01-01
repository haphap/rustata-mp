//! Kernel-weighted sums of products of scores that lie some periods apart (HAC), for `newey`,
//! `ivregress`, `gmm` and `nl`.

use std::collections::{BTreeMap, HashMap};

use rustata_mata::lag_sums::{LagSums, PairRun};

/// Kernel weight of lag `l` with `lags` truncation lags.
fn kernel_weight(kernel: &str, l: usize, lags: usize) -> f64 {
    let z = l as f64 / (lags as f64 + 1.0);
    match kernel {
        "parzen" => {
            if z <= 0.5 {
                1.0 - 6.0 * z * z + 6.0 * z * z * z
            } else {
                2.0 * (1.0 - z).powi(3)
            }
        }
        _ => 1.0 - z,
    }
}

/// Largest distance of `(t_i - t_j) / delta` from an integer that still counts as an exact lag
/// when either `times` or `delta` is fractional (stored doubles for a `delta(0.1)` grid are off
/// by a few ulps). Integer times with an integer `delta` (including `%tc` millisecond clocks up
/// to `2^53`) are compared exactly so a 1-millisecond offset on a biweekly grid never rounds into
/// a lag pair.
const LAG_STEP_TOL: f64 = 1e-12;
const EXACT_INT_MAX: f64 = 9_007_199_254_740_992.0; // 2^53
/// Whole numbers up to this one have exact differences, which are exact in `f64`, too.
const GRID_MAX: f64 = 2_251_799_813_685_248.0; // 2^51

/// The pairs of rows of one panel whose times differ by exactly `l * delta`, for the lags `l` from 1
/// on: `t_i - t_j = l * delta` exactly (exact equality for integer times and integer `delta` up to
/// `2^53`, else within [`LAG_STEP_TOL`] in units of `delta`). A time difference that is not an
/// integer multiple of `delta` is never a lag (black-box Stata 19.5: on `t = 1, 6, 8, 11` with
/// `delta(2)` only `(6, 8)` is a lag-1 pair, since `5 / 2` and `3 / 2` are not integers, so `newey,
/// lag(1) force` is `r(2001)`; on a biweekly millisecond grid `delta(1209600000)`, a gap of
/// `1209600001` is likewise not a lag-1 pair). The difference is taken pair by pair, so a grid
/// crossing zero keeps its spacing (`t = -1, 1, 3` with `delta(2)` has both lag-1 pairs).
pub(crate) enum LagPairs {
    Grid(Grid),
    /// By lag, one row after the other.
    Listed(BTreeMap<usize, Vec<PairRun>>),
}

/// Rows whose times are whole numbers, with none twice in a panel.
pub(crate) struct Grid {
    delta: i64,
    /// The rows by panel and time, unless they are in that order.
    order: Option<Vec<usize>>,
    runs: Vec<Run>,
}

/// Rows of one panel, each a period after the one before.
struct Run {
    panel: i64,
    first: i64,
    last: i64,
    /// The place of the first row.
    start: usize,
    len: usize,
}

impl Grid {
    fn new(panel: &[i64], times: &[f64], delta: f64) -> Option<Self> {
        let is_whole = |v: f64| v.fract() == 0.0 && v.abs() <= GRID_MAX;
        if !is_whole(delta) || !times.iter().all(|&t| is_whole(t)) {
            return None;
        }
        let delta = delta as i64;
        let key = |row: usize| (panel[row], times[row] as i64);
        let n = times.len();
        let order = (1..n).any(|row| key(row - 1) >= key(row)).then(|| {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_unstable_by_key(|&row| key(row));
            order
        });
        let mut runs: Vec<Run> = Vec::new();
        for place in 0..n {
            let (panel, time) = key(order.as_ref().map_or(place, |order| order[place]));
            match runs.last_mut().filter(|run| run.panel == panel) {
                Some(run) if run.last == time => return None,
                Some(run) if run.last + delta == time => {
                    run.last = time;
                    run.len += 1;
                }
                _ => runs.push(Run {
                    panel,
                    first: time,
                    last: time,
                    start: place,
                    len: 1,
                }),
            }
        }
        Some(Self { delta, order, runs })
    }

    /// Whether no two rows of a panel are closer together than a period.
    fn has_whole_periods(&self) -> bool {
        let mut neighbours = self.runs.windows(2);
        neighbours.all(|w| w[0].panel != w[1].panel || w[1].first - w[0].last >= self.delta)
    }

    /// No two rows are further apart.
    fn longest(&self) -> usize {
        let first = self.runs.iter().map(|run| run.first).min();
        let last = self.runs.iter().map(|run| run.last).max();
        let span = last.unwrap_or(0) - first.unwrap_or(0);
        (span / self.delta) as usize
    }

    /// The pairs for one lag, by the later row.
    fn pairs(&self, lag: usize) -> Vec<PairRun> {
        let mut pairs = Vec::new();
        let back = i64::try_from(lag).map_or(i64::MAX, |lag| lag.saturating_mul(self.delta));
        let mut from = 0;
        for (nth, late) in self.runs.iter().enumerate() {
            // The periods of the earlier rows, if there are any.
            let (first, last) = (
                late.first.saturating_sub(back),
                late.last.saturating_sub(back),
            );
            while (self.runs[from].panel, self.runs[from].last) < (late.panel, first) {
                from += 1;
            }
            for early in &self.runs[from..=nth] {
                if early.first > last {
                    break;
                }
                let apart = early.first - first;
                if apart % self.delta != 0 {
                    continue;
                }
                // Row `k` of `late` belongs to row `k - shift` of `early`.
                let shift = apart / self.delta;
                let start = shift.max(0);
                let end = (late.len as i64).min(early.len as i64 + shift);
                if start < end {
                    pairs.push(PairRun {
                        late: late.start + start as usize,
                        early: early.start + (start - shift) as usize,
                        len: (end - start) as usize,
                    });
                }
            }
        }
        match &self.order {
            None => pairs,
            Some(order) => by_row(&pairs, order),
        }
    }
}

/// The `pairs` of places in `order` as pairs of the rows there, by the later row.
fn by_row(pairs: &[PairRun], order: &[usize]) -> Vec<PairRun> {
    let mut partners = vec![usize::MAX; order.len()];
    for run in pairs {
        for k in 0..run.len {
            partners[order[run.late + k]] = order[run.early + k];
        }
    }
    let mut pairs: Vec<PairRun> = Vec::new();
    let known = partners.into_iter().enumerate();
    for (late, early) in known.filter(|&(_, early)| early != usize::MAX) {
        match pairs.last_mut() {
            Some(run) if [run.late + run.len, run.early + run.len] == [late, early] => run.len += 1,
            _ => pairs.push(PairRun {
                late,
                early,
                len: 1,
            }),
        }
    }
    pairs
}

impl LagPairs {
    /// The pairs up to `lags` periods apart.
    pub(crate) fn new(panel: &[i64], times: &[f64], delta: f64, lags: usize) -> Self {
        if lags > 0
            && delta > 0.0
            && let Some(grid) = Grid::new(panel, times, delta)
        {
            return Self::Grid(grid);
        }
        Self::listed(lag_partners(panel, times, delta, lags))
    }

    /// Black-box Stata 19.5: `ivregress` finds the row `l` periods earlier only among the `l` rows
    /// before in the panel. So with times closer together than `delta` a pair can be missed.
    pub(crate) fn near(panel: &[i64], times: &[f64], delta: f64, lags: usize) -> Self {
        if lags > 0
            && delta > 0.0
            && let Some(grid) = Grid::new(panel, times, delta)
            && grid.has_whole_periods()
        {
            return Self::Grid(grid);
        }
        let mut partners = lag_partners(panel, times, delta, lags);
        let mut order: Vec<usize> = (0..times.len()).collect();
        order.sort_by(|&a, &b| (panel[a].cmp(&panel[b])).then(times[a].total_cmp(&times[b])));
        let mut place = vec![0; order.len()];
        for (at, &row) in order.iter().enumerate() {
            place[row] = at;
        }
        for (row, partners) in partners.iter_mut().enumerate() {
            partners.retain(|&(l, j)| place[row] - place[j] <= l);
        }
        Self::listed(partners)
    }

    fn listed(partners: Vec<Vec<(usize, usize)>>) -> Self {
        let mut by_lag: BTreeMap<usize, Vec<PairRun>> = BTreeMap::new();
        for (late, mut partners) in partners.into_iter().enumerate() {
            // Where a time appears twice, the first row counts.
            partners.dedup_by_key(|partner| partner.0);
            for (lag, early) in partners {
                by_lag.entry(lag).or_default().push(PairRun {
                    late,
                    early,
                    len: 1,
                });
            }
        }
        Self::Listed(by_lag)
    }

    /// There are no pairs that are further apart.
    fn longest(&self) -> usize {
        match self {
            Self::Grid(grid) => grid.longest(),
            Self::Listed(by_lag) => by_lag.last_key_value().map_or(0, |(&lag, _)| lag),
        }
    }

    fn with_lag<T>(&self, lag: usize, use_pairs: impl FnOnce(&[PairRun]) -> T) -> T {
        match self {
            Self::Grid(grid) => use_pairs(&grid.pairs(lag)),
            Self::Listed(by_lag) => use_pairs(by_lag.get(&lag).map_or(&[], Vec::as_slice)),
        }
    }

    /// The number of rows with a partner `lag` periods earlier.
    pub(crate) fn count(&self, lag: usize) -> usize {
        self.with_lag(lag, |pairs| pairs.iter().map(|run| run.len).sum())
    }

    /// Kernel-weighted long-run cross-product sum of the row scores `h` (`n x q`, row-major):
    /// `sum_i h_i h_i' + sum_{l=1..lags} k(l) sum_t (h_t h_{t-l}' + h_{t-l} h_t')`, one term after
    /// the other.
    pub(crate) fn sum(&self, h: &[f64], q: usize, kernel: &str, lags: usize) -> Vec<f64> {
        let mut sums = LagSums::new(h, q);
        sums.add_squares();
        for lag in 1..=lags.min(self.longest()) {
            let weight = kernel_weight(kernel, lag, lags);
            if weight != 0.0 {
                self.with_lag(lag, |pairs| sums.add_pairs(weight, pairs));
            }
        }
        sums.finish()
    }
}

/// [`LagPairs`] of any times: `out[i]` lists `(l, j)` for each row `j` that lies `l` periods before
/// row `i`, `1 <= l <= lags`, in increasing order.
pub(crate) fn lag_partners(
    panel: &[i64],
    times: &[f64],
    delta: f64,
    lags: usize,
) -> Vec<Vec<(usize, usize)>> {
    let n = times.len();
    let mut out: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    if lags == 0 || delta.is_nan() || delta <= 0.0 {
        return out;
    }
    let mut by_panel: HashMap<i64, Vec<usize>> = HashMap::new();
    for (i, &p) in panel.iter().enumerate().take(n) {
        by_panel.entry(p).or_default().push(i);
    }
    let max_steps = lags as f64 + 0.5;
    let delta_is_int = delta.fract() == 0.0 && delta <= EXACT_INT_MAX;
    for rows in by_panel.values_mut() {
        rows.sort_by(|&a, &b| times[a].total_cmp(&times[b]));
        for (a, &j) in rows.iter().enumerate() {
            for &i in &rows[a + 1..] {
                let diff = times[i] - times[j];
                let q = diff / delta;
                if q > max_steps {
                    break;
                }
                let l = q.round();
                if l >= 1.0 && l <= lags as f64 {
                    let is_exact_int_grid = delta_is_int
                        && times[i].fract() == 0.0
                        && times[j].fract() == 0.0
                        && times[i].abs() <= EXACT_INT_MAX
                        && times[j].abs() <= EXACT_INT_MAX
                        && diff.abs() <= EXACT_INT_MAX;
                    let is_lag = if is_exact_int_grid {
                        diff == l * delta
                    } else {
                        (q - l).abs() <= LAG_STEP_TOL
                    };
                    if is_lag {
                        out[i].push((l as usize, j));
                    }
                }
            }
        }
    }
    for partners in &mut out {
        partners.sort_unstable();
    }
    out
}

/// [`LagPairs::sum`] of the rows with these panels and times.
pub(crate) fn hac_meat(
    h: &[f64],
    q: usize,
    panel: &[i64],
    times: &[f64],
    delta: f64,
    kernel: &str,
    lags: usize,
) -> Vec<f64> {
    LagPairs::new(panel, times, delta, lags).sum(h, q, kernel, lags)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bartlett_and_parzen_weights() {
        assert!((kernel_weight("bartlett", 1, 2) - 2.0 / 3.0).abs() < 1e-15);
        assert!((kernel_weight("parzen", 1, 3) - (1.0 - 6.0 / 16.0 + 6.0 / 64.0)).abs() < 1e-15);
        assert!((kernel_weight("parzen", 3, 3) - 2.0 / 64.0).abs() < 1e-15);
    }

    #[test]
    fn hac_meat_pairs_rows_by_time() {
        // Two rows one period apart, scalar scores 1 and 2, one Bartlett lag (weight 1/2).
        let h = [1.0, 2.0];
        let out = hac_meat(&h, 1, &[0, 0], &[1.0, 2.0], 1.0, "bartlett", 1);
        assert!((out[0] - (1.0 + 4.0 + 0.5 * 4.0)).abs() < 1e-12);
    }

    #[test]
    fn lag_partners_need_exact_multiples_of_delta() {
        // `t = 1, 6, 8, 11` with `delta(2)`: only `(6, 8)` is a lag-1 pair (5/2 and 3/2 are not
        // integers), and `(6, 11)`, `(1, 8)` are no lag-2 / lag-4 pairs either.
        let p = lag_partners(&[0; 4], &[1.0, 6.0, 8.0, 11.0], 2.0, 4);
        assert_eq!(p, vec![vec![], vec![], vec![(1, 1)], vec![]]);
        // A grid crossing zero keeps every lag (data order is irrelevant).
        let p = lag_partners(&[0; 3], &[3.0, -1.0, 1.0], 2.0, 2);
        assert_eq!(p, vec![vec![(1, 2), (2, 1)], vec![], vec![(1, 1)]]);
        // A decimal grid is exact to the tolerance; panels never pair across.
        let p = lag_partners(&[0, 0, 1, 1], &[0.1, 0.3, 0.2, 0.3], 0.1, 2);
        assert_eq!(p, vec![vec![], vec![(2, 0)], vec![], vec![(1, 2)]]);
    }

    /// Whole numbers from 0 to `below`, always the same ones.
    fn draws() -> impl FnMut(u64) -> u64 {
        let mut state = 88_172_645_463_325_252_u64;
        move |below| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) % below
        }
    }

    /// Every order of rows, gaps, panels and kinds of times give the pairs and the sums of the search
    /// row by row.
    #[test]
    fn sums_have_the_bits_of_a_search_for_each_row() {
        let mut draw = draws();
        let mut on_grid = 0;
        for round in 0..600 {
            let n = draw(40) as usize;
            let panels = 1 + draw(4);
            let delta = [1.0, 2.0, 7.0, 0.1, 1.5][(draw(8) as usize).saturating_sub(3)];
            let scale = [1.0, 1.0, 1.0, delta, 0.5][draw(5) as usize];
            let shift = [0.0, -9.0, 2.0_f64.powi(51), 2.0_f64.powi(53)]
                [(draw(9) as usize).saturating_sub(5)];
            let mut rows: Vec<(i64, f64)> = (0..n)
                .map(|_| (draw(panels) as i64, draw(60) as f64 * scale + shift))
                .collect();
            if draw(3) > 0 {
                rows.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
            }
            if draw(4) > 0 {
                let mut seen = Vec::new();
                rows.retain(|row| {
                    let is_new = !seen.contains(row);
                    seen.push(*row);
                    is_new
                });
            }
            if let Some(row) = rows.first_mut().filter(|_| draw(20) == 0) {
                row.1 = f64::NAN;
            }
            let (panel, times): (Vec<i64>, Vec<f64>) = rows.into_iter().unzip();
            let lags = [0, 1, 3, 12, 200][draw(5) as usize];
            let pairs = LagPairs::new(&panel, &times, delta, lags);
            on_grid += usize::from(matches!(pairs, LagPairs::Grid(_)));

            let q = 1 + draw(6) as usize;
            let h: Vec<f64> = (0..times.len() * q)
                .map(|_| draw(1_000) as f64 / 7.0 - 70.0)
                .collect();
            let kernel = ["bartlett", "parzen"][draw(2) as usize];
            let found = pairs.sum(&h, q, kernel, lags);

            let mut expected = vec![0.0; q * q];
            for x in h.chunks(q) {
                (0..q * q).for_each(|at| expected[at] += x[at / q] * x[at % q]);
            }
            let partners = if lags == 0 {
                vec![Vec::new(); times.len()]
            } else {
                lag_partners(&panel, &times, delta, lags)
            };
            for lag in 1..=lags {
                let weight = kernel_weight(kernel, lag, lags);
                let partner = |i: usize| partners[i].iter().find(|(l, _)| *l == lag);
                let mut count = 0;
                for i in 0..times.len() {
                    let Some(&(_, j)) = partner(i) else { continue };
                    count += 1;
                    let (x, y) = (&h[i * q..], &h[j * q..]);
                    for (at, cell) in expected.iter_mut().enumerate() {
                        let (a, b) = (at / q, at % q);
                        *cell += weight * (x[a] * y[b] + y[a] * x[b]);
                    }
                }
                assert_eq!(pairs.count(lag), count, "round {round}, lag {lag}");
            }
            let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&found), bits(&expected), "round {round}");
        }
        // Both ways come up often.
        assert!((100..500).contains(&on_grid), "{on_grid}");
    }
}
