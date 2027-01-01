//! Streaming column statistics and fit statistics (plan Phase 3.1 and 3.8, reghdfe 6.13.1).
//!
//! All row passes are chunked by [`CHUNK`] with chunk-ordered combination, so results do not
//! depend on the thread count. Blocks are N x R row-major.

#[cfg(target_arch = "x86_64")]
use crate::par::has_avx2_fma;
use crate::columns::Columns;
use crate::par::{self, CHUNK, MAX_DISPATCH_WIDTH, Pool, dispatch_width, width};

/// Pass-A statistics of the raw (un-residualized) columns.
#[derive(Clone, Debug)]
pub(crate) struct ColStats {
    /// Unweighted raw sum x^2 (reghdfe `norm2`, the stage-1 collinearity denominator).
    pub sumsq: Vec<f64>,
    /// reghdfe `compute_stdevs`: unweighted sample sd (denominator n-1), floored at 1e-3.
    pub sd: Vec<f64>,
    /// Weighted means with the raw weights (reghdfe `mean(data, weights)`).
    pub wmean: Vec<f64>,
    /// sum w(x - xbar_w)^2 with the raw weights.
    pub wss: Vec<f64>,
    /// sum w*x^2 with the raw weights.
    pub wss_unc: Vec<f64>,
}

impl ColStats {
    /// The statistics of column `j`.
    pub(crate) fn column(&self, j: usize) -> [f64; 5] {
        [self.sumsq[j], self.sd[j], self.wmean[j], self.wss[j], self.wss_unc[j]]
    }

    /// Puts the statistics of single columns together.
    pub(crate) fn of_columns(columns: &[[f64; 5]]) -> ColStats {
        let [sumsq, sd, wmean, wss, wss_unc] = std::array::from_fn(|i| columns.iter().map(|c| c[i]).collect());
        ColStats { sumsq, sd, wmean, wss, wss_unc }
    }
}

#[derive(Clone)]
struct Part {
    n: f64,
    mean: Vec<f64>,
    m2: Vec<f64>,
    sumsq: Vec<f64>,
    w: f64,
    wmean: Vec<f64>,
    wm2: Vec<f64>,
    wsumsq: Vec<f64>,
}

/// Fused Pass A over `rows` (N x r, row-major) with optional raw weights (same row order).
/// Within a chunk means and centered sums are two-pass; chunks are merged with Chan's update in
/// chunk order.
pub(crate) fn col_stats(rows: &[f64], r: usize, w: Option<&[f64]>, pool: &Pool) -> ColStats {
    let n = rows.len().checked_div(r).unwrap_or(0);
    let parts: Vec<Part> = par::map_chunks(pool, n, CHUNK, |_, range| dispatch_width!(r, w.is_some(), col_stats_chunk(rows, r, w, range)));
    finish_col_stats(parts, r)
}

/// Pass-A statistics of one chunk. Unweighted (`W = false`), the weighted sums equal the
/// unweighted ones bit for bit (w = 1), so they are copied instead of recomputed.
fn col_stats_chunk<const R: usize, const W: bool>(rows: &[f64], r: usize, w: Option<&[f64]>, range: std::ops::Range<usize>) -> Part {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support on this CPU.
        return unsafe { col_stats_chunk_avx2::<R, W>(rows, r, w, range) };
    }
    col_stats_chunk_inner::<R, W>(rows, r, w, range)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn col_stats_chunk_avx2<const R: usize, const W: bool>(rows: &[f64], r: usize, w: Option<&[f64]>, range: std::ops::Range<usize>) -> Part {
    col_stats_chunk_inner::<R, W>(rows, r, w, range)
}

#[inline(always)]
fn col_stats_chunk_inner<const R: usize, const W: bool>(rows: &[f64], r: usize, w: Option<&[f64]>, range: std::ops::Range<usize>) -> Part {
    let r = width::<R>(r);
    let cn = range.len() as f64;
    let rows = &rows[range.start * r..range.end * r];
    // Accumulators in a local array for const widths (kept in registers; accumulating into heap
    // slices chains every term through store-to-load forwarding).
    let (mut arr, mut heap) = ([0.0f64; 7 * MAX_DISPATCH_WIDTH], Vec::new());
    let buf: &mut [f64] = if R > 0 && R <= MAX_DISPATCH_WIDTH {
        &mut arr[..7 * r]
    } else {
        heap.resize(7 * r, 0.0);
        &mut heap
    };
    let (mean_s, rest) = buf.split_at_mut(r);
    let (m2_s, rest) = rest.split_at_mut(r);
    let (sumsq_s, rest) = rest.split_at_mut(r);
    let (wsx_s, rest) = rest.split_at_mut(r);
    let (wmean_s, rest) = rest.split_at_mut(r);
    let (wm2_s, wsumsq_s) = rest.split_at_mut(r);
    if range.is_empty() {
        return Part {
            n: 0.0,
            mean: vec![0.0; r],
            m2: vec![0.0; r],
            sumsq: vec![0.0; r],
            w: 0.0,
            wmean: vec![0.0; r],
            wm2: vec![0.0; r],
            wsumsq: vec![0.0; r],
        };
    }
    let base = &rows[..r];
    if !W {
        for row in rows.chunks_exact(r) {
            for j in 0..r {
                let x = row[j];
                mean_s[j] += x - base[j];
                sumsq_s[j] += x * x;
            }
        }
        for j in 0..r {
            mean_s[j] = base[j] + mean_s[j] / cn;
        }
        for row in rows.chunks_exact(r) {
            for j in 0..r {
                let d = row[j] - mean_s[j];
                m2_s[j] += d * d;
            }
        }
        let (mean, m2, sumsq) = (mean_s.to_vec(), m2_s.to_vec(), sumsq_s.to_vec());
        return Part { n: cn, w: cn, wmean: mean.clone(), wm2: m2.clone(), wsumsq: sumsq.clone(), mean, m2, sumsq };
    }
    let w = &w.expect("weighted chunk")[range];
    let mut pw = 0.0;
    for (row, &wi) in rows.chunks_exact(r).zip(w) {
        pw += wi;
        for j in 0..r {
            let x = row[j];
            let dx = x - base[j];
            mean_s[j] += dx;
            sumsq_s[j] += x * x;
            wsx_s[j] += wi * dx;
            wsumsq_s[j] += wi * x * x;
        }
    }
    for j in 0..r {
        mean_s[j] = base[j] + mean_s[j] / cn;
        wmean_s[j] = base[j] + wsx_s[j] / pw;
    }
    for (row, &wi) in rows.chunks_exact(r).zip(w) {
        for j in 0..r {
            let d = row[j] - mean_s[j];
            m2_s[j] += d * d;
            let dw = row[j] - wmean_s[j];
            wm2_s[j] += wi * dw * dw;
        }
    }
    Part {
        n: cn,
        mean: mean_s.to_vec(),
        m2: m2_s.to_vec(),
        sumsq: sumsq_s.to_vec(),
        w: pw,
        wmean: wmean_s.to_vec(),
        wm2: wm2_s.to_vec(),
        wsumsq: wsumsq_s.to_vec(),
    }
}

/// Merges chunk statistics in chunk order (Chan's update).
fn finish_col_stats(parts: Vec<Part>, r: usize) -> ColStats {
    let mut it = parts.into_iter();
    let mut acc = it.next().unwrap_or(Part {
        n: 0.0,
        mean: vec![0.0; r],
        m2: vec![0.0; r],
        sumsq: vec![0.0; r],
        w: 0.0,
        wmean: vec![0.0; r],
        wm2: vec![0.0; r],
        wsumsq: vec![0.0; r],
    });
    for p in it {
        let n = acc.n + p.n;
        let w = acc.w + p.w;
        for j in 0..r {
            let d = p.mean[j] - acc.mean[j];
            acc.mean[j] += d * p.n / n;
            acc.m2[j] += p.m2[j] + d * d * acc.n * p.n / n;
            acc.sumsq[j] += p.sumsq[j];
            let dw = p.wmean[j] - acc.wmean[j];
            acc.wmean[j] += dw * p.w / w;
            acc.wm2[j] += p.wm2[j] + dw * dw * acc.w * p.w / w;
            acc.wsumsq[j] += p.wsumsq[j];
        }
        acc.n = n;
        acc.w = w;
    }
    let sd = acc.m2.iter().map(|m2| (m2 / (acc.n - 1.0)).sqrt().max(1e-3)).collect();
    ColStats { sumsq: acc.sumsq, sd, wmean: acc.wmean, wss: acc.wm2, wss_unc: acc.wsumsq }
}

/// reghdfe `compute_stdevs` for one variable: unweighted sample sd floored at 1e-3.
pub(crate) fn stdev(x: &[f64]) -> f64 {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let m2: f64 = x.iter().map(|v| (v - mean) * (v - mean)).sum();
    (m2 / (n - 1.0)).sqrt().max(1e-3)
}

/// Pass B: weighted Gram G = sum w_i z_i z_i^T (r x r) and unweighted sum z^2 per column.
pub(crate) fn gram(rows: &[f64], r: usize, w: Option<&[f64]>, pool: &Pool) -> (Vec<f64>, Vec<f64>) {
    let acc = gram_sums(&Columns::of_block(rows, r), None, w, pool);
    let mut g = acc[..r * r].to_vec();
    for a in 0..r {
        for b in 0..a {
            g[a * r + b] = g[b * r + a];
        }
    }
    (g, acc[r * r..].to_vec())
}

/// [`gram`] of columns that may lie apart, when only the products of the columns `new` (ascending)
/// with all columns are needed. The others are zero in both results.
pub(crate) fn gram_of(cols: &Columns, new: &[usize], w: Option<&[f64]>, pool: &Pool) -> (Vec<f64>, Vec<f64>) {
    let r = cols.len();
    // Half of all products come twice when only some columns are asked for.
    let some = 2 * new.len() <= r;
    let acc = if new.is_empty() { vec![0.0; r * r + r] } else { gram_sums(cols, some.then_some(new), w, pool) };
    let mut g = vec![0.0; r * r];
    let mut ss = vec![0.0; r];
    for (t, &a) in new.iter().enumerate() {
        ss[a] = acc[r * r + if some { t } else { a }];
        for b in 0..r {
            let at = match some {
                true => (2 * t + usize::from(w.is_some() && b < a)) * r + b,
                false => a.min(b) * r + a.max(b),
            };
            (g[a * r + b], g[b * r + a]) = (acc[at], acc[at]);
        }
    }
    (g, ss)
}

/// Pass B: the upper triangle of G, then sum z^2. With `some`, two rows for each of these columns:
/// its products with all columns, the weight multiplied to this column, and to the other one. Then
/// sum z^2 of these columns.
fn gram_sums(cols: &Columns, some: Option<&[usize]>, w: Option<&[f64]>, pool: &Pool) -> Vec<f64> {
    let r = cols.len();
    par::sum_chunks(pool, cols.rows(), CHUNK, r * r + r, |range, acc| {
        let mut buffer = Vec::new();
        for lo in range.clone().step_by(cols.tile_rows()) {
            let tile = lo..lo.saturating_add(cols.tile_rows()).min(range.end);
            let w = w.map(|w| &w[tile.clone()]);
            let rows = cols.tile(tile, &mut buffer);
            let what = some.map_or(Sums::Pairs, Sums::PairsOf);
            dispatch_width!(r, w.is_some(), add_rows(rows, what, r, w, acc));
        }
    })
}

/// What [`add_rows`] adds up from rows of `r` values with weights.
#[derive(Clone, Copy)]
pub(crate) enum Sums<'a> {
    /// The products of all pairs of columns (the upper triangle of r x r), then the squares.
    Pairs,
    /// For each of these columns two rows of products with all columns, the weight multiplied to
    /// this column, and to the other one. The squares of these columns come after r x r values.
    PairsOf(&'a [usize]),
    /// The products of all pairs, the weight multiplied to the first one (the upper triangle).
    Outer,
    /// The rows themselves, each to the sums of its group: r values per group.
    Groups(&'a [u32]),
}

/// Adds `what` of some rows (row-major, `r` values each) with the weights `w` to the sums `acc`,
/// one row after the other.
pub(crate) fn add_rows<const R: usize, const W: bool>(rows: &[f64], what: Sums, r: usize, w: Option<&[f64]>, acc: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support on this CPU.
        unsafe { add_rows_avx2::<R, W>(rows, what, r, w, acc) };
        return;
    }
    add_rows_inner::<R, W>(rows, what, r, w, acc);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn add_rows_avx2<const R: usize, const W: bool>(rows: &[f64], what: Sums, r: usize, w: Option<&[f64]>, acc: &mut [f64]) {
    add_rows_inner::<R, W>(rows, what, r, w, acc);
}

#[inline(always)]
fn add_rows_inner<const R: usize, const W: bool>(rows: &[f64], what: Sums, r: usize, w: Option<&[f64]>, acc: &mut [f64]) {
    let w = if W { w.expect("weighted rows") } else { &[][..] };
    match what {
        Sums::Pairs => add_pairs::<R, W>(rows, r, w, acc),
        Sums::PairsOf(some) => add_pairs_of::<R, W>(rows, some, r, w, acc),
        Sums::Outer => add_outer::<R, W>(rows, r, w, acc),
        Sums::Groups(codes) => add_groups::<R, W>(rows, codes, r, w, acc),
    }
}

#[inline(always)]
fn add_pairs<const R: usize, const W: bool>(rows: &[f64], r: usize, w: &[f64], acc: &mut [f64]) {
    let r = width::<R>(r);
    // Accumulate in a local array for const widths (registers); `acc` holds the sums so far.
    const BUF_CAP: usize = MAX_DISPATCH_WIDTH * MAX_DISPATCH_WIDTH + MAX_DISPATCH_WIDTH;
    let mut arr = [0.0f64; BUF_CAP];
    let local = R > 0 && R <= MAX_DISPATCH_WIDTH;
    if local {
        arr[..r * r + r].copy_from_slice(&acc[..r * r + r]);
    }
    let buf: &mut [f64] = if local { &mut arr[..r * r + r] } else { &mut acc[..r * r + r] };
    let (g, ss) = buf.split_at_mut(r * r);
    for (i, row) in rows.chunks_exact(r).enumerate() {
        let wi = if W { w[i] } else { 1.0 };
        // Among many dummies most values are exactly zero once the group means are out. A sum that
        // starts at 0.0 does not change when a zero is added, so with finite factors they can wait.
        let skip_zeros = !local && wi.is_finite() && row.iter().all(|z| z.is_finite());
        for a in 0..r {
            let za = row[a];
            if skip_zeros && za == 0.0 {
                continue;
            }
            ss[a] += za * za;
            let wa = if W { wi * za } else { za };
            let grow = &mut g[a * r..(a + 1) * r];
            for b in a..r {
                grow[b] += wa * row[b];
            }
        }
    }
    if local {
        acc[..r * r + r].copy_from_slice(&arr[..r * r + r]);
    }
}

#[inline(always)]
fn add_pairs_of<const R: usize, const W: bool>(rows: &[f64], some: &[usize], r: usize, w: &[f64], acc: &mut [f64]) {
    let r = width::<R>(r);
    let (g, ss) = acc.split_at_mut(r * r);
    for ((&a, sums), ss) in some.iter().zip(g.chunks_exact_mut(2 * r)).zip(ss.iter_mut()) {
        let (to_this, to_other) = sums.split_at_mut(r);
        for (i, row) in rows.chunks_exact(r).enumerate() {
            let wi = if W { w[i] } else { 1.0 };
            let za = row[a];
            *ss += za * za;
            let wa = if W { wi * za } else { za };
            for j in 0..r {
                to_this[j] += wa * row[j];
            }
            if W {
                for j in 0..r {
                    to_other[j] += wi * row[j] * za;
                }
            }
        }
    }
}

#[inline(always)]
fn add_outer<const R: usize, const W: bool>(rows: &[f64], r: usize, w: &[f64], acc: &mut [f64]) {
    let r = width::<R>(r);
    let mut arr = [0.0f64; MAX_DISPATCH_WIDTH * MAX_DISPATCH_WIDTH];
    let local = R > 0 && R <= MAX_DISPATCH_WIDTH;
    if local {
        arr[..r * r].copy_from_slice(&acc[..r * r]);
    }
    let g: &mut [f64] = if local { &mut arr[..r * r] } else { &mut acc[..r * r] };
    for (i, row) in rows.chunks_exact(r).enumerate() {
        for a in 0..r {
            let wa = if W { row[a] * w[i] } else { row[a] };
            if wa == 0.0 {
                continue;
            }
            let grow = &mut g[a * r..(a + 1) * r];
            for b in a..r {
                grow[b] += wa * row[b];
            }
        }
    }
    if local {
        acc[..r * r].copy_from_slice(&arr[..r * r]);
    }
}

#[inline(always)]
fn add_groups<const R: usize, const W: bool>(rows: &[f64], codes: &[u32], r: usize, w: &[f64], acc: &mut [f64]) {
    let r = width::<R>(r);
    for (i, (row, &code)) in rows.chunks_exact(r).zip(codes).enumerate() {
        let sums = &mut acc[code as usize * r..][..r];
        for j in 0..r {
            sums[j] += if W { w[i] * row[j] } else { row[j] };
        }
    }
}

/// reghdfe fit statistics (`reghdfe_solve_ols`, "Results" block).
#[derive(Clone, Copy, Debug)]
pub(crate) struct FitStats {
    pub r2: f64,
    pub r2_a: f64,
    pub r2_within: f64,
    pub r2_a_within: f64,
    pub rmse: f64,
    pub ll: f64,
    pub ll_0: f64,
    pub mss: f64,
}

/// `n` = N (sum fw for fweights), `used_df_r` = N - df_a - df_m - df_a_nested.
pub(crate) fn fit_stats(n: f64, rss: f64, tss: f64, tss_within: f64, used_df_r: f64, rank: f64, has_intercept: bool) -> FitStats {
    let ln2pi = (2.0 * std::f64::consts::PI).ln();
    let hi = if has_intercept { 1.0 } else { 0.0 };
    FitStats {
        r2: 1.0 - rss / tss,
        r2_a: 1.0 - (rss / used_df_r) / (tss / (n - hi)),
        r2_within: 1.0 - rss / tss_within,
        r2_a_within: 1.0 - (rss / used_df_r) / (tss_within / (used_df_r + rank)),
        rmse: if used_df_r != 0.0 { (rss / used_df_r).sqrt() } else { rss.sqrt() },
        ll: -0.5 * n * (1.0 + ln2pi + (rss / n).ln()),
        ll_0: -0.5 * n * (1.0 + ln2pi + (tss_within / n).ln()),
        mss: tss - rss,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn products_of_some_columns_have_the_bits_of_the_whole_pass() {
        let mut rng = crate::rng::SplitMix64::new(3);
        let n = CHUNK + 700;
        for r in [2, 7, 12, 15] {
            let values: Vec<f64> = (0..n * r).map(|_| rng.next_f64() - 0.5).collect();
            let weights: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
            // The same columns from two blocks: all but the last, and the last alone.
            let (most, last): (Vec<f64>, Vec<f64>) = (values.iter().enumerate().filter(|(i, _)| i % r != r - 1).map(|v| *v.1).collect(), values.iter().skip(r - 1).step_by(r).copied().collect());
            let apart = Columns::new(n, (0..r).map(|j| if j + 1 < r { (&most[..], r - 1, j) } else { (&last[..], 1, 0) }));
            for w in [None, Some(&weights[..])] {
                par::with_pool(2, |pool| {
                    let (g, ss) = gram(&values, r, w, pool);
                    for new in [vec![], vec![0], vec![r - 1], vec![r / 2], vec![0, r - 1], (1..r).collect(), (0..r).collect::<Vec<_>>()] {
                        let (part, squares) = gram_of(&apart, &new, w, pool);
                        for (i, v) in part.iter().enumerate() {
                            let wanted = new.contains(&(i / r)) || new.contains(&(i % r));
                            assert_eq!(v.to_bits(), if wanted { g[i].to_bits() } else { 0 }, "{r} columns, {new:?}, product {i}");
                        }
                        assert!(new.iter().all(|&a| squares[a].to_bits() == ss[a].to_bits()));
                    }
                })
                .unwrap();
            }
        }
    }

    #[test]
    fn gram_without_the_zeros_has_the_bits_of_the_plain_sums() {
        let bits = |m: &[f64]| -> Vec<u64> { m.iter().map(|v| if v.is_nan() { 1 } else { v.to_bits() }).collect() };
        let (n, r) = (300, 40);
        for special in [0.0, f64::INFINITY, f64::NAN] {
            for in_weight in [false, true] {
                let mut rows: Vec<f64> = (0..n * r)
                    .map(|i| match i * 13 % 11 {
                        0..=5 => 0.0,
                        6..=8 => -0.0,
                        j => (j as f64 - 9.5) * (1 + i % 7) as f64 / 3.0,
                    })
                    .collect();
                let mut weights: Vec<f64> = (0..n).map(|i| 0.5 + (i % 4) as f64).collect();
                *(if in_weight { &mut weights[7] } else { &mut rows[5 * r + 3] }) = special;
                for w in [None, Some(&weights[..])] {
                    let (mut g, mut ss) = (vec![0.0; r * r], vec![0.0; r]);
                    for (i, row) in rows.chunks(r).enumerate() {
                        for a in 0..r {
                            ss[a] += row[a] * row[a];
                            for b in a..r {
                                g[a * r + b] += w.map_or(1.0, |w| w[i]) * row[a] * row[b];
                                g[b * r + a] = g[a * r + b];
                            }
                        }
                    }
                    let got = par::with_pool(2, |pool| gram(&rows, r, w, pool)).unwrap();
                    assert_eq!((bits(&got.0), bits(&got.1)), (bits(&g), bits(&ss)), "{special} {in_weight}");
                }
            }
        }
    }
}
