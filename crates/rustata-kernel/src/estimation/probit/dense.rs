//! Scheduling for dense Logit and Probit. Only independent outputs can run out
//! of order. A reduction always visits every selected observation in order.

use super::{ROW_BLOCK, TASK_ROWS, dense_limit};
use crate::parallel::for_each_task;
use rustata_mata::linalg::QuadScoreInfo;

#[derive(Clone, Copy)]
pub(super) struct DensePlan {
    /// A single pool for the fit. Bound the cheaper row passes by task count
    /// instead of tearing down and rebuilding the pool on each Newton step.
    pub workers: usize,
    row_workers: usize,
    pub batch: usize,
    pub panel: usize,
    pub partitions: usize,
}

impl DensePlan {
    pub fn new(n: usize, p: usize, limit: usize, cores: usize) -> Self {
        let row_workers = dense_limit(n, p, cores.min(limit));
        // Extra hardware threads are useful only when the lower triangle
        // has enough independent rows to keep each worker busy.
        let workers = dense_limit(n, p, limit.min(row_workers.max((p + 1) / 3)));
        let batch = if workers > row_workers {
            n.div_ceil(row_workers).next_multiple_of(ROW_BLOCK)
        } else {
            TASK_ROWS
        };
        // Let idle workers pick up a second strip on wide, multi-core
        // designs. Very short strips spend too much time rereading the panel.
        let split = workers >= 12 && p / workers >= 6;
        let partitions = if split { 2 * workers } else { workers };
        // Target at most 4 MiB per worker and cap the shared working set.
        // More strips revisit the same data more often. Equalize the last
        // two panels too, rather than dispatching a nearly empty last panel.
        let mib = (workers * 4).clamp(8, if split { 16 } else { 32 });
        let stride = QuadScoreInfo::stride(p);
        let target = ((mib << 20) / size_of::<f64>() / stride).max(ROW_BLOCK);
        let panel = n.div_ceil(n.div_ceil(target));
        Self {
            workers,
            row_workers,
            batch,
            panel,
            partitions,
        }
    }

    pub fn costs(self, acc: &QuadScoreInfo) -> Vec<usize> {
        let mut costs = acc.row_costs();
        // Each output row also loads weights, branches on zero and sets up
        // its vector loop. Charging only vector length overloads short rows.
        let setup = if self.partitions <= 8 { 2 } else { 1 };
        for cost in &mut costs {
            *cost += setup;
        }
        costs
    }

    /// The original columns are still live here. Share one ordered pass
    /// over each column between the Newton scaling and the posted means.
    pub fn moments(self, columns: &[&[f64]], rows: &[usize], w: &[f64]) -> (Vec<f64>, Vec<f64>) {
        debug_assert_eq!(rows.len(), w.len());
        let straight = rows.iter().copied().eq(0..w.len());
        let mut norms = vec![0.0; columns.len()];
        let mut sums = vec![0.0; columns.len()];
        let group = columns.len().div_ceil(self.row_workers);
        let tasks = columns
            .chunks(group)
            .zip(norms.chunks_mut(group))
            .zip(sums.chunks_mut(group));
        for_each_task(self.workers, tasks.collect(), |((cols, norms), sums)| {
            for ((&col, norm), sum) in cols.iter().zip(norms).zip(sums) {
                let mut add = |wi: f64, v: f64| {
                    let weighted = wi * v;
                    if wi != 0.0 {
                        *norm += weighted * v;
                    }
                    *sum += weighted;
                };
                if straight {
                    for (&wi, &v) in w.iter().zip(col) {
                        add(wi, v);
                    }
                } else {
                    for (&wi, &r) in w.iter().zip(rows) {
                        add(wi, col[r]);
                    }
                }
            }
        });
        (norms, sums)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::estimation::probit::{BinaryData, BinaryLink, LikelihoodPass, RowDesign};

    #[test]
    fn schedule_limits_row_tasks_and_scales_only_independent_outputs() {
        let n = 1_000_000;
        let wide = DensePlan::new(n, 101, 32, 16);
        assert_eq!(wide.workers, 32);
        assert!(n.div_ceil(wide.batch) <= 16);
        assert!(wide.batch.is_multiple_of(ROW_BLOCK));
        let cores = DensePlan::new(n, 101, 16, 16);
        assert!(cores.partitions > cores.workers);
        assert!(cores.panel < wide.panel);
        assert_eq!(DensePlan::new(n, 101, 1, 1).workers, 1);
        for (n, p) in [(32768, 8), (65537, 21), (999999, 100), (999999, 513)] {
            for cap in [1, 2, 3, 8, 12, 16, 32] {
                let plan = DensePlan::new(n, p, cap, 16);
                assert!((1..=cap).contains(&plan.workers));
                assert!(plan.partitions <= p.saturating_add(1));
                assert!((1..=n).contains(&plan.panel));
                assert!(plan.row_workers <= plan.workers);
            }
        }
    }

    #[test]
    fn dense_passes_keep_order_through_gaps_zero_weights_and_short_panels() {
        let (p, n) = (17, 3407);
        let cols: Vec<Vec<_>> = (0..p)
            .map(|j| {
                (0..n)
                    .map(|i| ((i * 13 + j * 7) % 31) as f64 / 9.0 - 1.0)
                    .collect()
            })
            .collect();
        let cols: Vec<_> = cols.iter().map(Vec::as_slice).collect();
        let y: Vec<_> = (0..n).map(|i| i % 3 == 0).collect();
        let w: Vec<_> = (0..n).map(|i| (i % 13) as f64 / 3.0).collect();
        let plan = DensePlan {
            workers: 4,
            row_workers: 2,
            batch: 2048,
            panel: 317,
            partitions: 8,
        };
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for gap in [false, true] {
            let rows: Vec<_> = (0..n).filter(|i| !gap || i % 7 != 1).collect();
            let w = &w[..rows.len()];
            let x = RowDesign::with_plan(&cols, &rows, 4, Some(plan));
            assert!(x.plan.is_some());
            let (norms, sums) = plan.moments(&cols, &rows, w);
            assert_eq!(bits(&sums), bits(&x.weighted_col_sums(w)));
            for link in [BinaryLink::Logit, BinaryLink::Probit] {
                let mut off: Vec<_> = rows
                    .iter()
                    .map(|i| if i % 2 == 0 { 22.0 } else { -22.0 })
                    .collect();
                off[100] = link.det_cutoff();
                let on = |threads| BinaryData {
                    link,
                    x: &x,
                    y: &y[..rows.len()],
                    w,
                    off: &off,
                    p,
                    threads,
                };
                let serial = on(1);
                assert_eq!(bits(&norms), bits(&serial.col_norm2()));
                let parallel = on(4);
                let b = vec![0.0; p];
                for fw in [true, false] {
                    let result = parallel.determined(&b, fw);
                    assert!(result.0 > 0.0 && result.1 > 0.0 && result.2);
                    assert_eq!(serial.determined(&b, fw), result);
                }
                let derivs = |data: &BinaryData<'_>| {
                    let mut pass = LikelihoodPass::default();
                    data.evaluate(&vec![0.0123; p], &mut pass);
                    let d = data.derivs(&mut pass);
                    (d.ll.to_bits(), bits(&d.grad), bits(&d.neg_h))
                };
                assert_eq!(derivs(&serial), derivs(&parallel));
            }
        }
    }
}
