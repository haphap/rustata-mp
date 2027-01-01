# Logit and Probit on one million observations

All cells read **upstream → previous MP → updated MP**. Times and peak resident memory are medians of six runs per build and setting on a Linux Ryzen 9 7950X (16 cores, 32 logical CPUs). Each group ran all six orders of the three builds. We used Rust 1.94.1 and verified the source manifests of all three standard release binaries. Source fingerprints start with `ef7c685ca848` ([upstream 263bde6](https://github.com/AIEconomist/rustata/commit/263bde6a485c85d5d3aa09f1098be95f08e8b825)), `584ea5413f30` and `4557394b78de` (both local MP builds based on `27f4f18`).

The two standalone fits use the same outcome (`buy`) and 100 byte predictors. In a two-fit session, Logit runs first. The longer workflow runs OLS, clustered OLS, fixed effects, 2SLS, Logit and Probit. The synthetic panel has 50,000 groups of 20 observations each.

## Fit time in milliseconds

| Layout | 1 | 8 | 16 | 32 | Auto |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logit | 5,871.39 → 5,725.42 → 5,275.85 | 1,327.40 → 1,316.76 → 1,029.08 | 1,290.05 → 1,405.19 → 865.50 | 1,483.49 → 1,487.31 → 875.53 | 1,515.24 → 1,483.63 → 871.11 |
| Probit | 5,914.12 → 5,870.99 → 5,364.63 | 1,322.31 → 1,309.89 → 1,033.98 | 1,334.38 → 1,313.10 → 855.97 | 1,473.58 → 1,491.22 → 876.58 | 1,487.46 → 1,453.23 → 881.04 |
| Logit then Probit | 11,474.53 → 11,652.14 → 10,473.91 | 2,455.21 → 2,408.57 → 2,035.70 | 2,407.98 → 2,463.32 → 1,663.11 | 2,737.67 → 2,744.21 → 1,716.29 | 2,718.01 → 2,754.08 → 1,734.92 |
| Six models | 16,225.40 → 16,116.09 → 14,943.97 | 5,169.05 → 3,669.28 → 3,443.15 | 5,017.17 → 3,502.21 → 2,942.55 | 5,332.16 → 3,772.33 → 2,951.19 | 5,353.48 → 3,804.46 → 2,975.18 |

On automatic settings, the speed ratios of updated MP relative to upstream / previous MP were 1.74× / 1.70× for standalone Logit and 1.69× / 1.65× for standalone Probit. The driver adds command times within each session before taking medians.

## Peak RSS in MiB

| Layout | 1 | 8 | 16 | 32 | Auto |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logit | 1,775.8 → 1,783.2 → 1,775.4 | 1,893.0 → 1,904.0 → 1,895.9 | 1,899.6 → 1,906.3 → 1,898.2 | 1,947.5 → 1,954.0 → 1,854.9 | 1,944.7 → 1,951.6 → 1,855.5 |
| Probit | 1,774.1 → 1,781.5 → 1,773.8 | 1,893.4 → 1,903.5 → 1,896.2 | 1,900.4 → 1,906.6 → 1,897.2 | 1,947.1 → 1,953.3 → 1,854.9 | 1,944.8 → 1,951.0 → 1,854.3 |
| Logit then Probit | 1,856.8 → 1,863.6 → 1,856.2 | 1,924.2 → 1,933.3 → 1,926.1 | 1,948.4 → 1,959.8 → 1,950.3 | 1,993.2 → 2,006.1 → 1,869.0 | 1,992.6 → 2,000.9 → 1,874.8 |
| Six models | 2,519.5 → 2,529.3 → 2,520.5 | 3,201.6 → 3,178.6 → 3,170.1 | 3,362.0 → 3,369.8 → 3,362.5 | 3,507.9 → 3,504.4 → 3,503.8 | 3,511.4 → 3,508.9 → 3,498.1 |

Linux `wait4` records one peak per child over its entire lifetime. Model command timers exclude startup and data loading. Each layout starts a fresh process.

## Binary stages within each workflow in milliseconds

| Logit | 1 | 8 | 16 | 32 | Auto |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logit then Probit | 5,905.25 → 5,826.90 → 5,311.73 | 1,327.53 → 1,300.72 → 1,031.01 | 1,312.04 → 1,316.06 → 853.49 | 1,461.17 → 1,476.51 → 886.51 | 1,459.95 → 1,431.67 → 878.84 |
| Six models | 5,722.93 → 5,724.75 → 5,108.88 | 1,097.64 → 1,127.40 → 1,019.43 | 1,094.88 → 1,072.41 → 824.74 | 1,299.68 → 1,248.17 → 839.58 | 1,275.74 → 1,252.18 → 844.44 |

| Probit | 1 | 8 | 16 | 32 | Auto |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logit then Probit | 5,597.52 → 5,780.63 → 5,175.27 | 1,128.89 → 1,108.80 → 1,003.66 | 1,106.25 → 1,132.84 → 809.63 | 1,279.85 → 1,279.22 → 847.18 | 1,266.10 → 1,329.72 → 856.92 |
| Six models | 5,660.69 → 5,727.14 → 5,183.23 | 1,135.51 → 1,126.59 → 1,008.78 | 1,108.44 → 1,116.40 → 821.26 | 1,292.97 → 1,259.33 → 852.84 | 1,306.31 → 1,281.01 → 831.17 |

## What changed

- Full-sample binary fits can use the bounded packed-column buffer pool from the first fit and return empty buffers to the session. Inputs are refreshed on each fit.
- On sufficiently large dense designs the transpose writes consecutive groups of columns in small row tiles. Sparse designs keep their original storage.
- Independent gradient and Hessian rows consume the same panel of observations before moving to the next panel. SIMD lanes keep the sum and Neumaier correction for two successive updates in order. The kernel preserves zero-weight behavior and uses separate multiplication and addition.
- For dense fits with at least 32,768 surviving observations and eight fitted columns, the worker limit considers the estimated work, row tasks and independent outputs. On Linux it also uses the number of distinct cores in the allowed CPU set if available. On this machine, a session with a 32-thread or automatic ceiling uses up to 16 workers for the dense transpose and likelihood passes. Other stages may use more. Fixed runs use the first N available logical CPUs. Automatic runs keep the original affinity, clear thread overrides and use the upstream default or `--threads auto` on MP.

## Accuracy

All 900 fits in 360 processes matched the corresponding Rust coefficients and full covariance matrices bit for bit. The driver also checks sample size and binary convergence. In a separate 100,000-row test the two binary models agreed on sample membership, iteration counts, likelihood histories, final gradients and estimates across all three builds and five thread settings.

Both Stata/SE 14.2 and 17.0 ran the four layouts and agreed bit for bit on the main panel. The maximum absolute differences in coefficients and covariance entries versus either version were `5.2e-17` and `7.2e-20` for Logit and `8.67e-18` and `1.72e-20` for Probit. We checked the absolute difference divided by `max(1, abs(Stata value))` against `1e-12` and `1e-10` for every entry.

An additional 99,999-row sequence used mixed storage types, weights, excluded observations and robust or clustered covariance. The three Rust builds agreed bit for bit. For four of the ten cases the default estimates in the two Stata versions differed. Maximum absolute differences across the coefficients and covariance entries in this sequence were `6.34e-9` versus 14.2 and `3.98e-12` versus 17.0. These differences are present in upstream Rustata. Both Stata versions reported convergence in three iterations for those four cases at default settings. With all three convergence tolerances tightened to `1e-12`, 17.0 converged within six iterations and 14.2 did not. The additional 14.2 trial with those tolerances and the default iteration limit timed out after 180 seconds.

## Reproduce

Build each checkout separately using `cargo build --locked --release --bin rustata-cli`. With Linux, Python 3.11+, NumPy and pandas, supply the three executable paths. The driver generates the panel from seed 20270101 or accepts an existing file through `--panel`.

```sh
python3 scripts/bench-mp-binary.py "$UPSTREAM" "$PREVIOUS_MP" "$UPDATED_MP" \
  --threads 1 8 16 32 --rounds 6 --matrices values.npz > runs.csv
```

With licensed Stata/SE executables, use `scripts/bench-mp-estimation.py` with `--rows 1000000 --columns 100 --threads 16 --pin --check-bits --stata-se stata14 stata17` and `--models logit probit`. To repeat the independent fits, select one model at a time. Include all six names to run the longer sequence.
