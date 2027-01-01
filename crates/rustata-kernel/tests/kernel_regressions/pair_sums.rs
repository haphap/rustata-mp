//! `matrix accum`, `mean`, `total`, `alpha` and the statistics of `predict` with a quadratic form
//! take many sums of products at a time. Each sum must keep the bits of a plain loop over the rows
//! in their order, for every number of rows and columns. So must `matrix score` and the sums of
//! factors, which leave out the zeros of the levels that a row is not at.

use rustata_kernel::dataset::StataNum;
use rustata_kernel::session::{MatrixCell, StataMatrix, StataScalar, StataSession};

const ROWS: usize = 300;
const COLUMNS: usize = 11;

/// `x3` is zero and `x4` negative, so that the sum of their products is a zero.
const DATA: &str = "set seed 5
set obs 300
forvalues j = 1/11 {
    gen double x`j' = rnormal() + `j'
}
replace x3 = 0
replace x4 = -runiform()
replace x5 = runiform() < 0.3
replace x6 = x6 * 1e9
gen double w = 0.2 + runiform()
gen byte g = 1 + mod(_n, 3)
gen long id = ceil(_n / 4)
gen double y = x1 + x2 + g + rnormal()
";

fn session() -> StataSession {
    let mut session = StataSession::new(std::env::temp_dir());
    run(&mut session, DATA);
    session
}

fn run(session: &mut StataSession, script: &str) {
    session
        .run_script(script)
        .unwrap_or_else(|err| panic!("{script}: {err}"));
}

fn column(session: &StataSession, name: &str) -> Vec<f64> {
    let variable = session.dataset().variable(name).unwrap();
    (0..ROWS)
        .map(|row| match variable.data().get_num(row) {
            Some(StataNum::Finite(v)) => v,
            other => panic!("{name}[{row}] is {other:?}"),
        })
        .collect()
}

fn columns(session: &StataSession) -> Vec<Vec<f64>> {
    (1..=COLUMNS)
        .map(|j| column(session, &format!("x{j}")))
        .collect()
}

fn cells(matrix: Option<&StataMatrix>) -> Vec<f64> {
    let cells = &matrix.expect("matrix").values;
    cells
        .iter()
        .map(|cell| match cell {
            MatrixCell::Finite(v) => *v,
            MatrixCell::Missing(_) => panic!("missing"),
        })
        .collect()
}

fn assert_bits(name: &str, found: &[f64], expected: &[f64]) {
    assert_eq!(found.len(), expected.len(), "{name}");
    for (i, (found, expected)) in found.iter().zip(expected).enumerate() {
        assert_eq!(
            found.to_bits(),
            expected.to_bits(),
            "{name}, cell {i}: {found:e} instead of {expected:e}"
        );
    }
}

#[test]
fn matrix_accum_adds_row_after_row() {
    let mut session = session();
    let (x, w) = (columns(&session), column(&session, "w"));
    for k in 1..=COLUMNS {
        for n in [1, 2, 127, 128, 129, ROWS] {
            for deviations in [false, true] {
                let option = if deviations { ", deviations" } else { "" };
                let command = format!("matrix accum A = x1-x{k} [iw = w] in 1/{n}{option}");
                run(&mut session, &command);
                let mut used: Vec<Vec<f64>> = x[..k].iter().map(|x| x[..n].to_vec()).collect();
                used.push(vec![1.0; n]);
                let raw: Vec<f64> = (used.iter())
                    .map(|x| x.iter().zip(&w).map(|(x, w)| x * w).sum())
                    .collect();
                if deviations {
                    for (x, sum) in used[..k].iter_mut().zip(&raw) {
                        let mean = sum / raw[k];
                        x.iter_mut().for_each(|x| *x -= mean);
                    }
                }
                let mut expected = Vec::new();
                for a in 0..=k {
                    for b in 0..=k {
                        let rows = used[a].iter().zip(&used[b]).zip(&w);
                        expected.push(match (a == k, b == k) {
                            (true, _) => raw[b],
                            (_, true) => raw[a],
                            _ => rows.map(|((x, y), w)| x * y * w).sum(),
                        });
                    }
                }
                // The command stores every zero as `0.0`.
                expected.iter_mut().for_each(|sum| *sum += 0.0);
                assert_bits(&command, &cells(session.matrix("A")), &expected);
            }
        }
    }
}

#[test]
fn mean_adds_the_rows_of_each_group_in_their_order() {
    let mut session = session();
    let (x, w, g) = (
        columns(&session),
        column(&session, "w"),
        column(&session, "g"),
    );
    for k in 1..=COLUMNS {
        for (over, groups) in [("", 1), (" over(g)", 3)] {
            for robust in [false, true] {
                let kind = if robust { "pw" } else { "aw" };
                let command = format!("mean x1-x{k} [{kind} = w],{over}");
                run(&mut session, &command);
                let p = k * groups;
                let (mut variances, mut deviations) = (vec![0.0; p * p], vec![0.0; p]);
                for group in 0..groups {
                    let of_group = |&i: &usize| groups == 1 || g[i] == (group + 1) as f64;
                    let rows: Vec<usize> = (0..ROWS).filter(of_group).collect();
                    let n = rows.len() as f64;
                    let sum_w: f64 = rows.iter().map(|&i| w[i]).sum();
                    let mean = |a: usize| {
                        let products = rows.iter().map(|&i| w[i] * x[a][i]);
                        products.sum::<f64>() / sum_w
                    };
                    for a in 0..k {
                        for b in 0..=a {
                            let (mean_a, mean_b) = (mean(a), mean(b));
                            let mut sum = if robust { 0.0 } else { -0.0 };
                            for &i in &rows {
                                let (da, db) = (x[a][i] - mean_a, x[b][i] - mean_b);
                                sum += if robust {
                                    (w[i] * da / sum_w) * (w[i] * db / sum_w)
                                } else {
                                    (w[i] * (n / sum_w)) * da * db
                                };
                            }
                            let (row, col) = (a * groups + group, b * groups + group);
                            let v = if robust {
                                sum * (ROWS as f64 / (ROWS - 1) as f64)
                            } else {
                                sum / (n * (n - 1.0))
                            };
                            variances[row * p + col] = v;
                            variances[col * p + row] = v;
                            if row == col {
                                deviations[row] = (sum / (n - 1.0)).sqrt();
                            }
                        }
                    }
                }
                let e = session.e_returns();
                assert_bits(&command, &cells(e.get_matrix("V")), &variances);
                if !robust {
                    assert_bits(&command, &cells(e.get_matrix("sd")), &deviations);
                }
            }
        }
    }
}

#[test]
fn alpha_takes_the_rows_that_two_items_share() {
    let mut session = session();
    // The last two items have missing values in different rows.
    run(
        &mut session,
        "replace x10 = . if mod(_n, 7) == 0
replace x11 = . if mod(_n, 11) == 0",
    );
    let x: Vec<Vec<Option<f64>>> = (1..=COLUMNS)
        .map(|j| {
            let variable = session.dataset().variable(&format!("x{j}")).unwrap();
            let cells = (0..ROWS).map(|row| match variable.data().get_num(row) {
                Some(StataNum::Finite(v)) => Some(v),
                _ => None,
            });
            cells.collect()
        })
        .collect();
    for k in 2..=COLUMNS {
        let command = format!("alpha x1-x{k}, asis");
        run(&mut session, &command);
        // Stata leaves the constant `x3` out of the scale.
        let items: Vec<usize> = (0..k).filter(|&item| item != 2).collect();
        let (mut total, mut count) = (0.0, 0.0);
        for (place, &a) in items.iter().enumerate() {
            for &b in &items[place + 1..] {
                let pairs: Vec<(f64, f64)> = (x[a].iter().zip(&x[b]))
                    .filter_map(|(a, b)| Some(((*a)?, (*b)?)))
                    .collect();
                let n = pairs.len() as f64;
                let mean_a = pairs.iter().map(|p| p.0).sum::<f64>() / n;
                let mean_b = pairs.iter().map(|p| p.1).sum::<f64>() / n;
                let products = pairs.iter().map(|p| (p.0 - mean_a) * (p.1 - mean_b));
                total += n * (products.sum::<f64>() / (n - 1.0));
                count += n;
            }
        }
        match session.r_returns().get_scalar("cov") {
            Some(StataScalar::Float(cov)) => assert_bits(&command, &[*cov], &[total / count]),
            other => panic!("{command}: r(cov) is {other:?}"),
        }
    }
}

#[test]
fn predict_adds_the_columns_of_the_covariance_matrix_in_their_order() {
    let mut session = session();
    let (x, g) = (columns(&session), column(&session, "g"));
    for (regressors, k) in [("x1", 1), ("x1 x2 x3 x4", 4), ("x1-x11", COLUMNS)] {
        run(
            &mut session,
            &format!(
                "regress y {regressors} i.g
matrix V = e(V)
scalar s2 = e(rss) / e(df_r)
capture drop p h
predict double p, stdp
predict double h, hat"
            ),
        );
        let v = cells(session.matrix("V"));
        let (p, h) = (column(&session, "p"), column(&session, "h"));
        let s2 = match session.scalar("s2") {
            Some(StataScalar::Float(s2)) => *s2,
            other => panic!("{other:?}"),
        };
        let columns = k + 4;
        assert_eq!(v.len(), columns * columns, "{regressors}");
        for row in 0..ROWS {
            let mut values: Vec<f64> = x[..k].iter().map(|x| x[row]).collect();
            values.extend([2.0, 3.0].map(|level| f64::from(u8::from(g[row] == level))));
            values.insert(k, 0.0);
            values.push(1.0);
            let mut q = 0.0;
            for (a, xa) in values.iter().enumerate().filter(|(_, x)| **x != 0.0) {
                let mut sum = 0.0;
                for (b, xb) in values.iter().enumerate().filter(|(_, x)| **x != 0.0) {
                    sum += v[a * columns + b] * xb;
                }
                q += xa * sum;
            }
            let name = format!("{regressors}, row {row}");
            assert_bits(&name, &[p[row], h[row]], &[q.sqrt(), (q / s2).max(0.0)]);
        }
    }
}

/// Two factors with many levels, one of them with values between the levels and missing ones.
const LEVELS: &str = "clear
set seed 7
set obs 2000
gen long g = ceil(60 * runiform())
gen double h = ceil(40 * runiform()) / 2
gen double x = rnormal() * 1e5
gen double y = -runiform()
gen double w = 0.2 + runiform()
";

/// The value of the column `name` on a row: products of variables and levels, zero if omitted.
/// `1b.g` and `1o.g` are omitted, `1bn.g` is not.
fn design_value(name: &str, value: &dyn Fn(&str) -> f64) -> f64 {
    let factors = name.split('#').map(|part| match part.split_once('.') {
        None if part == "_cons" => 1.0,
        None => value(part),
        Some(("c", variable)) => value(variable),
        Some((level, variable)) => match level.trim_end_matches("bn").parse::<f64>() {
            Ok(level) => f64::from(u8::from(value(variable) == level)),
            Err(_) => 0.0,
        },
    });
    factors.product()
}

fn numbers(session: &StataSession, name: &str) -> Vec<Option<f64>> {
    let data = session.dataset().variable(name).unwrap().data();
    (0..session.dataset().n_obs())
        .map(|row| match data.get_num(row) {
            Some(StataNum::Finite(v)) => Some(v),
            _ => None,
        })
        .collect()
}

#[test]
fn matrix_accum_of_many_levels_adds_row_after_row() {
    let mut session = StataSession::new(std::env::temp_dir());
    run(&mut session, LEVELS);
    let columns = ["g", "x", "y", "w"].map(|name| (name, numbers(&session, name)));
    for (varlist, option) in [
        ("i.g x", ""),
        ("y i.g x i.g#c.x", ", noconstant"),
        ("ibn.g#c.x c.x#c.x ibn.g y", ""),
        ("i.g x y", ", deviations means(M)"),
    ] {
        let command = format!("matrix accum A = {varlist} [iw = w]{option}");
        run(&mut session, &command);
        let matrix = session.matrix("A").unwrap();
        let mut used: Vec<Vec<f64>> = (matrix.col_stripes.iter())
            .map(|(_, name)| {
                let on_row = |row: usize| {
                    design_value(name, &|variable| {
                        let found = columns.iter().find(|(name, _)| *name == variable);
                        found.unwrap().1[row].unwrap()
                    })
                };
                (0..2000).map(on_row).collect()
            })
            .collect();
        assert!(used.len() >= 60, "{command}");
        let w = &columns[3].1;
        let sum = |x: &[f64], y: &[f64]| -> f64 {
            let rows = x.iter().zip(y).zip(w);
            rows.map(|((x, y), w)| x * y * w.unwrap()).sum()
        };
        if option.contains("deviations") {
            let last = used.len() - 1;
            let ones = used[last].clone();
            let total = sum(&ones, &ones);
            let raw: Vec<f64> = used.iter().map(|x| sum(x, &ones)).collect();
            for (x, raw) in used[..last].iter_mut().zip(&raw) {
                let mean = raw / total;
                x.iter_mut().for_each(|x| *x -= mean);
            }
            // The row and the column of the constant keep the sums of the values themselves.
            for (j, raw) in raw.iter().enumerate() {
                let found = cells(Some(matrix))[last * used.len() + j];
                assert_eq!(found.to_bits(), (raw + 0.0).to_bits(), "{command}, {j}");
            }
        }
        let is_checked = |a: usize| !option.contains("deviations") || a + 1 < used.len();
        let found = cells(Some(matrix));
        for a in (0..used.len()).filter(|&a| is_checked(a)) {
            for b in (0..used.len()).filter(|&b| is_checked(b)) {
                let expected = sum(&used[a], &used[b]) + 0.0;
                let found = found[a * used.len() + b];
                assert_eq!(found.to_bits(), expected.to_bits(), "{command}, {a}, {b}");
            }
        }
    }
}

#[test]
fn matrix_score_adds_the_terms_in_their_order() {
    let mut session = StataSession::new(std::env::temp_dir());
    run(&mut session, LEVELS);
    run(
        &mut session,
        "replace h = . in 5
replace g = .a in 9
replace x = . in 12",
    );
    let levels = |of: &str, after: &str| -> Vec<String> {
        (0..=61)
            .map(|level| format!("{level}.{of}{after}"))
            .collect()
    };
    let one = |name: &str| vec![name.to_string()];
    let lists = [
        [levels("g", ""), one("x"), levels("h", ""), one("_cons")].concat(),
        [
            levels("g", "#c.x"),
            levels("g", ""),
            one("_cons"),
            levels("g", ""),
        ]
        .concat(),
        [levels("g", "#3.h"), levels("g", "#7.h#c.x"), one("y")].concat(),
        [levels("g", "#c.x"), one("c.x#c.x#4.g"), levels("g", "#2.g")].concat(),
    ];
    let columns = ["g", "h", "x", "y"].map(|name| (name, numbers(&session, name)));
    for (list, names) in lists.iter().enumerate() {
        for missval in [None, Some(2.0)] {
            let coefs: Vec<f64> = (1..=names.len()).map(|j| 1.0 / j as f64 - 0.02).collect();
            let coefs: Vec<f64> = coefs.iter().map(|coef| coef * 1e3).collect();
            let shown: Vec<String> = coefs.iter().map(|coef| format!("{coef:?}")).collect();
            let option = missval.map_or(String::new(), |v| format!(", missval({v})"));
            run(
                &mut session,
                &format!(
                    "matrix b = ({})\nmatrix colnames b = {}\nmatrix score double s = b{option}",
                    shown.join(", "),
                    names.join(" ")
                ),
            );
            let found = numbers(&session, "s");
            run(&mut session, "drop s");
            for (row, found) in found.iter().enumerate() {
                let is_missing = |name: &&(&str, Vec<Option<f64>>)| {
                    let is_used = names.iter().any(|term| {
                        let mut parts = term.split('#');
                        parts.any(|part| part.rsplit('.').next() == Some(name.0))
                    });
                    is_used && name.1[row].is_none()
                };
                let expected =
                    (missval.is_some() || !columns.iter().any(|c| is_missing(&c))).then(|| {
                        let value = |variable: &str| {
                            let found = columns.iter().find(|(name, _)| *name == variable);
                            found.unwrap().1[row].or(missval).unwrap()
                        };
                        let terms = coefs.iter().zip(names);
                        terms.fold(0.0, |sum, (coef, name)| {
                            sum + coef * design_value(name, &value)
                        })
                    });
                assert_eq!(
                    found.map(f64::to_bits),
                    expected.map(f64::to_bits),
                    "list {list}, row {row}, {missval:?}"
                );
            }
        }
    }
}
