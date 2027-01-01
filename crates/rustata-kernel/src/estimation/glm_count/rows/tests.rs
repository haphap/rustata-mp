use std::sync::Mutex;
use std::sync::atomic::AtomicUsize;

use statrs::function::gamma::ln_gamma;

use super::*;
use crate::estimation::design_rows::DesignRows;
use crate::estimation::ml_common::MlProblem;

/// Numbers from 0 to 1, in no order.
fn draws(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed;
    move || {
        state = (state.wrapping_mul(0x5851_f42d_4c95_7f2d)).wrapping_add(0x1405_7b7e_f767_814f);
        (state >> 11) as f64 / (1_u64 << 53) as f64
    }
}

fn is_same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

#[track_caller]
fn assert_same(found: &[f64], one: &[f64], what: &str) {
    assert_eq!(found.len(), one.len(), "{what}");
    for (i, (a, b)) in found.iter().zip(one).enumerate() {
        assert!(is_same(*a, *b), "{what}, row {i}: {a:e} instead of {b:e}");
    }
}

fn families() -> Vec<Family> {
    let mut families = vec![
        Family::Gaussian,
        Family::Poisson,
        Family::Gamma,
        Family::IGaussian,
    ];
    let trials = [1.0, 10.0, 2.5, 1e8].map(|m| Family::Binomial(Denom::Const(m)));
    families.extend(trials);
    families.push(Family::Binomial(Denom::Var("m".into())));
    let alphas = [0.5, 1e-13, 1e-9, 1e3].map(|alpha| Family::Nbinomial { alpha, ml: false });
    families.extend(alphas);
    families
}

const LINKS: [Link; 12] = [
    Link::Identity,
    Link::Log,
    Link::Logit,
    Link::Probit,
    Link::Cloglog,
    Link::Loglog,
    Link::Power(-1.0),
    Link::Power(-2.0),
    Link::Power(0.5),
    Link::Power(2.0),
    Link::Power(1.0 / 3.0),
    Link::Power(3.0),
];

/// `n` rows whose only regressor is the predictor, up to `size`, for the coefficient 1.
fn rows(family: &Family, link: Link, n: usize, size: f64, seed: u64) -> GlmProblem<'static> {
    let mut next = draws(seed);
    let (mut x, mut y, mut m) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        let u = next();
        let special = [
            0.0, -0.0, 1.0, -1.0, 18.5, -18.5, 1e-300, 40.0, 709.5, -709.5, 1e-170, 7.0,
        ];
        x.push(match i % 17 {
            0 => special[i / 17 % special.len()],
            _ if matches!(family, Family::Gaussian) || i % 3 == 0 => size * (2.0 * u - 1.0),
            _ => size * u,
        });
        let trials = match family {
            Family::Binomial(Denom::Const(m)) => *m,
            Family::Binomial(Denom::Var(_)) => (30.0 * next()).ceil().max(1.0),
            _ => 1.0,
        };
        m.push(trials);
        let count = match i % 5 {
            0 => 0.0,
            1 => (1.0 / (1.0 - next())).powi(3).floor(),
            2 => 5.0 * next(),
            _ => (12.0 * next()).floor(),
        };
        y.push(match family {
            Family::Gaussian => size * (2.0 * next() - 1.0),
            Family::Binomial(_) if i % 5 == 1 => trials,
            Family::Binomial(_) => (count / 12.0 * trials).round().min(trials),
            // Outcomes of 0 have a likelihood, but no deviance.
            Family::Gamma | Family::IGaussian => count + if i % 40 == 0 { 0.0 } else { 0.01 },
            Family::Poisson | Family::Nbinomial { .. } => count,
        });
    }
    let w = (0..n).map(|i| [1.0, 0.0, 3.0, 0.7][i % 4]).collect();
    let off = (0..n).map(|_| next() - 0.5).collect();
    GlmProblem {
        family: family.clone(),
        link,
        x: DesignRows::owned(x, n, 1),
        p: 1,
        y,
        w,
        off,
        m,
        limits: true,
        threads: 1,
        refused: AtomicUsize::default(),
        known: Mutex::default(),
    }
}

/// Calls `check` for every family and link with predictors of all sizes, with and without limits.
fn for_all(mut check: impl FnMut(&GlmProblem<'_>, &str)) {
    for (f, family) in families().iter().enumerate() {
        for (l, &link) in LINKS.iter().enumerate() {
            for (s, size) in [1.0, 6.0, 45.0, 800.0, 1e70].into_iter().enumerate() {
                let seed = (f * 100 + l * 10 + s) as u64;
                let mut problem = rows(family, link, 700, size, seed);
                check(&problem, &format!("{family:?} {link:?} up to {size}"));
                if matches!(link, Link::Log | Link::Power(_)) && s < 3 {
                    problem.limits = false;
                    // What it knows belongs to the means at the limits.
                    *problem.known.lock().unwrap() = None;
                    check(&problem, &format!("{family:?} {link:?} free to {size}"));
                }
            }
        }
    }
}

/// The rows `keep` of a problem.
fn only(problem: &GlmProblem<'_>, keep: &[usize]) -> GlmProblem<'static> {
    let of = |v: &[f64]| keep.iter().map(|&i| v[i]).collect::<Vec<_>>();
    let x: Vec<f64> = keep.iter().map(|&i| problem.x.row(i)[0]).collect();
    GlmProblem {
        family: problem.family.clone(),
        link: problem.link,
        x: DesignRows::owned(x, keep.len(), 1),
        p: 1,
        y: of(&problem.y),
        w: of(&problem.w),
        off: of(&problem.off),
        m: of(&problem.m),
        limits: problem.limits,
        threads: problem.threads,
        refused: AtomicUsize::default(),
        known: Mutex::default(),
    }
}

/// The dispersions of the score to try.
fn dispersions(problem: &GlmProblem<'_>) -> Vec<Option<f64>> {
    let mut all = vec![None];
    if problem.family.has_dispersion() {
        all.extend([Some(0.37), Some(1e9)]);
    }
    all
}

/// Weight of row `i` in the expected information.
fn expected_weight(problem: &GlmProblem<'_>, i: usize, eta: f64) -> f64 {
    let m = problem.m[i];
    let mu = problem.link.mu(eta, m);
    let (v, _) = problem.family.variance(mu, m);
    let (g1, _) = problem.link.derivs(mu, eta, m);
    let weight = 1.0 / (v * g1 * g1);
    match weight.is_finite() {
        true if problem.is_logit() => v,
        true => weight,
        false => 0.0,
    }
}

/// The log likelihood of row `i` with all constants, but for the factor of the whole sum.
fn one_family_loglik(problem: &GlmProblem<'_>, i: usize, mu: f64, s2: f64) -> f64 {
    let two_pi = 2.0 * std::f64::consts::PI;
    let (y, m) = (problem.y[i], problem.m[i]);
    let log_part = if y > 0.0 { y * mu.ln() } else { 0.0 };
    let term = match problem.family {
        Family::Gaussian => (y - mu).powi(2) / s2 + (two_pi * s2).ln(),
        Family::Binomial(_) => {
            let p = mu / m;
            let comb = ln_gamma(m + 1.0) - ln_gamma(y + 1.0) - ln_gamma(m - y + 1.0);
            let a = if y > 0.0 { y * p.ln() } else { 0.0 };
            let others = m - y > 0.0;
            let b = if others {
                (m - y) * (1.0 - p).ln()
            } else {
                0.0
            };
            comb + a + b
        }
        Family::Poisson => log_part - mu - ln_gamma(y + 1.0),
        Family::Gamma => -y / mu - mu.ln(),
        Family::IGaussian => (y - mu).powi(2) / (y * mu * mu) + y.powi(3).ln() + two_pi.ln(),
        Family::Nbinomial { alpha: a, .. } => {
            let am = a * mu;
            if a < 1e-12 && am < 1e-12 {
                log_part - mu - ln_gamma(y + 1.0)
            } else {
                let r = 1.0 / a;
                let t2 = if am < 1e-8 {
                    let series = 1.0 - am * (0.5 - am * (1.0 / 3.0 - 0.25 * am));
                    y * am.ln_1p() + mu * series
                } else {
                    (y + r) * am.ln_1p()
                };
                nb_ln_gamma_diff_scaled(y, r) - ln_gamma(y + 1.0) + log_part - t2
            }
        }
    };
    problem.w[i] * term
}

/// What one row adds to the least-squares step of `irls`: its weight and its response.
fn one_working_row(problem: &GlmProblem<'_>, i: usize, eta: f64, mu: f64) -> Option<(f64, f64)> {
    if eta.is_nan() || mu.is_nan() {
        return None;
    }
    let m = problem.m[i];
    let (v, _) = problem.family.variance(mu, m);
    let g1 = match problem.link {
        Link::Probit => problem.link.slope_at(mu, m),
        link => link.derivs(mu, eta, m).0,
    };
    if !eta.is_finite() || !v.is_finite() || v == 0.0 || !g1.is_finite() || g1 == 0.0 {
        return None;
    }
    let z = eta - problem.off[i] + (problem.y[i] - mu) * g1;
    let wt = problem.w[i] / (v * g1 * g1);
    (wt.is_finite() && z.is_finite()).then_some((wt, z))
}

#[test]
fn each_row_of_a_block_has_the_bits_of_a_single_row() {
    let (mut rows_seen, mut odd_seen) = (0, 0);
    for_all(|problem, what| {
        let (n, eta) = (problem.n(), problem.eta(&[1.0]));
        for start in (0..n).step_by(ROWS) {
            let rows = start..n.min(start + ROWS);
            let own = rows.clone().enumerate();
            let mut block = problem.block_at(&rows, &[1.0]);
            for (k, i) in own.clone() {
                assert!(is_same(block.index[k], eta(i)), "{what} {i}");
                let (mu, at) = problem.limited_mean(i, eta(i));
                let same = is_same(block.mu[k], mu) && is_same(block.eta[k], at);
                assert!(same, "{what} {i}: {:e} {mu:e}", block.mu[k]);
            }
            let [mut term, mut deviance, mut squares, mut expected] = [[0.0; ROWS]; 4];
            block.run(Step::Deviance(&mut deviance));
            block.run(Step::Squares(&mut squares));
            for (k, i) in own.clone() {
                let (y, m, mu, w) = (problem.y[i], problem.m[i], block.mu[k], problem.w[i]);
                let one = problem.family.deviance(y, mu, m);
                assert!(is_same(deviance[k], one), "{what} {i} {mu:e} {one:e}");
                let one = w * (y - mu) * (y - mu) / problem.family.variance(mu, m).0;
                assert!(is_same(squares[k], one), "{what} {i} {mu:e} {one:e}");
            }

            let checked = block.ok;
            if !(problem.is_free_share() || problem.is_gaussian_log()) {
                block.run(Step::CheckSlopes);
            }
            block.run(Step::QuasiLl(&mut term));
            for (k, i) in own.clone() {
                let one = problem.loglik_term(i, eta(i));
                if block.ok[k] != 0 {
                    let found = term[k] * problem.w[i];
                    assert!(is_same(found, one.unwrap()), "{what} {i}: {found:e}");
                }
            }

            for phi in dispersions(problem) {
                let mut terms = Terms::none();
                block.ok = checked;
                block.run(Step::Terms(false, phi, &mut terms));
                for (k, i) in own.clone().filter(|&(k, _)| block.ok[k] != 0) {
                    let [_, score, information] = problem.derivs_terms(i, eta(i), phi).unwrap();
                    let (_, w_oim, w_eim, _) = problem.obs_terms(i, eta(i)).unwrap();
                    let w = problem.w[i];
                    let found = [terms.score[k] * w, terms.observed[k] * w];
                    let what = format!("{what} {i} {phi:?}");
                    assert_same(&found, &[score, information], &what);
                    let found = [terms.observed[k], terms.expected[k]];
                    assert_same(&found, &[w_oim, w_eim], &what);
                }
                rows_seen += rows.len();
                // Where a mean leaves no slope, a row has derivatives of 0, and the fit ends.
                let counts = |&(k, i): &(usize, usize)| {
                    let terms = problem.obs_terms(i, eta(i));
                    block.ok[k] == 0 && terms.is_some_and(|(s, w, ..)| s != 0.0 || w != 0.0)
                };
                odd_seen += own.clone().filter(counts).count();
            }

            let mut free = GlmBlock::at(problem, &rows, &[1.0]);
            free.run(Step::Means);
            free.run(Step::Expected(&mut expected));
            for (k, i) in own {
                let one = expected_weight(problem, i, eta(i));
                assert!(is_same(expected[k], one), "{what} {i}: {one:e}");
            }
        }
    });
    // Few rows need the function for one row although they have derivatives.
    assert!(odd_seen * 50 < rows_seen, "{odd_seen} of {rows_seen}");
}

#[test]
fn sums_of_likelihoods_and_derivatives_are_those_of_single_rows() {
    let check = |problem: &GlmProblem<'_>, what: &str| {
        let (n, eta) = (problem.n(), problem.eta(&[1.0]));
        for (at, phi) in dispersions(problem).into_iter().enumerate() {
            let s2 = matches!(problem.family, Family::Gaussian).then_some(0.4 + at as f64);
            let total = |terms: &[f64]| {
                let mut sum = QuadSum::default();
                for (term, w) in terms.iter().zip(&problem.w) {
                    sum.add(s2.map_or(*term, |s2| {
                        term / s2 - w * (0.5 * (2.0 * std::f64::consts::PI * s2).ln())
                    }));
                }
                sum.value()
            };
            let terms: Vec<_> = (0..n).map(|i| problem.loglik_term(i, eta(i))).collect();
            let all: Option<Vec<f64>> = terms.iter().copied().collect();
            let known = all.map_or(f64::NEG_INFINITY, |terms| total(&terms));
            let first = problem.scaled_loglik(&[1.0], s2);
            if known == f64::NEG_INFINITY && n >= FEW_ROWS {
                let refused = problem.refused.load(Ordering::Relaxed);
                assert!(terms[refused].is_none(), "{what}");
            }
            let found = [
                first,
                problem.scaled_loglik(&[1.0], s2),
                problem.loglik_in_blocks(&[1.0], s2),
                problem.loglik_one_by_one(&[1.0], s2),
            ];
            assert_same(&found, &[known; 4], what);

            let rows: Option<Vec<[f64; 3]>> = (0..n)
                .map(|i| problem.derivs_terms(i, eta(i), phi))
                .collect();
            let numbers = |found: GlmDerivs| {
                let GlmDerivs { ml, pearson } = found;
                [ml.ll, ml.grad[0], ml.neg_h[0], pearson]
            };
            let usual = numbers(problem.scaled_derivs(&[1.0], phi, s2, true));
            let one_by_one = problem.derivs_one_by_one(&[1.0], phi, s2, true);
            let Some(rows) = rows else {
                assert_same(&usual[..3], &[f64::NEG_INFINITY, 0.0, 0.0], what);
                assert!(one_by_one.is_none(), "{what}");
                continue;
            };
            let (mut grad, mut h, mut squares) = (0.0, 0.0, 0.0);
            for (i, [_, score, information]) in rows.iter().enumerate() {
                let x = problem.x.row(i)[0];
                grad += score * x;
                h += information * x * x;
                let (mu, _) = problem.limited_mean(i, eta(i));
                let (v, _) = problem.family.variance(mu, problem.m[i]);
                squares += problem.w[i] * (problem.y[i] - mu) * (problem.y[i] - mu) / v;
            }
            let terms: Vec<f64> = rows.iter().map(|[term, ..]| *term).collect();
            let known = [total(&terms), grad, h, squares];
            assert_same(&usual, &known, what);
            assert_same(&numbers(one_by_one.unwrap()), &known, what);
        }
    };
    let mut without = 0;
    for_all(|problem, what| {
        check(problem, what);
        // The rows that have both, without and with another one in between.
        let eta = problem.eta(&[1.0]);
        let has = |i: &usize| problem.derivs_terms(*i, eta(*i), None).is_some();
        let (mut good, bad): (Vec<usize>, Vec<usize>) = (0..problem.n()).partition(has);
        without += usize::from(good.is_empty());
        check(&only(problem, &good), what);
        if let Some(&bad) = bad.first() {
            good.insert(good.len() / 2, bad);
            check(&only(problem, &good), what);
        }
    });
    assert_eq!(without, 0);
}

#[test]
fn a_row_that_was_refused_does_not_stay_refused() {
    // An outcome of this family has no likelihood where the mean is 0 or less.
    let mut problem = rows(&Family::Gamma, Link::Identity, 700, 1.0, 5);
    problem.limits = false;
    problem.x = DesignRows::owned((0..700).map(|i| f64::from(i % 350) + 1.0).collect(), 700, 1);
    problem.off = (0..700).map(|i| if i < 350 { 1.0 } else { 0.0 }).collect();
    let sum = |b: f64| {
        let b = [b];
        let eta = problem.eta(&b);
        let mut sum = QuadSum::default();
        for i in 0..700 {
            match problem.loglik_term(i, eta(i)) {
                Some(term) => sum.add(term),
                None => return f64::NEG_INFINITY,
            }
        }
        sum.value()
    };
    // At 0 only the second half is refused, far below it all rows are, above it none.
    let mut seen = [0, 0];
    for b in [0.01, 0.0, 0.01, 0.0, 0.0, 0.5, -1e4, 1e-3, 1e-3, 0.0] {
        let known = sum(b);
        assert_same(&[problem.loglik(&[b])], &[known], &format!("{b}"));
        assert_eq!(known.is_finite(), b > 0.0);
        seen[usize::from(b > 0.0)] += 1;
    }
    assert_eq!(seen, [5, 5]);
}

#[test]
fn scores_information_and_statistics_are_those_of_single_rows() {
    for_all(|problem, what| {
        let (n, eta) = (problem.n(), problem.eta(&[1.0]));
        let each = |f: &dyn Fn(usize) -> f64| (0..n).map(f).collect::<Vec<_>>();
        let score = |i| problem.obs_terms(i, eta(i)).map_or(0.0, |(s, ..)| s);
        assert_same(&problem.row_scores(&[1.0]), &each(&score), what);
        let observed = |i| {
            let terms = problem.obs_terms_inner(i, eta(i), true);
            problem.w[i] * terms.map_or(0.0, |(_, w_oim, ..)| w_oim)
        };
        let known = each(&observed);
        assert_same(&problem.observed_weights(&[1.0]), &known, what);
        let known = problem.x.weighted_xtx(&known);
        assert_same(&problem.information(&[1.0], false), &known, what);
        // Again, and after the derivatives, which know it already.
        assert_same(&problem.information(&[1.0], false), &known, what);
        *problem.known.lock().unwrap() = None;
        problem.scaled_derivs(&[1.0], None, None, false);
        assert_same(&problem.information(&[1.0], false), &known, what);
        let expected = each(&|i| problem.w[i] * expected_weight(problem, i, eta(i)));
        let known = problem.x.weighted_xtx(&expected);
        assert_same(&problem.information(&[1.0], true), &known, what);

        let means = each(&|i| problem.limited_mean(i, eta(i)).0);
        let mut sums = [0.0, 0.0];
        for (i, &mu) in means.iter().enumerate() {
            let (w, y, m) = (problem.w[i], problem.y[i], problem.m[i]);
            let deviance = problem.family.deviance(y, mu, m);
            if deviance.is_finite() || y > 0.0 {
                sums[0] += w * deviance;
            }
            sums[1] += w * (y - mu) * (y - mu) / problem.family.variance(mu, m).0;
        }
        let (found, mus) = problem.fit_statistics(&[1.0]);
        assert_same(&mus, &means, what);
        assert_same(&found, &sums, what);

        // Sums hide a wrong row behind one without a number.
        let factor = match problem.family {
            Family::Gaussian | Family::IGaussian => -0.5,
            _ => 1.0,
        };
        let term = |i: usize| one_family_loglik(problem, i, means[i], 0.3);
        for i in (0..n).step_by(7).chain(0..20) {
            let one = only(problem, &[i]);
            let found = one.family_loglik(&[means[i]], 0.3);
            assert_same(&[found], &[factor * term(i)], what);
        }
        let finite: Vec<usize> = (0..n).filter(|&i| term(i).is_finite()).collect();
        let some = only(problem, &finite);
        let sum: f64 = finite.iter().map(|&i| term(i)).sum();
        let means: Vec<f64> = finite.iter().map(|&i| means[i]).collect();
        assert_same(&[some.family_loglik(&means, 0.3)], &[factor * sum], what);
        let mut sum = QuadSum::default();
        for (i, mu) in means.iter().enumerate() {
            sum.add(some.w[i] * some.family.quasi_ll(some.y[i], *mu, some.m[i]));
        }
        assert_same(&[some.total_at(&means)], &[sum.value()], what);
    });
}

#[test]
fn steps_of_irls_are_those_of_single_rows() {
    for_all(|problem, what| {
        let (n, eta) = (problem.n(), problem.eta(&[1.0]));
        let (family, link, m) = (&problem.family, problem.link, &problem.m);
        let each = |f: &dyn Fn(usize) -> f64| (0..n).map(f).collect::<Vec<_>>();
        let raw = each(&|i| link.mu(eta(i), m[i]));
        assert_same(
            &problem.predictors(&raw),
            &each(&|i| link.eta(raw[i], m[i])),
            what,
        );

        // The means before were others.
        let before = each(&|i| clamp_irls_mu(family, raw[n - 1 - i], m[i]).unwrap_or(f64::NAN));
        let (etas, mus, dev, pearson) = problem.irls_pass(&[1.0], &before);
        let clamped = |i: usize| {
            let finite = eta(i).is_finite();
            finite
                .then(|| clamp_irls_mu(family, raw[i], m[i]))
                .flatten()
        };
        let known = |i: usize| if eta(i).is_finite() { eta(i) } else { f64::NAN };
        assert_same(&etas, &each(&known), what);
        assert_same(&mus, &each(&|i| clamped(i).unwrap_or(f64::NAN)), what);
        let mut sums = [0.0, 0.0];
        for (i, mu) in (0..n).filter_map(|i| Some((i, clamped(i)?))) {
            let (w, y) = (problem.w[i], problem.y[i]);
            let d = family.deviance(y, mu, m[i]);
            if d.is_finite() {
                sums[0] += w * d;
            }
            let v = family.variance(before[i], m[i]).0;
            if matches!(family, Family::Gaussian) {
                sums[1] += w * (y - mu) * (y - mu);
            } else if !before[i].is_nan() && v.is_finite() && v != 0.0 {
                sums[1] += w * (y - mu) * (y - mu) / v;
            }
        }
        assert_same(&[dev, pearson], &sums, what);

        let terms = |i: usize| (clamped(i)).and_then(|mu| problem.obs_terms_at(i, eta(i), mu));
        let score = each(&|i| terms(i).map_or(0.0, |(s, ..)| s));
        assert_same(&problem.irls_scores(&[1.0], &mus), &score, what);
        let observed = each(&|i| terms(i).map_or(0.0, |(_, w_oim, _)| problem.w[i] * w_oim));
        assert_same(
            &problem.irls_terms(&[1.0], &mus, Some(false)),
            &observed,
            what,
        );
        let expected = each(&|i| terms(i).map_or(0.0, |(.., w_eim)| problem.w[i] * w_eim));
        assert_same(
            &problem.irls_terms(&[1.0], &mus, Some(true)),
            &expected,
            what,
        );

        // The least-squares step, and what each of its rows adds.
        let mut sums = [0.0; 4];
        for i in 0..n {
            if let Some((wt, z)) = one_working_row(problem, i, etas[i], mus[i]) {
                let x = problem.x.row(i)[0];
                sums[0] += wt * x * x;
                sums[1] += wt * x * z;
                sums[2] += wt;
                sums[3] += problem.w[i];
            }
        }
        let (xx, xz, [wt, w]) = problem.working_sums(&etas, &mus);
        assert_same(&[xx[0], xz[0], wt, w], &sums, what);
        let mut block = GlmBlock::given(problem, &(0..ROWS), &mus);
        block.eta.copy_from_slice(&etas[..ROWS]);
        let [mut wt, mut z, mut own] = [[0.0; ROWS]; 3];
        block.run(Step::Working([&mut wt, &mut z, &mut own]));
        for k in 0..ROWS {
            let one = one_working_row(problem, k, etas[k], mus[k]);
            let (wt_one, z_one) = one.unwrap_or_default();
            let w_one = one.map_or(0.0, |_| problem.w[k]);
            assert_same(&[wt[k], z[k], own[k]], &[wt_one, z_one, w_one], what);
        }

        let mut sum = 0.0;
        for i in 0..n {
            let (new, _) = problem.limited_mean(i, eta(i) - problem.off[i]);
            let square = (problem.y[i] - new).powi(2) / family.variance(before[i], m[i]).0;
            let own = problem.w[i] * square;
            sum += if own.is_finite() { own } else { 0.0 };
        }
        let found = problem.squares_without_offset(&[1.0], &before);
        assert_same(&[found], &[sum], what);
        let index = problem.x.index(&[1.0]);
        let from_offset = each(&|i| index.at(i, problem.off[i]));
        let [found, exponentials] = problem.exponentials(&[1.0]);
        assert_same(&found, &from_offset, what);
        assert_same(&exponentials, &each(&|i| from_offset[i].exp()), what);
    });
}

#[test]
fn threads_and_columns_do_not_change_a_bit() {
    for (seed, family) in families().iter().enumerate() {
        let link = family.default_link();
        let mut next = draws(900 + seed as u64);
        for p in [2, 5, 7, 9] {
            let n = 9_000;
            let one = rows(family, link, n, 1.0, seed as u64);
            let x: Vec<f64> = (0..n * p).map(|_| 0.3 + next()).collect();
            let b: Vec<f64> = (0..p).map(|_| (0.2 + next()) / p as f64).collect();
            let problem = |threads: usize| GlmProblem {
                x: DesignRows::owned(x.clone(), n, p).with_threads(threads),
                p,
                off: one.off.iter().map(|off| 0.1 * off).collect(),
                threads,
                ..only(&one, &(0..n).collect::<Vec<_>>())
            };
            let numbers = |problem: &GlmProblem<'_>| {
                let phi = family.has_dispersion().then_some(0.7);
                let GlmDerivs { ml, pearson } = problem.scaled_derivs(&b, phi, phi, true);
                let ([dev, squares], mus) = problem.fit_statistics(&b);
                let ll = [problem.scaled_loglik(&b, phi), ml.ll, dev, pearson, squares];
                let fitted = [problem.family_loglik(&mus, 0.5), problem.total_at(&mus)];
                let eta = problem.predictors(&mus);
                let (xx, xz, sums) = problem.working_sums(&eta, &mus);
                let h = problem.information(&b, false);
                let old = [problem.squares_without_offset(&b, &mus)];
                let parts = [
                    &ll[..],
                    &fitted,
                    &ml.grad,
                    &ml.neg_h,
                    &h,
                    &xx,
                    &xz,
                    &sums,
                    &old,
                ];
                parts.concat()
            };
            let what = format!("{family:?} with {p} columns");
            let usual = numbers(&problem(1));
            for threads in [2, 5] {
                assert_same(&numbers(&problem(threads)), &usual, &what);
            }
            // Sums over all columns, one row after the other.
            let problem = problem(1);
            let (eta, mut grad) = (problem.eta(&b), vec![0.0; p]);
            let mut row_w = Vec::new();
            for i in 0..n {
                let [_, score, information] = problem.derivs_terms(i, eta(i), None).unwrap();
                problem.x.add_row(i, score, 1.0, &mut grad);
                row_w.push(information);
            }
            let ml = problem.derivs(&b);
            assert_same(&ml.grad, &grad, &what);
            assert_same(&ml.neg_h, &problem.x.weighted_xtx(&row_w), &what);
            let (_, mus) = problem.fit_statistics(&b);
            let etas = problem.predictors(&mus);
            let (mut xx, mut xz) = (vec![0.0; p * p], vec![0.0; p]);
            for i in 0..n {
                if let Some((wt, z)) = one_working_row(&problem, i, etas[i], mus[i]) {
                    problem.x.add_row(i, wt, z, &mut xz);
                    problem.x.add_outer(i, wt, &mut xx, p);
                }
            }
            let found = problem.working_sums(&etas, &mus);
            assert_same(&found.0, &xx, &what);
            assert_same(&found.1, &xz, &what);
        }
    }
}
