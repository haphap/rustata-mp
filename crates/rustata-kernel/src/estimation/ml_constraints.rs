//! `constraints()` of the maximum-likelihood commands, checked black-box against StataNow/SE 19.5.
//!
//! The model is fitted in the parameters that the constraints leave free ([`ConstraintSystem`]), and
//! so are its variance and rank. With constraints Stata posts a Wald test instead of a comparison
//! with the constant-only model, which it does not fit, and `e(Cns)`.

use rustata_mata::opt_core::ConstraintSystem;

use crate::commands::constraints::build_cns_matrix;
use crate::estimation::design_rows::DesignRows;
use crate::estimation::heavy_math::maximize_damped;
use crate::estimation::ml::{constraint_system, free_beside_others};
use crate::estimation::ml_common::{
    MlDerivs, MlFit, MlProblem, abbrev, chi2_tail, invert_sym, maximize, opg_variance, put,
    sym_invsym_pivoted, wald_invsym,
};
use crate::estimation::product_factor::reject_blocks;
use crate::estimation::result::EstimationResult;
use crate::estimation::sample::WeightKind;
use crate::session::{SessionError, StataMatrix, StataSession};

/// A model with constraints, over its estimated columns.
pub(crate) struct Restricted {
    pub(super) system: ConstraintSystem,
    /// `e(Cns)`
    pub(super) cns: Option<StataMatrix>,
}

/// The likelihood as a function of the free parameters.
struct Reduced<'a> {
    problem: &'a dyn MlProblem,
    system: &'a ConstraintSystem,
}

impl MlProblem for Reduced<'_> {
    fn dim(&self) -> usize {
        self.system.q
    }

    fn has_probabilities(&self) -> bool {
        self.problem.has_probabilities()
    }

    fn loglik(&self, free: &[f64]) -> f64 {
        self.problem.loglik(&self.system.expand(free))
    }

    fn derivs(&self, free: &[f64]) -> MlDerivs {
        let full = self.problem.derivs(&self.system.expand(free));
        MlDerivs {
            ll: full.ll,
            grad: self.system.project_grad(&full.grad),
            neg_h: self.system.project_sym(&full.neg_h),
        }
    }
}

/// Reads the option `name(arg)` if it is `constraints()`.
pub(crate) fn is_constraints(
    name: &str,
    arg: Option<&str>,
    list: &mut Option<String>,
) -> Result<bool, SessionError> {
    let Some(arg) = arg.filter(|_| abbrev(name, "constraints", 5)) else {
        return Ok(false);
    };
    if list.replace(arg.to_string()).is_some() {
        let text = "option constraints() not allowed twice";
        return Err(SessionError::runtime(198, text));
    }
    Ok(true)
}

impl Restricted {
    /// What `constraints(list)` asks of the model `cmd` with the columns `stripes`, of which `kept`
    /// are estimated; `None` if the model is fitted and tested as without constraints.
    pub(crate) fn read(
        session: &mut StataSession,
        cmd: &str,
        list: Option<&str>,
        stripes: &[(String, String)],
        kept: &[usize],
    ) -> Result<Option<Self>, SessionError> {
        let Some(list) = list else {
            return Ok(None);
        };
        // The notes below are printed once.
        reject_blocks();
        // Black-box Stata 19.5: the others have the option since version 11
        let is_new = !matches!(cmd, "poisson" | "nbreg" | "cnsreg");
        if is_new && session.version_num() < 11.0 {
            return Err(SessionError::option_not_allowed("constraints()"));
        }
        // Black-box Stata 19.5: before version 15 a constraint names `/cut1` as `[cut1]_cons`
        let is_old = session.version_num() < 15.0 || session.user_version_num() < 15.0;
        let old_name = |stripe: &(String, String)| match &stripe.0[..] {
            "/" if is_old => (stripe.1.clone(), "_cons".to_string()),
            _ => stripe.clone(),
        };
        let names: Vec<(String, String)> = stripes.iter().map(old_name).collect();
        let (cns, notes) = build_cns_matrix(session, list, &names)?;
        if session.output_enabled() {
            for note in &notes {
                session.write_output_line(note);
            }
        }
        let mut cns = cns.map(|(cns, _)| cns);
        if let Some(cns) = &mut cns {
            cns.col_stripes[..stripes.len()].clone_from_slice(stripes);
        }
        // Where no constraint applies, one that is not defined still changes the model test
        let undefined = notes.iter().any(|note| note.ends_with("not found)"));
        if cns.is_none() && !undefined && (notes.is_empty() || cmd != "poisson") {
            return Ok(None);
        }
        let system = match &mut cns {
            None => ConstraintSystem::from_cns_matrix(&[], 0, kept.len())
                .map_err(|e| SessionError::runtime(412, e))?,
            Some(cns) => {
                let full = constraint_system(cns)?;
                let q = full.q;
                let rows = kept.iter().flat_map(|&c| &full.t_mat[c * q..(c + 1) * q]);
                ConstraintSystem {
                    k: kept.len(),
                    q,
                    b_part: kept.iter().map(|&c| full.b_part[c]).collect(),
                    t_mat: rows.copied().collect(),
                }
            }
        };
        if system.q == 0 {
            let form = "constraints() on every parameter";
            return Err(SessionError::not_implemented(form));
        }
        Ok(Some(Self { system, cns }))
    }

    /// The fit from `start`, with derivatives by all parameters. `concave` picks the maximizer.
    pub(crate) fn maximize(
        &self,
        problem: &dyn MlProblem,
        start: &[f64],
        concave: bool,
        max_iter: usize,
        cancel: &crate::session::CancelToken,
    ) -> Result<MlFit, SessionError> {
        let system = &self.system;
        let reduced = Reduced { problem, system };
        let start = system.project_point(start);
        let fit = if concave {
            maximize(&reduced, start, max_iter, cancel)?
        } else {
            maximize_damped(&reduced, start, max_iter, cancel)?
        };
        let b = system.expand(&fit.b);
        let derivs = problem.derivs(&b);
        Ok(MlFit { b, derivs, ..fit })
    }

    /// The variance by all parameters, from the negative Hessian by all parameters.
    pub(crate) fn inverse(&self, neg_h: &[f64]) -> Result<Vec<f64>, SessionError> {
        self.lifted(invert_sym(&self.system.project_sym(neg_h), self.system.q))
    }

    /// The variance from the products of the scores.
    pub(crate) fn opg_variance(
        &self,
        scores: &DesignRows<'_>,
        w: &[f64],
        kind: Option<WeightKind>,
    ) -> Result<Vec<f64>, SessionError> {
        let ConstraintSystem { k, q, t_mat, .. } = &self.system;
        let mut reduced = vec![0.0; w.len() * q];
        for free in 0..*q {
            let direction: Vec<f64> = (0..*k).map(|j| t_mat[j * q + free]).collect();
            let score = scores.dots(&direction);
            for (i, row) in reduced.chunks_mut(*q).enumerate() {
                row[free] = score(i);
            }
        }
        let reduced = DesignRows::all(&reduced, w.len(), *q);
        self.lifted(opg_variance(*q, &reduced, w, kind))
    }

    /// Takes column `j` out of the variance, as one that does not vary, if no constraint names it.
    pub(crate) fn hold(&mut self, j: usize) {
        let ConstraintSystem { q, t_mat, .. } = &mut self.system;
        let free = t_mat[j * *q..(j + 1) * *q].iter().position(|t| *t == 1.0);
        if let Some(free) = free {
            let mut at = 0..t_mat.len();
            t_mat.retain(|_| at.next().is_some_and(|at| at % *q != free));
            *q -= 1;
        }
    }

    fn lifted(&self, v: Option<Vec<f64>>) -> Result<Vec<f64>, SessionError> {
        let v =
            v.ok_or_else(|| SessionError::runtime(430, "Hessian is not negative semidefinite"))?;
        Ok(self.system.lift_sym(&v))
    }

    /// The Wald statistic for all coefficients `tested`, and its degrees of freedom. If the constraints
    /// rule out that they are zero, it depends on which of them is left out: the one that varies least.
    /// Black-box Stata 19.5: if two vary equally, as `x1` and `x2` under `x1 = x2 + 1`, rounding errors
    /// decide (the order of the rows changes the statistic), and it is missing here.
    pub(super) fn model_test(
        &self,
        session: &mut StataSession,
        b: &[f64],
        v: &[f64],
        tested: &[usize],
    ) -> (f64, usize) {
        // Of two that vary equally, the last one in this order stays
        let test =
            |order: &[usize]| wald_invsym(b, v, b.len(), &free_beside_others(v, b.len(), order));
        let (chi2, df) = test(tested);
        // A coefficient without a constraint is a direction of its own
        let mut rows = self.system.t_mat.chunks(self.system.q.max(1)).enumerate();
        let is_arbitrary = rows.any(|(j, row)| {
            let mut order = tested.to_vec();
            order.sort_by_key(|&other| other == j);
            tested.contains(&j) && !row.contains(&1.0) && {
                let other = test(&order).0;
                (chi2 - other).abs() > 1e-6 * chi2.max(other).max(1e-6)
            }
        });
        if !is_arbitrary {
            return (chi2, df);
        }
        if session.output_enabled() {
            let note =
                "(note: no model test, with these constraints it depends on rounding errors)";
            session.write_output_line(note);
        }
        (f64::NAN, df)
    }

    /// Changes what a fit without constraints posts to what Stata posts with them. `b` and `v` are
    /// those of the estimated columns, and the model test is that of the columns `tested`.
    pub(crate) fn post(
        self,
        session: &mut StataSession,
        result: &mut EstimationResult,
        (b, v): (&[f64], &[f64]),
        tested: &[usize],
    ) {
        let (_, rank) = sym_invsym_pivoted(&self.system.project_sym(v), self.system.q);
        let (chi2, df) = self.model_test(session, b, v, tested);
        let scalars = &mut result.scalars;
        for name in ["ll_0", "rank0", "ll_c", "chi2_c", "r2_p"] {
            scalars.remove(name);
        }
        if matches!(result.cmd.as_str(), "poisson" | "nbreg") {
            put(scalars, "r2_p", f64::NAN);
        }
        put(scalars, "rank", rank as f64);
        put(scalars, "df_m", df as f64);
        put(scalars, "chi2", chi2);
        put(scalars, "p", chi2_tail(df as f64, chi2));
        result.macros.remove("chi2_ct");
        result.macros.insert("chi2type".into(), "Wald".into());
        if let Some(cns) = self.cns {
            result.extra_matrices.insert("Cns".into(), cns);
        }
    }
}
