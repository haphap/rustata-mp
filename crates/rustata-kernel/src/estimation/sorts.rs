//! The sorts inside Stata's estimation commands and tests. They only move the random numbers
//! behind `sort`, see [`crate::session::inner_sorts`].
//!
//! Black-box Stata 19.5: measured with about 200 commands on eight versions of one panel (sorted,
//! declared, with gaps, in random order, small), and many of them on 130 smaller data sets.

mod panels;

use std::cell::OnceCell;

use super::bootstrap::find_top_level;
use crate::commands::wrangle::cell_is_missing_at;
use crate::commands::{
    SelectedRows, eval_row_selection, extract_if_in, parse_options, resolve_varlist, split_options,
};
use crate::dataset::{ColumnData, StataDataset, StataNum};
use crate::session::inner_sorts::{Question, Run, remembered};
use crate::session::{StataScalar, StataSession};

/// What `command`, which just ended well, has sorted. `rest` is the text behind its name.
pub(crate) fn count_sorts_of_command(session: &StataSession, command: &str, rest: &str) {
    // Without a list of variables, old results are shown again.
    let after = |count: &dyn Fn(&After<'_>)| {
        if !split_options(rest).0.trim().is_empty() {
            count(&After::new(session));
        }
    };
    match command {
        "reg" | "regr" | "regre" | "regres" | "regress" | "_regress" => {
            after(&|_| count_sorts_of_regress(session));
        }
        "areg" => after(&|done| done.areg()),
        "reghdfe" | "ppmlhdfe" => after(&|done| done.hdfe(true)),
        "ivreg2" => after(&|done| done.ivreg2(rest)),
        "ivreghdfe" => after(&|done| {
            done.hdfe(false);
            done.ivreg2(rest);
        }),
        "logi" | "logit" | "logistic" | "prob" | "probi" | "probit" | "olo" | "olog" | "ologi"
        | "ologit" | "opr" | "opro" | "oprob" | "oprobi" | "oprobit" | "mlog" | "mlogi"
        | "mlogit" | "poisson" | "glm" | "cloglog" => after(&|done| {
            if !done.jackknife() && done.cluster().is_some() {
                done.skip(done.sample_size());
            }
        }),
        "tob" | "tobi" | "tobit" => after(&|done| done.tobit()),
        "ivprobit" => after(&|done| {
            if done.text("method").is_none_or(|method| method == "ml") {
                done.skip(84);
                done.skip(done.cluster().map_or(0, |_| done.sample_size()));
            }
        }),
        "nl" => after(&|done| {
            let k = done.coefficients().len();
            done.skip(if k < 2 { 125 } else { 2 * k * k + 58 * k + 56 });
            done.declare_again();
            done.skip(done.cluster().map_or(0, |_| done.sample_size()));
        }),
        "teffects" => after(&|done| {
            done.sort(done.column("tvar"));
            if done.text("subcmd") == Some("psmatch") {
                done.skip(done.rows());
            }
        }),
        "gmm" => after(&|done| done.gmm()),
        "ivregress" => after(&|done| match done.cluster() {
            Some(cluster) if done.text("estimator") == Some("gmm") => {
                session.inner_sort(&[cluster]);
            }
            Some(_) => done.skip(done.sample_size()),
            None => {}
        }),
        "nbreg" | "intreg" | "biprobit" | "heckman" | "streg" => after(&|done| done.likelihood()),
        "qreg" => after(&|done| done.skip(done.rows() + 6 * (done.sample_size() / 2))),
        "clog" | "clogi" | "clogit" => after(&|done| {
            done.clogit(rest);
        }),
        "mixed" | "xtmixed" | "melogit" => after(&|done| done.levels()),
        "stcox" => after(&|done| {
            done.skip(done.sample_size());
            done.value_sort(done.cluster(), 0);
        }),
        // The options stand before the colon.
        "svy" if rest.contains(':') => After::new(session).svy(),
        "svy" => after(&|done| done.svy()),
        "jackknife" | "jknife" if rest.contains(':') => {
            After::new(session).jackknife();
        }
        "permute" => session.skip_sort(2),
        "simulate" | "simul" => {
            let head = &rest[..find_top_level(rest, ':').unwrap_or(rest.len())];
            let progress = shows_progress(split_options(head).1);
            session.skip_sort(if progress { 2 } else { 0 });
        }
        "pred" | "predi" | "predic" | "predict" => After::new(session).predict(rest),
        "estat" => After::new(session).estat(rest),
        "vif" => After::new(session).vif(),
        "lroc" | "lsens" => session.skip_sort(2 * session.dataset().n_obs()),
        "avplot" => session.skip_sort(session.dataset().n_obs()),
        "avplots" => {
            let names = After::new(session).coefficients();
            let slopes = names.iter().filter(|name| *name != "_cons").count();
            session.skip_sort(slopes * session.dataset().n_obs());
        }
        "sts" => After::new(session).survivor_function(rest),
        "xttest0" => After::new(session).declare_again(),
        _ if command.starts_with("xtdes") => {
            session.skip_sort(2 * session.dataset().n_obs());
            After::new(session).declare_again();
        }
        "swilk" | "sfrancia" | "sktest" => after(&|done| done.normality(command, rest)),
        "kwallis" => after(&|done| done.skip(6 * done.rows())),
        "ksmirnov" => after(&|done| done.ksmirnov(rest)),
        "spearman" => after(&|done| done.spearman(rest)),
        "median" => after(&|done| done.median(rest)),
        "xtsum" => After::new(session).sort(After::new(session).panel()),
        // They count their own sorts, whatever model was fitted before.
        "xtset" | "xtile" => {}
        _ if command.starts_with("xt") => after(&|done| done.panel_model(command, rest)),
        _ => {}
    }
}

/// Whether a command that repeats another one shows a dot or more for each time, by its options.
pub(crate) fn shows_progress(options: &str) -> bool {
    let options = parse_options(options).unwrap_or_default();
    let is_short = |name: &str, full: &str, least| name.len() >= least && full.starts_with(name);
    let without_dots = options.iter().any(|o| match &o.arg {
        Some(every) => o.name == "dots" && every.trim() == "0",
        None => o.name == "nodots",
    });
    let shows_more = |name: &str| is_short(name, "noisily", 3) || is_short(name, "trace", 2);
    !without_dots || options.iter().any(|o| shows_more(&o.name))
}

/// What `xtset` without variables sorts. `ordered`: when the panels are in order already.
pub(crate) fn count_declaration(session: &StataSession, ordered: bool) {
    let done = After::new(session);
    match done.panel() {
        Some(panel) if ordered && done.panels_are_balanced(panel) => done.skip(done.rows()),
        _ if ordered => {}
        _ => done.declare_again(),
    }
}

/// What `regress`, which just fitted a model, has sorted.
pub(crate) fn count_sorts_of_regress(session: &StataSession) {
    let done = After::new(session);
    if !done.jackknife() {
        done.value_sort(done.cluster(), 0);
    }
}

/// What a command that just ended leaves behind.
struct After<'a> {
    session: &'a StataSession,
    sample: OnceCell<Vec<usize>>,
}

impl<'a> After<'a> {
    fn new(session: &'a StataSession) -> Self {
        Self {
            session,
            sample: OnceCell::new(),
        }
    }

    fn data(&self) -> &'a StataDataset {
        self.session.dataset()
    }

    fn rows(&self) -> usize {
        self.data().n_obs()
    }

    /// Numbers for a sort of `rows` rows.
    fn skip(&self, rows: usize) {
        self.session.skip_sort(rows);
    }

    fn text(&self, name: &str) -> Option<&'a str> {
        self.session.e_returns().get_macro(name)
    }

    fn number(&self, name: &str) -> Option<f64> {
        match self.session.e_returns().get_scalar(name)? {
            StataScalar::Float(value) => Some(*value),
            _ => None,
        }
    }

    /// The variable that a stored name says.
    fn column(&self, name: &str) -> Option<usize> {
        self.data().variable_index(self.text(name)?)
    }

    fn columns(&self, names: &str) -> Vec<usize> {
        let names = names.split_whitespace();
        names
            .filter_map(|name| self.data().variable_index(name))
            .collect()
    }

    fn cluster(&self) -> Option<usize> {
        self.column("clustvar")
    }

    /// The declared panel variable.
    fn panel(&self) -> Option<usize> {
        self.data().variable_index(self.data().ts_panel()?)
    }

    fn time(&self) -> Option<usize> {
        self.data().variable_index(self.data().ts_var()?)
    }

    /// The rows of the estimation sample.
    fn sample(&self) -> &[usize] {
        self.sample.get_or_init(|| self.sample_rows().collect())
    }

    /// [`Self::sample`] for one walk over the rows.
    fn sample_rows(&self) -> SelectedRows<'_> {
        if let Some(rows) = self.session.deferred_esample_rows() {
            return SelectedRows::List(rows.iter());
        }
        match self.session.e_sample() {
            Some(sample) => SelectedRows::Flags(sample, 0),
            None => SelectedRows::Span(0..self.rows()),
        }
    }

    fn sample_size(&self) -> usize {
        // So many flags are counted in one byte, which is much faster.
        const BLOCK: usize = 255;
        if let Some(sample) = self.sample.get() {
            return sample.len();
        }
        match self.sample_rows() {
            SelectedRows::Flags(sample, _) => {
                let count = |flags: &[bool]| flags.iter().fold(0, |n: u8, &on| n + u8::from(on));
                sample
                    .chunks(BLOCK)
                    .map(|flags| usize::from(count(flags)))
                    .sum()
            }
            rows => rows.count(),
        }
    }

    fn sort(&self, key: Option<usize>) {
        if let Some(key) = key {
            self.session.inner_sort(&[key]);
        }
    }

    /// The course of the rows of the sample.
    #[inline]
    fn run_of(&self, compare: impl Fn(usize, usize) -> std::cmp::Ordering) -> Run {
        Run::by(self.sample_rows(), |a, b| compare(*a, *b))
    }

    /// A sort of the values of a variable in the sample, `less` of them.
    fn value_sort(&self, key: Option<usize>, less: usize) {
        let Some(key) = key else {
            return;
        };
        let run = match self.data().variables()[key].data() {
            ColumnData::Long(cells) => self.run_of(|a, b| cells[a].cmp_stata(cells[b])),
            ColumnData::Float(cells) => self.run_of(|a, b| cells[a].cmp_stata(cells[b])),
            ColumnData::Double(cells) => self.run_of(|a, b| cells[a].cmp_stata(cells[b])),
            column => self.run_of(|a, b| column.cmp_rows(a, b)),
        };
        if !run.rises && !run.falls {
            self.skip(run.count.saturating_sub(less) / 2);
        }
    }

    /// Whether the errors are those of the jackknife; it puts the sample in front, in the order of
    /// the clusters.
    fn jackknife(&self) -> bool {
        let is_jackknife = self.text("vce") == Some("jackknife");
        if is_jackknife {
            let cluster = self.cluster().or_else(|| self.column("cluster"));
            let names: Vec<String> = cluster
                .map(|at| self.data().variables()[at].name.clone())
                .into_iter()
                .collect();
            let by_cluster = || {
                let kept = self.sample_rows();
                self.session.inner_sort_of_rows(self.rows(), kept, &names);
            };
            by_cluster();
            // The second sort restores a declared order.
            if !self.data().sort_keys().is_empty() {
                by_cluster();
            }
            // `jackknife, nodots: regress y x` or `regress y x, vce(jackknife, nodots)`
            let line = self.text("cmdline").unwrap_or_default();
            let head = &line[..find_top_level(line, ':').unwrap_or(line.len())];
            let options = split_options(head).1;
            let vce = parse_options(options).unwrap_or_default().into_iter();
            let vce = vce.filter(|o| o.name == "vce").find_map(|o| o.arg);
            if shows_progress(vce.as_deref().map_or(options, |vce| split_options(vce).1)) {
                self.skip(4);
            }
        }
        is_jackknife
    }

    /// The names of the coefficients.
    fn coefficients(&self) -> Vec<String> {
        let b = self.session.e_returns().get_matrix("b");
        b.map_or_else(Vec::new, |b| {
            b.col_stripes.iter().map(|(_, name)| name.clone()).collect()
        })
    }

    /// `tobit` sorts the names and levels of its terms, and the rows for each factor variable.
    fn tobit(&self) {
        let names = self.coefficients();
        let names = names.iter().map(String::as_str);
        let names =
            names.filter(|name| *name != "_cons" && !name.contains("(") && *name != "sigma");
        let is_level = |part: &str| part.starts_with(|c: char| c.is_ascii_digit());
        let (levels, slopes): (Vec<&str>, Vec<&str>) =
            names.partition(|name| name.split('#').any(is_level));
        let term = |name: &str| -> Vec<String> {
            let parts = name.split('#');
            let parts = parts.map(|part| part.rsplit('.').next().unwrap_or(part).to_string());
            parts.collect()
        };
        let mut terms: Vec<Vec<String>> = levels.iter().map(|name| term(name)).collect();
        terms.sort_unstable();
        terms.dedup();
        let mut factors = terms.concat();
        factors.sort_unstable();
        factors.dedup();
        self.skip(366 + slopes.len() * if terms.is_empty() { 66 } else { 67 });
        self.skip(45 * terms.len() + 25 * levels.len());
        self.skip(factors.len() * self.rows());
        self.skip(self.cluster().map_or(0, |_| self.sample_size()));
    }

    fn predict(&self, rest: &str) {
        let options = parse_options(split_options(rest).1).unwrap_or_default();
        let has = |names: &[&str]| options.iter().any(|o| names.contains(&o.name.as_str()));
        let is_residual = |o: &str| "residuals".starts_with(o) || "dresiduals".starts_with(o);
        match self.text("cmd") {
            Some("areg") if has(&["xbd"]) || options.iter().any(|o| is_residual(&o.name)) => {
                self.predict_effects();
            }
            Some("xtreg") if has(&["u", "e", "xbu"]) => self.declare_again(),
            Some("cox" | "stcox" | "stcox_fvl" | "cox_fvl") if !has(&["xb", "hr", "stdp"]) => {
                self.skip(self.rows());
            }
            _ => {}
        }
    }

    /// `predict, d` after `areg`: by panel and time if they are declared, by the absorbed effect,
    /// and by panel and time again.
    fn predict_effects(&self) {
        self.declare_again();
        let Some(absorbed) = self.column("absvar") else {
            return;
        };
        let all = self.sample_size() == self.rows();
        match self.panel().zip(self.time()) {
            Some((panel, time)) => {
                if !all || !(self.session).in_order_after(&[panel, time], &[absorbed]) {
                    self.skip(2 * self.rows());
                }
                if self.panels_are_balanced(panel) {
                    self.skip(self.rows());
                }
            }
            None => {
                let mut kept = vec![false; self.rows()];
                self.sample_rows().for_each(|row| kept[row] = true);
                self.session.inner_sort_of_sample(&kept, &[absorbed]);
            }
        }
    }

    fn estat(&self, rest: &str) {
        let word = rest.split([' ', ',']).find(|word| !word.is_empty());
        match (word.unwrap_or_default(), self.text("cmd")) {
            ("vif", _) => self.vif(),
            ("gof", Some("logit" | "logistic" | "probit")) => self.skip(self.rows()),
            (word, _) if word.len() >= 3 && "phtest".starts_with(word) => {
                let options = parse_options(split_options(rest).1).unwrap_or_default();
                let detail = options.iter().any(|o| "detail".starts_with(&o.name));
                self.skip(if detail { 2 } else { 1 } * self.rows());
            }
            _ => {}
        }
    }

    /// Two sorts, and one more if the factors were not found in the order in which they are shown.
    fn vif(&self) {
        let names = self.coefficients();
        if names.iter().any(|name| name.contains('.')) {
            return;
        }
        let names = names.iter().filter(|name| *name != "_cons");
        let shown = (1..).map_while(|k| self.session.r_returns().get_macro(&format!("name_{k}")));
        let in_order = names.map(String::as_str).eq(shown);
        self.skip(if in_order { 2 } else { 3 } * self.rows());
    }

    /// `sts list`, `sts generate` and `sts test`.
    fn survivor_function(&self, rest: &str) {
        let (main, _) = split_options(rest);
        let mut words = main.split_whitespace();
        match words.next().unwrap_or_default() {
            "list" | "l" | "li" | "lis" => self.sort(self.data().variable_index("_t")),
            word if word.starts_with('g') && !word.starts_with("gr") => {
                (0..3).for_each(|_| self.sort(self.data().variable_index("_t")));
            }
            "test" | "t" | "te" | "tes" => {
                let by = self.columns(&words.collect::<Vec<_>>().join(" "));
                self.session.inner_sort(&by);
                self.skip(2 * self.rows());
            }
            _ => {}
        }
    }

    fn normality(&self, command: &str, rest: &str) {
        let Ok((main, if_expr, in_range)) = extract_if_in(split_options(rest).0) else {
            return;
        };
        let rows = eval_row_selection(self.session, if_expr.as_deref(), in_range.as_ref());
        let names = resolve_varlist(self.data(), &main, false);
        let (Ok(rows), Ok(names)) = (rows, names) else {
            return;
        };
        for name in &names {
            if command != "sktest" {
                let name = std::slice::from_ref(name);
                (self.session).inner_sort_of_rows(self.rows(), rows.rows(), name);
            } else if let Some(variable) = self.data().variable(name) {
                self.session.inner_number_sort(variable.data(), &rows);
            }
        }
    }

    fn areg(&self) {
        let absorbed = self.column("absvar");
        match self.cluster().filter(|_| self.cluster() != absorbed) {
            None => self.value_sort(absorbed, 1),
            Some(cluster) => {
                let column = self.data().variables()[cluster].data();
                if column.storage_type().is_string() {
                    self.sort(Some(cluster));
                }
            }
        }
    }

    /// Estimators that search with `ml` sort 50 numbers. These two distributions of `streg` start
    /// without a search.
    fn likelihood(&self) {
        if self.text("method").is_some_and(|m| m != "ml") {
            return;
        }
        if self.cluster().is_some() {
            self.skip(self.sample_size());
        }
        if !matches!(self.text("cmd"), Some("ereg" | "gompertz")) {
            self.session.skip_search();
        }
    }

    /// Multilevel models sort by the groups of each level.
    fn levels(&self) {
        let levels = self.columns(self.text("ivars").unwrap_or_default());
        if self.text("cmd2") == Some("melogit") {
            self.skip(384);
            (0..4).for_each(|_| self.session.inner_sort(&levels));
        } else if !levels.is_empty() {
            let (mut all, mut outer_levels) = (6, 4);
            if let Some(cluster) = self.cluster() {
                (all, outer_levels) = (13, 8);
                (0..2).for_each(|_| self.session.inner_sort(&[cluster]));
                let clusters = self.data().group_rows_sorted(&[cluster], self.sample());
                self.skip(clusters.len());
            }
            (0..all).for_each(|_| self.session.inner_sort(&levels));
            for outer in 1..levels.len() {
                (0..outer_levels).for_each(|_| self.session.inner_sort(&levels[..outer]));
            }
        }
    }

    fn svy(&self) {
        match self.text("cmd") {
            Some("mean" | "total" | "proportion" | "ratio") => self.sort(self.column("su1")),
            Some("tabulate") => {
                let alone = self.number("N_psu").is_some_and(|units| units < 2.0);
                self.skip(if alone { 1 } else { 2 } * self.sample_size());
            }
            _ => self.skip(self.sample_size()),
        }
    }

    /// `xtset` without variables: by panel and time, and by time if all panels have as many rows.
    fn declare_again(&self) {
        let Some(time) = self.time() else {
            return;
        };
        let Some(panel) = self.panel() else {
            return self.sort(Some(time));
        };
        self.session.inner_sort(&[panel, time]);
        if self.panels_are_balanced(panel) {
            self.skip(self.rows());
        }
    }

    /// Whether all panels have the same number of rows, and each row has a time.
    fn panels_are_balanced(&self, panel: usize) -> bool {
        let data = self.data();
        let time = data.ts_var().and_then(|name| data.variable_index(name));
        let look = || {
            let time = time.map(|at| data.variables()[at].data());
            if time.is_some_and(|time| (0..self.rows()).any(|row| cell_is_missing_at(time, row))) {
                return 0;
            }
            let threads = self.session.processors();
            let panels = data.group_all_rows_sorted_with_threads(&[panel], threads);
            let mut sizes = panels.iter().map(<[usize]>::len);
            let first = sizes.next().unwrap_or(0);
            usize::from(panels.len() > 1 && first > 1 && sizes.all(|size| size == first))
        };
        let columns: Vec<usize> = [Some(panel), time].into_iter().flatten().collect();
        remembered(data, Question::Balanced, &columns, look) != 0
    }

    /// The names of the declared order of the data start with `first` and `second`.
    fn is_declared_sorted(&self, names: &[&str]) -> bool {
        let order = self.data().sort_keys();
        order.len() >= names.len() && order.iter().zip(names).all(|(a, b)| a == b)
    }

    /// `reghdfe` sorts for each pair of absorbed effects that are not nested in a cluster, to count
    /// the parts that hang together, and, with `with_clusters`, for each combination of several
    /// cluster variables. Texts become numbers with a sort of their values.
    fn hdfe(&self, with_clusters: bool) {
        let absorbed = self.text("absvars").unwrap_or_default();
        let clusters: Vec<&str> = self
            .text("clustvar")
            .unwrap_or_default()
            .split_whitespace()
            .collect();
        // Slopes alone (`firm#c.year`) are no effects with levels.
        let effects = absorbed
            .split_whitespace()
            .filter(|term| *term != "_cons" && (!term.contains("c.") || term.contains("##")));
        let effects: Vec<Vec<&str>> = effects.map(effect_names).collect();

        let mut names: Vec<&str> = effects.concat();
        names.extend(&clusters);
        names.sort_unstable();
        names.dedup();
        for index in self.columns(&names.join(" ")) {
            if self.data().variables()[index].storage_type().is_string() {
                let levels = self.data().group_rows_sorted(&[index], self.sample()).len();
                self.skip(if levels > 1 { levels } else { 0 });
            }
        }

        let free: Vec<&Vec<&str>> = if effects.len() > 1 {
            let is_free = |effect: &&Vec<&str>| !self.is_nested(effect, &clusters);
            effects.iter().filter(is_free).collect()
        } else {
            Vec::new()
        };
        for (k, first) in free.iter().enumerate() {
            for second in &free[k + 1..] {
                if !self.is_declared_sorted(&[first.as_slice(), second.as_slice()].concat()) {
                    self.skip(self.sample_size());
                }
            }
        }
        if with_clusters {
            for chosen in 1_usize..1 << clusters.len().min(10) {
                let chosen: Vec<&str> = (0..clusters.len())
                    .filter(|k| chosen >> k & 1 == 1)
                    .map(|k| clusters[k])
                    .collect();
                if chosen.len() > 1 && !self.is_declared_sorted(&chosen) {
                    self.skip(self.sample_size());
                }
            }
        }
    }

    /// Whether each level of an absorbed effect lies in one cluster.
    fn is_nested(&self, effect: &[&str], clusters: &[&str]) -> bool {
        if clusters.iter().any(|cluster| effect.contains(cluster)) {
            return true;
        }
        let nested = self.session.e_returns().get_scalar("df_a_nested");
        if nested.is_none_or(|levels| matches!(levels, StataScalar::Float(0.0))) {
            return false;
        }
        let effect = self.columns(&effect.join(" "));
        let clusters = self.columns(&clusters.join(" "));
        let is_so_in = |rows: &[usize]| {
            let threads = self.session.processors();
            let levels = (self.data()).group_rows_sorted_with_threads(&effect, rows, threads);
            clusters.iter().any(|&cluster| {
                let cluster = self.data().variables()[cluster].data();
                let same =
                    |rows: &[usize]| rows.iter().all(|&r| cluster.cmp_rows(rows[0], r).is_eq());
                levels.iter().all(same)
            })
        };
        // A level in several clusters mostly shows among the first rows, and it is one in all rows.
        const FIRST_ROWS: usize = 1 << 14;
        let first: Vec<usize> = self.sample_rows().take(FIRST_ROWS).collect();
        is_so_in(&first) && (first.len() < FIRST_ROWS || is_so_in(self.sample()))
    }

    /// Whether data in the declared order have to be sorted by `keys`. Only with declared times.
    fn declared_order_differs(&self, keys: &[usize]) -> bool {
        self.time().is_some() && !self.session.in_order_after(&self.declared(), keys)
    }

    /// `xtset` in the middle of a command that has sorted the data, `differs`: in another order.
    /// After that the data are in the declared order.
    fn declare_after(&self, differs: bool) {
        if differs && self.session.rows_rise(&self.declared()) {
            self.skip(self.rows());
        }
        self.declare_again();
    }

    /// The declared panel and time variables.
    fn declared(&self) -> Vec<usize> {
        [self.panel(), self.time()].into_iter().flatten().collect()
    }

    /// Whether panels are declared that have the same number of rows.
    fn declared_panels_are_balanced(&self) -> bool {
        let panel = self.panel();
        panel.is_some_and(|panel| self.panels_are_balanced(panel))
    }

    /// By the clusters, and before and after that the data are declared again.
    fn gmm(&self) {
        let clusters: Vec<usize> = self.cluster().into_iter().collect();
        if self.time().is_none() {
            let Some(panel) = self.panel() else {
                return self.session.inner_sort(&clusters);
            };
            let sorted = self.session.rows_rise(&[panel]);
            if !self.session.in_order_after(&[panel], &clusters) {
                self.skip(if sorted { 2 } else { 3 } * self.rows());
            } else if !sorted {
                self.skip(2 * self.rows());
            }
            return;
        }
        self.declare_again();
        if self.declared_panels_are_balanced() {
            self.skip((1 + clusters.len()) * self.rows());
        }
        if self.declared_order_differs(&clusters) {
            self.skip(3 * self.rows());
        }
    }

    /// `ivreg2` sorts by the clusters for the errors, declares the data again, and, with
    /// instrumented variables, sorts by the clusters for the tests of the instruments.
    fn ivreg2(&self, rest: &str) {
        let clusters = self.columns(self.text("clustvar").unwrap_or_default());
        let instrumented = self.text("instd").is_some_and(|names| !names.is_empty());
        let rows = self.rows();
        let all = self.sample_size() == rows;
        let by_clusters = || self.session.inner_sort(&clusters);
        match clusters.as_slice() {
            [] if instrumented && self.text("vce").is_none_or(str::is_empty) => self.skip(2),
            [] => {}
            [_] if instrumented && !all => {
                self.skip(3 * rows);
                by_clusters();
            }
            [_] => (0..2).for_each(|_| by_clusters()),
            _ if instrumented && !all => self.skip(10 * rows),
            [first, second, ..] => {
                self.sort(Some(*first));
                self.sort(Some(*second));
                self.skip(2 * rows);
                if instrumented {
                    by_clusters();
                    if self.time().is_none() {
                        by_clusters();
                    }
                }
            }
        }
        // Two clusters put the rows that are left out in front.
        let differs = self.declared_order_differs(&clusters)
            || self.time().is_some() && !all && clusters.len() > 1;
        self.declare_after(differs);
        if !instrumented {
            return;
        }
        let mut sorts = 0;
        if differs {
            let moves = |&cluster: &usize| self.declared_order_differs(&[cluster]);
            sorts += match clusters.len() {
                _ if !all => 2,
                1 => 4,
                _ if clusters.iter().all(moves) => 7,
                _ => 5,
            };
        }
        let first_stage = ["first", "ffirst", "savefirst"];
        if self.time().is_some() && first_stage.iter().any(|name| has_option(rest, name)) {
            let balanced = self.declared_panels_are_balanced();
            sorts += 2 * usize::from(balanced) + 2 * usize::from(differs);
        }
        self.skip(sorts * rows);
    }

    /// By the groups (or the value, against a distribution) and, for two groups, twice more. Rows out
    /// of the sample need one more.
    fn ksmirnov(&self, rest: &str) {
        let (main, options) = split_options(rest);
        let Ok((main, if_expr, in_range)) = extract_if_in(main) else {
            return;
        };
        let kept = eval_row_selection(self.session, if_expr.as_deref(), in_range.as_ref());
        let Ok(kept) = kept else {
            return;
        };
        let group = parse_options(options).unwrap_or_default().into_iter();
        let group = group.filter(|o| o.name == "by").find_map(|o| o.arg);
        let value = main
            .split([' ', '='])
            .next()
            .unwrap_or_default()
            .to_string();
        let mut names = vec![value];
        names.extend(group.map(|group| group.trim().to_string()));
        let columns = names.iter().filter_map(|name| self.data().variable(name));
        let columns: Vec<&ColumnData> = columns.map(|variable| variable.data()).collect();
        let has_all = |row: &usize| {
            !columns
                .iter()
                .any(|column| cell_is_missing_at(column, *row))
        };
        let kept: Vec<usize> = kept.rows().filter(has_all).collect();
        let rows = self.rows();
        let more = usize::from(kept.len() < rows);
        self.skip((2 * (names.len() - 1) + more) * rows);
        (self.session).inner_sort_of_rows(rows, kept, &names[names.len() - 1..]);
    }

    /// 4 sorts for two variables, 10 for three, 20 for four.
    fn spearman(&self, rest: &str) {
        let main = split_options(rest).0;
        let varlist = main.split(" if ").next().unwrap_or_default();
        let varlist = varlist.split(" in ").next().unwrap_or_default();
        let Ok(names) = resolve_varlist(self.data(), varlist, false) else {
            return;
        };
        let keys = self.columns(&names.join(" "));
        if let [first, second] = keys.as_slice() {
            let unsorted = |key: usize| usize::from(!self.session.rows_rise(&[key]));
            self.skip((2 + unsorted(*first) + unsorted(*second)) * self.rows());
        } else {
            let k = keys.len();
            self.skip((k + 2) * (k + 1) * k / 6 * self.rows());
        }
    }

    fn median(&self, rest: &str) {
        let name = rest.split([' ', ',']).find(|word| !word.is_empty());
        let variable = name.and_then(|name| self.data().variable(name));
        if let Some(variable) = variable {
            let values = (0..self.rows()).filter_map(|row| variable.data().get_num(row));
            let finite = values.filter_map(StataNum::finite);
            self.session.inner_value_sort(finite);
        }
    }
}

fn has_option(rest: &str, name: &str) -> bool {
    let options = parse_options(split_options(rest).1).unwrap_or_default();
    options.iter().any(|option| option.name == name)
}

/// The variables of an absorbed effect: `fe=firm#year##c.x` has `firm` and `year`.
fn effect_names(term: &str) -> Vec<&str> {
    let term = term.split_once('=').map_or(term, |(_, term)| term);
    term.split('#')
        .map(|part| part.strip_prefix("i.").unwrap_or(part))
        .filter(|part| !part.is_empty() && !part.starts_with("c."))
        .collect()
}

#[cfg(test)]
mod tests {
    use crate::session::StataSession;

    /// `reghdfe` sorts for workers and years unless every worker stays in one firm.
    #[test]
    fn one_worker_with_two_firms_counts_wherever_it_stands() {
        let mut session = StataSession::new(std::env::temp_dir());
        let data = "set obs 20000\nset seed 5\ngen worker = ceil(_n / 5)\n\
            gen firm = ceil(worker / 10)\ngen year = mod(_n, 5)\n\
            gen y = rnormal()\ngen x = rnormal()\n";
        session.run_script(data).unwrap();
        let changes = [
            ("", 0),
            ("replace firm = 1 in 20000\n", 20_000),
            ("replace firm = 400 in 20000\n", 0),
            ("replace firm = 2 in 3\n", 20_000),
        ];
        for (change, sorted) in changes {
            session.run_script(change).unwrap();
            let mut stream = session.sort_stream();
            let regression = "quietly reghdfe y x, absorb(worker firm year) cluster(firm)\n";
            session.run_script(regression).unwrap();
            stream.skip_rows(sorted);
            assert_eq!(session.sort_stream(), stream, "{change}");
        }
    }
}
