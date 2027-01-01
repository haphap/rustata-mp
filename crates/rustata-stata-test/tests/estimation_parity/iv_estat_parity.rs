//! The tests behind `ivregress`: `estat firststage`, `estat overid` and `estat endogenous`, with every
//! kind of weight and of standard error, and what they refuse.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

/// `w` adds up to 45.8 and `low` to 4.4. `few` has fewer clusters than there are instruments. `country`
/// and `year` are two panels.
const HEAD: &str = r#"clear all
set seed 33
set obs 60
generate t = _n
quietly tsset t
generate byte few = 1 + mod(_n, 4)
generate byte country = 1 + (_n > 30)
generate byte year = _n - 30 * (country - 1)
generate byte one = 1
generate byte n = 1 + mod(_n, 3)
forvalues i = 1/4 {
    generate double z`i' = rnormal()
}
generate double c = rnormal()
generate double x1 = .6 * z1 + .3 * z2 + .3 * c + rnormal()
generate double x2 = .5 * z3 - .4 * z1 + rnormal()
generate double y = 1 + x1 - .5 * x2 + .3 * c + rnormal()
generate double w = .33 + .21 * mod(_n, 5)
generate double low = .02 + .04 * mod(_n, 4)
* The model, and behind every `|` a test. It shows the table of the test and what the table rounds.
program after
    gettoken model 0 : 0, parse("|")
    display _n "ivregress `model'"
    capture ivregress `model'
    if _rc display "r(" _rc ")"
    if _rc exit
    while `"`0'"' != "" {
        gettoken bar 0 : 0, parse("|")
        gettoken test 0 : 0, parse("|")
        display _n "estat `test'"
        capture estat `test'
        if _rc display "r(" _rc ")"
        else {
            * The column of a missing F is not compared.
            if e(N) > 4 estat `test'
            else quietly estat `test'
            foreach name in df lags score sargan basmann basmann_df_d ar durbin wu r_score hac_score regF regFdf_n C mineig {
                if r(`name') < . display "`name' " %11.0g r(`name')
            }
            capture confirm matrix r(singleresults)
            if !_rc matrix S = r(singleresults)
            if !_rc display %11.0g S[1, 2] %11.0g S[1, 3] %11.0g S[1, 4] %4.0f S[1, 5] %9.0g S[1, 6] %11.0g S[1, 7] %4.0f S[1, 8]
            capture confirm matrix r(multiresults)
            if !_rc matrix S = r(multiresults)
            if !_rc display %11.0g S[1, 1] %11.0g S[1, 2] %11.0g S[2, 1] %11.0g S[2, 2]
            capture confirm matrix r(mineigcv)
            if !_rc matrix S = r(mineigcv)
            if !_rc display rowsof(S) " " colsof(S) %8.0g S[1, 1] %8.0g S[2, 1] %8.0g S[3, 1] %8.0g S[3, 4]
        }
    }
end
"#;

/// Both engines must print the same tests behind the same models. A line behind `:` changes the data.
#[track_caller]
fn check(name: &str, models: &[&str]) {
    let line = |m: &&str| match m.strip_prefix(':') {
        Some(change) => format!("{change}\n"),
        None => format!("after {m}\n"),
    };
    let calls: String = models.iter().map(line).collect();
    let show = format!("{HEAD}program show\nset linesize 80\n{calls}end\n");
    let case = DiffCase::new(name, "run show.do\nshow\n* @OBSERVE\n")
        .with_input_file("show.do", show.into_bytes())
        .compare_stdout(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("{name} failed: {e}"));
}

/// Shea's adjusted partial R-squared leaves the constant out when it counts the terms of the first
/// stage. Without a constant there is no R-squared.
#[test]
fn first_stage_of_several_endogenous_regressors_parity() {
    check(
        "iv_estat_first_stage",
        &[
            "2sls y c (x1 x2 = z1 z2 z3 z4)|firststage|firststage, all|overid|endogenous x1",
            "liml y (x1 x2 = z1 z2 z3), noconstant|firststage, all|overid",
            "2sls y c (x1 x2 = z1 z2 z3 z4) [pw = w]|firststage, all|firststage, all forcenonrobust",
            "gmm y c (x1 x2 = z1 z2 z3 z4) [fw = n], vce(robust)|firststage, forcenonrobust",
            "2sls y c (x1 = z1 z2 z3 z4), vce(cluster few)|firststage|endogenous",
            "gmm y c (x1 = z1 z2) [pw = w], vce(unadjusted)|firststage",
            "2sls y c|firststage|firststage, all|overid",
        ],
    );
}

/// Only `2sls` cuts the sum of importance weights in the tests, and the first stage never does. There is
/// no F if the sum is less than the number of instruments.
#[test]
fn tests_with_weights_parity() {
    check(
        "iv_estat_weights",
        &[
            "2sls y c (x1 x2 = z1 z2 z3 z4) [iw = w]|firststage|overid|overid, forceweights|endogenous, forceweights|endogenous x2, forceweights",
            "liml y c (x1 x2 = z1 z2 z3 z4) [iw = w]|overid, forceweights|endogenous, forceweights",
            "gmm y c (x1 x2 = z1 z2 z3 z4) [iw = w], wmatrix(unadjusted)|overid, forceweights|endogenous, forceweights",
            "gmm y c (x1 x2 = z1 z2 z3 z4) [iw = w], vce(unadjusted)|endogenous|endogenous, forceweights",
            "2sls y c (x1 = z1 z2 z3 z4) [iw = w]|firststage, all",
            "2sls y c (x1 = z1 z2 z3 z4) [iw = low]|firststage|overid, forceweights",
            "2sls y c (x1 = z1 z2 z3 z4) [iw = t / 305]|firststage",
            "2sls y c (x1 = z1 z2 z3 z4) [iw = low / 9]|overid, forceweights|endogenous, forceweights",
            "2sls y c (x1 = z1 z2 z3 z4) [aw = w]|overid, forceweights(1)|endogenous, FORCEWEIGHTS|overid, forceweights forcenonrobust(1)",
            "2sls y c (x1 = z1 z2 z3 z4) [aw = w], vce(robust)|overid, forceweights|endogenous, forceweights",
            "2sls y c (x1 = z1 z2 z3 z4) [pw = w]|overid, forcenonrobust|overid, forceweights forcenonrobust|endogenous, forceweights forcenonrobust",
        ],
    );
}

/// `forcenonrobust` adds the tests that robust standard errors leave out, or brings the only ones. The
/// score tests with a HAC variance first take out `lags()` lags, one without the option.
#[test]
fn robust_tests_parity() {
    check(
        "iv_estat_robust",
        &[
            "liml y c (x1 x2 = z1 z2 z3 z4), vce(robust)|overid|overid, forcenonrobust|overid, lags(1)",
            "liml y c (x1 = z1 z2 z3 z4), vce(cluster few)|overid, forcenonrobust",
            "2sls y c (x1 = z1 z2 z3), vce(cluster few)|endogenous, forcenonrobust",
            "2sls y c (x1 x2 = z1 z2 z3 z4), vce(cluster few)|overid|overid, forcenonrobust|endogenous x1|endogenous x1, forcenonrobust",
            "2sls y c (x1 x2 = z1 z2 z3 z4), vce(cluster country)|endogenous|firststage, all",
            "2sls y c (x1 x2 = z1 z2 z3 z4), vce(cluster one)|firststage|firststage, all",
            "2sls y c (x1 x2 = z1 z2 z3 z4), vce(cluster one)|endogenous",
            "gmm y c (x1 = z1 z2), wmatrix(hac nwest 2) vce(hac parzen 3)|firststage",
            "gmm y c (x1 = z1 z2)|overid, forcenonrobust|endogenous, lags(1)",
            "2sls y c (x1 = z1 z2 z3), vce(hac nwest 2)|overid|overid, lags(2) forcenonrobust|overid, lags(0)|overid, lags(1.5)|overid, lags(40)|overid, lags(80)|endogenous|endogenous, lags(3)|endogenous, lags(0)",
            "2sls y c (x1 x2 = z1 z2 z3 z4) [aw = w] if t > 9, vce(hac gallant 3)|overid, forceweights",
            "2sls y c (x1 = z1), vce(hac parzen 2)|overid|firststage",
            "liml y c (x1 x2 = z1 z2 z3), vce(hac nwest 1)|firststage|firststage, all forcenonrobust",
            "2sls y (x1 = z1 z2), vce(hac gallant 1)|endogenous, forcenonrobust",
            "2sls y c (x1 = z1 z2), vce(hac nwest 0)",
            "liml y c (x1 = z1 z2), vce(hac nwest 60)",
            "gmm y c (x1 = z1 z2), wmatrix(hac nwest 60)",
        ],
    );
}

/// HAC standard errors need a single panel in the data, not only in the sample.
#[test]
fn hac_with_a_panel_variable_parity() {
    let model = "2sls y c (x1 = z1 z2), vce(hac nwest 2)";
    let tests = format!("{model}|overid|endogenous|firststage");
    check(
        "iv_estat_panels",
        &[
            ":quietly xtset one t",
            &tests,
            "gmm y c (x1 = z1 z2), wmatrix(hac nwest 2)|overid",
            ":quietly xtset country year",
            model,
            "2sls y c (x1 = z1 z2) if country == 1, vce(hac nwest 2)",
            "gmm y c (x1 = z1 z2), wmatrix(hac nwest 2)",
            "2sls y c (x1 x2 = z1), vce(hac nwest 2)",
            ":quietly keep if country == 2",
            &tests,
            "liml y c (x1 = z1 z2), vce(hac nwest 2)|firststage",
            ":quietly xtset country",
            model,
            ":quietly xtset country year",
            ":drop country",
            model,
            ":quietly tsset t",
            ":quietly replace t = 40 in 11",
            "2sls y c (x1 = z1 z2), vce(hac nwest 2)|overid|overid, lags(0)|endogenous",
        ],
    );
}

/// The lags of the test of endogeneity also come from rows outside of the sample, if all variables of
/// the model have a value there. The weight need not have one.
#[test]
fn hac_tests_with_rows_outside_of_the_sample_parity() {
    let fit = |rest: &str| format!("2sls y c (x1 = z1 z2 z3){rest}, vce(hac nwest 2)");
    let tests = "overid, forceweights|endogenous, forceweights|endogenous, forceweights lags(3)";
    let lines = [
        format!("{} |{tests}", fit(" if t != 10")),
        format!("{} |{tests}", fit(" in 8/50 [aw = w]")),
        "2sls y i.n (x1 x2 = L.z1 z2 z3 i.few) if t>9, vce(hac nwest 1) small|endogenous".into(),
        "2sls D.y c.c#i.n (x1 = z1 z2) if c < 1, vce(hac parzen 2) noconstant|endogenous".into(),
        ":quietly replace w = . in 20".into(),
        ":quietly replace w = 0 in 30".into(),
        format!("{} |{tests}", fit(" [aw = w]")),
        ":quietly replace x1 = . in 40".into(),
        format!("{} |{tests}", fit("")),
        ":quietly replace y = . in 1".into(),
        ":quietly replace y = .a in 33".into(),
        format!("{} |{tests}", fit("")),
        format!("{} |{tests}", fit(" [aw = w] if t < 55")),
        ":quietly gsort -c".into(),
        format!("{} |{tests}", fit(" if t != 10")),
    ];
    let lines: Vec<&str> = lines.iter().map(String::as_str).collect();
    check("iv_estat_hac_rows", &lines);
}

/// The score tests look for a repeated time within each panel of the whole dataset, where every kind
/// of missing value is a panel. Times that are not whole need sorted data.
#[test]
fn hac_tests_and_times_of_all_rows_parity() {
    let model = "2sls y c (x1 = z1 z2 z3), vce(hac nwest 2)|overid|endogenous";
    check(
        "iv_estat_hac_times",
        &[
            ":quietly generate byte k = 1 in 1/56",
            ":quietly replace k = .a in 59/60",
            ":quietly replace year = cond(_n <= 56, _n, 1 + mod(_n, 2))",
            ":quietly replace y = . if k >= .",
            ":quietly xtset k year",
            model,
            ":quietly replace year = 1 if k == .",
            model,
            ":quietly tsset t",
            ":quietly recast double t",
            ":quietly replace t = t + .5",
            model,
            ":sort t",
            model,
            ":quietly replace t = 7.5 in 8",
            ":sort t",
            model,
        ],
    );
}

/// With times closer together than `delta()`, `ivregress` finds a lag of `l` periods only among the
/// `l` rows before. The score tests find them all.
#[test]
fn hac_with_times_closer_than_delta_parity() {
    let models = [
        "2sls y c (x1 = z1 z2 z3), vce(hac nwest 2)|overid|endogenous, lags(2)",
        "2sls y c (x1 = z1 z2 z3) if mod(_n, 6), vce(hac gallant 3)|overid|endogenous",
        "gmm y c (x1 = z1 z2 z3), wmatrix(hac parzen 3)|overid|endogenous",
    ];
    let mut lines = vec![
        ":quietly replace t = 2 * _n",
        ":quietly tsset t, delta(2)",
        ":quietly replace t = _n",
    ];
    lines.extend(models);
    lines.push(":quietly replace t = _n + int(_n / 3) + int(_n / 7)");
    lines.extend(models);
    check("iv_estat_hac_delta", &lines);
}

/// `center` of `gmm` takes the mean of the moments away: the weighted mean in the weight matrix, the plain
/// one in the VCE. The unadjusted matrix and the tests after the fit, but for Hansen's J, stay as they are.
#[test]
fn centered_moments() {
    let calls = [
        "y (x1 = z1 z2)|",
        "y (x1 = z1 z2)|center",
        "y (x1 = z1 z2)|c",
        "y (x1 = z1 z2)|nocent",
        "y (x1 = z1 z2)|wmatrix(unadjusted) c",
        "y (x1 = z1 z2)|wmatrix(unadjusted) vce(robust) center",
        "y (x1 = z1 z2)|wmatrix(robust) vce(unadjusted) cent",
        "y (x1 = z1 z2)|wmatrix(cluster t) center",
        "y c (x1 = z1 z2 z3)|wmatrix(cluster t) vce(cluster few) center",
        "y c (x1 x2 = z1 z2 z3 z4) if t > 5|wmatrix(hac bartlett 3) center",
        "y c (x1 x2 = z1 z2 z3 z4)|wmatrix(robust) vce(hac parzen 2) center small",
        "y c (x1 x2 = z1 z2 z3 z4)|noconstant center",
        "y c (x1 x2 = z1 z2 z3)|noconstant wmatrix(cluster t) vce(robust) ce",
        "y (x1 = z1 z2) [fw = n]|center",
        "y (x1 = z1 z2) [fw = n]|wmatrix(cluster t) vce(cluster t) center",
        "y (x1 = z1 z2) [aw = w]|center",
        "y (x1 = z1 z2) [aw = w]|wmatrix(hac bartlett 2) center",
        "y (x1 = z1 z2) [pw = w]|center",
        "y (x1 = z1 z2) [pw = w]|wmatrix(cluster t) center",
        "y (x1 = z1 z2) [iw = n]|wmatrix(unadjusted) center",
        "y (x1 = z1 z2) [iw = n]|wmatrix(robust) center",
        "y (x1 = z1)|center",
        "y c x1|center",
        "y (x1 = z1 z2)|co",
        "y (x1 = z1 z2)|Center",
        "y (x1 = z1 z2)|center(1)",
        "y (x1 = z1 z2)|center c",
        "y (x1 = z1 z2)|center nocenter",
    ];
    let calls = calls.map(|c| format!("centered {c}\n")).concat();
    let others = "capture ivregress 2sls y (x1 = z1 z2), center\ndisplay _rc\n\
                  capture ivregress liml y (x1 = z1 z2), c\ndisplay _rc\n";
    let show = format!("{HEAD}{CENTERED}program show\nset linesize 80\n{calls}{others}end\n");
    let case = DiffCase::new(
        "ivregress_centered_moments",
        "run show.do\nshow\n* @OBSERVE\n",
    )
    .with_input_file("show.do", show.into_bytes())
    .compare_stdout(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("centered moments: {e}"));
}

const CENTERED: &str = r#"program centered
    gettoken model options : 0, parse("|")
    gettoken bar options : options, parse("|")
    display _n "`model', `options'"
    capture ivregress gmm `model', `options'
    if _rc display "r(" _rc ")"
    if _rc exit
    matrix b = e(b)
    matrix V = e(V)
    forvalues j = 1/`=colsof(b)' {
        display %11.0g b[1, `j'] " " %11.0g sqrt(V[`j', `j'])
    }
    display "J " %11.0g round(e(J), 1e-12) " `e(moments)'"
    foreach name in W S {
        capture confirm matrix e(`name')
        if !_rc matrix M = e(`name')
        if !_rc display "`name' " %11.0g M[1, 1] " " %11.0g M[2, 1] " " %11.0g M[2, 2]
    }
    capture estat overid
    display _rc " " %11.0g r(HansenJ) " " %11.0g r(p_HansenJ)
    capture estat endogenous
    display _rc " " %11.0g r(C) " " %11.0g r(p_C)
end
"#;
