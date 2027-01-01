//! Clean-room synthetic parity tests for what works after results that a program posted:
//! `predict`, `_predict`, `margins`, and the constraints of the last test in `get(Rr)`.

use rustata_kernel::session::StataSession;
use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

fn compare(name: &str, commands: &str, matrices: &[&str]) {
    let case = DiffCase::new(name, format!("{DATA}{PROGRAMS}{commands}finish\n"))
        .compare_dataset(true)
        .require_matrices(matrices.iter().copied())
        .tolerances(1e-7, 1e-6);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("{name} parity failed: {e:?}"));
}

/// `predict` runs the program in `e(predict)`, with everything that was typed. Such
/// programs begin with `_pred_se`: it does `xb` and `stdp`, and hands their own options back.
#[test]
fn predict_runs_the_program_of_the_results() {
    compare(
        "program_results_predict_program",
        PREDICT_PROGRAM,
        &["STATS"],
    );
}

/// Without such a program it is linear in `e(b)`: factor and lagged terms, `e(offset)`, the first
/// equation. So is `_predict`, also after built-in commands and whatever `e(predict)` says.
#[test]
fn predict_from_posted_coefficients() {
    compare("program_results_predict_linear", PREDICT_LINEAR, &["STATS"]);
}

/// The degrees of freedom count with `predict(xb)`, but not with the default prediction.
/// `margins` leaves the results and the data of the program as they are.
#[test]
fn margins_after_posted_results() {
    compare("program_results_margins", MARGINS, &["VALUES"]);
}

/// Options, factor terms, weights.
#[test]
fn margins_options_after_posted_results() {
    compare(
        "program_results_margins_options",
        MARGINS_OPTIONS,
        &["VALUES"],
    );
}

/// Capitals in the options, two of the same, odd lists of own options, and an offset that is gone.
#[test]
fn predict_options_after_posted_results() {
    compare(
        "program_results_predict_options",
        PREDICT_OPTIONS,
        &["STATS"],
    );
}

/// One equation with a name, `e(marginsok)` against `e(marginsnotok)`, a program with the name of
/// a built-in command, and `bootstrap` of a program.
#[test]
fn margins_of_named_results() {
    compare("program_results_margins_named", MARGINS_NAMED, &["VALUES"]);
}

/// Refused here on purpose: Stata has other numbers than those of the linear prediction, or than
/// the default of the program.
#[test]
fn margins_that_are_not_linear_stop() {
    let mut session = StataSession::new(std::env::temp_dir());
    session.run_script(&format!("{DATA}{PROGRAMS}")).unwrap();
    for lines in [
        "lin y x z, pred(twice_p) nosample\nmargins, noesample",
        "lin y x z, pred(regres_p)\nmargins, vce(unconditional)",
        "lin y x, off(z)\nmargins, expression(2 * predict(xb nooffset))",
        "logit h x\nmylin\nmargins, predict(xb)",
        "lin y x z, pred(lin_p) sets(marginsdefault predict(xb))\nmargins, dydx(x) predict()",
        "lin h x z, pred(poisso_p)\npredict double p, label",
        "lin h x z, pred(poisso_p)\npredict double p, nolabel",
    ] {
        let mylin = "capture program drop mylin\nprogram define mylin, eclass\n\
            ereturn local predict lin_p\nend\n";
        let refusal = session.run_script(&format!("{mylin}{lines}\n"));
        assert_eq!(refusal.unwrap_err().rc(), 199, "{lines}");
    }
}

/// `get(Rr)` has the constraints of the last `test`, `testparm` or `lincom`. An empty list of
/// names leaves the names of a matrix alone.
#[test]
fn constraints_of_the_last_test() {
    let case = DiffCase::new("program_results_get_rr", format!("{DATA}{GET_RR}"))
        .compare_dataset(true)
        .require_matrices(["R1", "R2", "R3", "R4", "R5", "A", "B"]);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("get(Rr) parity failed: {e:?}"));
}

const DATA: &str = r#"
clear all
quietly set obs 60
generate t = _n
quietly tsset t
generate double x = mod(_n * 37, 61) / 20 - 1.5
generate double z = mod(_n * 23, 59) / 20 - 1.5
generate byte g = 1 + mod(_n, 3)
generate byte h = mod(_n * 7, 11) > 4
generate double w = 1 + mod(_n * 13, 7)
generate double y = 1 + x / 3 - z / 5 + g / 10 + mod(_n * 41, 53) / 50
quietly replace x = . in 3
quietly replace y = . in 4/5
quietly generate str200 text = ""
"#;

const PROGRAMS: &str = r#"
* The results of regress, as a program of its own posts them.
program define lin, eclass
    syntax anything [if] [aweight] [, PRED(string) OFF(string) SETS(string) NOSAMPLE NOCMD *]
    quietly regress `anything' `if' [`weight'`exp'], vce(robust)
    tempname b V
    tempvar sample
    matrix `b' = e(b)
    matrix `V' = e(V)
    local n = e(N)
    quietly generate byte `sample' = e(sample)
    if "`nosample'" == "" ereturn post `b' `V', esample(`sample') obs(`n') `options'
    else ereturn post `b' `V', obs(`n') `options'
    if "`pred'" != "" ereturn local predict `pred'
    if "`off'" != "" ereturn local offset `off'
    if "`weight'" != "" {
        ereturn local wtype `weight'
        ereturn local wexp "`exp'"
    }
    if "`sets'" != "" ereturn local `sets'
    ereturn local cmdline "lin `0'"
    if "`nocmd'" == "" ereturn local cmd lin
end
* xb by default
program define lin_p
    syntax newvarname [if] [in] [, XB STDP Residuals noOFFset]
    if "`residuals'" == "" {
        _predict `typlist' `varlist' `if' `in', `xb' `stdp' `offset'
        exit
    }
    tempvar fit
    quietly _predict double `fit' `if' `in', xb
    generate `typlist' `varlist' = y - `fit' `if' `in'
    label variable `varlist' "What is left"
end
* twice xb by default
program define twice_p
    syntax newvarname [if] [in] [, XB]
    tempvar fit
    quietly _predict double `fit' `if' `in', xb
    if "`xb'" != "" generate `typlist' `varlist' = `fit' `if' `in'
    else generate `typlist' `varlist' = 2 * `fit' `if' `in'
    label variable `varlist' "My label"
end
* Runs a command and keeps its return code in `text'.
program define note
    gettoken row 0 : 0
    capture `0'
    quietly replace text = "`row': `=_rc'" in `row'
end
* Runs margins: numbers in a row of VALUES, texts in `text'.
program define mrow
    gettoken row 0 : 0
    capture margins`0'
    local rc = _rc
    quietly replace text = "`row': `rc'" in `row'
    if `rc' exit
    tempname b V
    matrix `b' = r(b)
    matrix `V' = r(V)
    local names : colfullnames `b'
    quietly replace text = "`row': `names'|`r(title)'|`r(predict_label)'|`r(expression)'|`r(est_cmd)'|`r(cmdline)'" in `row'
    matrix VALUES[`row', 1] = r(N), cond(missing(r(df_r)), -1, r(df_r)), 0, 0
    forvalues i = 1/`=colsof(`b')' {
        matrix VALUES[`row', 3] = VALUES[`row', 3] + `i' * `b'[1, `i'], VALUES[`row', 4] + `i' * `V'[`i', `i']
    }
end
* Keeps the texts, and of each new variable its type, format, label and two numbers.
program define finish
    foreach name of varlist * {
        if !inlist("`name'", "t", "x", "z", "g", "h", "w", "y", "text") local new `new' `name'
    }
    if "`new'" != "" {
        local k : word count `new'
        quietly set obs `=60 + `k''
        matrix STATS = J(`k', 2, 0)
        forvalues i = 1/`k' {
            local name : word `i' of `new'
            quietly replace text = "`name': `: type `name'' `: format `name'' `: variable label `name''" in `=60 + `i''
            tempvar product
            quietly generate double `product' = `name' * t
            quietly summarize `product'
            matrix STATS[`i', 1] = r(N), cond(r(N), r(mean), 0)
        }
    }
    keep text
    quietly drop if text == ""
end
"#;

const PREDICT_PROGRAM: &str = r#"
program define ask
    gettoken row 0 : 0
    capture _pred_se `0'
    quietly replace text = "`=_rc'|`s(done)'|`s(typ)'|`s(varn)'|`s(rest)'" in `row'
end
quietly lin y x, off(z)
local at 0
foreach typed in "" ", xb" " if x > 0, stdp" ", xb nooffset" ", nooffset" ", pr" " if x > 0 in 1/9, residuals" ", r" ", e(1)" ///
    ", foo" ", xb pr" ", xb stdp" ", pr residuals" ", nolabel index" " if nothere, pr" " [aw=w], pr" ///
    ", pr nolabel" ", nolab" ", pr(1)" ", offset" {
    local ++at
    ask `at' "PR Residuals E(str)" double p`at'`typed'
}
ask 21 "" q1, stdp
ask 22 "" q2, foo
ask 35 "noFOObar" q2, nofoo
ask 23 "XB1 D" float q3, xb
ask 24 "PR" x, pr
ask 25 "PR" 1bad, pr
ask 26 "PR"
local at 26
foreach typed in "" ", xb" ", stdp" ", residuals" ", nooffset" " if x > 0" " in 4/20, residuals" ", nothere" {
    local ++at
    quietly lin y x i.g, pred(lin_p) off(z)
    note `at' predict double a`at'`typed'
}
quietly lin y x z, pred(twice_p)
note 40 predict c0
note 41 predict double c1
note 42 predict double c2, xb
quietly lin y x z, pred(twice_p) nocmd
note 43 predict double c3
quietly lin y x z, pred(twice_p)
estimates store mine
quietly regress y z
note 44 predict double c4
estimates restore mine
note 45 predict double c5
* The results of a built-in command with a predict program of its own.
program define renamed, eclass
    quietly regress y x
    ereturn local predict twice_p
    ereturn local cmd renamed
end
renamed
note 46 predict double c6
note 47 predict double c7, stdp
"#;

const PREDICT_LINEAR: &str = r#"
local at 0
foreach fit in "lin y x z, pred(twice_p)" "lin y x i.g, off(z)" "regress y x i.g" "poisson g x z, offset(w)" {
    foreach typed in "" ", stdp" ", nooffset" ", index" ", nolabel" " if x > 0" {
        local ++at
        quietly `fit'
        note `at' _predict double p`at'`typed'
    }
}
note 51 _predict
note 52 _predict one two
note 53 _predict x
note 54 _predict float f1, xb
ereturn clear
note 55 _predict f2
local at 24
foreach list in "x z" "x i.g" "i.g##i.h z" "i.g#c.x" "L.x D.z" "c.x#c.z x" "ib2.g" "x i.g if g != 2" {
    local ++at
    quietly lin y `list'
    note `at' predict double p`at'
    note `at' predict double s`at', stdp
}
quietly lin y x, off(z)
note 33 predict double o1
note 34 predict double o2, nooffset
note 35 predict double o3 if x > 0, xb
note 36 predict double o4, stdp
quietly lin y x, off(ln(w))
note 37 predict double o5
quietly lin y x, pred(regres_p)
note 38 predict r1
* A zero coefficient still needs its variable.
matrix b = (1, 0, 3)
program define post_b, eclass
    tempname c
    matrix `c' = b
    ereturn post `c'
    if "`1'" != "" ereturn local `1' `2'
end
matrix colnames b = z x _cons
post_b
note 39 predict double q1
note 40 predict double q2, stdp
matrix colnames b = z nothere _cons
post_b
note 41 predict double q3
matrix colnames b = one:z two:h two:_cons
post_b
note 42 predict double q4
note 43 _predict double q5, equation(two)
note 44 _predict double q6, equation(#2) xb
note 45 _predict double q7, equation(three)
post_b offset2 w
note 46 _predict double q8, equation(two)
post_b offset nothere
note 47 predict double q9
"#;

const PREDICT_OPTIONS: &str = r#"
program define ask
    gettoken row 0 : 0
    capture _pred_se `0'
    quietly replace text = "`=_rc'|`s(done)'|`s(varn)'|`s(rest)'" in `row'
end
quietly lin y x
local at 0
foreach typed in XB Xb STDP INDEX NOOFFSET "offset offset" "nooffset offset" "nolabel nolabel" "xb nolabel" {
    local ++at
    note `at' _predict double p`at', `typed'
    local ++at
    note `at' predict double p`at', `typed'
}
foreach typed in `""FOoBAR" q1, foobar"' `""FOoBAR" q2, xb"' `""PR FOoBAR" q3, pr"' `""FOoBAR PR" q4, pr xb"' ///
    `""noFOO(string)" q5, nofoo(a)"' `""noFOO(string)" q6, stdp"' `""nODE" q7, node"' `""NOde" q8, node"' ///
    `""no PR" q9, pr"' `""no" r1, xb"' `""PR" r2, XB"' `""PR" r3, nooffset offset"' `""noOFFset" r4, nooffset xb"' ///
    `""noLABel" r5, nolabel stdp"' `""INDex" r6, index xb"' `""nodes(string)" r7, nodes(a)"' ///
    `""PR" r8, pr pr"' `""noFOO" r9, foo"' {
    local ++at
    ask `at' `typed'
}
program define set_offset, eclass
    ereturn local offset `0'
end
preserve
quietly drop in 1/L
local codes
foreach offset in x nothere ln(x) ln(nothere) {
    set_offset `offset'
    capture predict double none
    local codes `codes' `=_rc'
    capture drop none
}
restore
quietly replace text = "`codes'" in 40
* What is typed takes the first option that fits and that is still open.
set_offset x
local at 40
foreach own in noFOO FOO NOFoo "noFOO FOO" "FOO FOOb" "nofoo(string)" "nofoo(string) FOO(string)" noOFFset noLABel {
    local ++at
    local codes
    foreach typed in foo nofoo "foo foo" "nofoo foo" foo(a) "nofoo(a) foo(b)" "offset nooffset" "label xb" "label nolabel" {
        capture _pred_se "`own'" none, `typed'
        local codes `codes' `=_rc'`s(done)'
        capture drop none
    }
    quietly replace text = "`codes'" in `at'
}
"#;

const MARGINS_NAMED: &str = r#"
matrix VALUES = J(16, 4, .)
program define named, eclass
    quietly regress y x z
    tempname b V
    tempvar sample
    matrix `b' = e(b)
    matrix `V' = e(V)
    foreach side in "coleq `b'" "coleq `V'" "roweq `V'" {
        matrix `side' = eq1
    }
    local n = e(N)
    quietly generate byte `sample' = e(sample)
    ereturn post `b' `V', esample(`sample') obs(`n')
    ereturn local cmd named
end
named
local at 0
foreach typed in "[eq1]_b[x] * 2" "[eq1]x * z" "_b[eq1:x] + _b[z]" "[eq2]_b[x]" "_b[eq2:x]" {
    local ++at
    mrow `at' , expression(`typed')
}
mrow 6 , dydx(x)
program define forbid, eclass
    ereturn local marginsnotok `0'
end
foreach fit in "pred(lin_p) sets(marginsok XB DEFAULT)" "pred(regres_p)" "pred(lin_p) sets(marginsok default)" {
    quietly lin y x z, `fit'
    forbid XB
    local ++at
    mrow `=`at' + 1'
    local ++at
    mrow `=`at' + 1' , predict(xb)
}
* A program with the name of a built-in command.
program define fit, eclass
    lin `0'
    ereturn local cmd fit
end
quietly fit y x z, pred(lin_p)
mrow 14
program define boot, eclass
    if replay() exit
    lin `0'
    ereturn local cmd boot
end
quietly bootstrap, reps(4) seed(1): boot y x z, pred(lin_p)
note 15 predict double after
mrow 16
* A word in both lists stops a prediction, but not an expression without one. `_ALL` stops both.
local codes
foreach not_ok in XB stdp _ALL {
    quietly lin y x z, pred(lin_p) sets(marginsok XB stdp)
    forbid `not_ok'
    foreach typed in "" "predict(xb)" "expression(_b[x])" "expression(2 * predict(xb))" "dydx(x) expression(_b[x] * x)" {
        capture margins, `typed'
        local codes `codes' `=_rc'
    }
}
quietly replace text = "`codes'" in 17
"#;

const MARGINS: &str = r#"
matrix VALUES = J(39, 4, .)
local at 0
foreach fit in "" "dof(20)" "pred(lin_p) dof(20)" "pred(regres_p) dof(20)" "nosample dof(20)" "nocmd dof(20)" ///
    "pred(lin_p) sets(marginsnotok xb)" "pred(twice_p) dof(20) sets(marginsdefault predict(xb))" "pred(no_such_p)" {
    foreach typed in "" ", predict(xb)" {
        local ++at
        quietly lin y x z, `fit'
        mrow `at' `typed'
    }
}
quietly lin y x z, pred(twice_p) dof(20)
mrow 19 , predict(xb)
mrow 20 , predict(xb) dydx(x) df(9)
* The results of a built-in command under another name.
program define renamed, eclass
    quietly regress y x z
    if "`1'" != "" ereturn local predict `1'
    ereturn local cmd renamed
end
renamed
mrow 21
renamed lin_p
mrow 22
mrow 23 , dydx(*) predict(xb)
* An empty cell has no margin after a fit that is still there.
program define cells, eclass
    quietly regress y i.g##i.h z if !(g == 2 & h)
    ereturn local `1' `2'
end
cells cmd cells
mrow 32 g
* So has a level that came later.
cells predict lin_p
mrow 37 g
quietly replace g = 4 in 1/5
mrow 39 g, predict(xb)
quietly lin y x z, pred(lin_p) nosample
mrow 33 , noesample
quietly lin y x z, sets(marginsnotok _ALL)
mrow 34
quietly lin y x z, pred(lin_p) sets(marginsnotok XB)
mrow 35 , expression(2 * predict(xb))
quietly lin y x z, sets(offset1 w)
mrow 36 ,
quietly lin y L.x z
tempfile saved
quietly save `saved'
quietly margins
matrix VALUES[38, 1] = c(changed)
quietly lin y x z, pred(lin_p) dof(20) depname(y)
mrow 24 , at(x = 0)
quietly replace text = "`e(cmd)'|`e(predict)'|`e(depvar)'|`e(cmdline)'|`: colnames e(b)'" in 25
matrix VALUES[25, 1] = e(N), e(df_r)
quietly test x
matrix VALUES[25, 3] = r(p), r(df_r)
mrow 26 , dydx(nothere)
quietly test z
matrix VALUES[26, 3] = r(p)
quietly count if e(sample)
matrix VALUES[26, 4] = r(N)
* Changed data count, but not a changed outcome.
quietly replace y = 0
mrow 27
quietly replace x = 2 * x
mrow 28
quietly margins, dydx(x) post
quietly replace text = "`e(cmd)'|`e(est_cmd)'|`e(predict_label)'|`e(cmdline)'" in 29
matrix VALUES[29, 1] = e(N), cond(missing(e(df_r)), -1, e(df_r)), _b[x], _se[x]
note 30 predict double after
quietly test x
matrix VALUES[30, 1] = r(p)
quietly lin y x z, pred(lin_p)
drop z
mrow 31
"#;

const MARGINS_OPTIONS: &str = r#"
matrix VALUES = J(26, 4, .)
local at 0
foreach typed in " g" ", dydx(*)" ", dydx(x) at(g = 1)" ", dydx(x) over(g)" " g, atmeans" " r.g" ", eyex(x)" ///
    ", dydx(x) vce(unconditional)" " [aw=w]" " if x > 0" ", dydx(x) noesample" ", expression(_b[x] * 2)" ///
    ", expression(exp(predict(xb)))" " g, pwcompare" ", dydx(x) atmeans level(90)" " nothere" ", dydx(w)" ///
    ", at(z = 1 x = 2 g = 2)" {
    local ++at
    quietly lin y i.g##c.x z, pred(lin_p) dof(20)
    mrow `at' `typed'
}
foreach typed in " g" " h" " g#h" " g, dydx(x)" ", noweights" {
    local ++at
    quietly lin y i.g##i.h x if !(g == 2 & h) [aw=w]
    mrow `at' `typed'
}
foreach typed in "" ", dydx(L.x)" ", at(L.x = 1)" {
    local ++at
    quietly lin y L.x D.z
    mrow `at' `typed'
}
"#;

const GET_RR: &str = r#"
capture matrix R1 = get(Rr)
quietly replace text = "`=_rc'" in 1
quietly regress y x z h
capture matrix R1 = get(Rr)
quietly replace text = "`=_rc'" in 2
quietly test x z
matrix R1 = get(Rr)
quietly test x + 2 * z = 3
quietly summarize y
matrix R2 = get(Rr)
quietly test z, accumulate
matrix R3 = get(Rr)
quietly testparm x h
matrix R3 = R3 \ get(Rr)
quietly lincom x - 2 * z + 1
matrix R4 = get(Rr)
capture test nothere
quietly test h, accumulate
matrix R5 = get(Rr)
quietly replace text = "`: rowfullnames R5'|`: colfullnames R5'" in 3
quietly regress y x
capture matrix R7 = get(Rr)
quietly replace text = "`=_rc'" in 4
ereturn clear
capture matrix R7 = get(Rr)
quietly replace text = "`=_rc'" in 5
matrix A = (1, 2 \ 3, 4)
matrix rownames A = q:u v
local none
foreach what in rownames colnames roweq coleq {
    matrix `what' A = `none'
}
matrix B = A
matrix coleq B = "two words"
capture matrix roweq B = a b c
quietly replace text = "`=_rc'" in 6
capture matrix roweq nothere = `none'
quietly replace text = "`=_rc'" in 7
keep text
keep in 1/7
"#;
