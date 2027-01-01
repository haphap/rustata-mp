//! `display`, `file write`, `post`, `assert`, `return scalar`, `matrix M[1,2] =` and `confirm` in long
//! loops whose macros change their kind from pass to pass, and the length of a file while it is
//! written.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

/// Compares the data that `script` leaves.
fn check(case_id: &str, script: &str) {
    let case = DiffCase::new(case_id, script).compare_dataset(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|err| panic!("{}: {err}", case.case_id));
}

#[test]
fn small_statements_with_macros_of_every_kind() {
    let script = r#"clear
set obs 4
generate zed = _n * 10
scalar one = 1.5
matrix M = (1, 2 \ 3, 4)
program store, rclass
    return scalar z = `1' + 1
end
tempname out h
tempfile posted
postfile `out' int pass str12 x str40 (number words both kept) double (cell result) int (rc1 rc2 rc3 rc4 rc5 rc6 rc7 rc8 rc9) using `posted'
file open `h' using lines.txt, write text replace
local plain 1 2.5 -3 .25 7 007 1e-2 -0.5
local contents `"`plain' `plain' `plain' `plain' "3" "-3" ".5" "." ".b" "1 + 2" "zed" "one" "_N" "e" "" "(4)" "3 4" "zed[2]" "it's" "1.5e-07" "12345678901" "nosuch" "3" "-7""'
local pass = 0
foreach x of local contents {
    local ++pass
    foreach name in number words both {
        local `name' "none"
    }
    capture local number : display %9.3f `x'
    local rc1 = _rc
    capture local words : display "row `x' of" _skip(2) %6.1f one
    local rc2 = _rc
    capture local both : display `"`x'"' "|" %-8s "`x'" "|" %4.0f `pass'
    local rc3 = _rc
    capture assert `x' > 2
    local rc4 = _rc
    capture assert zed > `x'
    local rc5 = _rc
    matrix M[1,2] = 0
    capture matrix M[1,2] = `x'
    local rc6 = _rc
    capture store `"`x'"'
    capture confirm number `x'
    local rc7 = _rc
    capture confirm integer number `x'
    local rc8 = _rc
    capture file write `h' "`x'" _tab %9.2f (one) _tab "`pass'" _n
    local rc9 = _rc
    post `out' (`pass') ("`x'") ("`number'") ("`words'") (`"`both'"') ("`: display %5.0f `pass''") (M[1,2]) (one * `pass') (`rc1') (`rc2') (`rc3') (`rc4') (`rc5') (`rc6') (`rc7') (`rc8') (`rc9')
}
postclose `out'
file close `h'
use `posted', clear
generate str60 line = ""
file open `h' using lines.txt, read text
forvalues i = 1/`=_N' {
    file read `h' line
    quietly replace line = `"`line'"' in `i'
}
file close `h'
* @OBSERVE
"#;
    check("small_statements_with_macros_of_every_kind", script);
}

#[test]
fn results_and_rows_that_change_during_a_loop() {
    let script = r#"clear
set obs 3
generate zed = _n
scalar one = 1.5
program sums, rclass
    forvalues i = 1/40 {
        return scalar r`i' = `i' * one
        return scalar last = `i' + zed[2]
        if `i' == 20 scalar one = 2
    }
end
tempname out
tempfile posted
postfile `out' int i double (a b) str20 (c d) int (rc1 rc2 rc3) using `posted'
forvalues i = 1/60 {
    if `i' == 35 scalar one = "text"
    if `i' == 40 rename zed other
    if `i' == 45 generate zed = "s"
    if `i' == 50 scalar drop one
    if `i' == 55 scalar one = .a
    capture assert zed < one
    local rc1 = _rc
    capture assert one > 1 & `i' > 2
    local rc2 = _rc
    local c ""
    capture local c : display %6.2f one
    local rc3 = _rc
    local d ""
    capture local d : display zed "/" `i'
    post `out' (`i') (`i' / 3) (_N) ("`c'") ("`d'") (`rc1') (`rc2') (`rc3')
}
scalar one = 1.5
capture drop zed
generate zed = _n
sums
post `out' (0) (r(r20)) (r(r21)) ("`r(r40)'") ("`r(last)'") (0) (0) (0)
postclose `out'
use `posted', clear
* @OBSERVE
"#;
    check("small_statements_results_and_rows_that_change", script);
}

/// A full block of 512 bytes waits for the next byte, and blocks are counted from what the handle
/// wrote first, also with `append`.
#[test]
fn an_open_file_grows_by_blocks() {
    let script = r#"clear
program length
    args post step file
    mata: st_local("handle", strofreal(fopen("`file'", "r")))
    mata: fseek(`handle', 0, 1)
    mata: st_local("length", strofreal(ftell(`handle')))
    mata: fclose(`handle')
    post `post' (`step') (`length')
end
tempname out h
tempfile posted
postfile `out' int step long length using `posted'
file open `h' using lines.txt, write text replace
local step = 0
foreach n in 0 1 510 1 1 510 1 1 5000 3700 {
    mata: st_local("fill", `n' * "y")
    file write `h' "`fill'"
    length `out' `++step' lines.txt
}
file close `h'
length `out' `++step' lines.txt
file open `h' using lines.txt, write text append
foreach n in 510 2 1 600 {
    mata: st_local("fill", `n' * "y")
    file write `h' "`fill'"
    length `out' `++step' lines.txt
}
file close `h'
length `out' `++step' lines.txt
postclose `out'
use `posted', clear
* @OBSERVE
"#;
    check("small_statements_an_open_file_grows_by_blocks", script);
}
