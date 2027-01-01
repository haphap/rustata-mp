//! `reshape wide`: which row decides, and where the values go.

use rustata_kernel::StataSession;

fn run(script: &str) {
    let mut session = StataSession::new(std::path::Path::new("."));
    session.run_script(script).expect("the script");
}

#[test]
fn the_first_row_that_is_not_allowed_decides_the_error() {
    // The missing value sorts first, but the row before it has two words.
    run(r#"
clear
set obs 5
gen id = _n
gen str4 j = "a"
replace j = "c d" in 2
replace j = "" in 3
gen x = _n
capture reshape wide x, i(id) j(j) string
assert _rc == 111
replace j = " b" in 1
capture reshape wide x, i(id) j(j) string
assert _rc == 498
replace j = "a" in 1/3
capture reshape wide x, i(id) j(j) string
assert _rc == 0
"#);
}

#[test]
fn every_value_reaches_its_unit_and_its_variable() {
    run(r#"
clear
set seed 9
set obs 6000
gen long id = 1 + int((_n - 1) / 6)
bysort id: gen byte t = _n
gen str3 j = word("n s e w ne sw", t)
gen double x = rnormal()
gen name = "u" + string(id)
drop if runiform() < .2
gen double u = runiform()
sort u
drop u t
tempfile long
save `long'
reshape wide x, i(id name) j(j) string
isid id
rename x* w*
merge 1:m id using `long', assert(match) nogenerate
foreach j in n s e w ne sw {
  assert w`j' == x if j == "`j'"
  bysort id (j): egen byte has = max(j == "`j'")
  assert missing(w`j') if !has
  drop has
}
use `long', clear
expand 2 in 7
capture reshape wide x, i(id name) j(j) string
assert _rc == 9
"#);
}
