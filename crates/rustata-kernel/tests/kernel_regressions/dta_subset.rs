//! `use ... using`, `merge, keepusing()` and `append, keep()` read only what they keep.

use std::fs;
use std::path::Path;

use rustata_kernel::{MemoryFs, StataSession};

const MAKE: &str = r#"
clear
set obs 60
gen long id = ceil(_n / 3)
gen int year = 2000 + mod(_n, 3)
gen double x = _n / 7 if mod(_n, 5)
gen str6 s = "r" + string(mod(_n, 4))
gen strL t = "text " + string(_n) if mod(_n, 6)
gen byte income = mod(_n, 8)
label define yes 0 "no" 1 "yes"
label values income yes
notes: about the data
notes x: about x
char income[source] survey
xtset id year
sort id year
save f, replace
"#;

/// Bytes of one observation of `f.dta`, and where some of its variables start.
const ROW: usize = 4 + 2 + 8 + 6 + 8 + 1;
const X: usize = 6;
const T: usize = 20;
const INCOME: usize = 28;

fn run(session: &mut StataSession, script: &str) -> i32 {
    session
        .run_script(script)
        .map_or_else(|err| err.rc(), |_| 0)
}

fn patch(path: &Path, row: usize, at: usize, value: &[u8]) {
    let mut bytes = fs::read(path).unwrap();
    let data = bytes.windows(6).position(|w| w == b"<data>").unwrap() + 6;
    let start = data + (row - 1) * ROW + at;
    bytes[start..start + value.len()].copy_from_slice(value);
    fs::write(path, bytes).unwrap();
}

#[test]
fn a_subset_is_what_is_left_after_dropping_the_rest() {
    let dir = tempfile::tempdir().unwrap();
    let mut session = StataSession::new(dir.path());
    assert_eq!(run(&mut session, MAKE), 0);
    for (subset, then) in [
        ("x s", "keep x s"),
        ("year inc", "keep year income"),
        ("id-x t", "keep id-x t"),
        ("in 7/11", "keep in 7/11"),
        ("t in 55/l", "keep t\nkeep in 55/l"),
        ("if id == 7", "keep if id == 7"),
        ("if ye == 2001 & !mi(x)", "keep if ye == 2001 & !mi(x)"),
        (
            "x id if id > 18 in 10/57",
            "keep x id\nkeep in 10/57\nkeep if id > 18",
        ),
        ("t s if s == \"r3\"", "keep t s\nkeep if s == \"r3\""),
        ("if t == \"text 9\"", "keep if t == \"text 9\""),
        ("if x > five", "keep if x > 5"),
        ("if 0", "keep if 0"),
    ] {
        let script = format!(
            "scalar five = 5\nuse {subset} using f, clear\nassert c(changed) == 0\n\
             save a, replace emptyok\nuse f, clear\n{then}\nsave b, replace emptyok"
        );
        assert_eq!(run(&mut session, &script), 0, "{subset}");
        let (a, b) = (dir.path().join("a.dta"), dir.path().join("b.dta"));
        assert_eq!(fs::read(a).unwrap(), fs::read(b).unwrap(), "{subset}");
    }
}

/// `f.dta` in the formats of Stata 12 and 11, which have no `strL`.
const MAKE_OLD: &str = "drop t\nsaveold f12, version(12)\nsaveold f11, version(11)";

#[test]
fn a_subset_of_an_old_file_is_what_is_left_after_dropping_the_rest() {
    let dir = tempfile::tempdir().unwrap();
    let mut session = StataSession::new(dir.path());
    assert_eq!(run(&mut session, &format!("{MAKE}{MAKE_OLD}")), 0);
    for (subset, then) in [
        ("x s", "keep x s"),
        ("in 7/11", "keep in 7/11"),
        ("if ye == 2001 & !mi(x)", "keep if ye == 2001 & !mi(x)"),
        (
            "x id if id > 18 in 10/57",
            "keep x id\nkeep in 10/57\nkeep if id > 18",
        ),
        ("income if 0", "keep income\nkeep if 0"),
    ] {
        for file in ["f12", "f11"] {
            let script = format!(
                "use {subset} using {file}, clear\nassert c(changed) == 0\n\
                 save a, replace emptyok\nuse {file}, clear\n{then}\nsave b, replace emptyok"
            );
            assert_eq!(run(&mut session, &script), 0, "{subset}");
            let (a, b) = (dir.path().join("a.dta"), dir.path().join("b.dta"));
            assert_eq!(
                fs::read(a).unwrap(),
                fs::read(b).unwrap(),
                "{subset} {file}"
            );
        }
    }
}

/// `describe using` needs none of the observations of a file, of which there can be gigabytes.
#[test]
fn damaged_values_of_an_old_file_show_only_when_they_are_read() {
    let dir = tempfile::tempdir().unwrap();
    let mut session = StataSession::new(dir.path());
    assert_eq!(run(&mut session, &format!("{MAKE}{MAKE_OLD}")), 0);
    let x_of = |data: usize, row: usize, width: usize| data + (row - 1) * width + X;
    let too_small = (-1.7e308_f64).to_le_bytes();
    patch(&dir.path().join("f.dta"), 40, X, &too_small);
    for file in ["f12.dta", "f11.dta"] {
        let path = dir.path().join(file);
        let mut bytes = fs::read(&path).unwrap();
        // The first observation has the `id` 1 and the `year` 2000.
        let first = [1, 0, 0, 0, 0xD0, 7];
        let data = bytes.windows(6).position(|w| w == first).unwrap();
        let at = x_of(data, 40, ROW - 8);
        bytes[at..at + 8].copy_from_slice(&too_small);
        fs::write(path, bytes).unwrap();
    }
    for file in ["f", "f12", "f11"] {
        let mut rc = |command: &str| run(&mut session, command);
        assert_eq!(rc(&format!("use {file}, clear")), 610);
        assert_eq!(rc(&format!("use x in 40 using {file}, clear")), 610);
        assert_eq!(
            rc(&format!("use id s using {file}, clear\nassert _N == 60")),
            0
        );
        assert_eq!(
            rc(&format!(
                "use in 41/50 using {file}, clear\nassert _N == 10"
            )),
            0
        );
        let describe = format!("describe using {file}, varlist\nassert r(N) == 60");
        assert_eq!(rc(&describe), 0, "{file}");
        let results = "assert strpos(\"`r(varlist)'\", \"id year x s\") == 1\n\
                       assert \"`r(sortlist)'\" == \"id year\" & r(width) >= 21 & r(k) >= 5";
        assert_eq!(rc(results), 0, "{file}");
    }
}

/// Black-box Stata 19.5: `use` does not check values it does not keep, and they do not widen a
/// variable. Decoding them again would bring back the time and memory of the whole file.
#[test]
fn unread_values_are_not_decoded() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("f.dta");
    let mut session = StataSession::new(dir.path());
    assert_eq!(run(&mut session, MAKE), 0);
    patch(&path, 40, X, &(-1.7e308_f64).to_le_bytes());
    patch(&path, 41, T, &[9, 0, 9, 9, 0, 0, 0, 0]);
    patch(&path, 42, INCOME, &[0x80]);

    let mut rc = |command: &str| run(&mut session, command);
    assert_eq!(rc("use f, clear"), 610);
    assert_eq!(rc("use x using f, clear"), 610);
    assert_eq!(rc("use x in 40 using f, clear"), 610);
    assert_eq!(rc("use t in 41 using f, clear"), 610);
    assert_eq!(rc("use x t using f, clear"), 610);

    assert_eq!(rc("use id s using f, clear\nassert _N == 60"), 0);
    assert_eq!(rc("use in 1/39 using f, clear\nassert _N == 39"), 0);
    assert_eq!(rc("use if id == 2 using f, clear\nassert _N == 3"), 0);
    for (rows, storage_type) in [("in 1/39", "byte"), ("in 42/60", "int"), ("", "int")] {
        let script = format!(
            "use income {rows} using f, clear\nlocal t : type income\n\
             assert \"`t'\" == \"{storage_type}\""
        );
        assert_eq!(rc(&script), 0, "{rows}");
    }
    let merge = "use id year using f, clear\nmerge 1:1 id year using f";
    assert_eq!(rc(&format!("{merge}, keepusing(s)\nassert _merge == 3")), 0);
    assert_eq!(rc(&format!("{merge}, keepusing(x)")), 610);
    let append = "use id using f, clear\nappend using f, keep(id s)";
    assert_eq!(rc(&format!("{append}\nassert _N == 120")), 0);
}

/// Black-box Stata 19.5: `use` drops the data in memory before it reads the new ones, so that a
/// loop over large files never holds two of them.
#[test]
fn a_failed_use_leaves_the_memory_as_stata_does() {
    const OLD: &str = r#"
clear
set obs 3
gen byte z = 1
label data "old"
label define l 1 "one"
label values z l
char z[c] d
sort z
save old, replace
gen byte y = 2
"#;
    const KEPT: &str = r#"
assert _N == 3 & z == 1 & y == 2 & c(k) == 2 & c(changed) == 1
assert "`c(filename)'" == "old.dta" & "`: data label'" == "old" & "`: sortedby'" == "z"
assert "`: value label z'" == "l" & "`: label l 1'" == "one" & "`z[c]'" == "d"
"#;
    const EMPTY: &str = r#"
assert c(N) == 0 & c(k) == 0 & c(changed) == 0
assert "`c(filename)'`: data label'`: sortedby'`: char _dta[]'" == ""
capture label list l
assert _rc == 111
"#;
    let dir = tempfile::tempdir().unwrap();
    let mut session = StataSession::new(dir.path());
    assert_eq!(run(&mut session, MAKE), 0);
    let whole = fs::read(dir.path().join("f.dta")).unwrap();
    fs::write(dir.path().join("cut.dta"), &whole[..whole.len() / 2]).unwrap();
    fs::write(dir.path().join("head.dta"), &whole[..60]).unwrap();
    // The first byte is one a `.dta` file of Stata 8 to 12 may have, too.
    fs::write(dir.path().join("text.dta"), "name,x\none,1\n".repeat(20)).unwrap();

    for (command, rc, left) in [
        ("use f", 4, KEPT),
        ("use nosuch, clear", 601, KEPT),
        ("use x using nosuch, clear", 601, KEPT),
        ("use f, clear nosuch", 198, KEPT),
        ("use in 0/4 using f, clear", 198, KEPT),
        ("use x if using f, clear", 100, KEPT),
        ("use x if in 0/1 using f, clear", 100, KEPT),
        ("use x in 0/1 if using f, clear", 198, KEPT),
        ("use x using head, clear", 610, KEPT),
        ("use x using text, clear", 610, KEPT),
        ("append using cut", 610, KEPT),
        ("merge 1:1 _n using cut", 610, KEPT),
        ("use head, clear", 610, EMPTY),
        ("use text, clear", 610, EMPTY),
        ("use x using f if, clear", 198, EMPTY),
        ("use cut, clear", 610, EMPTY),
        ("use in 1/2 using head, clear", 610, EMPTY),
        ("use x using cut, clear", 610, EMPTY),
        ("use nosuch using f, clear", 111, EMPTY),
        ("use if z == 1 using f, clear", 111, EMPTY),
        ("use in 50/70 using f, clear", 198, EMPTY),
    ] {
        assert_eq!(run(&mut session, OLD), 0);
        assert_eq!(run(&mut session, command), rc, "{command}");
        assert_eq!(run(&mut session, left), 0, "{command}");
    }

    let elsewhere = "preserve\ncapture use cut, clear\nassert _rc == 610 & c(k) == 0\nrestore";
    assert_eq!(run(&mut session, &format!("{OLD}{elsewhere}{KEPT}")), 0);
    let elsewhere = "frame create other\nframe other: capture use cut, clear\nassert _rc == 610";
    assert_eq!(run(&mut session, &format!("{OLD}{elsewhere}{KEPT}")), 0);
}

#[test]
fn a_subset_of_a_file_in_the_browser_file_system() {
    let mut session = StataSession::with_memory_fs("work", MemoryFs::new());
    let script = format!(
        "{MAKE}\nuse t id if id == 4 using f, clear\nassert _N == 3 & t[2] == \"text 10\"\n\
         use in 60 using f, clear\nassert _N == 1 & id == 20\n\
         merge 1:1 id year using f, keepusing(s)"
    );
    assert_eq!(run(&mut session, &script), 0);
}
