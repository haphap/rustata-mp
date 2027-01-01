//! `assert` checks most expressions in blocks and the others row by row. Both have to count the same.
//! The counts and return codes below are those of Stata/SE 19.5.

use rustata_kernel::session::StataSession;

const DATA: &str = r#"
clear
set obs 200
gen a = mod(_n, 4)
replace a = . if mod(_n, 9) == 0
replace a = .b if mod(_n, 23) == 0
gen double x = mod(_n * 7, 11) - 3
replace x = . if mod(_n, 13) == 0
gen str4 s = cond(mod(_n, 3) == 0, "ab", "xy")
gen long uid = _n
gen g = ceil(_n / 50)
sort g uid
scalar k = 3
"#;

/// Return code of `line`, and the contradictions and observations it reports.
fn run(session: &mut StataSession, line: &str) -> (i32, Option<(usize, usize)>) {
    session.take_output();
    session
        .run_script(&format!("capture noisily {line}\n"))
        .unwrap();
    let counts = session.take_output().lines().find_map(|text| {
        let words: Vec<&str> = text.split_whitespace().collect();
        match words.as_slice() {
            [
                n,
                "contradiction" | "contradictions",
                "in",
                of,
                "observation" | "observations",
            ] => Some((n.parse().unwrap(), of.parse().unwrap())),
            _ => None,
        }
    });
    (session.last_rc(), counts)
}

/// A clause needs something before it, so these words are names here.
#[test]
fn a_scalar_can_have_the_name_of_a_clause() {
    let mut session = StataSession::new(".");
    session.run_script(DATA).unwrap();
    let scalars = "scalar using = 1\nscalar if = 1\nscalar in = 2\n";
    session.run_script(scalars).unwrap();
    for (line, rc) in [
        ("assert using == 1", 0),
        ("assert using == 2", 9),
        ("assert using", 0),
        ("assert using != 1", 9),
        ("assert using~=2", 0),
        ("assert using + 1 == 2", 0),
        ("assert if == 1", 0),
        ("assert if", 0),
        ("assert if > 1", 9),
        ("assert in == 2", 0),
        ("assert in", 0),
        ("assert in < 2", 9),
        ("assert using == 1 & uid > 0", 0),
        ("assert using == 1 if uid > 2", 0),
        ("assert in == 2 in 1/2", 0),
    ] {
        // On the later passes of a loop, too.
        session
            .run_script(&format!(
                "forvalues i = 1/30 {{\ncapture {line}\nif _rc != {rc} error 9\n}}\n"
            ))
            .unwrap_or_else(|error| panic!("{line}: {error:?}"));
    }
}

#[test]
fn counts_and_return_codes_match_stata() {
    let mut session = StataSession::new(".");
    session.run_script(DATA).unwrap();
    for (line, rc, counts) in [
        ("assert x < .", 9, Some((15, 200))),
        ("assert x", 9, Some((17, 200))),
        ("assert !missing(x, a)", 9, Some((44, 200))),
        ("assert a == .b", 9, Some((192, 200))),
        ("assert a >= . | a < 4", 0, None),
        ("assert s == \"ab\"", 9, Some((134, 200))),
        ("assert s != \"zz\"", 0, None),
        ("assert \"xy\" == s if a == 1", 9, Some((9, 42))),
        ("assert length(s) == 2", 0, None),
        ("assert length(s) == 1 in 3/9", 9, Some((7, 7))),
        (
            "assert x > 0 if a == 1 & x < . in 10/150",
            9,
            Some((12, 29)),
        ),
        ("assert uid == 5 in 5", 0, None),
        ("assert uid == 5 in 6", 9, Some((1, 1))),
        ("assert _n < _N", 9, Some((1, 200))),
        ("assert uid > uid[_n-1]", 9, Some((1, 200))),
        ("assert uid > uid[_n-1] if _n > 1", 0, None),
        ("assert x[_n+1] < . in -5/l", 9, Some((1, 5))),
        ("by g: assert _N == 50 & _n <= 50", 0, None),
        ("by g: assert _n < _N", 9, Some((4, 200))),
        ("by g: assert uid[1] == uid - _n + 1", 0, None),
        ("by g: assert x < . if _n > 40", 9, Some((3, 40))),
        ("assert sum(1) == _n", 0, None),
        ("assert sum(1) == _n if mod(_n, 2)", 9, Some((99, 100))),
        ("assert _N == 200", 0, None),
        ("assert k == 3", 0, None),
        ("assert k == 4", 9, Some((1, 1))),
        ("assert a == k", 9, Some((157, 200))),
        ("assert x < ., fast", 9, None),
        ("assert length(s) == 1, fast", 9, None),
        ("assert x < ., rc0", 0, Some((15, 200))),
        ("assert x < . if a > 100", 9, Some((1, 30))),
        ("assert x > 0 if 0", 0, None),
        ("assert x > 0 if 0, null", 8, None),
        ("assert x > 0 if a > 100 & a < ., null", 8, None),
        ("assert x > 0 if a > 100 & x < 0, null", 9, Some((8, 8))),
        ("assert uid == 3 if uid == 3, null", 0, None),
        ("assert s", 109, None),
        ("assert s == 1", 109, None),
        ("assert nosuch == 1", 111, None),
        ("assert x > 0 if s", 109, None),
        ("assert x > 0 in 5/900", 198, None),
        ("assert inlist(a, 0, 1, 2, 3)", 9, Some((30, 200))),
        ("assert inrange(x, -3, 7)", 9, Some((15, 200))),
        ("assert cond(a == 1, x, 1)", 9, Some((3, 200))),
    ] {
        assert_eq!(run(&mut session, line), (rc, counts), "{line}");
    }
}

#[test]
fn random_draws_are_one_for_each_tested_row() {
    let mut session = StataSession::new(".");
    session.run_script(DATA).unwrap();
    for (line, draws) in [
        ("assert runiform() + x * 0 < 1 | x == .", 200),
        ("assert x > runiform() * 0 in 5/9", 5),
        ("assert x < . if runiform() < 2", 200),
        ("assert uid < runiform(), fast", 1),
        ("assert uid + runiform() < 4, fast", 4),
        ("assert runiform() < 2", 1),
        ("assert x < .", 0),
    ] {
        session.run_script("set seed 5\n").unwrap();
        run(&mut session, line);
        session
            .run_script(&format!(
                "scalar after = runiform()\nset seed 5\nforvalues i = 1/{draws} {{\n\
                 scalar skipped = runiform()\n}}\nassert after == runiform()\n"
            ))
            .unwrap_or_else(|err| panic!("{line}: {err}"));
    }
}

/// One row costs one row: with a pass over the data for each, this would take many minutes.
#[test]
fn assert_in_one_row_does_not_read_the_others() {
    let mut session = StataSession::new(".");
    session
        .run_script(
            "clear\nset obs 1000000\ngen byte one = 1\n\
             forvalues i = 1/20000 {\nassert one == 1 & _n == `i' in `i'\n}\n",
        )
        .unwrap();
}
