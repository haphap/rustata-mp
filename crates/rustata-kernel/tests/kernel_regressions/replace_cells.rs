//! `replace` in a few rows of a variable: the rows that change, and the undo after an error.

use rustata_kernel::dataset::StataNum;
use rustata_kernel::session::{StataMissing, StataSession};

/// 40 rows, so that `in 1/4` is a small part of them and `in 1/30` a large one.
const DATA: &str = r#"clear
quietly set obs 40
gen byte b = _n
gen str2 s = "s" + string(mod(_n, 7))
gen strL t = "text " + string(_n)
format s %-5s
sort b
"#;

fn session(script: &str) -> StataSession {
    let mut session = StataSession::new(std::env::temp_dir());
    session.run_script(DATA).expect("data");
    session.run_script(script).expect(script);
    session
}

/// The third changed row stops the command. Before it, one value fits the variable and one makes
/// it wider: nothing of that may stay.
#[test]
fn an_error_in_a_later_row_restores_values_type_format_and_sort_order() {
    let before = session("");
    for (var, fits, wider) in [
        ("b", "5", "1000"),
        ("s", "\"z\"", "\"a longer text\""),
        ("t", "\"\"", "\"another text\""),
    ] {
        for rows in ["in 1/4", "in 1/30", "if b < 5", "if b < 5 & s != \"\""] {
            let stops = if var == "b" { "\"text\"" } else { "7" };
            let after = session(&format!(
                "capture replace {var} = cond(_n == 1, {fits}, cond(_n == 2, {wider}, {stops})) {rows}
                 assert _rc == 109"
            ));
            assert_eq!(before.dataset(), after.dataset(), "{var} {rows}");
            assert_eq!(
                before.dataset().sort_keys(),
                after.dataset().sort_keys(),
                "{var} {rows}"
            );
        }
    }
}

#[test]
fn a_loop_over_the_rows_of_a_long_text_changes_each_row_once() {
    session(
        r#"
forvalues i = 1/40 {
    replace t = t + "/" + string(`i') in `i'
    replace t = t[_n-1] + "|" + t in `i' if mod(`i', 10) == 0
}
assert t == "text " + string(b) + "/" + string(b) if mod(b, 10)
assert t == "text " + string(b - 1) + "/" + string(b - 1) + "|text " + string(b) + "/" + string(b) if mod(b, 10) == 0
replace t = "" in 3
replace t = "x" * 3000 if b == 4
assert t[3] == "" & strlen(t[4]) == 3000 & t[5] == "text 5/5"
"#,
    );
}

/// Blocks in which most rows are taken are computed as a whole, others row by row.
#[test]
fn a_condition_takes_exactly_its_rows_whatever_their_share() {
    for (rows, threads) in [(1_000, 1), (40_000, 4)] {
        let mut session = StataSession::new(std::env::temp_dir());
        session
            .run_script(&format!(
                "clear
                 set processors {threads}
                 quietly set obs {rows}
                 set seed 5
                 gen double x = rnormal() * 90
                 gen double m = cond(runiform() < .3, cond(runiform() < .5, ., .c), x)
                 gen double w = runiform()
                 replace w = 1 in 200/400
                 replace w = 0 in 401/600
                 gen long g = ceil(_n / 7)
                 sort g"
            ))
            .expect("data");
        for (exp, same_group) in [
            ("3", ""),
            ("m", ""),
            ("x * 2 - m", ""),
            ("x / w", ""),
            ("exp(x) + abs(m)", ""),
            ("normal(x)", ""),
            ("cond(x > 0, m, -x)", ""),
            ("x - x[_n-1]", "by g: "),
            ("_n * 100 + _N", "by g: "),
            ("missing(m) | x > 3", ""),
        ] {
            for limit in [".02", ".2", ".5", ".95"] {
                for kind in ["byte", "int", "long", "float", "double"] {
                    if threads > 1 && (limit == ".2" || kind == "int" || kind == "long") {
                        continue;
                    }
                    let script = format!(
                        "capture drop on-both
                         {same_group}gen byte on = w < {limit}
                         {same_group}gen {kind} all = {exp}
                         {same_group}gen {kind} some = {exp} if w < {limit}
                         {same_group}gen {kind} other = 7
                         {same_group}replace other = {exp} if w < {limit}, nopromote
                         gen {kind} start = x
                         gen {kind} both = x
                         {same_group}replace both = {exp} if w < {limit} & both > 0, nopromote"
                    );
                    session.run_script(&script).expect(&script);
                    let data = session.dataset();
                    let column = |name: &str| {
                        let at = data.variable_index(name).expect(name);
                        data.variables()[at].data()
                    };
                    let [on, all, some, other, start, both] =
                        ["on", "all", "some", "other", "start", "both"].map(column);
                    for row in 0..rows {
                        let taken = on.get_num(row) == Some(StataNum::Finite(1.0));
                        let old = start.get_num(row).expect("a number");
                        let above = !matches!(old, StataNum::Finite(value) if value <= 0.0);
                        let new = all.get_num(row).expect("a number");
                        let seven = StataNum::Finite(7.0);
                        let dot = StataNum::Missing(StataMissing::Dot);
                        for (name, column, wanted) in [
                            ("some", some, if taken { new } else { dot }),
                            ("other", other, if taken { new } else { seven }),
                            ("both", both, if taken && above { new } else { old }),
                        ] {
                            let found = column.get_num(row).expect("a number");
                            assert_eq!(found, wanted, "{name}, row {row}\n{script}");
                        }
                    }
                }
            }
        }
    }
}

/// A block is computed as a whole, but only the values of its own rows can change the type.
#[test]
fn a_value_outside_the_condition_does_not_change_the_type() {
    session(
        r#"
replace b = 1
replace b = cond(_n == 5, 1000, 2) if _n != 5
assert "`: type b'" == "byte" & b == cond(_n == 5, 1, 2)
replace b = cond(_n == 5, 1000, b + 1) if b != 1
assert "`: type b'" == "byte" & b == cond(_n == 5, 1, 3)
replace b = 1000 if b == 77
assert "`: type b'" == "byte"
replace b = cond(_n == 5, 1000, 4) if _n != 6
assert "`: type b'" == "int" & b == cond(_n == 5, 1000, cond(_n == 6, 3, 4))
"#,
    );
}
