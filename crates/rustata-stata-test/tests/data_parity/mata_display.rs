//! What Mata prints for the value of an expression statement, and the labels and missing codes that
//! `export excel` writes.

use crate::helper_commands::check;

/// One `mata:` line for each definition in `functions`, which have empty lines between them.
fn definitions(functions: &str) -> String {
    let mut out = String::new();
    for function in functions.trim().split("\n\n") {
        out += "mata:";
        let mut lines = function.lines().map(str::trim).peekable();
        while let Some(line) = lines.next() {
            let goes_on = line.ends_with(['{', '}']) || lines.peek() == Some(&"{");
            out += &format!(" {line}{}", if goes_on { "" } else { ";" });
        }
        out += "\n";
    }
    out
}

/// `capture noisily mata:` for each line of `expressions`, after the expression itself.
fn each(expressions: &str) -> String {
    let lines = expressions.trim().lines();
    lines
        .map(|line| format!("display `\"<{line}>\"'\ncapture noisily mata: {line}\n"))
        .collect()
}

#[test]
fn mata_shows_scalars_and_matrices() {
    let script = each(
        r#"
1/3
-1e10
1e-5/3
1e100
2^31
.a
-0
"two  words"
""
"x" + char(10) + "y"
NULL
1..12
(1::12) * (1, 1000) / 7
J(2, 0, .)
J(0, 0, "")
J(0, 0, AssociativeArray())
(1, .a \ .b, -2.5)
(1, 1000 \ 1000, 2)
("a", "bcd" \ "", "añb")
("a", "b" \ "b", "a")
("{it:x}", "y")
("x" + char(9) + "y", "日本")
C(1, -2.25)
C(0, .5)
C(-.5, 0)
C(1/3, 2e10/3)
C(.b)
(1 + 2i, 1/3 \ 1i, -7)
C((1, 2 \ 2, 1), (0, 1 \ -1, 0))
C((1, 2 \ 2, 1), (0, 1 \ 1, 0))
"#,
    );
    check(
        "mata_shows_scalars_and_matrices",
        &format!("set linesize 80\n{script}"),
    );
}

#[test]
fn mata_shows_wide_matrices_in_panels() {
    let mut script = String::new();
    for size in [40, 41, 42, 80] {
        script += &format!("set linesize {size}\n");
        script += &each("1..15\nJ(1, 8, 1000)\nJ(12, 7, 1)");
    }
    script += &each(
        r#"
I(17)
(70 * "x", "y")
(71 * "x", "y" \ "", "z")
("a", 80 * "x" \ 80 * "x", "b")
78 * "x"
79 * "x"
12 * "two words "
"#,
    );
    check("mata_shows_wide_matrices_in_panels", &script);
}

#[test]
fn mata_functions_show_the_values_of_statements() {
    let functions = r#"
real scalar twice(real scalar a) return(2*a)

void changes(real scalar a) a = a + 1

function plain(a) a = a + 1

function sometimes(a)
{
    if (a > 3) return(a)
}

void statements()
{
    real scalar x, i
    real matrix m
    x = 5
    x
    x++
    ++x
    x = x + 2
    (x = 7)
    x + 1
    m = (1, 2 \ 3, 4)
    m
    m[2, .]
    "tail", "two"
    x == 7 ? "yes" : "no"
    J(0, 2, .)
    if (x == 7) -x
    else x
    for (i = 1; i <= 3; i++) i
    while (i > 2) {
        i--
        m[1, i - 1]
    }
    {
        1i
    }
}

void calls()
{
    real scalar x
    x = 1
    twice(3)
    changes(x)
    plain(x)
    sometimes(9)
    sometimes(1)
    (void) twice(4)
    rows(J(3, 2, 1))
    st_local("a", "b")
    st_local("a")
    st_numscalar("s", 4)
    st_numscalar("s")
    printf("no line end ")
    twice(twice(x))
    display("text")
    x = twice(x) ; x
    stata("display 5")
}

real scalar loops(real scalar n)
{
    real scalar i, s
    s = 0
    for (i = 1; i <= n; i++) {
        s = s + mod(i, 7)
        if (mod(i, n / 2) == 0) s
    }
    return(s)
}
"#;
    let calls =
        "mata: statements()\nquietly mata: statements()\nmata: calls()\nmata: loops(20000)\n";
    check(
        "mata_functions_show_the_values_of_statements",
        &format!("set linesize 80\n{}{calls}", definitions(functions)),
    );
}

#[test]
fn exported_labels_and_missing_codes() {
    check(
        "exported_labels_and_missing_codes",
        r#"
set obs 9
generate double v = _n
replace v = . in 2
replace v = .a in 3
replace v = .b in 4
replace v = .z in 5
replace v = 7.25 in 6
replace v = 1234567 in 7
replace v = 8 + 1e-9 in 8
label define words 1 "Yes" .a "Refused" .z "  x " 8 "eight" 9 "nine"
label define some 3 "three"
foreach name in shown fixed day bare none {
    generate double `name' = v
}
label values shown fixed day words
label values bare some
label values none nolabel
format fixed %12.2f
format day %td
rename v plain
program readback
    args what
    preserve
    import excel using t.xlsx, clear allstring
    display "`what'"
    foreach v of varlist _all {
        display "  `v'" _continue
        forvalues i = 1/`=_N' {
            display "|" `v'[`i'] _continue
        }
        display
    }
    restore
end
quietly {
    foreach options in "" "nolabel" "missing(NA)" "firstrow(variables) missing(NA)" {
        export excel using t.xlsx, `options' replace
        noisily readback "`options'"
    }
    export excel shown none in 3/5 using t.xlsx, replace cell(B2)
    noisily readback "part"
}
import excel using t.xlsx, clear
"#,
    );
}
