//! Text behind a macro name (`` `i-1' ``), variables in data without observations, and `by()` in
//! `_get_gropts`.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

/// `put key text` keeps a line of results in a file of its own, so that the data can be empty.
const HEAD: &str = r#"clear all
tempname out
tempfile results
postfile `out' str32 key str200 value using "`results'"
global out `out'
program put
    gettoken key 0 : 0
    post $out ("`key'") (`"`0'"')
end
"#;

const TAIL: &str = r#"
postclose $out
use "`results'", clear
* @OBSERVE
"#;

#[track_caller]
fn check(name: &str, body: &str) {
    let mut script = HEAD.to_string();
    for line in body.lines() {
        // Stata keeps a blank at the end of the arguments, and Rustata drops it.
        let end = if line.trim_start().starts_with("put ") {
            "."
        } else {
            ""
        };
        script += &format!("{line}{end}\n");
    }
    script += TAIL;
    let case = DiffCase::new(name, &script).compare_dataset(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("{name} failed: {e}"));
}

/// Behind a name the rest of a reference is ignored, except for a `(` or `[` right behind it.
#[test]
fn text_behind_a_macro_name_parity() {
    let locals = [
        "i-1",
        "i+1",
        "i 1",
        "i - 1",
        "i.x",
        "i*2",
        "i/2",
        "i,2",
        "i#2",
        "i:2",
        "i=2",
        "i<2",
        "i!",
        "i)",
        "i]",
        "i{2}",
        "i\"x\"",
        "i\\2",
        "i;",
        "i.",
        "i(2)",
        "i[2]",
        "i()",
        "i[]",
        "i (2)",
        "i [2]",
        "i-(2)",
        "i.x[2]",
        "-i",
        "+i",
        ".i",
        "(i)",
        "{i}",
        "!i",
        " i",
        " i-1",
        " =1+1",
        " c(level)",
        "=1+1",
        ":word 2 of a b",
        "zz-1",
        "ab-c",
        "abc-1",
        "1-1",
        "1.1",
        "1(2)",
        "2-1",
        "3-1",
        "0-1",
        "0(1)",
        "*-1",
        "*2",
        "_x-1",
        "é-1",
        "i–1",
        "i-j",
        "i-`j'",
        "i`j'",
        "`n'-1",
        "`n'(2)",
        "i-$g",
        "long5678901234567890123456789ab-1",
        "macval(i)",
        "macval(i)-1",
        "macval( i ) x",
        "macval(i-1)",
        "macval(i(2))",
        "macval (i)",
        "macval-1",
        "c(level)-1",
        "r(zork)-1",
        "r-1",
        "c.x",
        "e 1",
        "return-1",
        "return(2)",
        "list-1",
        "Y[note]",
        "Y[note]-1",
        "Y [note]",
        "_dta[a]x",
        "two-1",
        "none-1",
        "i++1",
        "i++ 1",
        "i--(2)",
        "i ++",
        "++i-1",
        "--i 1",
        "i+ +",
        "two++",
        "++two",
        "two-- 1",
        "n++",
        "sum--",
        "++sum-1",
        "sum--[2",
        "dot++",
        "*(2)",
        "*[2]",
        "*++",
        "*-- 1",
        "* (2)",
        "macval(*)",
    ];
    let globals = [
        "g-1", "g+1", "g 1", "g.x", "g(2)", "g[2]", "g:2", "g=2", "g{2}", "g ", " g", "-g", "gg-1",
        "1-1", "é-1", "zz-1", "`gn'-1", "`gn'(2)", "g-`j'", "g`j'", "=1+1", "c(level)", "g-$g",
    ];
    let mut body = String::from(
        r#"program go
    args one two
    local i 3
    local j 5
    local ab 7
    local n i
    local gn g
    local _x under
    local é accent
    local long5678901234567890123456789ab long
    local two "a  b"
    local sum 2+2
    local dot .
    foreach word in macval r c e return list {
        local `word' <`word'>
    }
"#,
    );
    for (at, name) in locals.iter().enumerate() {
        body += &format!("    put l{at} [`{name}'] `i'\n    local i 3\n");
    }
    for (at, name) in globals.iter().enumerate() {
        body += &format!("    put g{at} [${{{name}}}]\n");
    }
    body += r#"end
set obs 2
generate Y = 1
char Y[note] nn
char _dta[a] da
global g 8
global gg 9
global é accent
go one two
"#;
    check("text_behind_a_macro_name_parity", &body);
}

/// The same references where do-files use them: in names, loops, conditions, and options.
#[test]
fn text_behind_a_macro_name_in_commands_parity() {
    check(
        "text_behind_a_macro_name_in_commands_parity",
        r#"program go
    args a b
    local y1 10
    local y2 20
    local y3 30
    local vars x y z
    local dollar "\$g"
    local quoted `"say "hi" now"'
    local i 2
    put names `y`i'' `y`i'-1' `y`i-1'' `y`=`i'-1'' `y`=`i'+1'-4'
    put global `dollar-1' | $`w-1' ${h`i-1'}
    put quotes `quoted.1' "`a-b'" "`b-a'"
    put words `:word `i-1' of `vars-1'' `:word count `vars 1''
    local s 0
    foreach k of numlist 1/3 {
        local s = `s' + `k-1'
        local t `t' `k-1'`k+1'
        scalar s`k-1' = `k*2' + 1
    }
    put loop `s' `t' `=s1' `=s3'
    local k 1
    while `k-0' < 4 {
        local ++k
    }
    put while `k'
    if `i-1' == 2 put if yes
    else put if no
    summarize y`i-1'
    put varlist `r(sum)'
    local i-1 9
    put assigned `i-1' `i'
    mata: st_local("m", "`a-1'")
    put mata `m'
    syntax [anything] [, opt(string)]
    put syntax `opt-1' `anything-1'
end
set obs 3
generate y1 = _n
generate y2 = 10 * _n
global h2 seven
go al be, opt(zed)
"#,
    );
}

const VARIABLES: &str = r#"program make
    args rows
    clear
    quietly set obs `rows'
    generate y = 30 + _n
    generate double d = 7
    replace d = .b if _n == 1
    generate str5 s = "ab" + string(_n)
    generate byte b = _n
end
program show
    args name
    foreach exp in y d s b y+5 !y missing(y) mi(d,b) missing(s) y==0 y>=. cond(y>5,1,2) _n _N ///
        _n+_N y[1] y[_n] d[1]+y s[1] s+"x" strlen(s) sum(y) max(y,.) inrange(y,-1,1) string(y) ///
        real(s) _n==1 e(sample) {
        capture local v = `exp'
        local rc = _rc
        capture scalar v = `exp'
        put `name' `exp' `rc' `v' | `=v' | `=`exp''
    }
end
"#;

/// Where one value is needed and there are no observations: 0 in new data, else what the first row
/// was before `drop` or `keep`, or the last row that `use` read.
#[test]
fn variables_without_observations_parity() {
    check(
        "variables_without_observations_parity",
        &format!(
            r#"{VARIABLES}make 0
show new
make 4
drop if y > 0
show drop_if
make 4
keep if y > 100
put keep_if `=y' `=d' `=s' `=b' `=_n'
make 4
keep in 3/4
drop in 1/2
show drop_in
make 5
drop if mod(b, 2)
gsort -b
quietly keep if mod(b, 2)
show sorted
rename y z
rename (z d) (y2 d2)
put renamed `=y2' `=d2' `=s'
generate later = 5
put later `=y2'
drop b
put dropped `=y2' `=s'
quietly set obs 1
quietly drop if 1
put again `=y2' `=s'
make 300
tempfile f
quietly save "`f'"
use "`f'" if y < 0, clear
put use_if `=y' `=d' `=s' `=b' `=_N'
use s y in 2/9 using "`f'" if y < 0, clear
put use_in `=y' `=s' `=_N'
use "`f'" if _n < 0, clear
put use_n `=y' `=s' `=_N'
make 3
preserve
quietly drop if b
put preserved `=y' `=s'
restore
put restored `=y' `=s'
quietly drop if b > 1
quietly drop if b
preserve
make 2
restore
put twice `=y' `=s'
frame copy default other
put copied `=y' `=s' `=_N'
frame other: put other `=y' `=s' `=_N'
make 3
quietly drop if b
tempfile none
quietly save "`none'", emptyok
quietly append using "`none'"
put appended `=y' `=s' `=_N'
foreach change in "tostring y, replace" "destring s, replace force" "recast str2 s" {{
    make 3
    quietly drop if b
    `change'
    foreach exp in strlen(y) y+1 strlen(s) s+1 {{
        capture local v = `exp'
        put changed `change': `exp' `=_rc'
    }}
}}
"#
        ),
    );
}

/// The commands that take one value, in new data and after `drop`.
#[test]
fn commands_without_observations_parity() {
    check(
        "commands_without_observations_parity",
        &format!(
            r#"{VARIABLES}program returns, rclass
    return scalar a = y
    return scalar b = _n
    return local c = b + 1
end
program options
    syntax [, r(real 5) i(integer 6)]
    put options `r' `i'
end
program commands
    if y == 0 put if zero
    else put if other
    if s == "" put if_text empty
    else if _n == 1 put if_text first
    if missing(d) put if_missing yes
    local k 0
    while b < `k' + 2 & `k' < 9 {{
        local ++k
    }}
    put while `k'
    local n 0
    forvalues i = 2/`=b' {{
        local ++n
    }}
    foreach i of numlist 1/`=_n+1' {{
        local ++n
        local a`i' = b + `i'
        scalar q`i' = b * `i' + _n
        if b < `i' local under `under' `i'
    }}
    put loops `n' `a1' `a2' `=q1' `=q2' `under'
    returns
    put return `r(a)' `r(b)' `r(c)'
    options, r(`=b + .5') i(`=b')
    foreach test in "b == 0" "b == 77" "_n == 5" "_N" {{
        capture assert `test'
        put assert `test' `=_rc'
    }}
    matrix K = (1, 2)
    matrix K[1, _n + 1] = 9
    put matrix `=K[1, _n + 1]' `=el(K, _n, 2)'
    local shown : display %5.2f b "|" s "|" (_n) "|" b[1]
    put display `shown'
    tempname fh
    file open `fh' using "value.txt", write text replace
    file write `fh' %5.2f (b) "|" (s) "|" (_n) "|" (b[1])
    file close `fh'
    file open `fh' using "value.txt", read text
    file read `fh' line
    put file `line'
    file close `fh'
    mata: stata("local m = b + _n")
    put mata `m'
    scalar b = 77
    put scalar `=b' `=scalar(b)' `=scalar(b) + b'
    scalar drop b
    capture local x = nosuch
    put nosuch `=_rc'
end
make 0
commands
make 3
quietly drop if y > 0
commands
make 3
commands
"#
        ),
    );
}

/// `_get_gropts` with `grbyable` and `getbyallowed()`, and what stays an error.
#[test]
fn get_gropts_with_by_parity() {
    let calls = [
        "graphopts(title(a) xtitle(b)) grbyable",
        "graphopts(title(a) by(z))",
        "graphopts(title(a) by(z)) grbyable",
        "graphopts(by()) grbyable",
        "graphopts(by) grbyable",
        "graphopts(by(, total)) grbyable",
        "graphopts(by(z, total)) grbyable getbyallowed(total)",
        "graphopts(by(z, miss)) grbyable",
        "graphopts(by(z, mis title(total))) grbyable",
        "graphopts(by(z w, title(q) legend(off) legend(on) note(n))) grbyable getbyallowed(LEGend note)",
        "graphopts(by(z, leg(off) title(q))) grbyable getbyallowed(LEGend)",
        "graphopts(by(z, le(off) legend)) grbyable getbyallowed(LEGend)",
        "graphopts(by(z, title(a, size(2)) cols(2))) grbyable getbyallowed()",
        "graphopts(by(z) title(a) by(w)) grbyable",
        "graphopts(by(z*)) grbyable",
        "graphopts(by(z z-w)) grbyable",
        "graphopts(by(nosuch)) grbyable",
        "graphopts(by(i.z)) grbyable",
        "graphopts(by(z if w)) grbyable",
        "graphopts(BY(z)) grbyable",
        "graphopts(by(z) foo(1) foo(2)) grbyable getallowed(foo)",
        "graphopts(foo foo(1 2) FOO(3)) getallowed(foo)",
        "graphopts(ba(1)) getallowed(BAr)",
        "graphopts(b(1)) getallowed(BAr)",
        "graphopts(title(a) by(z) foo) gettwoway grbyable",
        "graphopts(title(a) by(z)) gettwoway",
        "graphopts(by(z)) getby",
        "graphopts(by(z)) grby",
        "graphopts(by(z)) grbyab",
        "graphopts(title(a)) nosuch",
        "graphopts(by(z, miss title(q))) grbyable missingallowed",
        "graphopts(by(z, miss total)) grbyable missingallowed",
        "graphopts(by(z, tot total)) grbyable totalallowed",
        "graphopts(by(z, missing missing)) grbyable missingallowed",
        "graphopts(by(z)) missingallowed",
        "graphopts(by(z) foo(1)) getallowed(foo by)",
        "graphopts(by(z) by(w)) getallowed(by)",
        "graphopts(foo(1)) getallowed(foo) gettwoway",
        "graphopts(by(z) by(w, title(q))) grbyable getallowed(by)",
        "graphopts(by(z, nomissing nototal cols(2))) grbyable",
        "graphopts(by(z, nomiss missing)) grbyable missingallowed",
        "graphopts(by(z, title() cols(2))) grbyable getbyallowed(title)",
        "graphopts(foo() bar(2)) getallowed(foo bar)",
        "graphopts(bar(1)) getallowed(baR)",
        "graphopts(foo(1) bar(2)) getallowed(foo) getallowed(bar)",
        "graphopts(by(z)) grbyable(1)",
        "graphopts(by(z)) GRBYABLE",
    ];
    let mut body = String::from(
        "set obs 4\ngenerate z = 1\ngenerate zz = 2\ngenerate w = mod(_n, 2)\ngenerate str1 s = \"a\"\n",
    );
    for (at, call) in calls.iter().enumerate() {
        body += &format!(
            "sreturn clear\ncapture _get_gropts , {call}\nput c{at} `=_rc'\n\
             local all : s(macros)\nput c{at} `: list sort all'\n\
             foreach m in graphopts twowayopts varlist byopts missing total by_legend by_note foo bar {{\n\
             if `\"`s(`m')'\"' != \"\" put c{at} `m' `s(`m')'.\n}}\n"
        );
    }
    check("get_gropts_with_by_parity", &body);
}

/// `_get_gropts` with `gettwoway` and `getcombine`: which options, how short, in which order.
#[test]
fn get_gropts_of_figures_parity() {
    let twoway = "aspectratio b1title b2title caption graphregion l1title l2title legend name note \
                  plotregion r1title r2title recast saving scale scheme subtitle t1title t2title text \
                  title tlabel tline tmlabel tmtick tscale ttext ttick ttitle xlabel xline xmlabel \
                  xmtick xscale xsize xtick xtitle ylabel yline ymlabel ymtick yscale ysize ytick \
                  ytitle rows cols holes iscale imargin";
    let flags = "nodraw draw ycommon xcommon commonscheme altshrink colfirst";
    let twice = |n| {
        twoway
            .split_whitespace()
            .map(move |name| format!("{name}({n}) "))
    };
    let all: String = twice(1).chain(twice(2)).collect();
    let mut lists = vec![format!("{all}{flags} {flags}")];
    let names: Vec<_> = (twoway.split_whitespace())
        .chain(flags.split_whitespace())
        .collect();
    for names in names.chunks(5) {
        // All short forms of a name at once.
        let short = names.iter().flat_map(|name| {
            let arg = if flags.contains(name) { "" } else { "(1)" };
            (1..=name.len()).map(move |end| format!("{}{arg} ", &name[..end]))
        });
        lists.push(short.collect());
    }
    let more = "title() title(b)|title(a) title() title(b) note(c)|name() name(g)|r(1) r1(2) r(3)|\
                title(  a  ) foo( ) foo b(  c d )|title( ) name( )|xlabel(1) xlabel(2, add) ylabel(1)|\
                noycommon noxcom nocol nocolf|nodraw nonodraw|nonodraw nonodraw foo|\
                name(1) title(a)|nodraw(1)|ylabels(1) xticks(2)|TItle(a)|title(a), extra|a b, c d|\
                title(a)title(b)";
    lists.extend(more.split('|').map(|list| list.trim().to_string()));
    let mut body = String::from("generate z = 1\n");
    let mut call = |at: usize, call: String| {
        body += &format!(
            "sreturn clear\ncapture _get_gropts , {call}\nput c{at} `=_rc'\n\
             foreach m in graphopts twowayopts combineopts byopts foo by_legend {{\n\
             if `\"`s(`m')'\"' != \"\" put c{at} `m' `s(`m')'.\n}}\n"
        );
    };
    for (at, list) in lists.iter().enumerate() {
        // The short names do not depend on `getallowed()`.
        let is_short = (1..=names.len().div_ceil(5)).contains(&at);
        let hows = ["gettwoway", "getcombine", "gettwoway getallowed(foo title)"];
        for how in &hows[..if is_short { 2 } else { 3 }] {
            call(at, format!("graphopts({list}) {how}"));
        }
    }
    for other in [
        "graphopts(title(a)) gettwoway getcombine",
        "graphopts(title(a)) getallowed(plot*)",
        "graphopts(title(a)) getallowed(a, b)",
        "graphopts(by(z, cols(2), extra)) grbyable",
        "graphopts(by(z, legend( on ) title(  a ))) grbyable getbyallowed(LEGend)",
        "graphopts(by(1)) grbyable",
        "graphopts(by(z#w)) grbyable",
        "graphopts(by(z)) getallowed(BYlist)",
    ] {
        call(999, other.to_string());
    }
    check("get_gropts_of_figures_parity", &body);
}
