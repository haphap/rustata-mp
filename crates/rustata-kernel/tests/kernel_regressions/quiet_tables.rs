//! Commands leave the same results behind whether somebody sees their tables or not.

use rustata_kernel::StataSession;

const DATA: &str = "set obs 400
set seed 3
gen g = mod(_n * 7, 23)
gen str3 s = \"v\" + string(mod(_n, 5))
gen b = mod(_n * _n, 3)
gen x = round(rnormal(), .1)
gen w = 1 + mod(_n, 4)
replace x = . in 5/9
label define g 1 \"one\" 2 \"two\"
label values g g
set sortseed 9
";

const COMMANDS: [&str; 24] = [
    "tabulate g, matcell(f) matrow(v)",
    "tabulate s, generate(d)",
    "tabulate g [aw = w], missing",
    "tabulate x if x > 50",
    "tabulate g b, matcell(f) matrow(v) matcol(u)",
    "tabulate s b, row column cell nofreq",
    "tabulate g b, chi2 lrchi2 V gamma taub",
    "tabulate s b in 1/9, exact",
    "tabulate g b, summarize(x)",
    "tab1 g s b",
    "tab2 g s b, chi2",
    "tabulate g, generate(1bad)",
    "duplicates report g",
    "duplicates report g b if x > 0",
    "duplicates list g s in 1/125",
    "duplicates examples b",
    "duplicates examples x if x > 50",
    "duplicates drop g b, force",
    "codebook",
    "codebook g x if b == 1",
    "correlate g b x",
    "oneway x b, tabulate bonferroni",
    "oneway x g, noanova nomeans",
    "version 16: table g b, contents(mean x freq) replace",
];

/// Everything that a later command can see: results, matrices, the data and the numbers of `sort`.
const LOOK: &str = "display _rc \" \" c(sortseed) \" \" c(rngstate)
return list
capture noisily matrix list r(C)
capture noisily matrix list f
capture noisily matrix list v
capture noisily matrix list u
describe
gsort g -b
list in 1/30
";

#[test]
fn a_quiet_table_leaves_the_same_results() {
    let after = |command: &str| {
        let mut s = StataSession::new(".");
        s.run_script(DATA).unwrap();
        s.run_script(&format!("capture {command}\n")).unwrap();
        s.clear_output();
        s.run_script(LOOK).unwrap();
        s.output().to_string()
    };
    for command in COMMANDS {
        assert_eq!(
            after(command),
            after(&format!("noisily {command}")),
            "{command}"
        );
    }
}

/// `noisily` inside of `quietly`, and a log file, show the table all the same.
#[test]
fn a_table_that_somebody_sees_is_complete() {
    let shown = |script: &str| {
        let mut s = StataSession::new(".");
        s.run_script(DATA).unwrap();
        s.clear_output();
        s.run_script(script).unwrap();
        s.output().to_string()
    };
    for command in COMMANDS {
        let plain = shown(&format!("capture noisily {command}\n"));
        let inside = shown(&format!("quietly {{\ncapture noisily {command}\n}}\n"));
        assert_eq!(plain, inside, "{command}");
        assert_eq!(shown(&format!("capture {command}\n")), "", "{command}");
        // These show an error or one line, not a table.
        let is_short = ["> 50", "1bad", "force", "replace"];
        let has_table = !is_short.iter().any(|&part| command.contains(part));
        assert!(
            !has_table || plain.lines().count() > 1,
            "{command}: {plain}"
        );
    }
}
