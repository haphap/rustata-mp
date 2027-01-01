//! A command with `if g == #` gives what it gives when the data have only these rows, to the last
//! bit, whichever way the rows of the group are found: a loop over groups finds them by an index.

use rustata_kernel::session::StataSession;

const DATA: &str = "set seed 5
set obs 2400
generate int g = 1 + mod(_n * 7, 24)
generate str8 s = \"n\" + string(g)
generate int id = ceil(_n / 96)
generate int t = mod(floor((_n - 1) / 24), 4)
generate byte d = runiform() > .4
generate byte d2 = runiform() > .5
generate double y = rnormal() * 1e6
generate double x = y / 3 + rnormal() * 1e6
replace y = .a if mod(_n, 31) == 0
replace x = . if mod(_n, 29) == 0
";

const COMMANDS: &[&str] = &[
    "ttest y IF, by(d)",
    "ttest y IF, by(d) unequal reverse",
    "ttest y == .5 IF",
    "ttest y == x IF",
    "ttest y == x IF, unpaired welch",
    "signrank y = x IF",
    "ksmirnov y IF, by(d)",
    "ksmirnov y = normal(y / 1e6) IF",
    "_pctile y IF, nq(4)",
    "_pctile y [aw=abs(x)] IF, p(5 50 77.7)",
    "ranksum y IF, by(d)",
    "kwallis y IF, by(t)",
    "median y IF, by(d)",
    "prtest d IF, by(d2)",
    "sdtest y IF, by(d)",
    "sdtest y == x IF",
    "signtest y = x IF",
    "oneway y t IF",
    "anova y t##c.x IF",
    "reghdfe y x IF, absorb(t)",
    "xtreg y x IF, fe",
    "xtreg y x IF, re",
    "centile y IF, centile(5 50 77.7)",
    "pwcorr y x d IF",
    "pwcorr y x [aw=id] IF, listwise",
    "inspect y IF",
    "codebook d s IF",
    "codebook d s IF, compact",
    "estpost summarize y x IF",
    "estpost summarize y x IF, listwise detail",
    "nl (y = {a} + {b=.1} * x) IF",
    "nl (y = {a} + {b=.1} * x + {c} * d) IF",
];

fn session() -> StataSession {
    let mut session = StataSession::new(".");
    session.set_output_enabled(false);
    session.run_script(DATA).unwrap();
    session.run_script("xtset id\n").unwrap();
    session
}

fn results(session: &mut StataSession, command: &str) -> String {
    session
        .run_script(command)
        .unwrap_or_else(|error| panic!("{command}: {error}"));
    let (r, e) = (session.r_returns(), session.e_returns());
    let mut all = format!("{:?}\n{:?}", r.scalars, r.matrices);
    if ["anova", "reghdfe", "xtreg", "estpost", "nl"]
        .iter()
        .any(|name| command.starts_with(name))
    {
        all += &format!("{:?}\n{:?}", e.scalars, e.matrices);
    }
    all
}

#[test]
fn a_group_in_a_loop_gives_the_results_of_its_rows_alone() {
    std::thread::scope(|threads| {
        for command in COMMANDS {
            threads.spawn(move || {
                let mut looped = session();
                for k in 1..=9 {
                    let of_group = command.replace("IF", &format!("if g == {k}"));
                    let of_text = command.replace("IF", &format!("if s == \"n{k}\""));
                    let in_loop = results(&mut looped, &of_group);
                    assert_eq!(in_loop, results(&mut looped, &of_text), "{of_group}");
                    let mut alone = session();
                    alone.run_script(&format!("keep if g == {k}\n")).unwrap();
                    let of_all = command.replace("IF", "");
                    assert_eq!(in_loop, results(&mut alone, &of_all), "{of_group}");
                }
            });
        }
    });
}
