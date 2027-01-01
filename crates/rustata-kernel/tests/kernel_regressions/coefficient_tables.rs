//! Every estimator prints the numbers that it stores in `r(table)`: the same estimates, standard
//! errors, statistics, p-values and limits, in the same order, and no statistic where it stores `.b`.
//! So does `estimates replay`.
//! `ivprobit` is not here: like Stata it hides the parameters `/athrho` and `/lnsigma` of `r(table)`.

use rustata_kernel::session::StataSession;

const DATA: &str = r##"
    set seed 3
    set obs 200
    generate id = ceil(_n / 10)
    generate t = mod(_n - 1, 10) + 1
    generate double x = mod(_n * 7, 13) / 3
    generate double z = mod(_n * 5, 11) / 2 - x / 5
    generate double w = 1 + mod(_n, 4)
    generate double u = mod(id * 7, 9) / 3
    generate double e = mod(_n * 17, 23) / 5 - 2
    generate double y = 1 + .5 * x - .25 * z + u + e
    generate byte rare = _n <= 5
    generate byte b = (x - z / 2 + u - 1 + e * 1.7) > 1
    generate byte o = 1 + (y > 2) + (y > 4)
    generate byte g = 1 + mod(_n * 3, 7) / 3
    generate cnt = floor(max(0, y)) + mod(_n, 3)
    generate double small = 1e-9 * x + 1e-10 * e
    generate psu = mod(id - 1, 4) + 1
    generate str = ceil(id / 5)
    constraint 1 x = z
    svyset psu [pw = w], strata(str)
    quietly stset t, failure(b)
    xtset id t
    program table_rows
        tempname T
        matrix `T' = r(table)
        forvalues j = 1/`=colsof(`T')' {
            if `T'[2, `j'] >= . continue
            display "#" %9.0g `T'[1, `j'] " " %9.0g `T'[2, `j'] " " %8.2f `T'[3, `j'] " " ///
                %5.3f `T'[4, `j'] " " %9.0g `T'[5, `j'] " " %9.0g `T'[6, `j']
        }
    end
"##;

const COMMANDS: &str = "
    regress y x z
    regress y i.g##c.x, vce(robust)
    regress small x z
    regress y x z, vce(cluster id) level(90)
    areg y x, absorb(id)
    cnsreg y x z, constraints(1)
    eivreg y x, reliab(x .8)
    newey y x if id == 1, lag(1)
    ivregress 2sls y (x = z)
    ivregress gmm y (x = z)
    qreg y x
    sureg (y x) (z x t)
    nl (y = {a} + {b}*x)
    gmm (y - {b0} - {b1}*x), instruments(x)
    logit b x z
    logit b x z, or
    logistic b x z
    probit b x z, vce(robust)
    cloglog b x
    clogit b x, group(id) or
    fracreg logit b x
    ologit o x z, or
    mlogit o x z
    mlogit o x z, rrr
    biprobit b rare x
    heckman y x, select(b = x z)
    heckman y x, select(b = x z) twostep
    tobit y x, ll(3)
    truncreg y x, ll(0)
    intreg y y x
    poisson cnt x, exposure(w) irr
    nbreg cnt x
    zip cnt x, inflate(z)
    glm b x, family(binomial) eform
    glm y x
    proportion rare
    proportion rare, over(g)
    proportion rare [pw = w], level(90)
    proportion rare, citype(normal)
    proportion o rare
    mean y, over(g)
    total y x
    svy: regress y x z
    svy: proportion rare
    svy: mean y x
    svy: total y
    svy: logit b x
    stcox x
    streg x, distribution(weibull)
    streg x, distribution(weibull) time
    streg x, distribution(lognormal) tr
    bootstrap, reps(5): streg x, distribution(weibull)
    bootstrap, reps(5): mixed y x || id:, iterate(3)
    bootstrap, reps(5): melogit b x || id:, iterate(3)
    xtreg y x z, fe
    xtreg y x z, fe vce(cluster id)
    xtreg y x z, re
    xtreg y x z, be
    xtreg y x z, mle
    xtlogit b x, re
    xtpoisson cnt x, fe irr
    xttobit y x, ll(2)
    xtgee y x
    xtgls y x
    mixed y x || id:
    mixed y x || id:, stddeviations
    mixed y x || id: x, covariance(unstructured) iterate(3)
    mixed y x || str: || id:, iterate(3)
    melogit b x || id:
    melogit b x || id: x, covariance(unstructured) iterate(3)
    mepoisson cnt x || id:, irr
    metobit y x || id:, ll(2)
    meologit o x || id:
    bootstrap, reps(10): regress y x
    bootstrap, reps(10): mean y x
    bootstrap, reps(10): proportion rare
    bootstrap r = r(mean), reps(10): summarize y
    jackknife: mean y
    nlcom (r: _b[y] / 2) (_b[y] * 1e-9)
";

const REPLAY: &str = "estimates replay";

/// The numbers of a line, without missing values.
fn numbers(line: &str) -> Vec<&str> {
    line.split_whitespace()
        .filter(|cell| cell.parse::<f64>().is_ok())
        .collect()
}

#[test]
fn printed_rows_are_the_columns_of_r_table() {
    let mut session = StataSession::new(std::env::temp_dir());
    session.set_output_enabled(true);
    session.run_script(DATA).unwrap_or_else(|e| panic!("{e}"));
    let mut wrong = Vec::new();
    for command in COMMANDS.lines().map(str::trim).filter(|c| !c.is_empty()) {
        let mut run = |line: &str| {
            session.clear_output();
            match session.run_script(line) {
                Ok(_) => Some(session.take_output()),
                // Some commands cannot show their results again.
                Err(e) if line == REPLAY && e.to_string().contains("not implemented") => None,
                Err(e) => panic!("{command}, {line}: {e}"),
            }
        };
        // Their tables have no tests, though `r(table)` stores them.
        let is_mean = ["mean ", "total ", "proportion "];
        let is_mean = is_mean.iter().any(|name| command.contains(name));
        // The results of `nlcom` are not estimates.
        let shows = [command, REPLAY];
        let shows = &shows[..if command.starts_with("nlcom") { 1 } else { 2 }];
        for &show in shows {
            let Some(printed) = run(show) else { continue };
            let stored = run("table_rows").unwrap_or_default();
            let mut lines = printed.lines().filter_map(|line| line.split_once('|'));
            let rows = stored.lines().filter_map(|line| line.strip_prefix('#'));
            assert!(rows.clone().count() > 0, "{command}, {show}: no r(table)");
            for row in rows {
                let mut wanted = numbers(row);
                if is_mean {
                    wanted.drain(2..4);
                }
                if !lines.any(|(_, cells)| numbers(cells) == wanted) {
                    wrong.push(format!("{command}, {show}: no {row}\n{printed}"));
                    break;
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// What `command` prints after `DATA`.
fn printed(command: &str) -> String {
    let mut session = StataSession::new(std::env::temp_dir());
    session.run_script(DATA).unwrap_or_else(|e| panic!("{e}"));
    session.set_output_enabled(true);
    session.clear_output();
    (session.run_script(command)).unwrap_or_else(|e| panic!("{command}: {e}"));
    session.take_output()
}

#[test]
fn options_hide_tables_and_equations_stay_apart() {
    assert!(!printed("svy, notable: proportion rare").contains('|'));
    let title = "Random-effects parameters";
    assert!(!printed("mixed y x || id:, noretable").contains(title));
    let random = printed("mixed y x || id:, nofetable");
    assert!(random.contains(title) && !random.contains("P>|z|"));
    let again = printed("quietly mixed y x || id:\nmixed, noretable");
    assert!(!again.contains(title) && again.contains("P>|z|"));
    let apart = printed("mixed y x || id: x, nocons || id:, iterate(3)");
    assert_eq!(apart.matches("id: Identity").count(), 2, "{apart}");
}

/// `mi estimate` pools no functions of the parameters, so the parameters themselves stay.
#[test]
fn mi_estimate_keeps_the_parameters_of_ivprobit() {
    let shown = printed(
        "generate double miss = x if mod(_n, 16)
        mi set mlong
        mi register imputed miss
        mi impute regress miss = z, add(2) rseed(1)
        mi estimate, cmdok: ivprobit b (miss = z)",
    );
    let has = |name| shown.contains(name);
    assert!(has("/athrho2_1") && has("/lnsigma2"), "{shown}");
}
