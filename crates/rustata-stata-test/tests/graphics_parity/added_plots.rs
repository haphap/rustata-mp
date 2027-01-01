//! Plots that `addplot` puts in a drawn graph, `twoway bar, bartype()`, and the scopes of the options
//! of `coefplot`, against Stata 19.5.
//!
//! `addplot` and `coefplot` are not in the default reference install. To record these goldens, set
//! `RUSTATA_REFERENCE_PLUS_DIR` to a `PLUS` folder with both.

use super::placement_and_overlays::{layers, lines, rc, recorded_by, recorded_text, session};
use rustata_kernel::{PlotLayer, StataScalar};

const DATA: &str = "\
set obs 20
gen x = _n
gen y = 10 + 2*x + mod(x*7, 5)
gen lo = y - 3
gen hi = y + 30
gen byte b = mod(x, 2)
gen m = cond(x == 5, ., y)
gen w = cond(x == 5, ., x)
gen u = mod(x*5, 21)
gen sq = x^2
format sq %td
gen neg = y - 20
label variable y \"The y\"
label variable hi \"The hi\"
label variable lo \"The lo\"";

/// The first command draws a graph, the second one adds to it.
const TWO: &str = "
capture program drop two
program define two
  gettoken first rest : 0, parse(\"~\")
  gettoken tilde second : rest, parse(\"~\")
  `first'
  `second'
end";

const ADDED: &str = r#"
scatter y x ~ addplot: line hi x
twoway (scatter y x) (line lo x), legend(order(2 "B" 1 "A")) ~ addplot: line hi x
twoway (scatter y x) (line lo x), legend(label(1 "A")) ~ addplot: line hi x
twoway (scatter y x) (line lo x), legend(order(2 "B")) ~ addplot: line hi x, legend(label(3 "C"))
twoway (scatter y x) (line lo x), legend(off) ~ addplot: line hi x
twoway (scatter y x) (line lo x), legend(off) ~ addplot: line hi x, legend(on)
twoway (scatter y x) (line lo x), legend(off) ~ addplot: line hi x, legend(order(1 3))
scatter y x, ytitle(YY) xtitle("") title(T) note(N) xlabel(0(10)20) ylabel(0(10)50) ~ addplot: line hi x
scatter y x, title(T) subtitle(S) note(N) ~ addplot: line hi x, xlabel(0(5)20) title("") note(M)
scatter y x, ylabel(12 40) ~ addplot: line hi x
scatter y x, yscale(range(0 160)) ~ addplot: line lo x
scatter y x ~ addplot: line hi x, norescaling
scatter y x ~ addplot: (line hi x, norescaling)
scatter y x ~ addplot: line hi x, ytitle(Q) xtitle(P)
scatter y x, ytitle(YY) xtitle(XX) ~ addplot: line hi x, ytitle("") xtitle("")
twoway (scatter y x) (line lo x, yaxis(2)) ~ addplot: line hi x, yaxis(2)
twoway (scatter y x) (line lo x, yaxis(2)) ~ addplot: line hi x, yaxis(2) ytitle("", axis(2))
twoway (scatter y x) (line lo x, yaxis(2)) ~ addplot: line hi x, yaxis(2) ytitle(R, axis(2))
scatter y x ~ addplot: line hi x, xtitle("", axis(2))
twoway (scatter y x) (line lo x), by(b) ~ addplot: line hi x, legend(off)
scatter y x, name(g1) ~ addplot "g1": line hi x
scatter y x ~ addplot: , title(X)
scatter y x ~ addplot:
scatter y x ~ addplot: line hi x, title("a: b")
scatter y x ~ addplot: lfit y x
scatter y x ~ addplot: (line hi x) || (line lo x)
scatter y x ~ addplot 1: line hi x
scatter y x ~ addplot: twoway line hi x
scatter y x ~ addplot: line nosuch x
scatter y x ~ addplot: line hi x, name(g)
scatter y x ~ addplot: line hi x, saving(g)
scatter y x ~ addplot: line hi x, saving()
scatter y x ~ addplot: line hi x, ytitle("Y2", axis(2))
scatter y x ~ addplot: line hi x, ylabel(0 5, axis(2))
scatter y x ~ addplot: line hi x, xline(5, axis(2))
scatter y x ~ addplot: line hi x, yaxis(2) ytitle("Y2", axis(2))
scatter y x, xaxis(3) ~ addplot: line hi x, xscale(range(0 20) axis(2))
scatter y x ~ addplot: line hi x, by(b)
scatter y x ~ addplot: line hi x, nodraw
scatter y x ~ addplot: line hi x, norescale
scatter y x ~ addplot, title(a): line hi x
scatter y x ~ addplot line hi x
scatter y x ~ addplot nosuch: line hi x
scatter y x, name(g1) ~ addplot g1: line hi x
scatter y x, name(g1) nodraw ~ addplot: line hi x
histogram y ~ addplot: function 0.02, range(10 50)
kdensity y ~ addplot: function 0.02, range(10 50)
graph bar y ~ addplot: line hi x
graph box y ~ addplot: line hi x
graph pie b ~ addplot: line hi x
graph matrix y x ~ addplot: line hi x
scatter y x, by(b) ~ addplot: line hi x
scatter y x, by(b) ~ addplot 0: line hi x
scatter y x, by(b) ~ addplot -1: line hi x
scatter y x, by(b) ~ addplot 1.5: line hi x
scatter y x, by(b) ~ addplot 3: line hi x
scatter y x, by(b) ~ addplot 1 Graph: line hi x
scatter y x, by(b) ~ addplot Graph 2: line hi x, norescaling
line y sq ~ addplot: line hi x, xlabel(100 300) tline(03jan1960)
line sq x, xlabel(, format(%td)) ~ addplot: , xlabel(12) ylabel(100 300)
"#;

/// The texts of a drawn SVG file.
fn texts(svg: &str) -> Vec<&str> {
    let ends = svg.split("</text>");
    let text = |piece: &'_ str| piece.rfind('>').map(|at| at + 1);
    let count = svg.matches("</text>").count();
    ends.take(count)
        .filter_map(|piece| Some(&piece[text(piece)?..]))
        .collect()
}

/// `texts` without the numbers along the axes, which are chosen elsewhere, without notes, which the
/// SVG files of the kernel leave out, and without the headings of panels, which it words differently;
/// sorted.
fn words<'a>(texts: impl IntoIterator<Item = &'a str>) -> Vec<String> {
    let left_out = ["M", "N", "Graphs by b", "b = 0", "b = 1"];
    let is_word = |text: &&str| {
        let is_note = left_out.contains(text) || text.starts_with("kernel = ");
        !text.is_empty() && !is_note && text.parse::<f64>().is_err()
    };
    let words = texts.into_iter().map(str::trim).filter(is_word);
    let mut words: Vec<String> = words.map(String::from).collect();
    words.sort();
    words
}

/// The titles, the texts and the legend of the new graph.
#[test]
fn addplot_makes_axes_and_legend_anew() {
    let commands: Vec<String> = lines(ADDED).map(|line| format!("two {line}")).collect();
    let data = format!("{DATA}{TWO}");
    let stata = recorded_text("graph_added_plots", &data, &commands, |i| {
        format!(
            "if c{i} == \"0\" {{
  quietly graph export g.svg, replace
  file open svg using g.svg, read text
  file read svg line
  while r(eof) == 0 {{
    if regexm(`\"`macval(line)'\"', `\">([^<>]+)</text>\"') {{
      scalar c{i} = c{i} + \"|\" + regexs(1)
    }}
    file read svg line
  }}
  file close svg
}}
"
        )
    });
    let (dir, mut s) = session(&data);
    let mut unlike = Vec::new();
    for (command, stata) in commands.iter().zip(&stata) {
        let mut expected = stata.split('|');
        let stata_rc: i32 = expected.next().unwrap().parse().unwrap();
        let expected = words(expected);
        s.eval("graph drop _all").unwrap();
        let code = rc(&mut s, command);
        let mut found = Vec::new();
        if code == 0 {
            s.eval("graph export g.svg, replace").unwrap();
            let svg = std::fs::read_to_string(dir.path().join("g.svg")).unwrap();
            found = words(texts(&svg));
        }
        if code != stata_rc || found != expected {
            unlike.push((command, (code, found), (stata_rc, expected)));
        }
    }
    assert!(
        unlike.is_empty(),
        "command, kernel, Stata: {unlike:#?}, {} graphs",
        unlike.len()
    );
}

/// The old plots keep their data and the new ones read the data in memory.
#[test]
fn addplot_adds_to_the_plots_of_the_graph() {
    let (_dir, mut s) = session(DATA);
    let points = |layer: &PlotLayer| match layer {
        PlotLayer::Scatter { points, .. } | PlotLayer::Line { points, .. } => points.clone(),
        other => panic!("{other:?}"),
    };
    s.run_script("scatter y x in 1/3, name(g)\nreplace y = -y\naddplot: line y x in 4/5")
        .unwrap();
    let all = layers(&s);
    assert_eq!(points(&all[0]), [(1.0, 14.0), (2.0, 18.0), (3.0, 17.0)]);
    assert_eq!(points(&all[1]), [(4.0, -21.0), (5.0, -20.0)]);
    assert_eq!(s.latest_plot().unwrap().name.as_deref(), Some("g"));

    // A note stays until there is a new one.
    for (command, note) in [
        ("addplot: line hi x", "N"),
        ("addplot: line hi x, note(M)", "M"),
    ] {
        s.run_script(&format!("scatter y x, note(N)\n{command}"))
            .unwrap();
        assert_eq!(s.latest_plot().unwrap().note.as_deref(), Some(note));
    }

    // `r()` is cleared, but not when there is no colon.
    s.run_script("summarize x").unwrap();
    assert_eq!(rc(&mut s, "addplot"), 198);
    assert_eq!(rc(&mut s, "assert r(N) == 20"), 0);
    s.run_script("addplot: scatter y x").unwrap();
    assert_eq!(rc(&mut s, "assert missing(r(N))"), 0);

    // Panels: the same plot in each one that is named.
    for (command, expected) in [
        ("addplot: line hi x", [2, 2]),
        ("addplot 2: line hi x", [1, 2]),
    ] {
        s.run_script(&format!("scatter y x, by(b)\n{command}"))
            .unwrap();
        let plot = s.latest_plot().unwrap();
        let panels: Vec<&str> = plot.panels.iter().map(|panel| panel.id.as_str()).collect();
        let count = |id: &str| {
            layers(&s)
                .iter()
                .filter(|layer| layer.panel() == Some(id))
                .count()
        };
        assert_eq!([count(panels[0]), count(panels[1])], expected, "{command}");
    }

    // Black-box Stata 19.5: these axes are there.
    for (axes, option) in [
        ("1 2", "xline(5, axis(2))"),
        ("1 2", "xscale(range(0 20) axis(2))"),
        ("3", "xscale(range(0 20) axis(3))"),
    ] {
        s.run_script(&format!(
            "scatter y x, xaxis({axes})\naddplot: line hi x, {option}"
        ))
        .unwrap();
    }

    // What is not drawn as Stata does stops.
    s.run_script("scatter y x, by(b)").unwrap();
    assert_eq!(rc(&mut s, "addplot: line hi x, title(new)"), 199);
    s.run_script("line y sq, xla(9)\naddplot: li y x").unwrap();
    assert!(s.latest_plot().unwrap().x_ticks.is_empty());
    // The format of the labels says whether the axis has dates, not that of the variable.
    for (drawn, kept) in [
        (
            "line y sq, xlabel(9, format(%9.0f))\naddplot: line hi sq",
            1,
        ),
        ("line y x, xlabel(9, format(%td))\naddplot: line hi x", 0),
        ("line y x, xlabel(9, format(%tw))\naddplot: line hi x", 0),
        ("line y x, xlabel(9, format(%tq))\naddplot: line hi x", 1),
    ] {
        s.run_script(drawn).unwrap();
        assert_eq!(s.latest_plot().unwrap().x_ticks.len(), kept, "{drawn}");
    }
    s.run_script("scatter y x").unwrap();
    assert_eq!(rc(&mut s, "addplot: line hi x, yaxis(2) norescaling"), 199);
    assert_eq!(rc(&mut s, "addplot: , xlabel(, valuelabel)"), 199);
    s.run_script("scatter y x, name(a, replace)\ngraph combine a, name(c, replace)")
        .unwrap();
    assert_eq!(rc(&mut s, "addplot: line hi x"), 199);
}

const BAR_TYPES: &str = "
twoway bar y x, bartype(spanning)
twoway bar y x, bartype(s)
twoway bar y x, bartype( span )
twoway bar y x, bartype(\"spanning\")
twoway bar y x, bartype(spanning a)
twoway bar y x, bartype(a) bartype(spanning)
twoway bar y x, bartype(\"\") bartype(spanning) bartype()
twoway bar y x, bart(spanning)
twoway bar y x, bartype(`\"spanning\"')
twoway bar y sq, bartype(spanning)
twoway bar y u, bartype(spanning)
twoway bar y u, bartype(spanning) sort
twoway bar m x, bartype(spanning)
twoway bar y w, bartype(spanning)
twoway bar neg x, bartype(spanning)
twoway bar y x, bartype(spanning) barwidth(.3)
twoway bar y x if x > 3, bartype(spanning)
twoway scatter y x, recast(bar) bartype(spanning)
";

/// `bartype(spanning)`: how wide and how high the bars are.
#[test]
fn spanning_bars_reach_the_next_x() {
    let commands: Vec<String> = lines(BAR_TYPES)
        .map(|line| format!("{line} yscale(range(0))"))
        .collect();
    // The first five rectangles of Stata's file are the frame, then each bar has two.
    let stata = recorded_by("graph_spanning_bars", DATA, &commands, |i| {
        format!(
            "if c{i} == \"0\" {{
  quietly graph export g.svg, replace
  file open svg using g.svg, read text
  file read svg line
  local k = 0
  while r(eof) == 0 {{
    if regexm(`\"`macval(line)'\"', `\"<rect .*width=\"([0-9.]+)\" height=\"([0-9.]+)\"\"') {{
      local k = `k' + 1
      if `k' > 5 & mod(`k', 2) == 0 scalar c{i} = c{i} + \" \" + regexs(1) + \" \" + regexs(2)
    }}
    file read svg line
  }}
  file close svg
}}
"
        )
    });
    let (_dir, mut s) = session(DATA);
    for (command, (stata_rc, sizes)) in commands.iter().zip(&stata) {
        assert_eq!((*stata_rc, rc(&mut s, command)), (0, 0), "{command}");
        let [PlotLayer::Area { points, .. }] = &layers(&s)[..] else {
            panic!("{command}")
        };
        let bars: Vec<[f64; 2]> = points
            .chunks(2)
            .map(|top| [top[1].0 - top[0].0, top[0].1.abs()])
            .collect();
        // Both in units of all bars together. The numbers in the file have two decimals.
        let shares = |k: usize, sizes: &[[f64; 2]]| -> Vec<f64> {
            let sum: f64 = sizes.iter().map(|size| size[k]).sum();
            sizes.iter().map(|size| size[k] / sum).collect()
        };
        // Stata's file has no bar without a height.
        let bars: Vec<[f64; 2]> = bars
            .into_iter()
            .filter(|size| size[0] * size[1] > 0.0)
            .collect();
        let sizes: Vec<[f64; 2]> = sizes.chunks(2).map(|size| [size[0], size[1]]).collect();
        for k in 0..2 {
            let (kernel, stata) = (shares(k, &bars), shares(k, &sizes));
            let far = |(a, b): (&f64, &f64)| (a - b).abs() > 1e-4;
            let is_unlike = kernel.len() != stata.len() || kernel.iter().zip(&stata).any(far);
            assert!(!is_unlike, "{command}\nkernel {kernel:?}\nStata  {stata:?}");
        }
    }
}

/// Where `bartype()` may stand, and what else it may hold.
#[test]
fn bartype_belongs_to_bars() {
    let (_dir, mut s) = session(DATA);
    for (command, expected) in [
        ("twoway bar y x, bartype(stacked)", 0),
        ("twoway bar y x, bartype()", 0),
        ("twoway bar y x, bartype(a) bartype(b)", 0),
        ("twoway area y x, bartype(spanning)", 0),
        ("twoway spike y x, bartype(spanning)", 0),
        ("twoway dropline y x, bartype(spanning)", 0),
        ("twoway dot y x, bartype(spanning)", 0),
        ("twoway (bar y x, bartype(spanning)) (line y x)", 0),
        ("twoway bar y x, bartype", 198),
        ("twoway bar y x, bar(spanning)", 198),
        ("twoway bar y x, BARTYPE(spanning)", 198),
        ("twoway (bar y x) (line y x), bartype(spanning)", 198),
        ("twoway rcap y hi x, bartype(a)", 198),
        ("scatter y x, bartype(a)", 198),
        ("graph bar y, bartype(spanning)", 198),
        // Stata draws these.
        ("twoway bar y x, bartype(spanning) horizontal", 199),
        ("twoway bar y x, bartype(spanning) mlabel(x)", 199),
        ("twoway function y = x, recast(bar) bartype(spanning)", 199),
    ] {
        assert_eq!(rc(&mut s, command), expected, "{command}");
    }
    // The last type counts, and the others are normal bars.
    for types in [
        "bartype(spanning) bartype( ) bartype()",
        "bartype(\"\" spanning)",
    ] {
        s.run_script(&format!("twoway bar y x, {types}")).unwrap();
        assert!(matches!(&layers(&s)[..], [PlotLayer::Bar { .. }]));
    }
}

/// The options of a model come before those of `p#()`, of `||` and of the whole graph; only the
/// innermost ones count, also of `keep()` and `drop()`.
const SCOPES: &str = "
m1 m2, p1(drop(x)) p2(drop(z))
(m1, drop(x)) m2, drop(z)
(m1, keep(x)) m2, keep(z)
(m1, keep(x)) m2, drop(x)
(m1, keep(x)), p1(keep(z))
(m1, level(99)), p1(level(90))
m1, p1(level(90)) level(99)
m1, drop(x) || m2 ||, drop(z)
m1, drop(x) || m2, p1(keep(z))
m1 m2 || m2 m1, p2(drop(x))
(m1 \\ m2) m1, p2(drop(x))
m1 m2, p1(rescale(10)) p2(offset(-.3))
m1 m2, p1(noci) p2(level(80))
m1 m2, p1(eform(x)) p2(noeform)
m1 m2, eform(x) p2(noeform)
(m1, noeform) m2, eform
(m1, eform(x)) m2, eform(z)
m1 m2, p1(df(5))
m1 m2, p1(omitted)
(m1, noomitted), omitted
(m1, omitted) m2, noomitted
(m1, nobaselevels), baselevels
m1 m2, noomitted nobaselevels
m1 m2, noomit nobase
m1 m2, p3(drop(x)) p20(drop(z))
m1 m2, p1(drop(x)) p1(msymbol(S))
m1 m2, p1() p2(,)
m1, omitted baselevels
m1, keep(z2 1.g 2.g)
m1, keep(z2 1.g 2.g) omitted baselevels
m1, keep(o.z2 1b.g x) omitted baselevels
m1, drop(z2 1b.g) omitted baselevels
m1 m3, omitted
m1 (m2, offset(.1)) m3,
(m1, offset(.1)) (m2, offset(-.1)),
m1 m2, p1(offset(.1))
m1, offset(.1) || m2,
m1, offset(.3) || m2 ||, offset(.1)
(m1, offset(.3)) || m2, offset(.1) ||,
(m1, offset(.1)) || (m2, offset(.3)) || m3,
m1 m2 || m1, offset(.2) ||, offset(.5)
m1 m2, offset(.1) || m2, offset(.2) ||,
m1, offset(.1) || m2 m3 ||, p1(offset(.3))
m1 m3 m2, keep(z2) p3(offset(.1))
m1 m2 m3, vertical p2(offset(-.3))
m1 m2 || m2, offset(.2) ||, vertical bycoefs
m4,
m4, omitted keep(L.z L.z2)
m4, omitted keep(oL.z)
m1, eform eform(x)
m1, eform() noeform
(m1, eform()) m2, eform(z)
(m1, eform( )) m2, eform(x)
m1 m2, eform( ) eform
m1 m2, noeform nooffsets
m1 m2, noomitted level(90) nobaselevels nooffsets
m1 m2, p1(noomitted nobogus)
m1 m2, p1(noeform eform(x))
(m1, recast(bar) barwidth(.2) citop) m2,
m1 m2, p1(recast(bar) barwidth(.2))
m1 m2, p1(order(z x))
m1 m2, p1(vert)
(m1, horizontal) m2,
m1 m2, p1(drop(x)) p1(drop(z))
m1 m2, p21(drop(x))
m1 m2, p0(drop(x))
m1 m2, p01(drop(x))
m1 m2, P1(drop(x))
m1 m2, p1
m1 m2, p1(vertical)
m1 m2, p1(nosuch)
(m1, p1(drop(x))) m2,
m1, p1(drop(x)) || m2, drop(z)
m1 m2, noomitted(1)
m1 m2, omitted noomitted
m1 m2, p1(omitted noomitted)
m1 m2, eform noeform
m1 m2, noeform noeform
m1 m2, noom
m1 m2, omitted omitted
m1 m2, keep(x) keep(z)
(m1, drop(x) drop(z)) m2,
m1 m2, eform eform
(m1, vertical) m2,
(m1, format(%9.2f)) m2,
";

const FITS: &str = "\
set obs 60
gen x = _n
gen y = 10 + 2*x + mod(x*7, 5)
gen z = mod(x*x, 11)
gen z2 = 2*z
gen g = 1 + mod(x, 3)
quietly regress y x z z2 i.g
estimates store m1
quietly regress y x z
estimates store m2
quietly regress y z2 z x
estimates store m3
tsset x
quietly regress y L.z L.z2
estimates store m4";

/// The rows that `generate()` makes, added to the scalar `c{i}`.
fn rows_of_coefplot(i: usize) -> String {
    format!(
        "if c{i} == \"0\" {{
  quietly count if __at < .
  forvalues r = 1/`r(N)' {{
    foreach v in by plot at b ll1 df {{
      scalar c{i} = c{i} + \" \" + string(__`v'[`r'], \"%10.0g\")
    }}
  }}
}}
capture drop __*
"
    )
}

#[test]
fn coefplot_reads_options_from_the_innermost_scope() {
    let commands: Vec<String> = lines(SCOPES)
        .map(|line| format!("coefplot {line} generate nodraw"))
        .collect();
    let stata = recorded_by("coefplot_option_scopes", FITS, &commands, rows_of_coefplot);
    let (_dir, mut s) = session(FITS);
    for (command, (stata_rc, expected)) in commands.iter().zip(&stata) {
        let code = rc(&mut s, command);
        assert_eq!(code, *stata_rc, "{command}");
        s.run_script(&format!("scalar c0 = \"{code}\"\n{}", rows_of_coefplot(0)))
            .unwrap();
        let Some(StataScalar::String(text)) = s.scalar("c0") else {
            panic!("{command}")
        };
        let number = |word: &str| word.parse().unwrap_or(f64::NAN);
        let rows: Vec<f64> = text.split_whitespace().skip(1).map(number).collect();
        // `generate()` stores floats, and missing values are the same as missing ones only.
        let same = |(a, b): (&f64, &f64)| {
            a.is_nan() && b.is_nan() || (a - b).abs() <= 2e-6 * (1.0 + b.abs())
        };
        let all = rows.len() == expected.len() && rows.iter().zip(expected).all(same);
        assert!(all, "{command}\nkernel {rows:?}\nStata  {expected:?}");
    }
}
