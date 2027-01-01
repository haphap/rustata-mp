//! The slices, labels and keys of `graph pie`, against the SVG files of Stata 19.5.

use super::placement_and_overlays::{lines, rc, recorded_text, session};

const DATA: &str = r#"
set obs 12
gen y = mod(_n*5,7)+1
gen y2 = y+2
gen y3 = 3*mod(_n,3)+0.5
gen g = mod(_n,4)+1
gen z = cond(_n==3,-2,y)
gen neg = -y
gen byte h = _n>6
gen str1 s = cond(g<3,"a","b")
gen m = cond(_n==2,.,g)
gen ym = cond(_n<4,.,y)
gen zero = 0
gen none = .
gen u = 1+mod(_n*3,5)+_n/10
gen c = cond(g==1,3,cond(g==2,1,cond(g==3,4,2)))
gen n2 = cond(g==2 & h,-1,cond(g==2,9,1))
gen w = 1+mod(_n,2)
gen ord = cond(g==2,.,g*10)
gen str2 ords = cond(g==2,"",string(5-g))
gen hm = cond(_n<=6,mod(_n,2)+1,.)
gen g2 = cond(_n<=6,mod(_n,3)+1,4)
gen ord2 = cond(g2==4,1,g2*10)
gen big = 99000
gen tiny = 1
gen nine = mod(_n,9)
label define gl 1 "One" 2 "Two" 3 "Three" 4 "Four"
gen gv = g
label values gv gl
label variable y "Label of y"
"#;

const CASES: &str = r#"
y y2 y3
y, over(g)
, over(g)
y, over(gv) plabel(_all name)
y, over(s)
y
y, legend(on)
y y2 y3, angle0(0)
y y2 y3, angle0(-400)
y y2 y3, ang(30) noclockwise
y y2 y3, nocl noclockwise
y y2 y3, noclockwise cl
y y2 y3, clockwise(1)
y y2 y3, angle0(inf)
y y2 y3, angle0("30")
y y2 y3, noc
y y2 y3, an(0)
y y2 y3, angle0(x)
y y2 y3, angle0()
y y2 y3, angle0(0) angle0(20)
y y2 y3, sort
y y2 y3, sort descending
y y2 y3, descending
u, over(g) sort
u, over(g) sort descending plabel(1 name)
u, over(g) sort(c)
u, over(g) sort(c) des
u, over(g) sort()
u, over(g) sort(nosuch)
u, over(g) sort sort
u, over(g) sort(ord) plabel(_all name)
u, over(g) sort(ord) descending plabel(_all name)
u, over(g) sort(ords) descending
u, over(g) sort(ord w)
u, over(g2) sort(ord2) des
y, over(g2) by(hm) sort(ord2) pie(1, color(red)) plabel(1 name)
y, over(g2) by(hm, missing) plabel(_all sum)
y, over(g2) by(hm) allcategories
y, over(g, descending)
y y2, over(g)
y y2 y3, plabel(_all percent)
y y2 y3, plabel(_all sum)
y y2 y3, plabel(_all name)
y y2 y3, plabel(2 "some text")
y y2 y3, plabel(1 per) plabel(2 sum) plabel(3 na)
y y2 y3, plabel(_all percent) plabel(2 sum, gap(20))
y y2 y3, pl(1 percent) plabel(7 percent) plabel()
y y2 y3, plabel(1 2 percent)
y y2 y3, plabel(1/2 percent)
y y2 y3, plabel(percent)
y y2 y3, plabel(_all)
y y2 y3, plabel(1 bogus)
y y2 y3, plabel(1 su)
y y2 y3, plabel(0 percent)
y y2 y3, plabel(_all percent, format(%4.1f) gap(10))
y y2 y3, plabel(_all sum, form("%9.2f") gap(-10))
y y2 y3, plabel(_all percent, gap(large) color(red) size(large))
y y2 y3, plabel(_all percent, gap(*2) co("0 0 255") si(vsmall))
y y2 y3, plabel(_all percent, gap(x) size(x))
y y2 y3, plabel(_all percent, size(*2) placement(c) nobox)
y y2 y3, plabel(_all percent, size(tiny))
y y2 y3, plabel(_all percent, size(5))
y y2 y3, plabel(_all percent, bogus)
y y2 y3, plabel(_all percent, ring(0))
y y2 y3, plabel(_all percent, ga(5))
y y2 y3, plabel(_all percent, gap(5) gap(6))
y y2 y3, plabel(_all percent, c(red) s(large) for(%4.1f) j(center) a(middle))
y y2 y3, plabel(1 percent, b bfcolor(yellow) blc(red) blwidth(thick) nobexpand)
y y2 y3, plabel(1 percent, size(large) si(large))
y y2 y3, plabel(1 percent, color)
y y2 y3, plabel(1 percent, box(1))
y y2 y3, plabel(_all percent, format()) plabel(1 sum, format("") gap(20pt))
y y2 y3, plabel(_all "a" "b") plabel(2 "c" d, gap(20))
y y2 y3, plabel(1 percent, size(quarter))
y y2 y3, pie(1, explode)
y y2 y3, pie(2, explode(10)) plabel(_all percent)
y y2 y3, pie(_all, explode)
y y2 y3, pie(1, explode(large) color(red))
y y2 y3, pie(1, explode(10)) pie(2, explode(20))
y y2 y3, pie(1, explode(10)) pie(1, explode(20)) noclockwise
y y2 y3, pie(1, explode) pie(1, color(red))
y y2 y3, pie(1 3, explode(small))
y y2 y3, pie(1, explode(-10))
y y2 y3, pie(1, expl)
y y2 y3, pie(1, bogus)
y y2 y3, pie(1, explode explode)
y y2 y3, pie(0, color(red))
y y2 y3, pie()
y y2 y3, pie(1)
y y2 y3, pie(1, explode(20)) pie(1, explode())
y y2 y3, pi(1, color)
y y2 y3, by(h)
u, over(g) by(h) plabel(_all sum)
y y2 y3, by(h, total) plabel(_all percent)
y if g>2 | h, over(g) by(h)
y y2 y3, legend(off)
y y2 y3, legend(label(1 "A"))
y y2 y3, legend(order(2 1))
y, over(g) legend(label(2 "two") order(4 2))
y z
z, over(g)
neg y
neg, over(g)
neg
n2, over(g) by(h)
n2 y, by(h) plabel(_all sum)
zero y y2, plabel(_all percent)
y zero
zero
none y
none, over(g)
y, over(none)
y if g>9, over(g)
y if _n==1, over(g)
y if g!=2, over(g) allcategories
y, over(m)
y, over(m) missing plabel(_all sum)
y, over(m) mis
y ym, cw plabel(_all sum)
y ym, plabel(_all sum)
y [fw=g], over(g) plabel(_all sum)
y y2 [aw=w], plabel(_all sum)
ym y2 [aw=w], plabel(_all sum)
ym [aw=w], over(g) plabel(_all sum)
ym [aw=w], over(g) by(h) plabel(_all sum)
ym y2 [aw=w], cw plabel(_all sum)
[aw=w], over(m) plabel(_all sum)
y y2 [pw=w], plabel(_all sum)
y y2 [iw=w]
y y2, intensity(50) intensity(20)
y y2, inte
y y2, line(lwidth(thick) lcolor(red))
y y2, line(lpattern(dash))
y y2, line(lcolor(red)) line(lcolor(blue))
y y2 y3, pcycle(2)
y y2 y3, pcycle(x)
y y2 y3, pcyc(1) pcycle(2)
y y2, ptext(0 0 "m" 90 25 "k")
y y2, ptext(45 10 "a", color(red)) angle0(0)
y y2, ptext(0 25 "l1" "l2" 90 25 "other") pie(1, explode(10))
y y2, ptext("0" "25" "a" 90 25)
y y2, ptext(0 25 hi)
y y2, ptext(0 25 hi there)
y y2, ptext(abc 25 "hi")
y y2, ptext(nan 25 "hi")
y y2, ptext(0 25 "a", gap(5))
y y2, plabel
big zero, by(h)
big tiny, by(nine)
big tiny, angle0(45)
big tiny, angle0(60)
y y2, plabel(1 percent, color(red%50) angle(45))
y y2, ptext(0 25 "a", color(blue%30))
y y2, plabel(1 percent, angle)
u, over(g) sort("")
y y2 y3, pie(1, explode(20)) pie(1, explode(""))
y y2 y3, xtitle("X")
y y2 y3, ylabel(none)
y y2 y3, yline(1)
y y2 y3, xscale(off)
y y2 y3, ylines(1)
y y2 y3, text(1 1 "a")
y y2 y3, aspectratio(1)
y y2, bogus
s y
, bogus
"#;

/// Of each graph file: the slices, whole pies, and texts with their size, color and anchor.
const OBSERVE: &str = r#"program observe
if `1' == "0" {
  quietly graph export g.svg, replace
  file open svg using g.svg, read text
  file read svg line
  while r(eof) == 0 {
    local mark
    if regexm(`"`macval(line)'"', `"<path d="(M[^"]* A[^"]*)" style"') local mark = "P " + regexs(1)
    if regexm(`"`macval(line)'"', `"<circle cx="([0-9.]+)" cy="([0-9.]+)" r="([0-9.]+)" style"') {
      local mark = "C " + regexs(1) + " " + regexs(2) + " " + string(round(real(regexs(3)), 10))
    }
    if regexm(`"`macval(line)'"', `"<text x="([0-9.]+)" y="([0-9.]+)" style="[^"]*font-size:([0-9.]+)px;fill:([^"]*)"([^>]*)>(.*)</text>"') {
      local mark = "T " + regexs(1) + " " + regexs(2) + " " + regexs(3) + " " + lower(regexs(4)) + " " + cond(regexs(5) == "", "start", "middle") + " " + regexs(6)
    }
    if `"`mark'"' != "" & strpos(`1', `"`mark'"') == 0 scalar `1' = `1' + `"|`mark'"'
    file read svg line
  }
  file close svg
}
end
"#;

/// The marks of the kernel's file in the words of [`OBSERVE`].
fn marks(svg: &str) -> String {
    let mut marks = String::new();
    for tag in svg.split('<') {
        let value = |name: &str| {
            let at = tag.split_once(&format!(" {name}=\"")).map(|(_, at)| at);
            at.and_then(|at| at.split('"').next()).unwrap_or_default()
        };
        let mark = if tag.starts_with("path") && value("d").contains(" A") {
            format!("P {}", value("d"))
        } else if tag.starts_with("circle") {
            format!("C {} {} {}", value("cx"), value("cy"), value("r"))
        } else if tag.contains("rs-slice-label") || tag.contains("rs-legend-label") {
            let is_label = tag.contains("rs-slice-label");
            let anchor = if is_label { "middle" } else { "start" };
            let place = format!("{} {} {}", value("x"), value("y"), value("font-size"));
            let text = tag.split_once('>').unwrap().1;
            // The color of text that is not given.
            let mut color = value("fill").to_lowercase().replace("#14181f", "#000000");
            if tag.contains(" fill-opacity") {
                color = format!("{color};opacity:{}", value("fill-opacity"));
            }
            format!("T {place} {color} {anchor} {text}")
        } else {
            continue;
        };
        marks.push('|');
        marks.push_str(&mark);
    }
    marks
}

/// What a graph shows: numbers with their tolerance, and words.
type Seen = (Vec<(f64, f64)>, Vec<String>);

/// The slices by their start, clockwise in degrees from the top, their share of the circle and
/// their place next to the first one, where Stata has whole degrees; the labels by their place on their pie; and the keys.
fn seen(marks: &str, small: f64) -> Seen {
    let (mut pies, mut numbers, mut words) = (Vec::new(), Vec::new(), Vec::new());
    let mut texts = Vec::new();
    for mark in marks.split('|').skip(1) {
        let (kind, rest) = mark.split_once(' ').unwrap();
        if kind == "T" {
            texts.push(rest);
            continue;
        }
        let at: Vec<f64> = (rest.split([' ', 'M', 'L', 'A', 'Z']))
            .filter(|word| !word.is_empty())
            .map(|word| word.parse().unwrap())
            .collect();
        let (x, y) = (at[0], at[1]);
        let r = if kind == "C" { at[2] } else { at[4] };
        let angle = |k: usize| (at[k] - x).atan2(y - at[k + 1]).to_degrees();
        let (from, share) = match at.get(8) {
            Some(sweep) => {
                let end = at.len() - 2;
                let [from, to] = if *sweep > 0.0 { [2, end] } else { [end, 2] };
                let share = (angle(to) - angle(from)).rem_euclid(360.0);
                // Stata has a circle for nearly the whole pie.
                (if share > 359.9 { 0.0 } else { angle(from) }, share)
            }
            None => (0.0, 360.0),
        };
        let is_near = |pie: &&(f64, f64, f64)| (x - pie.0).hypot(y - pie.1) < r;
        if pies.last().filter(is_near).is_none() {
            pies.push((x, y, r));
        }
        let first = pies.last().unwrap();
        numbers.extend([
            // A start at the top can be on either side of it.
            ((from + 1.0).rem_euclid(360.0), 1.0),
            (share, 1.0),
            ((x - first.0) / r, 0.01),
            ((y - first.1) / r, 0.01),
        ]);
    }
    words.push(format!("{} pies, {} slices", pies.len(), numbers.len() / 4));
    for text in texts {
        let part: Vec<&str> = text.splitn(6, ' ').collect();
        let text = part[5].trim();
        if text.starts_with("Graphs by ") {
            continue;
        }
        if part[4] == "start" || pies.is_empty() {
            words.push(text.to_string());
            continue;
        }
        let at: Vec<f64> = part[..3].iter().map(|word| word.parse().unwrap()).collect();
        let (x, y) = (at[0], at[1] - 0.35 * at[2]);
        let far = |pie: &(f64, f64, f64)| (x - pie.0).hypot(y - pie.1) / pie.2;
        let pie = pies.iter().min_by(|a, b| far(a).total_cmp(&far(b)));
        let pie = pie.unwrap();
        // The titles of panels stand above them.
        if far(pie) > 1.2 {
            continue;
        }
        numbers.extend([
            ((x - pie.0) / pie.2, 0.025),
            ((y - pie.1) / pie.2, 0.025),
            // Stata makes the text of panels smaller.
            (if pies.len() > 1 { 1.0 } else { at[2] / small }, 0.03),
        ]);
        let is_usual = ["#000000", "#ffffff"].contains(&part[3]);
        words.push(format!("{text} {}", if is_usual { "" } else { part[3] }));
    }
    (numbers, words)
}

#[test]
fn pies_have_the_slices_labels_and_keys_of_stata() {
    let commands: Vec<String> = lines(CASES)
        .map(|case| format!("graph pie {case}"))
        .collect();
    let data = format!("{DATA}{OBSERVE}");
    let stata = recorded_text("graph_pie_slices", &data, &commands, |i| {
        format!("observe c{i}\n")
    });
    let (dir, mut session) = session(DATA);
    let mut unlike = Vec::new();
    for (command, stata) in commands.iter().zip(&stata) {
        let code = rc(&mut session, command);
        let mut found = Seen::default();
        if code == 0 {
            session.eval("graph export g.svg, replace").unwrap();
            let svg = std::fs::read_to_string(dir.path().join("g.svg")).unwrap();
            found = seen(&marks(&svg), 11.0);
            // Rounded ends of a long arc move the whole pie.
            let is_long = svg.contains(" 0 1 0 ") || svg.contains(" 0 1 1 ");
            assert!(!is_long, "{command}: an arc of more than 180 degrees");
        }
        let stata_rc: i32 = stata.split('|').next().unwrap().parse().unwrap();
        let expected = if stata_rc == 0 {
            seen(stata, 89.94)
        } else {
            Seen::default()
        };
        let is_near = |(a, b): (&(f64, f64), &(f64, f64))| (a.0 - b.0).abs() <= b.1;
        let is_same = found.0.len() == expected.0.len()
            && found.0.iter().zip(&expected.0).all(is_near)
            && found.1 == expected.1;
        if code != stata_rc || !is_same {
            let numbers = |seen: &Seen| -> String {
                let numbers = seen.0.iter();
                numbers.map(|(number, _)| format!("{number:.2} ")).collect()
            };
            unlike.push(format!(
                "{command}\n  kernel {code} {}{:?}\n  Stata  {stata_rc} {}{:?}",
                numbers(&found),
                found.1,
                numbers(&expected),
                expected.1
            ));
        }
    }
    let count = unlike.len();
    assert!(count == 0, "{count} graphs:\n{}", unlike.join("\n"));
}
