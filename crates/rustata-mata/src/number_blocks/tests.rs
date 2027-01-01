//! Loops at random, in blocks and one pass after the other.

use crate::host::MataHost;
use crate::number_loops::tests::STARTS_WITH_BLOCKS;
use crate::number_order::tests::PASSES_IN_BLOCKS;
use crate::vm::tests::TestHost;
use crate::vm::{MataEngineMode, MataVm, RunOptions};

/// Writes loops at random. The same number gives the same loop on every machine.
struct Loops {
    number: u64,
    /// Nearly all subscripts have a cell, so that more passes follow each other.
    is_mild: bool,
    /// The loop starts with 13, so that there are cells before it.
    is_late: bool,
}

impl Loops {
    fn below(&mut self, n: usize) -> usize {
        self.number = (self.number)
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.number >> 33) as usize % n
    }

    fn pick(&mut self, from: &[&str]) -> String {
        from[self.below(from.len())].to_string()
    }

    fn chance(&mut self, percent: usize) -> bool {
        self.below(100) < percent
    }

    fn number(&mut self) -> String {
        if self.is_mild && self.chance(90) {
            return self.pick(&["0", "1", "2", ".5", "-1", "1.25", "-.75", "10"]);
        }
        self.pick(&[
            "0", "1", "2", "3", "7", ".5", "-1", "1.25", "-.75", "10", "1e-3", "1e200", "1e308",
            ".", ".b", "-0",
        ])
    }

    fn scalar(&mut self) -> String {
        self.pick(&["a", "b", "c", "z", "w", "i", "i", "j", "n", "k"])
    }

    fn subscript(&mut self) -> String {
        if self.is_mild && self.is_late && self.chance(40) {
            return self.pick(&["i - 1", "i - 1", "i - 2", "i - 12", "i - 8", "n + 13 - i"]);
        }
        if self.is_mild {
            return self.pick(&["i", "i", "i", "g[i]", "n + 1 - i", "3", "mod(i, 20) + 1"]);
        }
        match self.below(16) {
            0..=6 => "i".into(),
            7 => "i - 1".into(),
            8 => "i + 1".into(),
            9 => "n + 1 - i".into(),
            10 => "i - 12".into(),
            11 => "g[i]".into(),
            12 => "k".into(),
            13 => "i / 2 + 1".into(),
            14 => "mod(i, 20) + 1".into(),
            _ => self.pick(&["j", "3", "a", "2 * i", "i + 40", "2.5"]),
        }
    }

    fn cell(&mut self) -> String {
        let at = self.subscript();
        match self.below(8) {
            0..=2 => format!("x[{at}]"),
            3 => format!("y[{at}]"),
            4 if self.is_mild => self.pick(&["h[g[i]]", "h[3]", "h[mod(i, 20) + 1]"]),
            4 => format!("h[{at}]"),
            5 | 6 if self.is_mild => format!("A[{at}, {}]", self.pick(&["1", "2", "3"])),
            5 => format!("A[{at}, {}]", self.pick(&["1", "2", "j", "k"])),
            6 if !self.is_mild => format!("A[{}, {at}]", self.pick(&["1", "2", "j", "k"])),
            _ => "g[i]".into(),
        }
    }

    fn value(&mut self, depth: usize) -> String {
        if depth == 0 || self.chance(15) {
            return match self.below(3) {
                0 => self.number(),
                1 => self.scalar(),
                _ => self.cell(),
            };
        }
        let a = self.value(depth - 1);
        match self.below(14) {
            0..=8 => {
                let how = self.pick(&["+", "-", "*", "+", "-", "*", "/", "^", "<", "&", "|"]);
                format!("({a} {how} {})", self.value(depth - 1))
            }
            9 => format!(
                "{}({a})",
                self.pick(&[
                    "exp",
                    "ln",
                    "sqrt",
                    "abs",
                    "floor",
                    "ceil",
                    "sign",
                    "trunc",
                    "round",
                    "missing",
                    "nonmissing",
                    "sin",
                    "invlogit",
                ])
            ),
            10 if self.chance(40) => format!(
                "{}(({a}{} {}))",
                self.pick(&["min", "max"]),
                self.pick(&[",", " \\", ", 1,", ", i,"]),
                self.value(depth - 1)
            ),
            // Some of these do not fit.
            10 if self.chance(10) => {
                let (b, c) = (self.value(0), self.value(0));
                match self.below(5) {
                    0 => format!("max(({a}, {b} \\ {c}))"),
                    1 => format!("min((({a} \\ {b}), {c}))"),
                    2 => format!("max((({a}, {b}) \\ ({c}, {a})))"),
                    3 => format!("min((({a} \\ {b}), ({c} \\ {a})))"),
                    _ => format!("min(({a}, {b}, {c} \\ {c}, {b}, {a}))"),
                }
            }
            // Where the quotient is rounded up to an integer, the remainder is negative at first.
            10 if self.chance(15) => format!("mod({} / 10, .1)", self.scalar()),
            10 => format!(
                "{}({a}, {})",
                self.pick(&["mod", "round", "reldif", "editmissing"]),
                self.pick(&["3", "2.5", "b", "."])
            ),
            11 => format!("(-{a})"),
            12 => self.pick(&["rows(x)", "cols(A)", "length(h)", "rows(A)"]),
            _ => format!("({} ? {a} : {})", self.condition(), self.value(depth - 1)),
        }
    }

    fn condition(&mut self) -> String {
        let (a, b) = (self.value(1), self.value(1));
        let how = self.pick(&["<", "<=", ">", ">=", "==", "!="]);
        match self.below(10) {
            0..=4 => format!("{a} {how} {b}"),
            8 | 9 => format!(
                "{a} {how} {b} {} {} {} {}",
                self.pick(&["&", "|", "|"]),
                self.value(1),
                self.pick(&["<", ">=", "=="]),
                self.value(0)
            ),
            5 => format!("{a} {how} {b} & {}", self.value(0)),
            6 => format!("{a} {how} {b} {} {}", self.pick(&["&&", "||"]), self.cell()),
            7 => format!("{}missing({a})", self.pick(&["!", "!", ""])),
            _ => format!("!({a} {how} {b})"),
        }
    }

    fn statement(&mut self, depth: usize) -> String {
        let v = self.pick(&["a", "b", "c", "z", "w", "z", "k"]);
        match self.below(24) {
            0..=2 => format!("{v} = {}", self.value(2)),
            3..=5 => format!("{v} = {v} + {}", self.value(1)),
            6 => format!("{v} = {} - {v} * {}", self.value(1), self.value(0)),
            7 => format!(
                "{v} = {v} {} {}",
                self.pick(&["*", "/", "-"]),
                self.value(1)
            ),
            8 | 9 => format!("{} = {}", self.cell(), self.value(2)),
            10 | 11 => {
                let cell = self.cell();
                let how = self.pick(&["+", "-", "*"]);
                format!("{cell} = {cell} {how} {}", self.value(1))
            }
            12 => format!("{v}{}", self.pick(&["++", "--"])),
            13 if depth > 0 => format!(
                "if ({}) {}",
                self.condition(),
                self.pick(&["break", "continue", "continue"])
            ),
            14 => format!("if ({}) {v} = {}", self.condition(), self.value(1)),
            15..=18 if depth > 0 => {
                let (condition, then) = (self.condition(), self.block(depth - 1));
                let otherwise = match self.below(3) {
                    0 => String::new(),
                    1 => format!("\nelse {{\n{}\n}}", self.block(depth - 1)),
                    _ => format!(
                        "\nelse if ({}) {{\n{}\n}}",
                        self.condition(),
                        self.block(depth - 1)
                    ),
                };
                format!("if ({condition}) {{\n{then}\n}}{otherwise}")
            }
            // A subscript that changes between two cells.
            19 => {
                let (at, other) = (
                    self.pick(&["k", "k", "j", "a"]),
                    self.pick(&["x", "y", "h"]),
                );
                let change = self.pick(&["++", "--", " = i", " = g[i]"]);
                format!("{v} = {v} + x[{at}]\n{at}{change}\n{v} = {v} * .5 - {other}[{at}]")
            }
            // The value of a comparison that changes before somebody asks for it.
            20 => {
                let (condition, value) = (self.condition(), self.value(1));
                let (one, two) = if self.chance(50) {
                    (format!("({condition})"), value)
                } else {
                    (value, format!("({condition})"))
                };
                let first = match self.below(2) {
                    0 => format!("c = {one}\nc = {two}"),
                    _ => format!("if ({}) c = {one}\nelse c = {two}", self.condition()),
                };
                format!("{first}\nif (c) {v} = {v} + 1")
            }
            _ => format!("{v} = {}", self.value(1)),
        }
    }

    fn block(&mut self, depth: usize) -> String {
        let count = 1 + self.below(3);
        let lines: Vec<_> = (0..count).map(|_| self.statement(depth)).collect();
        lines.join("\n")
    }

    fn a_loop(&mut self) -> String {
        let body = self.block(2);
        let last = self.pick(&["n", "rows(x)", "rows(x)", "n / 2", "40", "n - 12", "17"]);
        let one = match self.below(12) {
            _ if self.is_late => format!("for (i = 13; i <= {last}; i++) {{\n{body}\n}}"),
            0..=6 => format!("for (i = 1; i <= {last}; i++) {{\n{body}\n}}"),
            7 => format!("for (i = {last}; i > 0; i--) {{\n{body}\n}}"),
            8 => format!(
                "for (i = {}; i < {last}; i = i + {}) {{\n{body}\n}}",
                self.pick(&["1", "13", "0", "1.5", "-2"]),
                self.pick(&["1", "2", ".5", ".1", "1.5", "c"])
            ),
            9 => format!("i = 0\nwhile (i < {last}) {{\ni = i + 1\n{body}\n}}"),
            10 => format!("i = 1\nwhile (i <= {last} & w < 1e6) {{\n{body}\ni++\n}}"),
            _ => format!("i = 0\ndo {{\ni++\n{body}\n}} while (i < {last})"),
        };
        if self.chance(30) {
            let set = self.statement(0);
            return format!("for (j = 1; j <= 4; j++) {{\n{one}\n{set}\n}}");
        }
        one
    }
}

const VARIABLES: &str = "
real scalar a, b, c, i, j, k, n, w, z
real matrix A
real colvector x, y, h, g
a = c = 1
b = 2
z = w = 0
j = 2
k = 3
n = 300
x = mod((1::300) :* 7919, 101) :/ 8 :- 5
y = mod((1::300) :* 104729, 13) :- 3
h = (1::20) :/ 3
g = mod((1::300) :* 31, 20) :+ 1
A = J(300, 4, 1) :* mod((1::300) :* 17, 11)
";

const HOLES: &str = "x[77] = .\nx[90] = .c\nx[250] = .a\ny[30] = .\ny[31] = .z\n";

const HELD: &str = "
st_matrix(\"A\", A)
st_matrix(\"x\", x)
st_matrix(\"y\", y)
st_matrix(\"h\", h)
st_matrix(\"rest\", (a, b, c, i, j, k, w, z))
";

/// The return code of the loop, and every bit of what it leaves.
fn end_of(engine: MataEngineMode, body: &str) -> String {
    let holes = if body.len().is_multiple_of(3) {
        HOLES
    } else {
        ""
    };
    let mut vm = MataVm::new();
    vm.set_engine_mode(engine);
    let mut host = TestHost {
        // A loop may set its own variable and never end.
        interrupt_after: Some(3_000),
        ..TestHost::default()
    };
    let text = format!("void f() {{{VARIABLES}{holes}{body}{HELD}}}\nf()\n");
    let end = vm.run(&mut host, text.as_bytes(), &RunOptions::abort());
    let rc = end.map_or_else(|e| e.stata_rc(), |_| 0);
    let held = ["A", "x", "y", "h", "rest"].map(|name| match host.st_matrix(name) {
        Ok(Some(m)) => (m.as_slice().iter())
            .map(|x| format!("{:x} ", x.to_stata_double().to_bits()))
            .collect(),
        _ => String::new(),
    });
    format!("r({rc})\n{}", held.join("\n"))
}

/// Each loop also runs one step after the other: see `Plan::check`.
#[test]
fn blocks_of_passes_give_the_numbers_of_single_passes() {
    let setting = |name, or: u64| std::env::var(name).map_or(or, |n| n.parse().unwrap());
    let (first, count) = (setting("FIRST_LOOP", 0), setting("LOOPS", 1_000));
    let mut ends = [0; 3];
    let mut in_blocks = 0;
    for number in first..first + count {
        let mut loops = Loops {
            number: number.wrapping_mul(0x9E37_79B9_7F4A_7C15),
            is_mild: number % 2 == 1,
            is_late: number % 4 == 1,
        };
        let body = loops.a_loop();
        STARTS_WITH_BLOCKS.set(number % 5 != 0);
        let run = std::panic::catch_unwind(|| end_of(MataEngineMode::Bytecode, &body));
        let Ok(run) = run else {
            panic!("loop {number}:\n{body}");
        };
        // The Break key stops a loop somewhere.
        let kind = if run.starts_with("r(1)") {
            2
        } else {
            let tree = end_of(MataEngineMode::Ast, &body);
            let is_same = run == tree || tree.starts_with("r(1)");
            assert!(is_same, "loop {number}:\n{body}\n{tree}\n{run}");
            usize::from(!run.starts_with("r(0)"))
        };
        ends[kind] += 1;
        in_blocks += u64::from(PASSES_IN_BLOCKS.replace(0) > 0);
    }
    println!("ended, refused, without an end: {ends:?}");
    println!("loops with blocks: [{in_blocks}]");
}
