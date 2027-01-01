//! `file write` collects its text in blocks, as Stata does, and loses none of it.

#[cfg(unix)]
use std::io::BufRead as _;
use std::path::Path;

use rustata_kernel::{CancelToken, MemoryFs, StataSession};

fn read(dir: &Path, name: &str) -> String {
    std::fs::read_to_string(dir.join(name)).unwrap()
}

/// Run `script`; its return code (0 without an error).
fn run(session: &mut StataSession, script: &str) -> i32 {
    session.run_script(script).err().map_or(0, |err| err.rc())
}

/// Lines long enough for some blocks and a rest.
const LINES: &str = "file open f using a.txt, write text replace\n\
    forvalues i = 1/200 {\nfile write f \"line `i'\" _n\n}\n";

fn all_lines() -> String {
    (1..=200).map(|i| format!("line {i}\n")).collect()
}

#[test]
fn however_a_run_ends_its_text_is_in_the_file() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("inner.do"), "file write f \"\"\n").unwrap();
    for (end, rc) in [
        ("", 0),
        ("file close f\n", 0),
        ("file close _all\n", 0),
        ("clear all\n", 0),
        ("exit\n", 0),
        ("exit 7\n", 7),
        ("error 111\n", 111),
        ("display (\n", 198),
        ("do inner.do\n", 0),
        ("capture program drop p\nprogram p\nerror 9\nend\np\n", 9),
    ] {
        let mut session = StataSession::new(dir.path());
        let code = run(&mut session, &format!("{LINES}{end}"));
        assert_eq!(code == 0, rc == 0, "{end}: r({code})");
        // While the session lives, and after it.
        assert_eq!(read(dir.path(), "a.txt"), all_lines(), "{end}");
        drop(session);
        assert_eq!(read(dir.path(), "a.txt"), all_lines(), "{end}");
    }
}

#[test]
fn a_break_keeps_what_was_written_before() {
    let dir = tempfile::tempdir().unwrap();
    let mut session = StataSession::new(dir.path());
    let cancel = CancelToken::new();
    session.set_cancel_token(cancel.clone());
    let handle = std::thread::spawn({
        let first_block = dir.path().join("a.txt");
        move || {
            // The first block shows that the loop runs.
            while std::fs::metadata(&first_block).map_or(0, |file| file.len()) < 512 {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            cancel.cancel();
        }
    });
    let script = "file open f using a.txt, write text replace\nlocal i = 0\n\
        while 1 {\nlocal ++i\nfile write f \"line `i'\" _n\nglobal last = `i'\n}\n";
    assert_eq!(run(&mut session, script), 1);
    handle.join().unwrap();
    let written = read(dir.path(), "a.txt");
    let last: usize = session.global_macro("last").unwrap().parse().unwrap();
    let count = written.lines().count();
    assert!(count == last || count == last + 1, "{count} {last}");
    assert!(written.ends_with(&format!("line {count}\n")));
}

/// Black-box Stata 19.5: the length of the file after so many bytes. A full block waits for the
/// next byte, and blocks are counted from what the handle wrote first, also with `append`.
#[test]
fn an_open_file_grows_by_blocks() {
    let dir = tempfile::tempdir().unwrap();
    let mut session = StataSession::new(dir.path());
    let script = r#"
program fill
    args handle n in_file
    mata: st_local("text", `n' * "y")
    file write `handle' `"`text'"'
    mata: assert(strlen(sum_of_lines("a.txt")) == `in_file')
end
mata: string scalar sum_of_lines(string scalar name) return(invtokens(cat(name)', ""))
file open h using a.txt, write text replace
fill h 511 0
fill h 1 0
fill h 1 512
fill h 510 512
fill h 1 512
fill h 1 1024
fill h 5000 5632
fill h 0 5632
file close h
file open h using a.txt, write text append
fill h 510 6025
fill h 3 6537
file close h
fill nosuch 1 6538
"#;
    // The last line has no handle.
    assert_eq!(run(&mut session, script), 111);
    assert_eq!(read(dir.path(), "a.txt").len(), 6025 + 513);
}

/// With two handles on one file every text goes there at once: to its end with `append`, else behind
/// what the same handle wrote last.
#[test]
fn two_handles_on_one_file_write_in_the_order_of_the_statements() {
    let texts = "file write h \"aaaa\"\nfile write g \"bb\"\nfile write h \"cc\"\n";
    for (first, second, name, expected) in [
        ("append", "append", "a.txt", "startaaaabbcc"),
        ("append", "append", "./sub/../a.txt", "startaaaabbcc"),
        #[cfg(unix)]
        ("append", "append", "link.txt", "startaaaabbcc"),
        ("replace", "append", "a.txt", "aaaacc"),
        ("append", "replace", "a.txt", "bbaacc"),
    ] {
        for end in [
            "file close h\nfile close g",
            "file close g\nfile close h",
            "",
            "error 5",
        ] {
            let dir = tempfile::tempdir().unwrap();
            std::fs::create_dir(dir.path().join("sub")).unwrap();
            std::fs::write(dir.path().join("a.txt"), "start").unwrap();
            #[cfg(unix)]
            std::os::unix::fs::symlink("a.txt", dir.path().join("link.txt")).unwrap();
            let mut session = StataSession::new(dir.path());
            // `replace` empties the file with what the first handle has written before.
            let script = format!(
                "file open h using a.txt, write text {first}\n\
                 if \"{second}\" == \"replace\" file write h \"old\"\n\
                 file open g using {name}, write text {second}\n{texts}{end}\n"
            );
            run(&mut session, &script);
            assert_eq!(
                read(dir.path(), "a.txt"),
                expected,
                "{first} {second} {name} {end}"
            );
        }
    }
}

/// What a command does to a file on which a handle has text waiting: the same as if that had been
/// closed before.
#[test]
fn a_command_that_changes_an_open_file_finds_its_text_there() {
    let mata = |mode: &str, code: &str| {
        format!("mata: f = fopen(\"t.txt\", \"{mode}\"); {code}; fclose(f)")
    };
    let commands = [
        "file open g using t.txt, write text replace\nfile write g \"new\"\nfile close g".into(),
        "file open g using t.txt, write text append\nfile write g \"new\"\nfile close g".into(),
        "copy s.txt t.txt, replace".into(),
        "copy t.txt u.txt".into(),
        "erase t.txt".into(),
        "outfile x using t.txt, replace".into(),
        "outsheet x using t.txt, replace".into(),
        "export delimited using t.txt, replace".into(),
        "label save one using t.txt, replace".into(),
        "save t.txt, replace".into(),
        "log using t.txt, text append name(l)\nlog off l\nlog close l".into(),
        "filefilter s.txt t.txt, from(\"s\") to(\"b\") replace".into(),
        "estout using t.txt, replace".into(),
        "estout using t.txt, append".into(),
        "esttab using t.txt, append plain".into(),
        "mat2txt, matrix(M) saving(t.txt) replace".into(),
        "mat2txt, matrix(M) saving(t.txt) append".into(),
        mata("a", "fput(f, \"new\")"),
        mata("rw", "fput(f, \"new\")"),
        format!("mata: unlink(\"t.txt\")\n{}", mata("w", "fput(f, \"new\")")),
        #[cfg(unix)]
        "shell echo new > t.txt".into(),
        #[cfg(unix)]
        "shell echo new >> t.txt".into(),
    ];
    // A text that waits, and one of which a block is in the file already.
    for text in ["OLD_TEXT", &"0123456789".repeat(70)] {
        for in_memory in [false, true] {
            for command in &commands {
                if in_memory && command.starts_with("shell") {
                    continue;
                }
                let left = |closes_before: bool| {
                    let dir = tempfile::tempdir().unwrap();
                    let fs = MemoryFs::new();
                    let mut session = match in_memory {
                        true => StataSession::with_memory_fs("files", fs.clone()),
                        false => StataSession::new(dir.path()),
                    };
                    let close = |now: bool| if now { "file close h\n" } else { "" };
                    let script = format!(
                        "set obs 5\ngenerate x = _n\ngenerate y = x^2\nmatrix M = (1, 2)\n\
                         label define one 1 \"a\"\nregress y x\n\
                         file open s using s.txt, write text\nfile write s \"source\" _n\n\
                         file close s\n\
                         file open h using t.txt, write text\nfile write h \"{text}\"\n\
                         {}capture noisily {command}\nglobal rc = _rc\n{}",
                        close(closes_before),
                        close(!closes_before)
                    );
                    let rc = run(&mut session, &script);
                    let read = |name: &str| match in_memory {
                        true => fs.read_bytes(&fs.root().join(name)).ok(),
                        false => std::fs::read(dir.path().join(name)).ok(),
                    };
                    let files = ["t.txt", "u.txt"].map(|name| {
                        let text = read(name)?;
                        Some(String::from_utf8_lossy(&text).into_owned())
                    });
                    let said = session.global_macro("rc").map(str::to_string);
                    (rc, said, files)
                };
                let (open, closed) = (left(false), left(true));
                let is_known = closed.1.as_deref() == Some("0") || in_memory;
                assert!(is_known && closed.0 == 0, "{command}: {closed:?}");
                assert_eq!(open, closed, "{command}, in memory: {in_memory}");
            }
        }
    }
}

/// Mata has open files of its own, and may run `file write` between two of its writes.
#[test]
fn text_of_mata_comes_after_what_waited() {
    let script = "file open h using a.txt, write text append\nmata: m = fopen(\"a.txt\", \"a\")\n\
        file write h \"one\" _n\nmata: fput(m, \"two\")\nfile write h \"three\" _n\n\
        mata: fput(m, \"four\"); stata(`\"file write h \"five\" _n\"'); fwrite(m, \"six\")\n\
        mata: fclose(m)\nfile close h\n";
    let expected = "one\ntwo\nthree\nfour\nfive\nsix";
    let dir = tempfile::tempdir().unwrap();
    assert_eq!(run(&mut StataSession::new(dir.path()), script), 0);
    assert_eq!(read(dir.path(), "a.txt"), expected);
    let fs = MemoryFs::new();
    let mut session = StataSession::with_memory_fs("file", fs.clone());
    assert_eq!(run(&mut session, script), 0);
    let text = fs.read_to_string(&fs.root().join("a.txt")).unwrap();
    assert_eq!(text, expected);
}

/// Where Mata writes next depends on where the file ends, if Mata has looked for the end or read
/// up to it. Black-box Stata 19.5: a file opened with `"r"` has the full blocks only.
#[test]
fn mata_finds_the_end_of_a_file_that_it_can_write_to() {
    let open = |mode: &str| format!("f = fopen(\"t.txt\", \"{mode}\"); ");
    for count in [10, 512, 600, 1500] {
        let text = "x".repeat(count);
        let all = format!("{text}new\n");
        let blocks = (count - 1) / 512 * 512;
        for (code, expected, on_disk_only) in [
            (open("rw") + "fseek(f, 0, 1); fput(f, \"new\")", &all, false),
            (open("rw") + "s = fget(f); fput(f, \"new\")", &all, false),
            (
                open("rw") + "s = fread(f, 9999); fput(f, \"new\")",
                &all,
                false,
            ),
            (open("a") + "fseek(f, 0, 1); fput(f, \"new\")", &all, false),
            // `h` writes while Mata has the file open.
            (
                open("rw")
                    + "stata(\"file write h (\" + char(34) + \"y\" + char(34) + \" * 3)\"); \
                 fseek(f, 0, 1); fput(f, \"new\")",
                &format!("{text}yyynew\n"),
                true,
            ),
            (
                open("rw")
                    + "stata(\"file write h (\" + char(34) + \"y\" + char(34) + \" * 3)\"); \
                 s = fread(f, 9999); fput(f, \"new\")",
                &format!("{text}yyynew\n"),
                true,
            ),
            (
                open("r") + &format!("fseek(f, 0, 1); assert(ftell(f) == {blocks})"),
                &text,
                false,
            ),
        ] {
            let script = format!(
                "file open h using t.txt, write text replace\nfile write h (\"x\" * {count})\n\
                 mata: {code}; fclose(f)\nfile close h\n"
            );
            let dir = tempfile::tempdir().unwrap();
            let code = run(&mut StataSession::new(dir.path()), &script);
            assert_eq!(code, 0, "{script}");
            assert_eq!(&read(dir.path(), "t.txt"), expected, "{script}");
            if on_disk_only {
                continue;
            }
            let fs = MemoryFs::new();
            let mut session = StataSession::with_memory_fs("mata", fs.clone());
            assert_eq!(run(&mut session, &script), 0, "in memory: {script}");
            let written = fs.read_to_string(&fs.root().join("t.txt")).unwrap();
            assert_eq!(&written, expected, "in memory: {script}");
        }
    }
}

/// The thread of a log writes to the file when it likes, and does not know what waits here.
#[cfg(unix)]
#[test]
fn a_file_that_is_a_log_as_well_gets_each_text_at_once() {
    let log = "log using l.txt, text append\n";
    for name in ["l.txt", "link.txt", "hard.txt"] {
        let open = format!("file open h using {name}, write text append\n");
        for start in [format!("{log}{open}"), format!("{open}{log}")] {
            let dir = tempfile::tempdir().unwrap();
            let at = |name: &str| dir.path().join(name);
            std::fs::write(at("l.txt"), "").unwrap();
            std::os::unix::fs::symlink("l.txt", at("link.txt")).unwrap();
            for link in ["hard.txt", "look.txt"] {
                std::fs::hard_link(at("l.txt"), at(link)).unwrap();
            }
            // `cat()` of the log by its own name would bring its text up to date.
            let script = format!(
                "{start}file write h (\"a\" * 9)\ndisplay \"b\" * 9\n\
                 mata: assert(strpos(invtokens(cat(\"look.txt\")', \"\"), \"a\" * 9) > 0)\n\
                 log close\nfile close h\n"
            );
            assert_eq!(
                run(&mut StataSession::new(dir.path()), &script),
                0,
                "{script}"
            );
            let text = read(dir.path(), "l.txt");
            let place = |letter: &str| text.find(&letter.repeat(9));
            assert!(
                place("a").is_some() && place("a") < place("b"),
                "{start}: {text}"
            );
        }
    }
}

#[test]
fn copies_of_a_session_write_each_text_once() {
    let dir = tempfile::tempdir().unwrap();
    let mut first = StataSession::new(dir.path());
    let start = "file open f using a.txt, write text replace\nfile write f \"a\"\n";
    assert_eq!(run(&mut first, start), 0);
    let mut second = first.clone();
    assert_eq!(run(&mut second, "file write f \"b\""), 0);
    assert_eq!(run(&mut first, "file write f \"c\"\nfile close f"), 0);
    assert_eq!(read(dir.path(), "a.txt"), "abc");
    drop(first);
    assert_eq!(run(&mut second, "file write f \"d\""), 0);
    drop(second);
    assert_eq!(read(dir.path(), "a.txt"), "abcd");
}

/// Repetitions run in copies of the session where that changes nothing for others.
#[test]
fn repetitions_write_their_lines_in_order() {
    let dir = tempfile::tempdir().unwrap();
    let mut session = StataSession::new(dir.path());
    let script = r#"
set processors 4
program p, rclass
    global i = ${i} + 1
    file write f "${i} "
    return scalar x = ${i}
end
global i = 0
file open f using a.txt, write text replace
file write f "start "
simulate x = r(x), reps(20) nodots: p
file write f "end"
file close f
"#;
    assert_eq!(run(&mut session, script), 0);
    let text = read(dir.path(), "a.txt");
    let runs = text.strip_prefix("start ").unwrap();
    let runs = runs.strip_suffix(" end").unwrap();
    let expected: Vec<String> = (1..=runs.split(' ').count())
        .map(|i| i.to_string())
        .collect();
    assert!(expected.len() >= 20);
    assert_eq!(runs, expected.join(" "));
}

#[test]
fn a_temporary_handle_ends_with_its_program() {
    let dir = tempfile::tempdir().unwrap();
    let mut session = StataSession::new(dir.path());
    let script = "program p\ntempname f\nfile open `f' using a.txt, write text replace\n\
        file write `f' \"abc\"\nend\np\nmata: assert(cat(\"a.txt\") == \"abc\")\n";
    assert_eq!(run(&mut session, script), 0);
}

#[cfg(unix)]
#[test]
fn a_shell_command_finds_the_text() {
    let dir = tempfile::tempdir().unwrap();
    let mut session = StataSession::new(dir.path());
    let script = "file open f using a.txt, write text replace\nfile write f \"abc\"\n\
        shell cp a.txt b.txt\nmata: assert(cat(\"b.txt\") == \"abc\")\n\
        file write f \"def\"\nfile close f\n";
    assert_eq!(run(&mut session, script), 0);
    assert_eq!(read(dir.path(), "a.txt"), "abcdef");
}

/// Who reads a pipe may answer to a line, and the do-file waits for that.
#[cfg(unix)]
#[test]
fn a_pipe_gets_each_line_at_once() {
    let dir = tempfile::tempdir().unwrap();
    let pipe = dir.path().join("pipe");
    let made = std::process::Command::new("mkfifo").arg(&pipe).status();
    assert!(made.unwrap().success());
    let answer = dir.path().join("answer.txt");
    let reader = std::thread::spawn(move || {
        let mut lines = std::io::BufReader::new(std::fs::File::open(pipe).unwrap()).lines();
        let first = lines.next().unwrap().unwrap();
        std::fs::write(answer, &first).unwrap();
        (first, lines.next().unwrap().unwrap())
    });
    let script = "file open f using pipe, write text append\nfile write f \"one\" _n\n\
        local n 0\nwhile `n' < 100 & !fileexists(\"answer.txt\") {\nsleep 50\nlocal ++n\n}\n\
        file write f \"two\" _n\nfile close f\nassert `n' < 100\n";
    assert_eq!(run(&mut StataSession::new(dir.path()), script), 0);
    let lines = reader.join().unwrap();
    assert_eq!(lines, ("one".to_string(), "two".to_string()));
}

/// Black-box Stata 19.5: the return codes of a full disk.
#[cfg(target_os = "linux")]
#[test]
fn a_full_disk_is_reported_as_in_stata() {
    let dir = tempfile::tempdir().unwrap();
    let mut session = StataSession::new(dir.path());
    let open = "file open h using /dev/full, write text append\n";
    let script = format!(
        r#"
{open}
file write h "abc" _n
mata: st_local("long", 40000 * "y")
capture file write h `"`long'"'
assert _rc == 691
capture file write h "abc" _n
assert _rc == 691
capture file write h ""
assert _rc == 691
capture file write h _n
assert _rc == 691
capture file write h `"`long'"'
assert _rc == 691
capture file close h
assert _rc == 691
capture file close h
assert _rc == 111
{open}
file write h ""
file close h
{open}
file write h "abc" _n
capture file close h
assert _rc == 691
capture file write h "abc" _n
assert _rc == 111
{open}
file write h "abc" _n
file close _all
program p
    tempname t
    file open `t' using /dev/full, write text append
    file write `t' "abc"
end
p
{open}
file write h "abc" _n
clear all
"#
    );
    assert_eq!(run(&mut session, &script), 0);
    // A run that leaves the file open says it once.
    let err = session
        .run_script(&format!("{open}file write h \"abc\" _n\n"))
        .unwrap_err();
    assert_eq!(
        (err.rc(), err.to_string().as_str()),
        (691, "I/O error (r(691))")
    );
    assert_eq!(run(&mut session, "display 1"), 0);
    assert_eq!(run(&mut session, "file write h \"\""), 691);
    assert_eq!(run(&mut session, "display 1"), 0);
    assert_eq!(run(&mut session, "file close h"), 691);
    // A statement that was told so is enough, also if a command found out before it.
    let script = format!(
        "{open}file write h \"abc\"\nshell true\ncapture file write h \"\"\nassert _rc == 691\n"
    );
    assert_eq!(run(&mut session, &script), 0);
    assert_eq!(run(&mut session, "file close h"), 691);
}

#[test]
fn a_file_in_memory_is_written_in_the_same_way() {
    let fs = MemoryFs::new();
    let mut session = StataSession::with_memory_fs("file", fs.clone());
    let path = fs.root().join("a.txt");
    let text = || fs.read_to_string(&path).unwrap();
    assert_eq!(run(&mut session, LINES), 0);
    assert_eq!(text(), all_lines());
    assert_ne!(
        run(&mut session, "file write f \"more\"\ndisplay nosuch"),
        0
    );
    assert_eq!(text(), format!("{}more", all_lines()));
    let script = "file close f\nfile open f using a.txt, write replace\nfile write f \"abc\"\n\
        mata: assert(rows(cat(\"a.txt\")) == 0)\nfile close f\n\
        mata: assert(cat(\"a.txt\") == \"abc\")\n";
    assert_eq!(run(&mut session, script), 0);
}

/// Black-box Stata 19.5: a file that was erased while it is open gets its text without an error, and
/// stays away.
#[test]
fn an_erased_file_stays_away() {
    let dir = tempfile::tempdir().unwrap();
    let mut session = StataSession::new(dir.path());
    let script = "file open f using a.txt, write text replace\nfile write f \"abc\"\nerase a.txt\n\
        file write f \"def\"\nfile close f\n";
    assert_eq!(run(&mut session, script), 0);
    assert!(!dir.path().join("a.txt").exists());
}
