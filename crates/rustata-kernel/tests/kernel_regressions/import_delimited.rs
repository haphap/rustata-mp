//! `import delimited` keeps the file once in memory, with one offset per cell, and reads numbers in
//! blocks of lines. These tests hold the results that storage could have changed, and its cost.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use rustata_kernel::session::{StataScalar, StataSession};

/// The system allocator, counting what the current thread asks for.
struct CountingAlloc;

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

thread_local! {
    pub(crate) static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    pub(crate) static LIVE_BYTES: Cell<isize> = const { Cell::new(0) };
    static PEAK_BYTES: Cell<isize> = const { Cell::new(0) };
}

fn count(allocations: usize, bytes: isize) {
    let _ = ALLOCATIONS.try_with(|n| n.set(n.get() + allocations));
    let _ = LIVE_BYTES.try_with(|live| {
        live.set(live.get() + bytes);
        let _ = PEAK_BYTES.try_with(|peak| peak.set(peak.get().max(live.get())));
    });
}

// SAFETY: every call goes to `System` unchanged; the counters are plain thread-local cells that
// neither allocate nor run a destructor.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(1, layout.size() as isize);
        // SAFETY: the caller upholds the contract of `alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        count(0, -(layout.size() as isize));
        // SAFETY: the caller upholds the contract of `dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count(1, new_size as isize - layout.size() as isize);
        // SAFETY: the caller upholds the contract of `realloc`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

/// Write `csv`, run `script` in its folder and return the session.
fn run(csv: &[u8], script: &str) -> StataSession {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("t.csv"), csv).unwrap();
    let mut session = StataSession::new(dir.path());
    if let Err(err) = session.run_script(script) {
        panic!("script failed: {err}\n{script}");
    }
    session
}

fn holds(session: &StataSession, name: &str) -> bool {
    matches!(session.scalar(name), Some(StataScalar::Float(x)) if *x == 1.0)
}

/// 20 columns of numbers and `rows` lines below the header.
fn numeric_csv(rows: usize) -> String {
    let mut text = (0..20).map(|c| format!("x{c}")).collect::<Vec<_>>();
    let mut out = text.join(",") + "\n";
    for r in 0..rows {
        text.clear();
        text.extend((0..20).map(|c| format!("{}.{:03}", r % 97 + c, (r * 31 + c) % 1000)));
        out += &(text.join(",") + "\n");
    }
    out
}

#[test]
fn import_allocates_nothing_per_cell() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.csv");
    let text = numeric_csv(2_000);
    std::fs::write(&path, &text).unwrap();
    let mut session = StataSession::new(dir.path());

    let start_live = LIVE_BYTES.get();
    PEAK_BYTES.set(start_live);
    let start_allocations = ALLOCATIONS.get();
    session.import_delimited_path(&path, true).unwrap();
    let allocations = ALLOCATIONS.get() - start_allocations;
    let peak = PEAK_BYTES.get() - start_live;

    assert_eq!(session.dataset().n_obs(), 2_000);
    // 40,000 cells. One `String` per cell and copy made more than 160,000 allocations and a peak of
    // over 20 times the file.
    assert!(allocations < 4_000, "{allocations} allocations");
    assert!(
        peak < 4 * text.len() as isize,
        "peak of {peak} bytes for a file of {} bytes",
        text.len()
    );
}

#[test]
fn a_cancel_stops_a_running_import() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.csv");
    std::fs::write(&path, numeric_csv(50)).unwrap();
    let mut session = StataSession::new(dir.path());
    // Called directly, so that the import has to notice the request: a do-file line would already
    // stop at the statement boundary before it.
    session.cancel_token().cancel();
    let err = session.import_delimited_path(&path, true).unwrap_err();
    assert!(err.is_interrupted(), "{err}");
    assert_eq!(session.dataset().n_vars(), 0);
    session.cancel_token().reset();
    session.import_delimited_path(&path, true).unwrap();
    assert_eq!(session.dataset().n_obs(), 50);
}

#[test]
fn a_column_that_widens_late_keeps_every_value() {
    // 6,000 lines of 6 cells are more than one block. The last line widens each column from the type
    // that held all the others; `f` goes from `float` to `double`, which needs the unrounded early
    // values.
    let mut csv = String::from("b,i,l,f,m,s\n");
    for r in 1..=6_000 {
        csv += &format!("{},{r},{},{r}.1,.a,{r}\n", r % 100, r * 100_000);
    }
    csv += "101,40000,3000000000,3000000000,7,x\n";
    let session = run(
        csv.as_bytes(),
        r#"
        import delimited using "t.csv", clear
        scalar types = "`:type b' `:type i' `:type l' `:type f' `:type m' `:type s'" == "int long double double byte str4"
        generate byte ok = b == mod(_n, 100) & i == _n & l == _n * 100000 & f == real(string(_n) + ".1") & m == .a & s == string(_n) in 1/6000
        quietly count if ok == 1
        scalar early = r(N) == 6000
        scalar late = b[6001] == 101 & i[6001] == 40000 & l[6001] == 3000000000 & f[6001] == 3000000000 & m[6001] == 7 & s[6001] == "x"
        "#,
    );
    assert!(holds(&session, "types"));
    assert!(holds(&session, "early"));
    assert!(holds(&session, "late"));
}

#[test]
fn cells_rewritten_in_place_keep_their_text() {
    // Quotes, doubled quotes, delimiters and line ends inside quotes, short and long lines, a blank
    // line, mixed line ends and no line end at the end.
    let csv = "id,\"na,me\",note\r\n1,\"Zoë, Ann\",\"say \"\"hi\"\"\"\n\n2,plain\r3,\"\",\"x\",extra\r\n4,a\"b,\"日本\"";
    let session = run(
        csv.as_bytes(),
        r#"
        import delimited using "t.csv", clear varnames(1)
        scalar shape = _N == 4 & c(k) == 4
        scalar row1 = name[1] == "Zoë, Ann" & note[1] == `"say "hi""'
        scalar row2 = name[2] == "plain" & note[2] == "" & v4[2] == ""
        scalar row3 = name[3] == "" & note[3] == "x" & v4[3] == "extra"
        scalar row4 = name[4] == `"a"b,"日本""'
        import delimited using "t.csv", clear varnames(1) colrange(2:3) rowrange(4:5)
        scalar window = _N == 2 & c(k) == 2 & name[1] == "plain" & note[2] == "x"
        "#,
    );
    for name in ["shape", "row1", "row2", "row3", "row4", "window"] {
        assert!(holds(&session, name), "{name}");
    }

    // Under `bindquotes(strict)` a quoted cell runs over line ends.
    let session = run(
        b"id,note\n1,\"two\r\nlines, \"\"q\"\"\"\n\n2,end\n",
        r#"
        import delimited using "t.csv", clear bindquotes(strict)
        scalar bound = _N == 2 & note[1] == "two" + char(13) + `"lines, "q""' & note[2] == "end"
        import delimited using "t.csv", clear bindquotes(strict) stripquotes(yes)
        scalar stripped = _N == 2 & note[1] == "two" + char(13) + "lines, q" & note[2] == "end"
        import delimited using "t.csv", clear bindquotes(strict) stripquotes(no)
        scalar kept = _N == 2 & note[1] == char(34) + "two" + char(13) + `"lines, ""q"""' + char(34) & note[2] == "end"
        "#,
    );
    for name in ["bound", "stripped", "kept"] {
        assert!(holds(&session, name), "{name}");
    }
}
