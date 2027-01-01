//! Whether other programs already use the processors.
//!
//! Several threads finish light work sooner only if each of them gets a processor at once: the
//! command waits for the last one. On a machine where more processes want to run than there are
//! processors, a step of 0.4 ms took 0.5 to 4 ms with 4, 8 or 32 threads.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
#[cfg(not(test))]
use std::time::Instant;

/// So many times more work is worth several threads on a busy machine.
const FACTOR: usize = 24;

/// Microseconds for which an answer is good. Asking takes about 25.
const GOOD_FOR: u64 = 5_000;

/// Whether light work is worth several threads: `amount` rows (or cells) of it, if `limit` of them
/// are on a machine with idle processors.
///
/// This changes only the time. So it must not choose between ways that round differently.
pub(crate) fn is_worth_threads(amount: usize, limit: usize) -> bool {
    amount >= limit && leaves_room_for(amount, limit)
}

/// [`is_worth_threads`] where another rule decides on a machine with idle processors.
pub(crate) fn leaves_room_for(amount: usize, limit: usize) -> bool {
    amount / FACTOR >= limit || !is_busy()
}

/// What the last questions found.
struct Watch {
    /// When the last one was asked, in microseconds; 0 before the first.
    asked: AtomicU64,
    /// Whether it found too many running processes, and the one before, too.
    was_full: AtomicBool,
    is_busy: AtomicBool,
}

impl Watch {
    const fn new() -> Self {
        Self {
            asked: AtomicU64::new(0),
            was_full: AtomicBool::new(true),
            is_busy: AtomicBool::new(false),
        }
    }

    /// The answer at the time `now`, for which `is_full` is asked if the last one is too old.
    ///
    /// It takes two in a row to find the machine busy: the threads of the last command may still
    /// be about to go to sleep.
    fn ask(&self, now: u64, is_full: impl FnOnce() -> bool) -> bool {
        let asked = self.asked.load(Relaxed);
        let is_old = asked == 0 || now.saturating_sub(asked) >= GOOD_FOR;
        // Of several threads, one asks.
        let mine = is_old
            && (self.asked)
                .compare_exchange(asked, now.max(1), Relaxed, Relaxed)
                .is_ok();
        if mine {
            let is_full = is_full();
            let was_full = self.was_full.swap(is_full, Relaxed);
            self.is_busy.store(is_full && was_full, Relaxed);
        }
        self.is_busy.load(Relaxed)
    }
}

#[cfg(not(test))]
fn is_busy() -> bool {
    static WATCH: Watch = Watch::new();
    static START: OnceLock<Instant> = OnceLock::new();
    let start = START.get_or_init(Instant::now);
    WATCH.ask(start.elapsed().as_micros() as u64, processors_are_full)
}

#[cfg(test)]
thread_local! {
    /// Tests say it themselves.
    pub(crate) static IS_BUSY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
fn is_busy() -> bool {
    IS_BUSY.get()
}

/// Whether at least 7 of 8 processors have something to do. Only Linux tells it quickly.
#[cfg_attr(test, allow(dead_code))]
fn processors_are_full() -> bool {
    if !cfg!(target_os = "linux") {
        return false;
    }
    static ONLINE: OnceLock<usize> = OnceLock::new();
    // All of the machine, not only those that this process may use: the others count, too.
    let online = *ONLINE.get_or_init(|| {
        let list = std::fs::read_to_string("/sys/devices/system/cpu/online");
        let count = list.ok().and_then(|list| count_of_list(&list));
        count.unwrap_or_else(super::host_processors_max)
    });
    let load = std::fs::read_to_string("/proc/loadavg");
    load.is_ok_and(|load| are_full(&load, online))
}

/// `load` is `0.20 0.18 0.12 1/80 11206`: the fourth word has the processes that run or could.
fn are_full(load: &str, online: usize) -> bool {
    let running = load
        .split(' ')
        .nth(3)
        .and_then(|word| word.split('/').next());
    let running = running.and_then(|word| word.parse::<usize>().ok());
    running.is_some_and(|running| running >= online - online / 8)
}

/// How many numbers a list such as `0-3,8` has.
fn count_of_list(list: &str) -> Option<usize> {
    let mut count = 0;
    for part in list.trim().split(',') {
        let (first, last) = part.split_once('-').unwrap_or((part, part));
        let (first, last) = (first.parse::<usize>().ok()?, last.parse::<usize>().ok()?);
        count += last.checked_sub(first)? + 1;
    }
    Some(count)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn processors_and_processes_are_counted() {
        assert_eq!(count_of_list("0-31\n"), Some(32));
        assert_eq!(count_of_list("0\n"), Some(1));
        assert_eq!(count_of_list("0-3,8,10-11\n"), Some(7));
        for wrong in ["", "\n", "a-b", "3-1", "0-"] {
            assert_eq!(count_of_list(wrong), None, "{wrong}");
        }
        assert!(are_full("81.5 74.02 70.11 28/3008 99\n", 32));
        assert!(!are_full("81.5 74.02 70.11 27/3008 99\n", 32));
        assert!(are_full("0.1 0.1 0.1 2/90 99\n", 2));
        assert!(!are_full("0.1 0.1 0.1 1/90 99\n", 2));
        for wrong in ["", "1 2 3", "1 2 3 x/2 4"] {
            assert!(!are_full(wrong, 1), "{wrong}");
        }
        // It answers here, whatever it is.
        processors_are_full();
    }

    #[test]
    fn one_full_moment_is_not_enough() {
        let watch = Watch::new();
        let never = || -> bool { panic!("asked again") };
        // The first answer counts at once.
        assert!(watch.ask(0, || true));
        assert!(watch.ask(GOOD_FOR, never));
        assert!(!watch.ask(GOOD_FOR + 1, || false));
        assert!(!watch.ask(GOOD_FOR + 2, never));
        assert!(!watch.ask(3 * GOOD_FOR, || true));
        assert!(!watch.ask(4 * GOOD_FOR - 1, never));
        assert!(watch.ask(4 * GOOD_FOR, || true));
        assert!(watch.ask(9 * GOOD_FOR, || true));
        assert!(!watch.ask(10 * GOOD_FOR, || false));
        assert!(!Watch::new().ask(7, || false));
    }

    #[test]
    fn a_busy_machine_needs_more_work_for_its_threads() {
        for busy in [false, true] {
            IS_BUSY.set(busy);
            assert!(!is_worth_threads(99, 100));
            assert_eq!(is_worth_threads(100, 100), !busy);
            assert_eq!(is_worth_threads(2399, 100), !busy);
            assert!(is_worth_threads(2400, 100));
            assert_eq!(leaves_room_for(5, 100), !busy);
        }
        IS_BUSY.set(false);
    }

    /// The commands whose limits depend on it give the same results.
    #[test]
    fn results_do_not_depend_on_it() {
        let folder = std::env::temp_dir().join(format!("busy-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        // The bits of every column, which depend on the order of the rows.
        let look = "foreach v of varlist _all {\n\
            capture generate double z = sum(`v' * mod(_n, 97))\n\
            if _rc generate double z = sum(strlen(`v') * mod(_n, 97))\n\
            display \"`v' \" %21x z[_N]\ndrop z\n}";
        let script = "set seed 7\nset obs 40000\ngenerate long id = ceil(_n / 10)\n\
            generate int t = mod(_n, 10)\ngenerate k = 1 + mod(_n * 7919, 1000)\n\
            generate str8 s = \"k\" + string(mod(_n, 321))\ngenerate double x = rnormal()\n\
            generate double y = ln(x^2 + 1) + k if x < 2\ngenerate u = runiform()\n\
            replace y = 0 if x > 1.5\ngenerate str q = substr(s, 2, 3)\n\
            egen double m = mean(y), by(k)\negen double h = max(y), by(s)\n\
            egen byte o = mode(t), by(k) minmode\negen r = rank(x)\negen g = group(k s)\n\
            egen double w = rowmean(x y u)\nsort u\nLOOK\nsort k s\n\
            bysort s (u): generate n = _n\nLOOK\n\
            count if x > .3 & k < 500\nsummarize y x, detail\ntabulate t, summarize(y)\n\
            xtset id t\ngenerate double l = L.x + F.y\nsort k u\nsave FILE, replace\n\
            collapse (mean) c = y (sd) d = x (median) e = u, by(k)\nLOOK\nsave FILE2, replace\n\
            use FILE, clear\nmerge m:1 k using FILE2, nogenerate\nkeep if x < 1.9\nLOOK\n\
            append using FILE\nputmata V = (x y u), replace\nmata: V = V :+ 1\n\
            getmata (a1 a2 a3) = V, replace\nLOOK\nduplicates drop k s, force\n\
            reshape long a, i(k s) j(j)\nLOOK";
        let run = |busy: bool| {
            let of = |n: &str| folder.join(format!("{n}.dta")).display().to_string();
            let script = script.replace("LOOK", look);
            let script = script
                .replace("FILE2", &of("two"))
                .replace("FILE", &of("one"));
            let mut session = crate::session::StataSession::new(std::env::temp_dir());
            session.set_processors(4).unwrap();
            IS_BUSY.set(busy);
            let done = session.run_script(&script);
            IS_BUSY.set(false);
            assert!(done.is_ok(), "{done:?}");
            session.take_output()
        };
        let (calm, busy) = (run(false), run(true));
        assert_eq!(calm, busy);
        assert!(calm.len() > 2000, "{calm}");
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
