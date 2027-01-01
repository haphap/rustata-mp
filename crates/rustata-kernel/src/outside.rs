//! The world outside a session: files and folders, other programs, the network.
//!
//! `simulate` and `permute` run repetitions in copies of the session, on several threads
//! (`runtime::repetitions`). Some of these runs do not count, and all of them happen at another
//! time than one after the other. So nobody outside may see anything of them: every function that
//! changes something out there calls [`may_change`] first. A test below looks for functions that
//! forgot it. Text that `file write` has collected for a file is written there, before the file is
//! changed.

use std::cell::Cell;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::session::write_file::write_waiting;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Run {
    Ordinary,
    /// Of a program that is watched, in the session itself.
    Watched,
    /// In a copy of the session.
    InCopy,
}

thread_local! {
    static RUN: Cell<Run> = const { Cell::new(Run::Ordinary) };
    /// Something was changed, or would have been, since the run began.
    static ASKED: Cell<bool> = const { Cell::new(false) };
}

/// How often [`may_have_changed`] was called in this process.
static CHANGES: AtomicU64 = AtomicU64::new(0);

/// A number that goes up with each change that can bring the file of a command, or another text
/// into one: for `runtime::ado_loader::absent`.
pub(crate) fn changes() -> u64 {
    CHANGES.load(Ordering::Acquire)
}

/// Something outside may be different from now on, for all that is known here.
pub(crate) fn may_have_changed() {
    CHANGES.fetch_add(1, Ordering::AcqRel);
}

/// Has to be called before anything outside the session is changed. An error means that it must not
/// be changed now. The thread has to be the one that runs the command: another thread that helps
/// with it does not know of the run.
pub(crate) fn may_change() -> io::Result<()> {
    may_change_later()?;
    write_waiting(None);
    Ok(())
}

/// [`may_change`] for what runs statements or functions that each call it before they change a file.
pub(crate) fn may_change_later() -> io::Result<()> {
    may_have_changed();
    may_change_other()
}

/// Whether a file of this name can be that of a command. A name without an ending can be a folder.
pub(crate) fn can_be_of_a_command(path: &Path) -> bool {
    path.extension().is_none_or(|kind| {
        // Windows drops dots and blanks at the end.
        let kind = kind.to_string_lossy();
        let kind = kind.trim_end_matches(['.', ' ']);
        kind.is_empty() || kind.eq_ignore_ascii_case("ado")
    })
}

/// Whether what is written to `path` may stand in a file of another name, too: it is a link.
fn has_another_name(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|file| {
        #[cfg(unix)]
        let has_several = file.is_file() && std::os::unix::fs::MetadataExt::nlink(&file) > 1;
        #[cfg(not(unix))]
        let has_several = false;
        has_several || file.file_type().is_symlink()
    })
}

/// [`may_change`] for one file that is no folder. Only that of a command is one of [`changes`].
pub(crate) fn may_change_file(path: &Path) -> io::Result<()> {
    may_change_open_file(path)?;
    write_waiting(Some(path));
    Ok(())
}

/// [`may_change_file`] for the text that has waited for it.
pub(crate) fn may_change_open_file(path: &Path) -> io::Result<()> {
    if can_be_of_a_command(path) || has_another_name(path) {
        may_have_changed();
    }
    may_change_other()
}

/// Makes a folder and those above it. A new one is one of [`changes`], also if it is empty: the ado
/// path can lead through it (`new/../ado`).
pub(crate) fn create_folders(path: &Path) -> io::Result<()> {
    // Without a name it is the working directory.
    if path.as_os_str().is_empty() || path.is_dir() {
        return Ok(());
    }
    may_change()?;
    std::fs::create_dir_all(path)
}

/// [`may_change`] for what is no file.
pub(crate) fn may_change_other() -> io::Result<()> {
    match RUN.get() {
        Run::Ordinary => {
            #[cfg(not(target_arch = "wasm32"))]
            debug_assert!(
                rayon::current_thread_index().is_none(),
                "a thread that only helps changes something outside"
            );
            Ok(())
        }
        Run::Watched => {
            ASKED.set(true);
            Ok(())
        }
        Run::InCopy => {
            ASKED.set(true);
            Err(io::Error::other("a repetition cannot change this now"))
        }
    }
}

/// The time that a watched run takes on this thread. Ends when it is dropped.
pub(crate) struct WatchedRun(());

impl WatchedRun {
    pub(crate) fn begin(in_copy: bool) -> Self {
        let run = if in_copy { Run::InCopy } else { Run::Watched };
        RUN.set(run);
        ASKED.set(false);
        Self(())
    }

    /// Whether the run has changed anything out there, or tried to.
    pub(crate) fn has_asked(&self) -> bool {
        ASKED.get()
    }
}

impl Drop for WatchedRun {
    fn drop(&mut self) {
        RUN.set(Run::Ordinary);
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::{WatchedRun, may_change};

    /// What changes something out there, or can.
    const CHANGES: [&str; 33] = [
        "fs::write(",
        "fs::copy(",
        "fs::create_dir",
        "fs::remove_",
        "fs::rename(",
        "fs::hard_link(",
        "fs::set_permissions(",
        "OpenOptions::new(",
        "DirBuilder::new(",
        "File::create",
        "File::options(",
        "Command::new(",
        "set_current_dir(",
        "env::set_var(",
        "env::remove_var(",
        "println!(",
        "eprintln!(",
        "print!(",
        "stdout()",
        "stderr()",
        "TcpStream::",
        "UdpSocket::",
        ".send()",
        "::symlink(",
        "renameat(",
        "linkat(",
        "unlinkat(",
        "mkdirat(",
        ".set_len(",
        "set_modified(",
        "set_times(",
        "process::exit(",
        ".kill()",
    ];

    /// What makes a folder needs [`may_change`] itself.
    const NEW_FOLDERS: [&str; 3] = ["fs::create_dir", "DirBuilder::new(", "mkdirat("];

    /// Functions that change nothing out there, or not for a command that a repetition can run.
    const OTHERS: [(&str, &str, &str); 6] = [
        // The host of a session keeps its transcript when a do-file has ended.
        ("session/transcript.rs", "", ""),
        // The folder goes with the last copy of its session.
        (
            "session/mod.rs",
            "fn drop(",
            "fs::remove_dir_all(&self.path)",
        ),
        // On a thread of its own, after `check_network_allowed`.
        ("commands/pkg_mirror.rs", "fn open_url(", ".send()"),
        // Of a vector.
        ("mata_host.rs", "fn gather_real(", ".set_len("),
        (
            "estimation/design_scratch.rs",
            "fn write_avx2(",
            "out.set_len(n)",
        ),
        // `open_plain` asks for them.
        (
            "session/workspace.rs",
            "fn open_plain(",
            "OpenOptions::new()",
        ),
    ];

    fn sources(folder: &Path, found: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                sources(&path, found);
            } else if path.extension().is_some_and(|kind| kind == "rs") {
                found.push(path);
            }
        }
    }

    /// The functions of a source that change something without a call of [`may_change`].
    fn that_forgot(source: &str) -> Vec<(String, String)> {
        let indent = |line: &str| line.len() - line.trim_start().len();
        let (mut forgot, mut function) = (Vec::new(), (0, ""));
        let (mut asks, mut asks_for_all) = (false, false);
        // Tests stand at the end of a source.
        let tests = ["\n#[cfg(test)]\nmod ", "\n#[cfg(all(test, unix))]\nmod "];
        let end = tests.iter().filter_map(|tests| source.find(tests)).min();
        let source = &source[..end.unwrap_or(source.len())];
        for line in source.lines() {
            let text = line.trim_start();
            if text.starts_with("//") {
                continue;
            }
            let is_qualifier = |word: &str| {
                matches!(word, "const" | "unsafe" | "async")
                    || word.starts_with("pub")
                    || word.ends_with(')')
            };
            let before = text.split_once("fn ").map(|(before, _)| before);
            let is_function =
                before.is_some_and(|before| before.split_whitespace().all(is_qualifier));
            if is_function && (function.1.is_empty() || indent(line) <= function.0 || !asks) {
                function = (indent(line), text);
                (asks, asks_for_all) = (false, false);
            }
            asks |= text.contains("may_change");
            asks_for_all |= text.contains("may_change()");
            let has = |changes: &[&str]| changes.iter().any(|change| text.contains(change));
            let forgets = !asks && has(&CHANGES) || !asks_for_all && has(&NEW_FOLDERS);
            if forgets && !is_function {
                forgot.push((function.1.to_string(), text.to_string()));
            }
        }
        forgot
    }

    /// Mata is not looked at: it has files of its own, but does not start in a repetition.
    #[test]
    fn whatever_changes_something_outside_asks_first() {
        let mut files = Vec::new();
        sources(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
            &mut files,
        );
        let mut wrong = Vec::new();
        for file in files {
            let name = file.to_string_lossy().replace('\\', "/");
            for (function, line) in that_forgot(&std::fs::read_to_string(&file).unwrap()) {
                let is_other = |(path, name_of, part): &(&str, &str, &str)| {
                    name.ends_with(path) && function.contains(name_of) && line.contains(part)
                };
                if !OTHERS.iter().any(is_other) {
                    wrong.push(format!("{name}: {function} {line}"));
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    #[test]
    fn a_function_that_forgot_to_ask_is_found() {
        let source = "impl S {\n    fn a(&self) {\n        may_change()?;\n        fs::write(a, b);\n    }\n\n\
            \x20   pub(crate) fn b(&self) {\n        fs::write(a, b);\n    }\n}\n\
            #[cfg(test)]\nmod tests {\n    fn c() {\n        fs::write(a, b);\n    }\n}\n";
        let forgot = [("pub(crate) fn b(&self) {".into(), "fs::write(a, b);".into())];
        assert_eq!(that_forgot(source), forgot);
        let folder = |asks: &str| {
            let source = format!("fn a() {{\n    {asks}?;\n    fs::create_dir(b);\n}}\n");
            that_forgot(&source).len()
        };
        assert_eq!(folder("may_change()"), 0);
        assert_eq!(folder("may_change_file(b)"), 1);
    }

    #[test]
    fn a_copy_changes_nothing() {
        assert!(may_change().is_ok());
        let run = WatchedRun::begin(false);
        assert!(!run.has_asked() && may_change().is_ok() && run.has_asked());
        let run = WatchedRun::begin(true);
        assert!(!run.has_asked() && may_change().is_err() && run.has_asked());
        drop(run);
        assert!(may_change().is_ok());
    }
}
