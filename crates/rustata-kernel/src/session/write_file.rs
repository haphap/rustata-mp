//! Files that `file open` has opened for writing.
//!
//! Black-box Stata 19.5: `file write` only collects its text. The file grows by blocks of
//! [`BLOCK`] bytes, a full block when the next byte comes, and by the rest with `file close`; a
//! do-file that looks at the file before (`checksum`, `file read`, `cat()` of Mata) finds the blocks
//! only. Here it is the same, so a line costs no system call.
//!
//! Stata loses the rest of a file that a do-file leaves open. Here it is written: when a run ends, in
//! whatever way, before a shell command, and with the last copy of the session.
//!
//! Text that waits must not come later than what another statement does to the same file. So every
//! command that changes files has the text for them written first ([`write_waiting`]). A file with two
//! handles or an open log gets each text at once: the thread of a log writes at times of its own. So
//! does a pipe or a terminal, where somebody may wait for the text.

use std::cell::RefCell;
use std::fs::{File, Metadata};
use std::io::{self, IsTerminal as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use super::MemoryFs;

const BLOCK: usize = 512;

/// One file that is open for writing. Copies of a session share it, so nothing is written twice.
#[derive(Debug)]
pub(crate) struct WriteFile {
    path: PathBuf,
    place: Place,
    /// Its [`id`], which stays the same whatever happens to its name.
    id: Option<(u64, u64)>,
    text: Mutex<Text>,
    /// Nothing waits: another handle or a log writes to the same file, or somebody listens.
    is_direct: AtomicBool,
}

#[derive(Debug, Default)]
struct Text {
    /// What is not in the file yet, in the order of the statements.
    waiting: Vec<u8>,
    /// A write has failed. Black-box Stata 19.5: every later `file write` fails then, also one without
    /// text, and so does `file close`.
    failed: bool,
    /// A statement or the end of a run has said so.
    told: bool,
}

impl Text {
    /// Note the `result` of a write. After an error the file ends where that happened.
    fn note(&mut self, result: &io::Result<()>) {
        if result.is_err() {
            self.waiting.clear();
            self.failed = true;
        }
    }
}

thread_local! {
    /// The files with text that waits since a statement on this thread. A run ends on the thread it
    /// began on, and nothing waits behind its end.
    static WAITING: RefCell<Vec<Weak<WriteFile>>> = const { RefCell::new(Vec::new()) };
}

/// Write the text that waits for the file at `path`, or for any file: a command is about to change it.
pub(crate) fn write_waiting(path: Option<&Path>) {
    let mut files = WAITING.take();
    if files.is_empty() {
        return;
    }
    let target = path.map_or(Target::Unknown, Target::at);
    files.retain(|file| {
        let Some(file) = file.upgrade() else {
            return false;
        };
        if target.may_be(&file) {
            // An error is told by the next statement with this handle, or by the end of the run.
            let _ = file.flush();
        }
        !file.text().waiting.is_empty()
    });
    WAITING.set(files);
}

/// The file that a command is about to change. Too early a write does no harm.
enum Target {
    /// It can be any file.
    Unknown,
    /// There is none yet.
    New,
    /// The one with this [`id`].
    Known((u64, u64)),
}

impl Target {
    fn at(path: &Path) -> Self {
        // Only a name: its folder is known to the caller. Any other relative path is opened as it is.
        if path
            .parent()
            .is_none_or(|folder| folder.as_os_str().is_empty())
        {
            return Self::Unknown;
        }
        match look_up(path) {
            Ok(data) => id(&data).map_or(Self::Unknown, Self::Known),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Self::New,
            Err(_) => Self::Unknown,
        }
    }

    fn may_be(&self, file: &WriteFile) -> bool {
        match (self, file.id) {
            (Self::Unknown, _) | (_, None) => true,
            (Self::New, Some(_)) => false,
            (Self::Known(target), Some(own)) => *target == own,
        }
    }
}

fn look_up(path: &Path) -> io::Result<Metadata> {
    #[cfg(test)]
    tests::LOOK_UPS.set(tests::LOOK_UPS.get() + 1);
    std::fs::metadata(path)
}

#[derive(Debug)]
pub(crate) enum Place {
    /// What `file open` authorised and opened. The path is never opened again, so another file or
    /// folder in its place gets nothing.
    Disk(File),
    Memory(MemoryFs),
}

impl WriteFile {
    pub(crate) fn new(path: PathBuf, place: Place) -> Self {
        let (id, is_direct) = match &place {
            Place::Disk(file) => {
                let data = file.metadata().ok();
                (data.as_ref().and_then(id), has_listener(file, data))
            }
            Place::Memory(_) => (None, false),
        };
        Self {
            path,
            place,
            id,
            text: Mutex::default(),
            is_direct: AtomicBool::new(is_direct),
        }
    }

    fn text(&self) -> MutexGuard<'_, Text> {
        self.text.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Have both handles write at once if they are open on one file.
    pub(super) fn share_with(&self, other: &Self) {
        let is_same = match (self.id, other.id) {
            (Some(own), Some(other)) => own == other,
            _ => self.path == other.path || is_same_file(&self.path, &other.path),
        };
        if is_same {
            self.write_directly();
            other.write_directly();
        }
    }

    /// Write at once if the log at `path` writes to this file.
    pub(super) fn share_with_log(&self, path: &Path) {
        let is_same = match self.id {
            Some(own) => std::fs::metadata(path).is_ok_and(|log| id(&log) == Some(own)),
            None => self.path == path || is_same_file(&self.path, path),
        };
        if is_same {
            self.write_directly();
        }
    }

    /// Let nothing wait from now on.
    fn write_directly(&self) {
        self.is_direct.store(true, Ordering::Relaxed);
        let _ = self.flush();
    }

    /// `file write`.
    pub(crate) fn append(self: &Arc<Self>, bytes: &[u8]) -> io::Result<()> {
        let mut text = self.text();
        if text.failed {
            text.told = true;
            return Err(failed_before());
        }
        let is_first = text.waiting.is_empty();
        text.waiting.extend_from_slice(bytes);
        let len = text.waiting.len();
        let blocks = match self.is_direct.load(Ordering::Relaxed) {
            true => len,
            false => len.saturating_sub(1) / BLOCK * BLOCK,
        };
        if blocks > 0 {
            let result = self.write(&text.waiting[..blocks]);
            text.note(&result);
            text.told = text.failed;
            result?;
            text.waiting.drain(..blocks);
        }
        let waits = !text.waiting.is_empty();
        drop(text);
        if is_first && waits {
            self.note_waiting();
        }
        Ok(())
    }

    /// Have [`write_waiting`] find this file.
    fn note_waiting(self: &Arc<Self>) {
        WAITING.with_borrow_mut(|files| {
            files.retain(|file| {
                let other = file.upgrade().filter(|file| !Arc::ptr_eq(file, self));
                other.is_some_and(|file| !file.text().waiting.is_empty())
            });
            files.push(Arc::downgrade(self));
        });
    }

    /// Writes whatever waits.
    pub(super) fn flush(&self) -> io::Result<()> {
        let mut text = self.text();
        if text.waiting.is_empty() {
            return Ok(());
        }
        let result = self.write(&text.waiting);
        text.note(&result);
        text.waiting.clear();
        result
    }

    /// `file close`: [`Self::flush`], and an error if that or any write before has failed.
    pub(super) fn finish(&self) -> io::Result<()> {
        self.flush()?;
        match self.text().failed {
            true => Err(failed_before()),
            false => Ok(()),
        }
    }

    /// [`Self::flush`] at the end of a run: an error only if no statement has told it.
    pub(super) fn end_run(&self) -> io::Result<()> {
        let result = self.finish();
        let mut text = self.text();
        let was_told = text.told;
        text.told = text.failed;
        if was_told { Ok(()) } else { result }
    }

    /// Appends `bytes` to the file.
    fn write(&self, bytes: &[u8]) -> io::Result<()> {
        // The file of a command has another text from now on.
        crate::outside::may_change_open_file(&self.path)?;
        match &self.place {
            Place::Disk(file) => (&*file).write_all(bytes),
            Place::Memory(fs) => fs.append_waiting(&self.path, bytes),
        }
    }
}

fn failed_before() -> io::Error {
    io::Error::other("an earlier write failed")
}

/// Which file of which disk it is, where that can be asked.
fn id(data: &Metadata) -> Option<(u64, u64)> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        Some((data.dev(), data.ino()))
    }
    #[cfg(not(unix))]
    {
        let _ = data;
        None
    }
}

/// Whether `file` is a pipe or a terminal.
fn has_listener(file: &File, data: Option<Metadata>) -> bool {
    let Some(kind) = data.map(|data| data.file_type()) else {
        return true;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileTypeExt as _;
        if kind.is_fifo() || kind.is_socket() {
            return true;
        }
    }
    !kind.is_file() && file.is_terminal()
}

impl Drop for WriteFile {
    fn drop(&mut self) {
        let _ = self.flush();
    }
}

/// Whether two paths lead to one file, through any spelling or link.
fn is_same_file(a: &Path, b: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        let id = |path| std::fs::metadata(path).map(|m| (m.dev(), m.ino()));
        matches!((id(a), id(b)), (Ok(a), Ok(b)) if a == b)
    }
    #[cfg(not(unix))]
    {
        let real = std::fs::canonicalize;
        matches!((real(a), real(b)), (Ok(a), Ok(b)) if a == b)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    thread_local! {
        /// How often a path was looked up.
        pub(super) static LOOK_UPS: Cell<usize> = const { Cell::new(0) };
    }

    /// The length of `file` on the disk.
    fn len(file: &WriteFile) -> u64 {
        std::fs::metadata(&file.path).unwrap().len()
    }

    #[test]
    fn a_changed_path_is_looked_up_once() {
        let dir = tempfile::tempdir().unwrap();
        let open = |name: String| {
            let path = dir.path().join(name);
            let place = Place::Disk(File::create(&path).unwrap());
            Arc::new(WriteFile::new(path, place))
        };
        let look_ups = |path: Option<&Path>| {
            LOOK_UPS.set(0);
            write_waiting(path);
            LOOK_UPS.get()
        };
        let files: Vec<_> = (0..30).map(|i| open(format!("{i}.txt"))).collect();
        assert_eq!(look_ups(Some(&files[0].path)), 0, "nothing waits");
        for file in &files {
            file.append(b"text").unwrap();
        }
        assert_eq!(look_ups(Some(&dir.path().join("new.txt"))), 1);
        assert_eq!(look_ups(Some(&files[7].path)), 1);
        #[cfg(unix)]
        for (i, file) in files.iter().enumerate() {
            assert_eq!(len(file), if i == 7 { 4 } else { 0 }, "{i}");
        }
        assert_eq!(look_ups(None), 0);
        assert!(files.iter().all(|file| len(file) == 4));
        assert_eq!(look_ups(Some(&files[0].path)), 0, "nothing waits any more");
    }

    /// The default working folder is `.`, so most paths of a do-file are relative.
    #[cfg(unix)]
    #[test]
    fn a_relative_path_is_that_of_one_file() {
        let dir = tempfile::tempdir().unwrap();
        let here = std::env::current_dir().unwrap();
        let folder: PathBuf = here.components().skip(1).map(|_| "..").collect();
        let folder = folder.join(dir.path().strip_prefix("/").unwrap());
        assert!(folder.is_relative() && folder.is_dir());
        let path = folder.join("a.txt");
        let place = Place::Disk(File::create(&path).unwrap());
        let file = Arc::new(WriteFile::new(path.clone(), place));
        std::fs::write(folder.join("b.txt"), "").unwrap();
        file.append(b"text").unwrap();
        for other in ["b.txt", "new.txt"] {
            write_waiting(Some(&folder.join(other)));
            assert_eq!(len(&file), 0, "{other}");
        }
        std::fs::create_dir(folder.join("sub")).unwrap();
        write_waiting(Some(&folder.join("sub/../a.txt")));
        assert_eq!(len(&file), 4);
        // Without its folder a name can be that of any file.
        file.append(b"more").unwrap();
        write_waiting(Some(Path::new("b.txt")));
        assert_eq!(len(&file), 8);
    }
}
