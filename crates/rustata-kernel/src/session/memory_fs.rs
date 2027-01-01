//! In-memory virtual filesystem for browser WASM sessions and sandboxed tests.
//!
//! Native `StataSession` instances use the real OS filesystem confined by
//! [`WorkspaceRootPolicy`](super::WorkspaceRootPolicy) (`memory_fs: None`). Browser WASM
//! sessions (and opt-in tests) attach a [`MemoryFs`] rooted at `/workspace` (with `/tmp`
//! reserved for session `tempfile` allocations and `/ado` for virtual ado directories).
//!
//! Every relative path is normalized lexically against the session working directory and
//! checked against the allowed roots (`/workspace`, `/tmp`, `/ado`). Path traversal (`..`)
//! above `/` or outside `/workspace` (for user paths) is rejected cleanly.

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// Default virtual workspace root inside [`MemoryFs`].
pub const VIRTUAL_WORKSPACE_ROOT: &str = "/workspace";
/// Default virtual temporary directory inside [`MemoryFs`].
pub const VIRTUAL_TEMP_ROOT: &str = "/tmp";
/// Default virtual ado root inside [`MemoryFs`].
pub const VIRTUAL_ADO_ROOT: &str = "/ado";

/// One entry returned by [`MemoryFs::list_dir`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryDirEntry {
    pub name: String,
    pub path: PathBuf,
    pub is_dir: bool,
    pub size: u64,
}

/// Lightweight metadata for a single file beneath `/workspace` (zero byte copies).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkspaceFileMeta {
    pub path: String,
    pub size: u64,
    pub revision: u64,
}

/// Metadata-only delta of `/workspace` file mutations since the last acknowledged revision.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct WorkspaceDeltaMeta {
    pub revision: u64,
    pub upserted: Vec<WorkspaceFileMeta>,
    pub deleted: Vec<String>,
}

/// Byte-bearing delta of `/workspace` file mutations since the last acknowledged revision.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct WorkspaceDelta {
    pub revision: u64,
    pub upserted: Vec<(String, Vec<u8>)>,
    pub deleted: Vec<String>,
}

#[derive(Debug, Default)]
struct MemoryFsInner {
    dirs: BTreeSet<PathBuf>,
    /// Contents are never changed while something else refers to them (see [`MemoryFs::contents`]).
    files: BTreeMap<PathBuf, Arc<Vec<u8>>>,
    /// Monotonic counter incremented on every file mutation beneath `/workspace`.
    revision: u64,
    /// Last mutation revision for each live file beneath `/workspace`.
    file_revisions: BTreeMap<PathBuf, u64>,
    /// Files beneath `/workspace` created or modified since the last acknowledged revision.
    dirty_paths: BTreeSet<PathBuf>,
    /// Files beneath `/workspace` deleted since the last acknowledged revision, mapped to the
    /// revision at which they were deleted.
    deleted_paths: BTreeMap<PathBuf, u64>,
}

/// Thread-safe (and clone-cheap) in-memory virtual filesystem.
#[derive(Debug, Clone)]
pub struct MemoryFs {
    root: PathBuf,
    inner: Arc<RwLock<MemoryFsInner>>,
}

impl Default for MemoryFs {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryFs {
    /// Create a fresh virtual filesystem rooted at `/workspace` with `/workspace`, `/tmp`,
    /// and `/ado/plus` pre-created.
    #[must_use]
    pub fn new() -> Self {
        let mut inner = MemoryFsInner::default();
        for dir in [
            "/",
            VIRTUAL_WORKSPACE_ROOT,
            VIRTUAL_TEMP_ROOT,
            VIRTUAL_ADO_ROOT,
            "/ado/plus",
            "/ado/personal",
            "/ado/site",
        ] {
            inner.dirs.insert(PathBuf::from(dir));
        }
        Self {
            root: PathBuf::from(VIRTUAL_WORKSPACE_ROOT),
            inner: Arc::new(RwLock::new(inner)),
        }
    }

    /// The virtual workspace root (`/workspace`).
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    fn read_lock(&self) -> RwLockReadGuard<'_, MemoryFsInner> {
        self.inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn write_lock(&self) -> RwLockWriteGuard<'_, MemoryFsInner> {
        self.inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Normalize a path lexically against `base` (usually the working directory or `/workspace`).
    /// Backslashes are converted to `/` so Stata paths with either separator resolve cleanly.
    #[must_use]
    pub fn normalize(base: &Path, raw: &Path) -> PathBuf {
        let raw_str = raw.to_string_lossy();
        let slash_norm = if raw_str.contains('\\') {
            PathBuf::from(raw_str.replace('\\', "/"))
        } else {
            raw.to_path_buf()
        };
        let combined = if slash_norm.is_absolute() {
            slash_norm
        } else {
            base.join(slash_norm)
        };
        let mut parts: Vec<String> = Vec::new();
        for comp in combined.components() {
            match comp {
                Component::RootDir | Component::CurDir | Component::Prefix(_) => {}
                Component::ParentDir => {
                    parts.pop();
                }
                Component::Normal(seg) => {
                    parts.push(seg.to_string_lossy().into_owned());
                }
            }
        }
        if parts.is_empty() {
            PathBuf::from("/")
        } else {
            PathBuf::from(format!("/{}", parts.join("/")))
        }
    }

    /// Resolve a user-facing workspace path (relative to `/workspace`, or absolute beneath
    /// `/workspace`). Rejects attempts to escape `/workspace`.
    pub fn resolve_workspace(&self, raw: &Path) -> io::Result<PathBuf> {
        let norm = Self::normalize(&self.root, raw);
        if norm == self.root || norm.starts_with(&self.root) {
            Ok(norm)
        } else {
            Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "{} cannot access {}: it resolves outside the workspace root",
                    crate::session::workspace::WORKSPACE_DENIED_PREFIX,
                    raw.display(),
                ),
            ))
        }
    }

    /// Resolve a path against `base` while verifying it remains inside `/workspace`, `/tmp`,
    /// or `/ado`.
    pub fn resolve_confined(&self, base: &Path, raw: &Path) -> io::Result<PathBuf> {
        let norm = Self::normalize(base, raw);
        if norm == self.root
            || norm.starts_with(&self.root)
            || norm == Path::new(VIRTUAL_TEMP_ROOT)
            || norm.starts_with(VIRTUAL_TEMP_ROOT)
            || norm == Path::new(VIRTUAL_ADO_ROOT)
            || norm.starts_with(VIRTUAL_ADO_ROOT)
        {
            Ok(norm)
        } else {
            Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "{} cannot access {}: it resolves outside the workspace root",
                    crate::session::workspace::WORKSPACE_DENIED_PREFIX,
                    raw.display(),
                ),
            ))
        }
    }

    /// Display path relative to `/workspace` using `/` separators (`"."` for the root itself).
    #[must_use]
    pub fn display_relative(&self, path: &Path) -> Option<String> {
        let norm = Self::normalize(&self.root, path);
        let rel = norm.strip_prefix(&self.root).ok()?;
        let s = rel.to_string_lossy().replace('\\', "/");
        if s.is_empty() {
            Some(".".to_string())
        } else {
            Some(s)
        }
    }

    /// Read the full byte contents of a file.
    pub fn read_bytes(&self, path: &Path) -> io::Result<Vec<u8>> {
        self.contents(path).map(|bytes| bytes.as_ref().clone())
    }

    /// The contents of a file, shared. A later write to the file gives it other contents, so an
    /// `Arc` or a `Weak` to them also tells whether the file has changed.
    pub(crate) fn contents(&self, path: &Path) -> io::Result<Arc<Vec<u8>>> {
        let norm = Self::normalize(&self.root, path);
        let guard = self.read_lock();
        if guard.dirs.contains(&norm) {
            return Err(io::Error::new(
                io::ErrorKind::IsADirectory,
                format!("{} is a directory", norm.display()),
            ));
        }
        guard.files.get(&norm).cloned().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("file {} not found", norm.display()),
            )
        })
    }

    /// Read a UTF-8 file as a `String`.
    pub fn read_to_string(&self, path: &Path) -> io::Result<String> {
        let bytes = self.read_bytes(path)?;
        String::from_utf8(bytes).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    /// Write bytes to `path`. When `create_parents` is `true`, missing parent directories are
    /// created automatically; otherwise the parent directory must already exist.
    pub fn write_bytes(
        &self,
        path: &Path,
        bytes: &[u8],
        replace: bool,
        create_parents: bool,
    ) -> io::Result<()> {
        self.write_contents(path, Arc::new(bytes.to_vec()), replace, create_parents)
    }

    /// [`Self::write_bytes`] of contents that others may share.
    pub(crate) fn write_contents(
        &self,
        path: &Path,
        bytes: Arc<Vec<u8>>,
        replace: bool,
        create_parents: bool,
    ) -> io::Result<()> {
        super::write_file::write_waiting(Some(path));
        let norm = Self::normalize(&self.root, path);
        let mut guard = self.write_lock();
        if guard.dirs.contains(&norm) {
            return Err(io::Error::new(
                io::ErrorKind::IsADirectory,
                format!("{} is a directory", norm.display()),
            ));
        }
        if !replace && guard.files.contains_key(&norm) {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("file {} already exists", norm.display()),
            ));
        }
        if let Some(parent) = norm.parent() {
            if create_parents {
                insert_dir_ancestors(&mut guard, parent)?;
            } else if !guard.dirs.contains(parent) {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("directory {} not found", parent.display()),
                ));
            }
        }
        guard.files.insert(norm.clone(), bytes);
        record_workspace_upsert(&mut guard, &self.root, &norm);
        Ok(())
    }

    /// Append bytes to `path`, creating it if missing (parent directory must exist).
    pub fn append_bytes(&self, path: &Path, bytes: &[u8]) -> io::Result<()> {
        super::write_file::write_waiting(Some(path));
        self.append_waiting(path, bytes)
    }

    /// [`Self::append_bytes`] for the text of `file write` itself.
    pub(super) fn append_waiting(&self, path: &Path, bytes: &[u8]) -> io::Result<()> {
        let norm = Self::normalize(&self.root, path);
        let mut guard = self.write_lock();
        if guard.dirs.contains(&norm) {
            return Err(io::Error::new(
                io::ErrorKind::IsADirectory,
                format!("{} is a directory", norm.display()),
            ));
        }
        if let Some(parent) = norm.parent()
            && !guard.dirs.contains(parent)
        {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("directory {} not found", parent.display()),
            ));
        }
        let contents = guard.files.entry(norm.clone()).or_default();
        Arc::make_mut(contents).extend_from_slice(bytes);
        record_workspace_upsert(&mut guard, &self.root, &norm);
        Ok(())
    }

    /// Create one directory (parent must exist; errors if already exists).
    pub fn create_dir(&self, path: &Path) -> io::Result<()> {
        let norm = Self::normalize(&self.root, path);
        let mut guard = self.write_lock();
        if guard.dirs.contains(&norm) || guard.files.contains_key(&norm) {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("{} already exists", norm.display()),
            ));
        }
        if let Some(parent) = norm.parent()
            && !guard.dirs.contains(parent)
        {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("parent directory {} not found", parent.display()),
            ));
        }
        guard.dirs.insert(norm);
        Ok(())
    }

    /// Create `path` and any missing ancestors.
    pub fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        let norm = Self::normalize(&self.root, path);
        let mut guard = self.write_lock();
        insert_dir_ancestors(&mut guard, &norm)
    }

    /// Remove a regular file.
    pub fn remove_file(&self, path: &Path) -> io::Result<()> {
        super::write_file::write_waiting(Some(path));
        let norm = Self::normalize(&self.root, path);
        let mut guard = self.write_lock();
        if guard.files.remove(&norm).is_some() {
            record_workspace_delete(&mut guard, &self.root, &norm);
            Ok(())
        } else if guard.dirs.contains(&norm) {
            Err(io::Error::new(
                io::ErrorKind::IsADirectory,
                format!("{} is a directory", norm.display()),
            ))
        } else {
            Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("file {} not found", norm.display()),
            ))
        }
    }

    /// Copy a file within the virtual filesystem.
    pub fn copy(&self, from: &Path, to: &Path, replace: bool) -> io::Result<u64> {
        let bytes = self.read_bytes(from)?;
        let len = bytes.len() as u64;
        self.write_bytes(to, &bytes, replace, false)?;
        Ok(len)
    }

    #[must_use]
    pub fn exists(&self, path: &Path) -> bool {
        let norm = Self::normalize(&self.root, path);
        let guard = self.read_lock();
        guard.files.contains_key(&norm) || guard.dirs.contains(&norm)
    }

    #[must_use]
    pub fn is_file(&self, path: &Path) -> bool {
        let norm = Self::normalize(&self.root, path);
        self.read_lock().files.contains_key(&norm)
    }

    #[must_use]
    pub fn is_dir(&self, path: &Path) -> bool {
        let norm = Self::normalize(&self.root, path);
        self.read_lock().dirs.contains(&norm)
    }

    #[must_use]
    pub fn file_len(&self, path: &Path) -> Option<u64> {
        let norm = Self::normalize(&self.root, path);
        self.read_lock()
            .files
            .get(&norm)
            .map(|bytes| bytes.len() as u64)
    }

    /// List direct children of directory `dir`, sorted directories-first then lexicographically.
    pub fn list_dir(&self, dir: &Path) -> io::Result<Vec<MemoryDirEntry>> {
        let norm = Self::normalize(&self.root, dir);
        let guard = self.read_lock();
        if !guard.dirs.contains(&norm) {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("directory {} not found", norm.display()),
            ));
        }
        let mut out = Vec::new();
        for d in &guard.dirs {
            if d != &norm
                && d.parent() == Some(norm.as_path())
                && let Some(name) = d.file_name()
            {
                out.push(MemoryDirEntry {
                    name: name.to_string_lossy().into_owned(),
                    path: d.clone(),
                    is_dir: true,
                    size: 0,
                });
            }
        }
        for (f, bytes) in &guard.files {
            if f.parent() == Some(norm.as_path())
                && let Some(name) = f.file_name()
            {
                out.push(MemoryDirEntry {
                    name: name.to_string_lossy().into_owned(),
                    path: f.clone(),
                    is_dir: false,
                    size: bytes.len() as u64,
                });
            }
        }
        out.sort_by(|a, b| (!a.is_dir, &a.name).cmp(&(!b.is_dir, &b.name)));
        Ok(out)
    }

    /// List lightweight metadata for all user files under `/workspace` without cloning file bytes.
    #[must_use]
    pub fn list_workspace_file_metadata(&self) -> Vec<WorkspaceFileMeta> {
        let guard = self.read_lock();
        let mut out = Vec::new();
        for (path, bytes) in &guard.files {
            if let Some(key) = workspace_rel_key(&self.root, path) {
                let revision = guard.file_revisions.get(path).copied().unwrap_or(0);
                out.push(WorkspaceFileMeta {
                    path: key,
                    size: bytes.len() as u64,
                    revision,
                });
            }
        }
        out
    }

    /// Current monotonic mutation revision for files beneath `/workspace`.
    #[must_use]
    pub fn workspace_revision(&self) -> u64 {
        self.read_lock().revision
    }

    /// Returns `true` if any `/workspace` file has been written or deleted since the last
    /// acknowledged delta.
    #[must_use]
    pub fn has_workspace_delta(&self) -> bool {
        let guard = self.read_lock();
        !guard.dirty_paths.is_empty() || !guard.deleted_paths.is_empty()
    }

    /// Inspect pending `/workspace` file mutations without cloning file bytes or clearing the
    /// dirty set. Call [`Self::ack_workspace_delta`] once the caller has persisted/transferred the
    /// upserted files up to `delta.revision`.
    #[must_use]
    pub fn peek_workspace_delta_meta(&self) -> WorkspaceDeltaMeta {
        let guard = self.read_lock();
        build_delta_meta(&guard, &self.root)
    }

    /// Acknowledge all pending `/workspace` deltas recorded at or before `up_to_revision`.
    /// Any concurrent mutations with `revision > up_to_revision` remain dirty.
    pub fn ack_workspace_delta(&self, up_to_revision: u64) {
        let mut guard = self.write_lock();
        let file_revs = &guard.file_revisions;
        let retain_dirty: BTreeSet<PathBuf> = guard
            .dirty_paths
            .iter()
            .filter(|p| file_revs.get(*p).copied().unwrap_or(0) > up_to_revision)
            .cloned()
            .collect();
        guard.dirty_paths = retain_dirty;
        guard
            .deleted_paths
            .retain(|_, del_rev| *del_rev > up_to_revision);
    }

    /// Drain pending `/workspace` file metadata mutations atomically without cloning file bytes.
    #[must_use]
    pub fn take_workspace_delta_meta(&self) -> WorkspaceDeltaMeta {
        let mut guard = self.write_lock();
        let meta = build_delta_meta(&guard, &self.root);
        guard.dirty_paths.clear();
        guard.deleted_paths.clear();
        meta
    }

    /// Drain pending `/workspace` file mutations, cloning bytes ONLY for files modified since the
    /// last snapshot/delta (untouched files are never cloned).
    #[must_use]
    pub fn take_workspace_delta(&self) -> WorkspaceDelta {
        let mut guard = self.write_lock();
        let revision = guard.revision;
        let mut upserted = Vec::with_capacity(guard.dirty_paths.len());
        for path in &guard.dirty_paths {
            if let Some(bytes) = guard.files.get(path)
                && let Some(key) = workspace_rel_key(&self.root, path)
            {
                upserted.push((key, bytes.as_ref().clone()));
            }
        }
        let mut deleted = Vec::with_capacity(guard.deleted_paths.len());
        for path in guard.deleted_paths.keys() {
            if let Some(key) = workspace_rel_key(&self.root, path) {
                deleted.push(key);
            }
        }
        guard.dirty_paths.clear();
        guard.deleted_paths.clear();
        WorkspaceDelta {
            revision,
            upserted,
            deleted,
        }
    }

    /// Mark all currently pending `/workspace` changes clean (for example after restoring an
    /// already-cached workspace into a freshly spawned worker).
    pub fn mark_workspace_clean(&self) {
        let mut guard = self.write_lock();
        guard.dirty_paths.clear();
        guard.deleted_paths.clear();
    }

    /// Mark a single workspace-relative path clean and return its canonical relative path.
    pub fn mark_workspace_path_clean(&self, rel_path: &str) -> io::Result<String> {
        let target = self.resolve_workspace(Path::new(rel_path))?;
        let mut guard = self.write_lock();
        guard.dirty_paths.remove(&target);
        guard.deleted_paths.remove(&target);
        Ok(self
            .display_relative(&target)
            .unwrap_or_else(|| rel_path.to_string()))
    }

    /// Upload/overwrite a file relative to `/workspace` (creating parent subdirectories).
    pub fn put_workspace_file(&self, rel_path: &str, bytes: &[u8]) -> io::Result<String> {
        let target = self.resolve_workspace(Path::new(rel_path))?;
        self.write_bytes(&target, bytes, true, true)?;
        Ok(self
            .display_relative(&target)
            .unwrap_or_else(|| rel_path.to_string()))
    }

    /// Read a file relative to `/workspace`.
    pub fn get_workspace_file(&self, rel_path: &str) -> io::Result<Vec<u8>> {
        let target = self.resolve_workspace(Path::new(rel_path))?;
        self.read_bytes(&target)
    }

    /// Delete a file relative to `/workspace`.
    pub fn delete_workspace_file(&self, rel_path: &str) -> io::Result<()> {
        let target = self.resolve_workspace(Path::new(rel_path))?;
        self.remove_file(&target)
    }
}

fn workspace_rel_key(root: &Path, norm: &Path) -> Option<String> {
    let rel = norm.strip_prefix(root).ok()?;
    let key = rel.to_string_lossy().replace('\\', "/");
    if key.is_empty() { None } else { Some(key) }
}

fn record_workspace_upsert(guard: &mut MemoryFsInner, root: &Path, norm: &Path) {
    if workspace_rel_key(root, norm).is_none() {
        return;
    }
    guard.revision = guard.revision.saturating_add(1);
    let rev = guard.revision;
    guard.file_revisions.insert(norm.to_path_buf(), rev);
    guard.deleted_paths.remove(norm);
    guard.dirty_paths.insert(norm.to_path_buf());
}

fn record_workspace_delete(guard: &mut MemoryFsInner, root: &Path, norm: &Path) {
    if workspace_rel_key(root, norm).is_none() {
        return;
    }
    guard.revision = guard.revision.saturating_add(1);
    let rev = guard.revision;
    guard.file_revisions.remove(norm);
    guard.dirty_paths.remove(norm);
    guard.deleted_paths.insert(norm.to_path_buf(), rev);
}

fn build_delta_meta(guard: &MemoryFsInner, root: &Path) -> WorkspaceDeltaMeta {
    let mut upserted = Vec::with_capacity(guard.dirty_paths.len());
    for path in &guard.dirty_paths {
        if let Some(bytes) = guard.files.get(path)
            && let Some(key) = workspace_rel_key(root, path)
        {
            let rev = guard.file_revisions.get(path).copied().unwrap_or(0);
            upserted.push(WorkspaceFileMeta {
                path: key,
                size: bytes.len() as u64,
                revision: rev,
            });
        }
    }
    let mut deleted = Vec::with_capacity(guard.deleted_paths.len());
    for path in guard.deleted_paths.keys() {
        if let Some(key) = workspace_rel_key(root, path) {
            deleted.push(key);
        }
    }
    WorkspaceDeltaMeta {
        revision: guard.revision,
        upserted,
        deleted,
    }
}

fn insert_dir_ancestors(guard: &mut MemoryFsInner, dir: &Path) -> io::Result<()> {
    let mut cur = PathBuf::from("/");
    guard.dirs.insert(cur.clone());
    for comp in dir.components() {
        if let Component::Normal(seg) = comp {
            cur.push(seg);
            if guard.files.contains_key(&cur) {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    format!("{} is a file", cur.display()),
                ));
            }
            guard.dirs.insert(cur.clone());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_fs_roundtrip_and_confinement() {
        let fs = MemoryFs::new();
        assert!(fs.is_dir(Path::new("/workspace")));
        assert!(fs.is_dir(Path::new("/tmp")));

        let rel = fs
            .put_workspace_file("data/auto.csv", b"a,b\n1,2\n")
            .unwrap();
        assert_eq!(rel, "data/auto.csv");
        assert!(fs.is_dir(Path::new("/workspace/data")));
        assert!(fs.is_file(Path::new("/workspace/data/auto.csv")));
        assert_eq!(
            fs.get_workspace_file("data/auto.csv").unwrap(),
            b"a,b\n1,2\n"
        );

        // Traversal outside /workspace is rejected.
        assert!(fs.resolve_workspace(Path::new("../etc/passwd")).is_err());
        assert!(fs.resolve_workspace(Path::new("/etc/passwd")).is_err());

        // Directory listing sorts directories before files.
        fs.put_workspace_file("analysis.do", b"display 42\n")
            .unwrap();
        let entries = fs.list_dir(Path::new("/workspace")).unwrap();
        assert_eq!(entries.len(), 2);
        assert!(entries[0].is_dir);
        assert_eq!(entries[0].name, "data");
        assert!(!entries[1].is_dir);
        assert_eq!(entries[1].name, "analysis.do");
    }

    #[test]
    fn memory_fs_metadata_listing_and_delta_tracking() {
        let fs = MemoryFs::new();
        assert_eq!(fs.workspace_revision(), 0);
        assert!(!fs.has_workspace_delta());

        // Non-workspace files (/tmp, /ado) never pollute workspace metadata or dirty deltas.
        fs.write_bytes(Path::new("/tmp/scratch.tmp"), b"temp", true, false)
            .unwrap();
        assert_eq!(fs.workspace_revision(), 0);
        assert!(!fs.has_workspace_delta());
        assert!(fs.list_workspace_file_metadata().is_empty());

        // Large uploaded file + script; mark uploaded file clean so it isn't re-cloned on deltas.
        let large_payload = vec![b'X'; 65_536];
        fs.put_workspace_file("big.dta", &large_payload).unwrap();
        assert_eq!(fs.workspace_revision(), 1);
        assert_eq!(fs.mark_workspace_path_clean("big.dta").unwrap(), "big.dta");
        assert!(!fs.has_workspace_delta());

        // Listing metadata sees big.dta with exact size and revision without cloning bytes.
        let meta = fs.list_workspace_file_metadata();
        assert_eq!(meta.len(), 1);
        assert_eq!(meta[0].path, "big.dta");
        assert_eq!(meta[0].size, 65_536);
        assert_eq!(meta[0].revision, 1);

        // Failed non-replace write does not mark big.dta dirty or bump revision.
        assert!(
            fs.write_bytes(Path::new("/workspace/big.dta"), b"nope", false, false)
                .is_err()
        );
        assert_eq!(fs.workspace_revision(), 1);
        assert!(!fs.has_workspace_delta());

        // Write a new small output and append to another; only those two appear in the delta!
        fs.put_workspace_file("out/results.csv", b"a,b\n1,2\n")
            .unwrap();
        fs.append_bytes(Path::new("/workspace/log.txt"), b"line1\n")
            .unwrap();
        let peek = fs.peek_workspace_delta_meta();
        assert_eq!(peek.revision, 3);
        assert_eq!(
            peek.upserted
                .iter()
                .map(|m| m.path.as_str())
                .collect::<Vec<_>>(),
            vec!["log.txt", "out/results.csv"]
        );
        assert!(peek.deleted.is_empty());

        // Peek is non-destructive; concurrent write after peek survives ack(peek.revision)!
        fs.put_workspace_file("later.txt", b"after").unwrap();
        fs.ack_workspace_delta(peek.revision);
        let remaining = fs.take_workspace_delta();
        assert_eq!(remaining.revision, 4);
        assert_eq!(
            remaining.upserted,
            vec![("later.txt".into(), b"after".to_vec())]
        );
        assert!(remaining.deleted.is_empty());
        assert!(!fs.has_workspace_delta());

        // Delete-after-write reports deleted (not upserted), and recreate-after-delete reports upserted.
        fs.put_workspace_file("ephemeral.txt", b"v1").unwrap();
        fs.delete_workspace_file("ephemeral.txt").unwrap();
        fs.delete_workspace_file("log.txt").unwrap();
        fs.put_workspace_file("log.txt", b"reborn").unwrap();
        let d2 = fs.take_workspace_delta_meta();
        assert_eq!(
            d2.upserted
                .iter()
                .map(|m| m.path.as_str())
                .collect::<Vec<_>>(),
            vec!["log.txt"]
        );
        assert_eq!(d2.deleted, vec!["ephemeral.txt"]);
        assert!(!fs.has_workspace_delta());
    }
}
