use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};

use serde::{Deserialize, Serialize};

use crate::DifferentialError;
use crate::schema::{CapturedObservation, CapturedRun, DiffCase, validate_case_id};

pub const GOLDEN_SCHEMA_VERSION: u32 = 1;
pub const ENV_STATA_MODE: &str = "RUSTATA_STATA_MODE";
pub const ENV_UPDATE_GOLDEN: &str = "RUSTATA_UPDATE_GOLDEN";

/// Execution mode for differential tests.
///
/// Defaults to `GoldenOnly` so routine `cargo test --workspace` runs fast offline.
/// `RUSTATA_STATA_MODE=live` switches to live execution against local Stata and fails
/// closed on any missing binary, add-on, or artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionMode {
    GoldenOnly,
    Live,
}

impl ExecutionMode {
    pub fn from_env() -> Result<Self, DifferentialError> {
        match env::var(ENV_STATA_MODE) {
            Err(env::VarError::NotPresent) => Ok(Self::GoldenOnly),
            Err(env::VarError::NotUnicode(_)) => Err(DifferentialError::InvalidEnv {
                var: ENV_STATA_MODE.to_string(),
                value: "<non-utf8>".to_string(),
                expected: "golden or live".to_string(),
            }),
            Ok(raw) => Self::parse(&raw),
        }
    }

    pub fn parse(raw: &str) -> Result<Self, DifferentialError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "golden" | "golden_only" | "offline" => Ok(Self::GoldenOnly),
            "live" => Ok(Self::Live),
            other => Err(DifferentialError::InvalidEnv {
                var: ENV_STATA_MODE.to_string(),
                value: other.to_string(),
                expected: "golden or live".to_string(),
            }),
        }
    }
}

/// Hold `lock` while a real Stata runs, so that one module starts one Stata at a time.
///
/// A comparison with recorded answers does not lock: every engine run is a process of its own in a
/// stage folder of its own, so the tests of one program can run side by side.
#[must_use]
pub fn live_engine_lock(lock: &'static Mutex<()>) -> Option<MutexGuard<'static, ()>> {
    matches!(ExecutionMode::from_env(), Ok(ExecutionMode::Live))
        .then(|| lock.lock().unwrap_or_else(PoisonError::into_inner))
}

#[must_use]
pub fn should_update_golden() -> bool {
    env::var(ENV_UPDATE_GOLDEN)
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false)
}

/// Deterministic JSON golden snapshot persisted under `tests/differential/golden/<case_id>.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GoldenSnapshot {
    pub schema_version: u32,
    pub case_id: String,
    pub reference_engine: String,
    pub observation: CapturedObservation,
}

impl GoldenSnapshot {
    #[must_use]
    pub fn new(
        case_id: impl Into<String>,
        reference_engine: impl Into<String>,
        observation: CapturedObservation,
    ) -> Self {
        Self {
            schema_version: GOLDEN_SCHEMA_VERSION,
            case_id: case_id.into(),
            reference_engine: reference_engine.into(),
            observation,
        }
    }
}

/// Filesystem store for offline JSON golden snapshots.
#[derive(Debug, Clone)]
pub struct GoldenStore {
    root: PathBuf,
    /// The list of cases that still wait for a golden. Without a list, no case does.
    pending_manifest: Option<PathBuf>,
}

impl GoldenStore {
    #[must_use]
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            pending_manifest: None,
        }
    }

    /// Use the list of pending goldens in `path` (see [`GoldenStore::pending_case_ids`]).
    #[must_use]
    pub fn with_pending_manifest(mut self, path: impl Into<PathBuf>) -> Self {
        self.pending_manifest = Some(path.into());
        self
    }

    /// Resolve the default workspace golden directory (`<workspace>/tests/differential/golden`)
    /// and its list of pending goldens (`<workspace>/tests/differential/pending_goldens.txt`).
    #[must_use]
    pub fn workspace_default() -> Self {
        let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let workspace_root = crate_dir
            .parent()
            .and_then(Path::parent)
            .unwrap_or(&crate_dir);
        let differential = workspace_root.join("tests").join("differential");
        Self::new(differential.join("golden"))
            .with_pending_manifest(differential.join("pending_goldens.txt"))
    }

    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn path_for(&self, case_id: &str) -> Result<PathBuf, DifferentialError> {
        validate_case_id(case_id).map_err(DifferentialError::InvalidCase)?;
        Ok(self.root.join(format!("{case_id}.json")))
    }

    /// The cases whose golden is still to be recorded: one `case_id` per line of the manifest,
    /// besides blank lines and `#` comments. A manifest that cannot be read, an invalid `case_id`
    /// and a `case_id` listed twice are errors.
    pub fn pending_case_ids(&self) -> Result<BTreeSet<String>, DifferentialError> {
        let mut pending = BTreeSet::new();
        let Some(manifest) = &self.pending_manifest else {
            return Ok(pending);
        };
        let invalid = |reason: String| DifferentialError::InvalidPendingManifest {
            manifest: manifest.clone(),
            reason,
        };
        let text = fs::read_to_string(manifest).map_err(|err| invalid(err.to_string()))?;
        for (index, line) in text.lines().enumerate() {
            let case_id = line.trim();
            if case_id.is_empty() || case_id.starts_with('#') {
                continue;
            }
            let line = index + 1;
            validate_case_id(case_id).map_err(|err| invalid(format!("line {line}: {err}")))?;
            if !pending.insert(case_id.to_string()) {
                return Err(invalid(format!(
                    "line {line}: case_id {case_id:?} is listed twice"
                )));
            }
        }
        Ok(pending)
    }

    /// Whether `case_id` is listed as pending and has no golden yet. A listed case that already
    /// has a golden of either kind (`<case_id>.json`, `<case_id>.run.json`) is an error, so that
    /// an old entry never stands in for a comparison with Stata.
    pub fn is_pending(&self, case_id: &str) -> Result<bool, DifferentialError> {
        if !self.pending_case_ids()?.contains(case_id) {
            return Ok(false);
        }
        for golden in [
            self.path_for(case_id)?,
            crate::run_golden_path(self, case_id)?,
        ] {
            if golden.try_exists()? {
                return Err(DifferentialError::StalePendingGolden {
                    case_id: case_id.to_string(),
                    golden,
                });
            }
        }
        Ok(true)
    }

    /// Write a legacy golden after structured content inspection
    /// ([`crate::inspect_golden_content`]): a replication-corpus workflow identity or any
    /// embedded pinned bundle payload (captured output bytes, stdout, ...) is refused. Prefer
    /// [`GoldenStore::save_observation`], which also enforces the case-level corpus /
    /// pinned-source guard.
    pub fn save(&self, snapshot: &GoldenSnapshot) -> Result<PathBuf, DifferentialError> {
        let path = self.path_for(&snapshot.case_id)?;
        crate::inspect_golden_content(&snapshot.case_id, &serde_json::to_value(snapshot)?)?;
        fs::create_dir_all(&self.root)?;
        let mut json = serde_json::to_string_pretty(snapshot)?;
        json.push('\n');
        fs::write(&path, json)?;
        Ok(path)
    }

    /// Guarded legacy golden write for `case`: the case-level guard
    /// ([`crate::guard_golden_persistence`]: corpus workflows, pinned sources / inputs that are
    /// bundle payloads, corpus-cache host inputs, payload-matching outputs or stdout) AND the
    /// structured content inspection of [`GoldenStore::save`].
    pub fn save_observation(
        &self,
        case: &DiffCase,
        reference_engine: &str,
        observation: &CapturedObservation,
    ) -> Result<PathBuf, DifferentialError> {
        crate::guard_golden_persistence(case, &[observation])?;
        self.save(&GoldenSnapshot::new(
            &case.case_id,
            reference_engine,
            observation.clone(),
        ))
    }

    /// Guarded run golden write for `case` (`<case_id>.run.json`): the case-level guard over
    /// every checkpoint AND the structured content inspection of [`crate::save_run_golden`].
    pub fn save_run(
        &self,
        case: &DiffCase,
        reference_engine: &str,
        run: &CapturedRun,
    ) -> Result<PathBuf, DifferentialError> {
        let observations: Vec<&CapturedObservation> = run.checkpoints.iter().collect();
        crate::guard_golden_persistence(case, &observations)?;
        crate::save_run_golden(self, &case.case_id, reference_engine, run)
    }

    pub fn load(&self, case_id: &str) -> Result<GoldenSnapshot, DifferentialError> {
        let path = self.path_for(case_id)?;
        self.is_pending(case_id)?;
        if !path.exists() {
            return Err(DifferentialError::MissingGolden {
                case_id: case_id.to_string(),
                path,
            });
        }
        let raw = fs::read_to_string(&path)?;
        let snapshot: GoldenSnapshot = serde_json::from_str(&raw)?;
        if snapshot.schema_version != GOLDEN_SCHEMA_VERSION {
            return Err(DifferentialError::InvalidCase(format!(
                "unsupported golden schema_version {} in {} (expected {})",
                snapshot.schema_version,
                path.display(),
                GOLDEN_SCHEMA_VERSION
            )));
        }
        if snapshot.case_id != case_id {
            return Err(DifferentialError::InvalidCase(format!(
                "golden file {} records case_id {:?}, expected {:?}",
                path.display(),
                snapshot.case_id,
                case_id
            )));
        }
        Ok(snapshot)
    }
}

/// Say that `case_id` ran in Rustata only. This writes to standard error itself, because the test
/// runner hides what a passing test prints with `eprintln!`.
pub(crate) fn report_pending(case_id: &str, rc: i32) {
    let line = format!(
        "PENDING golden: {case_id} (Rustata ended with r({rc}); nothing was compared with Stata)\n"
    );
    let _ = io::stderr().write_all(line.as_bytes());
}
