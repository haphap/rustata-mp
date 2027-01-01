pub mod bundles;
pub mod clean_room;
pub mod compare;
pub mod crater;
pub mod doc_fuzz;
pub mod driver;
pub mod dta_snapshot;
pub mod gauntlet_w2;
pub mod golden;
pub mod mata_fuzz;
pub mod report;
pub mod rustata_adapter;
pub mod schema;

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use clean_room::{sha256_hex, validate_case, validate_case_inputs, validate_do_script};
pub use compare::{
    ParityMismatch, ParityReport, compare_csv_bytes, compare_dta_bytes, compare_observations,
    compare_runs, compare_text_table_bytes, compare_xlsx_bytes,
};
pub use driver::{
    BWRAP_NAMESPACE_ARGS, ConfinedCommand, DEFAULT_STATA_BIN, ENV_BWRAP_BIN, ENV_CONFINED_RUN_TAG,
    ENV_STATA_BIN, LocalStataEngine, STAGE_HOME_DIR, STAGE_PATH_PLACEHOLDER, STAGE_STATATMP_DIR,
    STAGE_STATE_DIR, Sandbox, Stage, VerifiedInputSnapshot, bwrap_args, capture_ack_filename,
    capture_request_filename, capture_stage_outputs, done_marker_filename, eof_marker_filename,
    host_stata_masks, normalize_stage_paths, parse_captured_artifacts, parse_stata_trk,
    probe_bwrap, probe_bwrap_binary, run_confined, run_confined_with_hook, safe_fs,
    stata_masks_for_homes, tagged_processes, verify_tracked_package,
};
pub use dta_snapshot::read_dta_snapshot;
pub use golden::{
    ENV_STATA_MODE, ENV_UPDATE_GOLDEN, ExecutionMode, GOLDEN_SCHEMA_VERSION, GoldenSnapshot,
    GoldenStore, live_engine_lock, should_update_golden,
};
pub use report::{
    GitEvidence, ObservableCheck, REPLICATION_REPORT_STEM, ReplicationReport, ReplicationRun,
    ReportSummary, W2_REPORT_STEM, WorkflowReport, render_markdown, run_replication, write_report,
};
pub use rustata_adapter::{
    ENV_CLI_BIN, RustataEngine, provision_cli_binary, provisioned_cli_binary,
};
pub use rustata_kernel::{ExecutionTraceEntry, TraceKind};
pub use schema::{
    CapturedObservation, CapturedRun, CellValue, CheckpointPlan, ConfinementEvidence,
    DEFAULT_ABS_TOL, DEFAULT_OBSERVATION_MARKER, DEFAULT_REL_TOL, DEFAULT_TIMEOUT_SECS,
    DatasetSnapshot, DiffCase, MissingTag, NumericCell, OutputDecoder, PinnedSource, ScalarValue,
    StataStorageType, StripedMatrix, VariableSnapshot, scalar_key,
};

#[derive(Debug, Error)]
pub enum DifferentialError {
    #[error("clean-room violation on line {line}: {reason}")]
    CleanRoomViolation { line: usize, reason: String },

    #[error("invalid differential case: {0}")]
    InvalidCase(String),

    #[error("invalid environment variable {var}={value:?} (expected {expected})")]
    InvalidEnv {
        var: String,
        value: String,
        expected: String,
    },

    #[error("missing golden snapshot for case {case_id:?} at {path}")]
    MissingGolden { case_id: String, path: PathBuf },

    #[error(
        "case {case_id:?} is listed as pending but already has the golden {golden}: remove its line from the list of pending goldens"
    )]
    StalePendingGolden { case_id: String, golden: PathBuf },

    #[error("invalid list of pending goldens {manifest}: {reason}")]
    InvalidPendingManifest { manifest: PathBuf, reason: String },

    #[error("engine {engine:?} execution failed: {message}")]
    EngineFailure { engine: String, message: String },

    #[error("{0}")]
    ParityMismatch(#[from] ParityReport),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Legacy single-observation entry points ([`DifferentialEngine::execute`],
/// [`run_differential_case`], [`assert_parity`]) project ONE observation and therefore reject a
/// multi-checkpoint case outright (a projection would silently drop every later checkpoint and
/// the EOF contract).
pub fn reject_multi_checkpoint_legacy(case: &DiffCase) -> Result<(), DifferentialError> {
    if case.multi_checkpoint {
        return Err(DifferentialError::InvalidCase(format!(
            "case {:?} is a multi-checkpoint case; legacy single-observation entry points reject it (use execute_run / run_differential_run)",
            case.case_id
        )));
    }
    Ok(())
}

/// One tracked bundle metadata file, loaded and validated on its own.
struct BundleMetadataFile {
    /// Every payload digest the file pins (see [`collect_payload_digests`]).
    digests: std::collections::BTreeSet<String>,
    /// Every replication-corpus workflow identity the file records.
    workflow_ids: std::collections::BTreeSet<String>,
}

/// The tracked bundle metadata (`candidates_frozen.json`, `manifest.json`) in `metadata_dir`,
/// EACH deserialized on its own as its typed schema ([`bundles::CandidatesFrozen`],
/// [`bundles::BundleManifest`], unknown fields refused) and EACH required to pin a non-empty
/// set of payload digests and of workflow identities by itself (a `{}` or emptied manifest
/// next to the real candidates, or the reverse, can never pass on the other file's pins).
/// FAILS CLOSED: a missing, unreadable, malformed, mistyped or empty metadata file is a
/// clean-room violation (the golden payload guard cannot run without the pins), never
/// silently skipped.
fn load_bundle_metadata(metadata_dir: &Path) -> Result<Vec<BundleMetadataFile>, DifferentialError> {
    let violation = |reason: String| DifferentialError::CleanRoomViolation { line: 1, reason };
    let mut out = Vec::new();
    for name in [bundles::CANDIDATES_FROZEN_FILE, bundles::MANIFEST_FILE] {
        let path = metadata_dir.join(name);
        let raw = fs::read_to_string(&path).map_err(|err| {
            violation(format!(
                "golden persistence guard: tracked bundle metadata {} is missing or unreadable ({err}); refusing to persist any golden without the replication-corpus payload pins",
                path.display()
            ))
        })?;
        let malformed = |err: serde_json::Error| {
            violation(format!(
                "golden persistence guard: tracked bundle metadata {} is malformed or does not match its typed schema ({err}); refusing to persist any golden",
                path.display()
            ))
        };
        let value: serde_json::Value = serde_json::from_str(&raw).map_err(malformed)?;
        let workflow_ids: std::collections::BTreeSet<String> =
            if name == bundles::CANDIDATES_FROZEN_FILE {
                serde_json::from_str::<bundles::CandidatesFrozen>(&raw)
                    .map_err(malformed)?
                    .candidates
                    .into_iter()
                    .map(|c| c.workflow_id)
                    .collect()
            } else {
                serde_json::from_str::<bundles::BundleManifest>(&raw)
                    .map_err(malformed)?
                    .workflows
                    .into_iter()
                    .map(|w| w.workflow_id)
                    .collect()
            };
        let mut digests = std::collections::BTreeSet::new();
        collect_payload_digests(&value, true, &mut digests);
        if digests.is_empty() || workflow_ids.is_empty() || workflow_ids.contains("") {
            return Err(violation(format!(
                "golden persistence guard: tracked bundle metadata {} pins {} payload digest(s) and {} workflow identit(ies) on its own; each metadata file must pin a non-empty set of both, refusing to persist any golden",
                path.display(),
                digests.len(),
                workflow_ids.len()
            )));
        }
        out.push(BundleMetadataFile {
            digests,
            workflow_ids,
        });
    }
    Ok(out)
}

/// SHA-256 digests of every pinned replication-corpus payload (deposit files, ZIP archives,
/// ZIP members, Stata dependency package files, staged/normalized inputs, expected outputs and
/// disk ados) recorded in the tracked bundle metadata (`candidates_frozen.json`,
/// `manifest.json`). A missing, unreadable or malformed metadata file FAILS CLOSED
/// ([`DifferentialError::CleanRoomViolation`]). EVERY declared digest is protected: none is
/// dropped because the metadata also records the matching string verbatim (that exemption
/// applies to the metadata files themselves only, never to goldens).
pub fn pinned_payload_digests() -> Result<std::collections::BTreeSet<String>, DifferentialError> {
    pinned_payload_digests_in(&bundles::bundles_dir())
}

/// [`pinned_payload_digests`] for the bundle metadata in `metadata_dir` (fails closed; metadata
/// that pins no payload digest at all is refused too).
pub fn pinned_payload_digests_in(
    metadata_dir: &Path,
) -> Result<std::collections::BTreeSet<String>, DifferentialError> {
    let mut digests = std::collections::BTreeSet::new();
    for file in load_bundle_metadata(metadata_dir)? {
        digests.extend(file.digests);
    }
    if digests.is_empty() {
        return Err(DifferentialError::CleanRoomViolation {
            line: 1,
            reason: format!(
                "golden persistence guard: the bundle metadata in {} pins no replication-corpus payload digest; refusing to persist any golden",
                metadata_dir.display()
            ),
        });
    }
    Ok(digests)
}

/// Collect every SHA-256 recorded under a `*sha256` key, except the top-level freeze digests of
/// tracked metadata files themselves. Mirrors `scripts/pre-push-guard.sh`.
pub fn collect_payload_digests(
    value: &serde_json::Value,
    top_level: bool,
    out: &mut std::collections::BTreeSet<String>,
) {
    match value {
        serde_json::Value::Object(map) => {
            for (key, child) in map {
                if top_level
                    && matches!(
                        key.as_str(),
                        "candidates_frozen_sha256" | "initial_freeze_sha256"
                    )
                {
                    continue;
                }
                if key.to_ascii_lowercase().ends_with("sha256")
                    && let Some(text) = child.as_str()
                    && bundles::is_sha256_hex(text.trim())
                {
                    out.insert(text.trim().to_ascii_lowercase());
                }
                collect_payload_digests(child, false, out);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                collect_payload_digests(item, false, out);
            }
        }
        _ => {}
    }
}

/// Workflow identities of the tracked replication corpus (frozen candidates and locked
/// manifest workflows) in `metadata_dir`: a golden may never be recorded under one of them.
/// Fails closed on missing / malformed metadata.
fn corpus_workflow_ids_in(
    metadata_dir: &Path,
) -> Result<std::collections::BTreeSet<String>, DifferentialError> {
    let mut ids = std::collections::BTreeSet::new();
    for file in load_bundle_metadata(metadata_dir)? {
        ids.extend(file.workflow_ids);
    }
    Ok(ids)
}

/// Structured inspection of a golden about to be written: refuse a golden recorded under a
/// replication-corpus workflow identity, and walk its JSON form refusing ANY string value or
/// byte array (captured output files, stdout, diagnostics, matrices' labels, ...) whose SHA-256
/// is a pinned replication-corpus payload digest. Enforced by every golden write entry point
/// ([`GoldenStore::save`], [`GoldenStore::save_observation`], [`GoldenStore::save_run`],
/// [`save_run_golden`]).
pub fn inspect_golden_content(
    case_id: &str,
    golden: &serde_json::Value,
) -> Result<(), DifferentialError> {
    inspect_golden_content_in(&bundles::bundles_dir(), case_id, golden)
}

/// [`inspect_golden_content`] against the bundle metadata in `metadata_dir` (fails closed when
/// `candidates_frozen.json` or `manifest.json` is missing, unreadable or malformed).
pub fn inspect_golden_content_in(
    metadata_dir: &Path,
    case_id: &str,
    golden: &serde_json::Value,
) -> Result<(), DifferentialError> {
    if corpus_workflow_ids_in(metadata_dir)?.contains(case_id) {
        return Err(DifferentialError::InvalidCase(format!(
            "refusing to persist golden {case_id:?}: it is a replication-corpus workflow identity (corpus workflows are verified live against manifest semantic references only)"
        )));
    }
    let digests = pinned_payload_digests_in(metadata_dir)?;
    let mut stack: Vec<(String, &serde_json::Value)> = vec![(String::new(), golden)];
    while let Some((at, node)) = stack.pop() {
        match node {
            serde_json::Value::Object(map) => {
                for (key, child) in map {
                    stack.push((format!("{at}/{key}"), child));
                }
            }
            serde_json::Value::Array(items) => {
                let bytes: Option<Vec<u8>> = (!items.is_empty())
                    .then(|| {
                        items
                            .iter()
                            .map(|v| v.as_u64().and_then(|n| u8::try_from(n).ok()))
                            .collect()
                    })
                    .flatten();
                if let Some(bytes) = bytes {
                    let digest = sha256_hex(&bytes);
                    if digests.contains(&digest) {
                        return Err(DifferentialError::InvalidCase(format!(
                            "refusing to persist golden {case_id:?}: byte array at {at} matches pinned replication-bundle payload {digest}"
                        )));
                    }
                } else {
                    for (idx, child) in items.iter().enumerate() {
                        stack.push((format!("{at}/{idx}"), child));
                    }
                }
            }
            serde_json::Value::String(text) => {
                let digest = sha256_hex(text.as_bytes());
                if digests.contains(&digest) {
                    return Err(DifferentialError::InvalidCase(format!(
                        "refusing to persist golden {case_id:?}: string at {at} matches pinned replication-bundle payload {digest}"
                    )));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn observation_payloads(obs: &CapturedObservation) -> Vec<(String, Vec<u8>)> {
    let mut out: Vec<(String, Vec<u8>)> = obs
        .output_files
        .iter()
        .map(|(path, bytes)| (format!("output file {path:?}"), bytes.clone()))
        .collect();
    out.push(("stdout".to_string(), obs.stdout.as_bytes().to_vec()));
    out
}

/// Refuse to persist a golden that would carry third-party replication-corpus content: corpus
/// workflows (`DiffCase::corpus_workflow`) never write goldens; a case whose pinned sources or
/// inline inputs are pinned bundle payloads, or whose host inputs come from the corpus cache,
/// never writes goldens; and no captured output file / stdout may hash to a pinned bundle
/// payload.
pub fn guard_golden_persistence(
    case: &DiffCase,
    observations: &[&CapturedObservation],
) -> Result<(), DifferentialError> {
    guard_golden_persistence_in(&bundles::bundles_dir(), case, observations)
}

/// [`guard_golden_persistence`] against the bundle metadata in `metadata_dir`: fails closed
/// (before anything is written) when `candidates_frozen.json` or `manifest.json` is missing,
/// unreadable or malformed.
pub fn guard_golden_persistence_in(
    metadata_dir: &Path,
    case: &DiffCase,
    observations: &[&CapturedObservation],
) -> Result<(), DifferentialError> {
    // Metadata first: without the pins no other check is meaningful.
    let digests = pinned_payload_digests_in(metadata_dir)?;
    if case.corpus_workflow {
        return Err(DifferentialError::InvalidCase(format!(
            "refusing to persist a golden for replication-corpus workflow {:?}: corpus workflows are verified live against manifest semantic references only",
            case.case_id
        )));
    }
    let cache = bundles::corpus_cache_dir();
    let canonical_cache = fs::canonicalize(&cache).unwrap_or(cache);
    for (rel, host) in &case.host_input_files {
        let canonical = fs::canonicalize(host).unwrap_or_else(|_| host.clone());
        if canonical.starts_with(&canonical_cache) {
            return Err(DifferentialError::InvalidCase(format!(
                "refusing to persist golden {:?}: host input {rel:?} is staged from the replication-corpus cache",
                case.case_id
            )));
        }
    }
    for (rel, pin) in &case.pinned_sources {
        if digests.contains(&pin.sha256) {
            return Err(DifferentialError::InvalidCase(format!(
                "refusing to persist golden {:?}: pinned source {rel:?} is pinned replication-bundle payload {}",
                case.case_id, pin.sha256
            )));
        }
    }
    for (rel, bytes) in &case.input_files {
        let digest = sha256_hex(bytes);
        if digests.contains(&digest) {
            return Err(DifferentialError::InvalidCase(format!(
                "refusing to persist golden {:?}: input {rel:?} is pinned replication-bundle payload {digest}",
                case.case_id
            )));
        }
    }
    for obs in observations {
        for (label, bytes) in observation_payloads(obs) {
            let digest = sha256_hex(&bytes);
            if digests.contains(&digest) {
                return Err(DifferentialError::InvalidCase(format!(
                    "refusing to persist golden {:?}: {label} matches pinned replication-bundle payload {digest}",
                    case.case_id
                )));
            }
        }
    }
    Ok(())
}

/// Engine abstraction implemented independently by `RustataEngine` (`T03b`)
/// and `LocalStataEngine` (`T02b`).
pub trait DifferentialEngine {
    fn name(&self) -> &str;
    /// Legacy single-observation execution (checkpoint 0 of a run).
    fn execute(&self, case: &DiffCase) -> Result<CapturedObservation, DifferentialError>;

    /// Execute every checkpoint plus the EOF contract. Engines without multi-checkpoint support
    /// wrap the legacy observation.
    fn execute_run(&self, case: &DiffCase) -> Result<CapturedRun, DifferentialError> {
        if case.multi_checkpoint {
            return Err(DifferentialError::EngineFailure {
                engine: self.name().to_string(),
                message: "multi-checkpoint runs are not supported by this engine".to_string(),
            });
        }
        self.execute(case).map(CapturedRun::from_single)
    }
}

/// Validate `case`, verify clean-room rules, and compare reference vs candidate observations.
pub fn assert_parity(
    case: &DiffCase,
    reference: &CapturedObservation,
    candidate: &CapturedObservation,
) -> Result<(), DifferentialError> {
    case.validate().map_err(DifferentialError::InvalidCase)?;
    reject_multi_checkpoint_legacy(case)?;
    validate_case(case)?;
    compare_observations(case, reference, candidate).map_err(DifferentialError::ParityMismatch)
}

/// Execute a differential test case under `mode` (`GoldenOnly` or `Live`).
///
/// Under `GoldenOnly`, a case that waits for its golden ([`GoldenStore::is_pending`]) is compared
/// with nothing: the candidate runs, and its observation is returned for the test's own assertions.
pub fn run_differential_case(
    case: &DiffCase,
    candidate: &dyn DifferentialEngine,
    live_reference: Option<&dyn DifferentialEngine>,
    store: &GoldenStore,
    mode: ExecutionMode,
    update_golden: bool,
) -> Result<CapturedObservation, DifferentialError> {
    case.validate().map_err(DifferentialError::InvalidCase)?;
    reject_multi_checkpoint_legacy(case)?;
    if update_golden && mode == ExecutionMode::Live {
        guard_golden_persistence(case, &[])?;
    }
    // ONE verified input snapshot per comparison: host inputs are read, clean-room verified and
    // hashed once, and BOTH engines are staged from those exact in-memory bytes.
    let snapshot = VerifiedInputSnapshot::materialize(case)?;
    let case = snapshot.case();

    let reference_obs = match mode {
        ExecutionMode::Live => {
            let reference = live_reference.ok_or_else(|| DifferentialError::EngineFailure {
                engine: "live-reference".to_string(),
                message: "RUSTATA_STATA_MODE=live requested but no live Stata engine was provided"
                    .to_string(),
            })?;
            let obs = reference.execute(case)?;
            if update_golden {
                store.save_observation(case, reference.name(), &obs)?;
            }
            obs
        }
        ExecutionMode::GoldenOnly if store.is_pending(&case.case_id)? => {
            let candidate_obs = candidate.execute(case)?;
            golden::report_pending(&case.case_id, candidate_obs.observed_rc);
            return Ok(candidate_obs);
        }
        ExecutionMode::GoldenOnly => store.load(&case.case_id)?.observation,
    };

    let candidate_obs = candidate.execute(case)?;
    compare_observations(case, &reference_obs, &candidate_obs)?;
    Ok(candidate_obs)
}

/// Run a differential test case using `RUSTATA_STATA_MODE` and `RUSTATA_UPDATE_GOLDEN`
/// against `RustataEngine` and (when `Live`) `LocalStataEngine::from_env()`.
pub fn run_case_from_env(
    case: &DiffCase,
    store: &GoldenStore,
) -> Result<CapturedObservation, DifferentialError> {
    let mode = ExecutionMode::from_env()?;
    let update = should_update_golden();
    let candidate = RustataEngine::new();
    match mode {
        ExecutionMode::Live => {
            let live = LocalStataEngine::from_env()?;
            run_differential_case(case, &candidate, Some(&live), store, mode, update)
        }
        ExecutionMode::GoldenOnly => {
            run_differential_case(case, &candidate, None, store, mode, false)
        }
    }
}

/// Version of [`RunGoldenSnapshot`] files (`<case_id>.run.json`).
pub const RUN_GOLDEN_SCHEMA_VERSION: u32 = 1;

/// Golden reference for a multi-checkpoint run (stored next to legacy `<case_id>.json` goldens).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunGoldenSnapshot {
    pub schema_version: u32,
    pub case_id: String,
    pub reference_engine: String,
    pub run: CapturedRun,
}

/// Path of the run golden for `case_id` inside `store`.
pub fn run_golden_path(store: &GoldenStore, case_id: &str) -> Result<PathBuf, DifferentialError> {
    schema::validate_case_id(case_id).map_err(DifferentialError::InvalidCase)?;
    Ok(store.root().join(format!("{case_id}.run.json")))
}

/// Persist a run golden (ephemeral confinement evidence is stripped). The serialized golden is
/// structurally inspected first ([`inspect_golden_content`]): a corpus workflow identity or any
/// embedded pinned bundle payload is refused. Prefer [`GoldenStore::save_run`], which also
/// enforces the case-level corpus / pinned-source guard.
pub fn save_run_golden(
    store: &GoldenStore,
    case_id: &str,
    reference_engine: &str,
    run: &CapturedRun,
) -> Result<PathBuf, DifferentialError> {
    save_run_golden_with_metadata(
        store,
        &bundles::bundles_dir(),
        case_id,
        reference_engine,
        run,
    )
}

/// [`save_run_golden`] inspecting against the bundle metadata in `metadata_dir`: fails closed
/// (no directory created, no file written) when that metadata is missing or malformed.
pub fn save_run_golden_with_metadata(
    store: &GoldenStore,
    metadata_dir: &Path,
    case_id: &str,
    reference_engine: &str,
    run: &CapturedRun,
) -> Result<PathBuf, DifferentialError> {
    let path = run_golden_path(store, case_id)?;
    let mut run = run.clone();
    run.confinement = None;
    let snapshot = RunGoldenSnapshot {
        schema_version: RUN_GOLDEN_SCHEMA_VERSION,
        case_id: case_id.to_string(),
        reference_engine: reference_engine.to_string(),
        run,
    };
    inspect_golden_content_in(metadata_dir, case_id, &serde_json::to_value(&snapshot)?)?;
    fs::create_dir_all(store.root())?;
    let mut json = serde_json::to_string_pretty(&snapshot)?;
    json.push('\n');
    fs::write(&path, json)?;
    Ok(path)
}

/// Load a run golden, failing closed on a missing file, schema drift, or case-id mismatch.
pub fn load_run_golden(
    store: &GoldenStore,
    case_id: &str,
) -> Result<CapturedRun, DifferentialError> {
    let path = run_golden_path(store, case_id)?;
    store.is_pending(case_id)?;
    if !path.exists() {
        return Err(DifferentialError::MissingGolden {
            case_id: case_id.to_string(),
            path,
        });
    }
    let snapshot: RunGoldenSnapshot = serde_json::from_str(&fs::read_to_string(&path)?)?;
    if snapshot.schema_version != RUN_GOLDEN_SCHEMA_VERSION || snapshot.case_id != case_id {
        return Err(DifferentialError::InvalidCase(format!(
            "run golden {} has schema_version {} / case_id {:?} (expected {} / {case_id:?})",
            path.display(),
            snapshot.schema_version,
            snapshot.case_id,
            RUN_GOLDEN_SCHEMA_VERSION
        )));
    }
    Ok(snapshot.run)
}

/// Validate `case`, verify clean-room rules, and compare reference vs candidate runs.
pub fn assert_run_parity(
    case: &DiffCase,
    reference: &CapturedRun,
    candidate: &CapturedRun,
) -> Result<(), DifferentialError> {
    case.validate().map_err(DifferentialError::InvalidCase)?;
    validate_case(case)?;
    compare_runs(case, reference, candidate).map_err(DifferentialError::ParityMismatch)
}

/// Multi-checkpoint counterpart of [`run_differential_case`] (run goldens: `<case_id>.run.json`).
pub fn run_differential_run(
    case: &DiffCase,
    candidate: &dyn DifferentialEngine,
    live_reference: Option<&dyn DifferentialEngine>,
    store: &GoldenStore,
    mode: ExecutionMode,
    update_golden: bool,
) -> Result<CapturedRun, DifferentialError> {
    case.validate().map_err(DifferentialError::InvalidCase)?;
    if update_golden && mode == ExecutionMode::Live {
        guard_golden_persistence(case, &[])?;
    }
    // ONE verified input snapshot per comparison, shared by both engines.
    let snapshot = VerifiedInputSnapshot::materialize(case)?;
    let case = snapshot.case();
    let reference_run = match mode {
        ExecutionMode::Live => {
            let reference = live_reference.ok_or_else(|| DifferentialError::EngineFailure {
                engine: "live-reference".to_string(),
                message: "RUSTATA_STATA_MODE=live requested but no live Stata engine was provided"
                    .to_string(),
            })?;
            let run = reference.execute_run(case)?;
            if update_golden {
                store.save_run(case, reference.name(), &run)?;
            }
            run
        }
        ExecutionMode::GoldenOnly if store.is_pending(&case.case_id)? => {
            let candidate_run = candidate.execute_run(case)?;
            golden::report_pending(&case.case_id, candidate_run.eof_rc);
            return Ok(candidate_run);
        }
        ExecutionMode::GoldenOnly => load_run_golden(store, &case.case_id)?,
    };
    let candidate_run = candidate.execute_run(case)?;
    compare_runs(case, &reference_run, &candidate_run)?;
    Ok(candidate_run)
}

/// Run a multi-checkpoint case using `RUSTATA_STATA_MODE` / `RUSTATA_UPDATE_GOLDEN`.
pub fn run_workflow_from_env(
    case: &DiffCase,
    store: &GoldenStore,
) -> Result<CapturedRun, DifferentialError> {
    let mode = ExecutionMode::from_env()?;
    let candidate = RustataEngine::new();
    match mode {
        ExecutionMode::Live => {
            let live = LocalStataEngine::from_env()?;
            run_differential_run(
                case,
                &candidate,
                Some(&live),
                store,
                mode,
                should_update_golden(),
            )
        }
        ExecutionMode::GoldenOnly => {
            run_differential_run(case, &candidate, None, store, mode, false)
        }
    }
}
