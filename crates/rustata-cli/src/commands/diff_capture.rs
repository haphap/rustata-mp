//! Hidden `rustata-cli __diff-capture` subcommand used by the differential harness
//! (`crates/rustata-stata-test`) to execute a checkpointed differential case in a fresh,
//! confined `rustata-cli` process and return typed observables.
//!
//! This is an internal harness protocol, deliberately separate from (and never altering) the
//! public `rustata-cli run --json` payload schema. The wire types below mirror the serde shape of
//! `rustata_stata_test::schema::{CapturedObservation, DatasetSnapshot, ...}` exactly.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use clap::Args;
use rustata_kernel::session::{AdoSysdirs, RestrictedExecutionPolicy};
use rustata_kernel::{
    ColumnData, ExecutionTraceEntry, MatrixCell, PackedNum, StataDataset, StataMatrix, StataScalar,
    StataSession, StataStorageType, StateRoot, StrLValue, ado_loader, append_transcript_entries,
};
use serde::{Deserialize, Serialize};

use crate::output::{CliError, CliResult};

/// Version of the `__diff-capture` request/response protocol.
/// v2: the response carries `checkpoint_capture_refusals` (refused output-artifact reads).
pub const DIFF_CAPTURE_PROTOCOL_VERSION: u32 = 2;

#[derive(Debug, Clone, Args)]
pub struct DiffCaptureArgs {
    /// Path to the JSON `DiffCaptureRequest`.
    #[arg(long, value_name = "REQUEST_JSON")]
    pub request: PathBuf,

    /// Path the JSON `DiffCaptureResponse` is written to.
    #[arg(long, value_name = "RESPONSE_JSON")]
    pub response: PathBuf,

    /// Optional explicit CPU thread limit overriding `RUSTATA_THREADS` / `RAYON_NUM_THREADS`.
    #[arg(long, value_name = "N")]
    pub threads: Option<usize>,

    #[command(flatten)]
    pub mp: super::MpOptions,
}

/// Typed request written by the harness.
#[derive(Debug, Clone, Deserialize)]
pub struct DiffCaptureRequest {
    pub protocol_version: u32,
    pub case_id: String,
    /// Session working directory (the confined staging directory).
    pub working_directory: PathBuf,
    /// Ordered script segments. A segment with `checkpoint = true` is followed by an
    /// observation checkpoint; a trailing `checkpoint = false` segment is the EOF suffix.
    pub segments: Vec<DiffCaptureSegment>,
    pub capture: DiffCaptureSpec,
    /// Restricted execution: nested `do`/`run`/`include` sources and `.ado` autoloads may only
    /// use `admitted_sources` beneath `working_directory` (SHA-256 verified at execution), and
    /// `PERSONAL`/`PLUS`/`OLDPLACE` resolve inside the private stage home.
    #[serde(default)]
    pub restricted: bool,
    /// Admitted executable sources (working-directory-relative path -> SHA-256).
    #[serde(default)]
    pub admitted_sources: BTreeMap<String, String>,
    /// Explicit opt-in for synthetic `cmd:shell` doc-fuzzing batches (always `false` for
    /// restricted differential and replication-bundle captures).
    #[serde(default)]
    pub allow_shell: bool,
}

/// Private per-run home inside the stage (mirrors the harness `STAGE_HOME_DIR`).
pub const STAGE_HOME_DIR: &str = ".home";

#[derive(Debug, Clone, Deserialize)]
pub struct DiffCaptureSegment {
    pub source: String,
    pub checkpoint: bool,
    /// The segment's final logical statement carries a `capture` prefix, so the checkpoint
    /// records `_rc` (computed harness-side with the same parser used for Stata).
    pub capture_terminal: bool,
    /// `#delimit ;` is in effect at the start of this segment (carried over from earlier ones).
    #[serde(default)]
    pub starts_in_semicolon_delimit: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct DiffCaptureSpec {
    #[serde(default)]
    pub required_scalars: Vec<String>,
    #[serde(default)]
    pub required_matrices: Vec<String>,
    #[serde(default)]
    pub require_sample: bool,
    #[serde(default)]
    pub compare_dataset: bool,
    #[serde(default)]
    pub capture_output_files: Vec<String>,
}

/// Typed response read back by the harness.
#[derive(Debug, Clone, Serialize)]
pub struct DiffCaptureResponse {
    pub protocol_version: u32,
    pub case_id: String,
    pub session_id: String,
    pub checkpoints: Vec<WireCheckpoint>,
    /// Per-checkpoint diagnostic (error message when the checkpoint segment failed, plus any
    /// refused output-artifact read).
    pub checkpoint_diagnostics: Vec<Option<String>>,
    /// Per-checkpoint REFUSED / FAILED output-artifact reads (a symlink, a non-regular file, an
    /// escape or an I/O error while capturing a declared output file). Never an absent output:
    /// the harness fails the run on any entry, even at an expected-error checkpoint.
    pub checkpoint_capture_refusals: Vec<Vec<String>>,
    /// `_rc` that ended execution (`0` for a clean end-of-file or an early `exit`).
    pub eof_rc: i32,
    /// All segments (including the EOF suffix) ran to end-of-file without an uncaught error
    /// or an early `exit`.
    pub eof_completed: bool,
    pub eof_diagnostic: Option<String>,
    pub execution_trace: Vec<ExecutionTraceEntry>,
    pub state_root: PathBuf,
    pub transcript_path: Option<PathBuf>,
    pub state_error: Option<String>,
}

/// Mirror of `rustata_stata_test::schema::CapturedObservation`.
#[derive(Debug, Clone, Serialize)]
pub struct WireCheckpoint {
    pub observed_rc: i32,
    pub scalars: BTreeMap<String, StataScalar>,
    pub matrices: BTreeMap<String, StataMatrix>,
    pub sample: Option<Vec<bool>>,
    pub dataset: Option<WireDataset>,
    pub stdout: String,
    pub output_files: BTreeMap<String, Vec<u8>>,
    pub completed: bool,
}

/// Mirror of `rustata_stata_test::schema::DatasetSnapshot`.
#[derive(Debug, Clone, Serialize)]
pub struct WireDataset {
    pub dataset_label: Option<String>,
    pub n_obs: usize,
    pub variables: Vec<WireVariable>,
    pub value_labels: BTreeMap<String, BTreeMap<i32, String>>,
    pub characteristics: Vec<WireCharacteristic>,
    pub sort_keys: Vec<String>,
    pub unordered_tie_keys: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct WireCharacteristic {
    pub target: String,
    pub name: String,
    pub value: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct WireVariable {
    pub name: String,
    pub storage_type: WireStorageType,
    pub label: Option<String>,
    pub display_format: String,
    pub value_label_name: Option<String>,
    pub values: Vec<WireCell>,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(tag = "kind", content = "width", rename_all = "snake_case")]
pub enum WireStorageType {
    Byte,
    Int,
    Long,
    Float,
    Double,
    Str(u16),
    StrL,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum WireCell {
    Numeric(MatrixCell),
    Str(String),
    StrBytes(Vec<u8>),
    StrLText(String),
    StrLBinary(Vec<u8>),
}

pub fn run(args: DiffCaptureArgs) -> CliResult {
    let raw = match fs::read_to_string(&args.request) {
        Ok(raw) => raw,
        Err(err) => {
            eprintln!(
                "__diff-capture: cannot read request {}: {err}",
                args.request.display()
            );
            return Err(CliError::ExecutionFailed);
        }
    };
    let request: DiffCaptureRequest = match serde_json::from_str(&raw) {
        Ok(request) => request,
        Err(err) => {
            eprintln!("__diff-capture: malformed request: {err}");
            return Err(CliError::ExecutionFailed);
        }
    };
    if request.protocol_version != DIFF_CAPTURE_PROTOCOL_VERSION {
        eprintln!(
            "__diff-capture: unsupported protocol_version {} (expected {DIFF_CAPTURE_PROTOCOL_VERSION})",
            request.protocol_version
        );
        return Err(CliError::ExecutionFailed);
    }

    if args.threads == Some(0) {
        eprintln!("__diff-capture: --threads must be a positive integer");
        return Err(CliError::ExecutionFailed);
    }

    let response = execute(&request, args.threads, args.mp.mp_threads);
    let json = serde_json::to_vec(&response)?;
    if let Err(err) = fs::write(&args.response, json) {
        eprintln!(
            "__diff-capture: cannot write response {}: {err}",
            args.response.display()
        );
        return Err(CliError::ExecutionFailed);
    }
    if let Some(state_error) = &response.state_error {
        eprintln!("__diff-capture: session state persistence failed: {state_error}");
        return Err(CliError::ExecutionFailed);
    }
    Ok(())
}

/// Session id derived from the case id (`.` is not a legal session-id character).
#[must_use]
pub fn session_id_for_case(case_id: &str) -> String {
    let sanitized: String = case_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    format!("diffcap-{sanitized}")
}

fn execute(
    request: &DiffCaptureRequest,
    threads: Option<usize>,
    mp_threads: rustata_kernel::parallel::MpThreads,
) -> DiffCaptureResponse {
    let session_id = session_id_for_case(&request.case_id);
    let mut session = StataSession::with_id(&session_id, &request.working_directory);
    // Differential captures are strictly offline and deterministic.
    session.set_network_policy(rustata_kernel::NetworkPolicy::Offline);
    // As the driver script of the reference engine sets it.
    session.set_linesize(255);
    session.set_mp_threads(mp_threads);
    if let Some(n) = threads {
        let _ = session.set_processors(n.max(1));
    }
    if request.restricted {
        session.set_ado_sysdirs(AdoSysdirs::from_home(Some(
            &request.working_directory.join(STAGE_HOME_DIR),
        )));
        session.set_execution_policy(Some(RestrictedExecutionPolicy::new(
            request.working_directory.clone(),
            request.admitted_sources.clone(),
        )));
    }
    if request.allow_shell {
        session.set_shell_policy(rustata_kernel::ShellPolicy::Allowed);
    }
    let total_checkpoints = request.segments.iter().filter(|s| s.checkpoint).count();

    let mut checkpoints = Vec::with_capacity(total_checkpoints);
    let mut diagnostics = Vec::with_capacity(total_checkpoints);
    let mut capture_refusals: Vec<Vec<String>> = Vec::with_capacity(total_checkpoints);
    // `Some((rc, diagnostic))` once a segment ends execution early.
    let mut aborted: Option<(i32, Option<String>)> = None;

    for segment in &request.segments {
        let source = if segment.starts_in_semicolon_delimit {
            format!("#delimit ;\n{}", segment.source)
        } else {
            segment.source.clone()
        };
        let (observed_rc, completed, diagnostic) = match session.run_script(&source) {
            Ok(outcome) => {
                let rc = if segment.capture_terminal {
                    session.last_rc()
                } else {
                    0
                };
                if outcome.exited_early {
                    aborted = Some((0, Some("execution ended early via `exit`".to_string())));
                }
                (rc, !outcome.exited_early, None)
            }
            Err(err) => {
                let message = err.to_string();
                aborted = Some((err.rc(), Some(message.clone())));
                (err.rc(), false, Some(message))
            }
        };
        let stdout = session.take_output();
        if segment.checkpoint {
            let (checkpoint, refused) = capture_checkpoint(
                &session,
                &request.capture,
                &request.working_directory,
                observed_rc,
                completed,
                stdout,
            );
            checkpoints.push(checkpoint);
            let capture_diagnostic = (!refused.is_empty()).then(|| refused.join("; "));
            diagnostics.push(match (diagnostic, capture_diagnostic) {
                (Some(a), Some(b)) => Some(format!("{a}; {b}")),
                (a, b) => a.or(b),
            });
            capture_refusals.push(refused);
        }
        if aborted.is_some() {
            break;
        }
    }

    // Checkpoints after an aborting segment are never reached.
    let abort_rc = aborted.as_ref().map_or(0, |(rc, _)| *rc);
    while checkpoints.len() < total_checkpoints {
        checkpoints.push(WireCheckpoint {
            observed_rc: abort_rc,
            scalars: BTreeMap::new(),
            matrices: BTreeMap::new(),
            sample: None,
            dataset: None,
            stdout: String::new(),
            output_files: BTreeMap::new(),
            completed: false,
        });
        diagnostics.push(Some("checkpoint not reached".to_string()));
        capture_refusals.push(Vec::new());
    }

    let (eof_rc, eof_completed, eof_diagnostic) = match aborted {
        Some((rc, diagnostic)) => (rc, false, diagnostic),
        None => (0, true, None),
    };

    let state_root = StateRoot::detect_default();
    let (transcript_path, state_error) = match append_transcript_entries(
        state_root.path(),
        &session_id,
        session.incarnation_id(),
        session.working_directory(),
        session.transcript(),
    ) {
        Ok(path) => (Some(path), None),
        Err(err) => (None, Some(err.to_string())),
    };

    DiffCaptureResponse {
        protocol_version: DIFF_CAPTURE_PROTOCOL_VERSION,
        case_id: request.case_id.clone(),
        session_id,
        checkpoints,
        checkpoint_diagnostics: diagnostics,
        checkpoint_capture_refusals: capture_refusals,
        eof_rc,
        eof_completed,
        eof_diagnostic,
        execution_trace: session.execution_trace().to_vec(),
        state_root: state_root.path().to_path_buf(),
        transcript_path,
        state_error,
    }
}

/// Read a declared output artifact beneath the working directory without following any
/// symlink: `Ok(None)` when absent, `Err` when it is a symlink / non-regular file / escapes.
pub fn read_output_artifact(
    working_directory: &Path,
    rel_path: &str,
) -> Result<Option<Vec<u8>>, String> {
    match ado_loader::safe_open::read_beneath(working_directory, Path::new(rel_path)) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(format!("refusing output artifact {rel_path:?}: {err}")),
    }
}

fn capture_checkpoint(
    session: &StataSession,
    spec: &DiffCaptureSpec,
    working_directory: &Path,
    observed_rc: i32,
    completed: bool,
    stdout: String,
) -> (WireCheckpoint, Vec<String>) {
    let mut scalars = BTreeMap::new();
    for key in &spec.required_scalars {
        if let Some(value) = lookup_scalar(session, key) {
            scalars.insert(key.clone(), value);
        }
    }
    let mut matrices = BTreeMap::new();
    for name in &spec.required_matrices {
        if let Some(matrix) = lookup_matrix(session, name) {
            matrices.insert(name.clone(), matrix.clone());
        }
    }
    let sample = if spec.require_sample {
        session.e_sample().map(<[bool]>::to_vec)
    } else {
        None
    };
    let dataset = spec
        .compare_dataset
        .then(|| dataset_to_wire(session.dataset()));
    let mut output_files = BTreeMap::new();
    let mut refused = Vec::new();
    for rel_path in &spec.capture_output_files {
        match read_output_artifact(working_directory, rel_path) {
            Ok(Some(bytes)) => {
                output_files.insert(rel_path.clone(), bytes);
            }
            Ok(None) => {}
            Err(message) => refused.push(message),
        }
    }
    let checkpoint = WireCheckpoint {
        observed_rc,
        scalars,
        matrices,
        sample,
        dataset,
        stdout,
        output_files,
        completed,
    };
    (checkpoint, refused)
}

fn lookup_scalar(session: &StataSession, key: &str) -> Option<StataScalar> {
    let inner = |prefix: &str| {
        key.strip_prefix(prefix)
            .and_then(|rest| rest.strip_suffix(')'))
    };
    if let Some(name) = inner("r(") {
        return session.r_returns().get_value(name);
    }
    if let Some(name) = inner("e(") {
        return session.e_returns().get_value(name);
    }
    if let Some(name) = inner("s(") {
        return session.s_returns().get_value(name);
    }
    if let Some(name) = inner("scalar(") {
        return session.scalar(name).cloned();
    }
    None
}

fn lookup_matrix<'a>(session: &'a StataSession, name: &str) -> Option<&'a StataMatrix> {
    if let Some(inner) = name.strip_prefix("e(").and_then(|s| s.strip_suffix(')')) {
        return session.e_returns().get_matrix(inner);
    }
    if let Some(inner) = name.strip_prefix("r(").and_then(|s| s.strip_suffix(')')) {
        return session.r_returns().get_matrix(inner);
    }
    session.matrix(name)
}

fn numeric_cell<P: PackedNum>(cell: &P) -> WireCell {
    WireCell::Numeric(match cell.missing_tag() {
        Some(tag) => MatrixCell::Missing(tag),
        None => MatrixCell::Finite(cell.finite_f64().expect("finite")),
    })
}

fn dataset_to_wire(ds: &StataDataset) -> WireDataset {
    let variables = ds
        .variables()
        .iter()
        .map(|var| {
            let values = match var.data() {
                ColumnData::Byte(col) => col.iter().map(numeric_cell).collect(),
                ColumnData::Int(col) => col.iter().map(numeric_cell).collect(),
                ColumnData::Long(col) => col.iter().map(numeric_cell).collect(),
                ColumnData::Float(col) => col.iter().map(numeric_cell).collect(),
                ColumnData::Double(col) => col.iter().map(numeric_cell).collect(),
                ColumnData::Str(col) => col
                    .iter()
                    .map(|b| match std::str::from_utf8(b) {
                        Ok(valid) => WireCell::Str(valid.to_string()),
                        Err(_) => WireCell::StrBytes(b.to_vec()),
                    })
                    .collect(),
                ColumnData::StrL(col) => col
                    .iter()
                    .map(|v| match v {
                        StrLValue::Text(s) => WireCell::StrLText(s.clone()),
                        StrLValue::Binary(b) => WireCell::StrLBinary(b.clone()),
                    })
                    .collect(),
            };
            WireVariable {
                name: var.name.clone(),
                storage_type: storage_type_to_wire(var.storage_type()),
                label: var.label.clone(),
                display_format: var.display_format.clone(),
                value_label_name: var.value_label_name.clone(),
                values,
            }
        })
        .collect();
    WireDataset {
        dataset_label: ds.dataset_label().map(str::to_string),
        n_obs: ds.n_obs(),
        variables,
        value_labels: ds.value_labels().clone(),
        characteristics: ds
            .characteristics()
            .iter()
            .map(|((target, name), value)| WireCharacteristic {
                target: target.clone(),
                name: name.clone(),
                value: value.clone(),
            })
            .collect(),
        sort_keys: ds.sort_keys().to_vec(),
        unordered_tie_keys: None,
    }
}

const fn storage_type_to_wire(st: StataStorageType) -> WireStorageType {
    match st {
        StataStorageType::Byte => WireStorageType::Byte,
        StataStorageType::Int => WireStorageType::Int,
        StataStorageType::Long => WireStorageType::Long,
        StataStorageType::Float => WireStorageType::Float,
        StataStorageType::Double => WireStorageType::Double,
        StataStorageType::Str(w) => WireStorageType::Str(w),
        StataStorageType::StrL => WireStorageType::StrL,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The CLI's declared-output capture walks the working directory
    /// descriptor-relative (`openat` + `O_NOFOLLOW`): a symlinked artifact or directory
    /// component is refused, an absent artifact is `None`, a regular file is read.
    #[cfg(unix)]
    #[test]
    fn read_output_artifact_refuses_symlinks() {
        use std::os::unix::fs::symlink;
        let wd = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(outside.path().join("secret.csv"), b"secret\n").unwrap();
        std::fs::create_dir(wd.path().join("out")).unwrap();
        std::fs::write(wd.path().join("out/table.csv"), b"a,b\n").unwrap();
        symlink(
            outside.path().join("secret.csv"),
            wd.path().join("out/leaf.csv"),
        )
        .unwrap();
        symlink(outside.path(), wd.path().join("linked")).unwrap();
        assert_eq!(
            read_output_artifact(wd.path(), "out/table.csv").unwrap(),
            Some(b"a,b\n".to_vec())
        );
        assert_eq!(
            read_output_artifact(wd.path(), "out/missing.csv").unwrap(),
            None
        );
        for rel in [
            "out/leaf.csv",
            "linked/secret.csv",
            "../escape.csv",
            "/etc/passwd",
        ] {
            let err = read_output_artifact(wd.path(), rel).unwrap_err();
            assert!(err.contains("refusing"), "{rel}: {err}");
        }
    }

    /// A MISSING intermediate directory of an optional output (`ENOENT` on
    /// a parent component) means the artifact is absent (`Ok(None)`), exactly like a missing
    /// leaf. A symlinked (`ELOOP`) or dangling-symlink component, a non-directory component
    /// (`ENOTDIR`), an unreadable directory, a non-regular leaf and an escape stay refusals.
    #[cfg(unix)]
    #[test]
    fn read_output_artifact_treats_missing_parents_as_absent() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let wd = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::fs::create_dir(outside.path().join("reports")).unwrap();
        std::fs::write(outside.path().join("reports/absent.csv"), b"x\n").unwrap();
        std::fs::write(wd.path().join("file.csv"), b"a\n").unwrap();
        for rel in ["reports/absent.csv", "a/b/c/absent.csv", "absent.csv"] {
            assert_eq!(read_output_artifact(wd.path(), rel).unwrap(), None, "{rel}");
        }
        symlink(outside.path().join("reports"), wd.path().join("reports")).unwrap();
        symlink(outside.path().join("gone"), wd.path().join("dangling")).unwrap();
        std::fs::create_dir(wd.path().join("locked")).unwrap();
        std::fs::create_dir(wd.path().join("fifo_dir")).unwrap();
        let fifo = wd.path().join("fifo_dir/pipe.csv");
        let made = std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .is_ok_and(|s| s.success());
        std::fs::set_permissions(
            wd.path().join("locked"),
            std::fs::Permissions::from_mode(0o000),
        )
        .unwrap();
        let mut refused = vec![
            "reports/absent.csv",
            "dangling/absent.csv",
            "file.csv/absent.csv",
            "locked/absent.csv",
            "../absent.csv",
        ];
        if made {
            refused.push("fifo_dir/pipe.csv");
        }
        let root_can_read_anything = std::fs::read_dir(wd.path().join("locked")).is_ok();
        for rel in refused {
            if rel.starts_with("locked/") && root_can_read_anything {
                continue;
            }
            let err = read_output_artifact(wd.path(), rel).unwrap_err();
            assert!(err.contains("refusing"), "{rel}: {err}");
        }
        std::fs::set_permissions(
            wd.path().join("locked"),
            std::fs::Permissions::from_mode(0o755),
        )
        .unwrap();
    }
}
