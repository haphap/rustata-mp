use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use clap::Args;
use rustata_kernel::session::{
    AdoSysdirs, CommunityDispatchPolicy, NetworkPolicy, RestrictedExecutionPolicy,
};
use rustata_kernel::{
    ExecutionTraceEntry, StataSession, StateRoot, append_transcript_entries, load_transcript,
    reserve_session_sequence, validate_session_id,
};
use serde::{Deserialize, Serialize};

use crate::commands::diff_capture::STAGE_HOME_DIR;
use crate::live_output::{LiveOutput, emit_unprinted};
use crate::output::{CliResult, OutputMode, emit_error, emit_success};

/// Schema tag of an `--execution-policy` file.
pub const EXECUTION_POLICY_SCHEMA: &str = "rustata.execution_policy";
/// Version of the `--execution-policy` file format.
pub const EXECUTION_POLICY_VERSION: u32 = 1;

#[derive(Debug, Clone, Args)]
pub struct RunDoFileArgs {
    #[arg(value_name = "DO_FILE")]
    pub do_file_path: PathBuf,

    #[arg(
        long,
        alias = "cwd",
        value_name = "WORKING_DIRECTORY",
        default_value = "."
    )]
    pub working_directory: PathBuf,

    #[arg(long, value_name = "SESSION_ID")]
    pub session_id: Option<String>,

    /// Prefer any non-stub disk `.ado` file on `adopath` (including `PLUS`) ahead of native
    /// Rustata community fast paths.
    #[arg(long, conflicts_with = "prefer_native")]
    pub prefer_ado: bool,

    /// Force native Rustata community fast paths even when a project-local `.ado` exists on
    /// `adopath` (emits a diagnostic warning naming the shadowed local file).
    #[arg(long, conflicts_with = "prefer_ado")]
    pub prefer_native: bool,

    /// Number of CPU worker threads (`c(processors)`, clamped to host CPU count; overrides
    /// `RUSTATA_THREADS` and `RAYON_NUM_THREADS`). Pass `--threads 1` for deterministic serial parity.
    #[arg(long, value_name = "N")]
    pub threads: Option<usize>,

    #[command(flatten)]
    pub mp: super::MpOptions,

    /// Disable live network package fetches (`ssc` / `net` over HTTPS); only local mirrors and
    /// built-in native companions are permitted.
    #[arg(long)]
    pub offline: bool,

    /// Internal release-harness protocol (not a public interface): restrict execution to the
    /// admitted, SHA-256-pinned sources of a staged workflow, exactly like the differential
    /// `__diff-capture` restricted mode (entry script included).
    #[arg(long, value_name = "POLICY_JSON", hide = true)]
    pub execution_policy: Option<PathBuf>,
}

/// `--execution-policy` file: the confinement root (the session working directory) and the
/// admitted executable sources beneath it (root-relative `/` path -> SHA-256).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionPolicyFile {
    pub schema: String,
    pub version: u32,
    pub root: PathBuf,
    pub admitted_sources: BTreeMap<String, String>,
}

/// Load and validate an execution policy for a session rooted at `working_directory`.
pub fn load_execution_policy(
    path: &Path,
    working_directory: &Path,
) -> Result<RestrictedExecutionPolicy, String> {
    let raw = fs::read_to_string(path)
        .map_err(|err| format!("cannot read execution policy {}: {err}", path.display()))?;
    let policy: ExecutionPolicyFile = serde_json::from_str(&raw)
        .map_err(|err| format!("malformed execution policy {}: {err}", path.display()))?;
    if policy.schema != EXECUTION_POLICY_SCHEMA || policy.version != EXECUTION_POLICY_VERSION {
        return Err(format!(
            "unsupported execution policy {:?} v{} (expected {EXECUTION_POLICY_SCHEMA:?} v{EXECUTION_POLICY_VERSION})",
            policy.schema, policy.version
        ));
    }
    if !policy.root.is_absolute() {
        return Err(format!(
            "execution policy root {} is not absolute",
            policy.root.display()
        ));
    }
    let canonical = |p: &Path| {
        fs::canonicalize(p).map_err(|err| format!("cannot resolve {}: {err}", p.display()))
    };
    if canonical(&policy.root)? != canonical(working_directory)? {
        return Err(format!(
            "execution policy root {} is not the session working directory {}",
            policy.root.display(),
            working_directory.display()
        ));
    }
    for (rel, sha) in &policy.admitted_sources {
        let valid_path = !rel.is_empty()
            && !rel.starts_with('/')
            && rel
                .split('/')
                .all(|c| !c.is_empty() && c != "." && c != "..");
        let valid_sha = sha.len() == 64 && sha.chars().all(|c| c.is_ascii_hexdigit());
        if !valid_path || !valid_sha {
            return Err(format!(
                "execution policy admits an invalid source {rel:?} -> {sha:?}"
            ));
        }
    }
    Ok(RestrictedExecutionPolicy::new(
        policy.root,
        policy.admitted_sources,
    ))
}

#[derive(Debug, Serialize)]
struct RunPayload {
    session_id: String,
    do_file_path: PathBuf,
    rc: i32,
    executed_commands: usize,
    output: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    execution_trace: Vec<ExecutionTraceEntry>,
}

pub fn run(args: RunDoFileArgs, mode: OutputMode) -> CliResult {
    let state_root = StateRoot::detect_default();
    let session_id = args
        .session_id
        .unwrap_or_else(|| format!("session-{}", reserve_session_sequence(state_root.path())));

    if let Err(err) = validate_session_id(&session_id) {
        return emit_error("run", err.rc(), err.to_string(), mode);
    }
    // Fail closed if an existing transcript for `session_id` is malformed.
    if let Err(err) = load_transcript(state_root.path(), &session_id) {
        return emit_error("run", err.rc(), err.to_string(), mode);
    }

    let mut session = StataSession::with_id(&session_id, &args.working_directory);
    if let Some(n) = args.threads
        && let Err(err) = session.set_processors(n)
    {
        return emit_error("run", err.rc(), err.to_string(), mode);
    }
    session.set_mp_threads(args.mp.mp_threads);
    let policy = if args.prefer_ado {
        CommunityDispatchPolicy::PreferAdo
    } else if args.prefer_native {
        CommunityDispatchPolicy::PreferNative
    } else {
        CommunityDispatchPolicy::Auto
    };
    session.set_community_dispatch_policy(policy);
    if args.offline {
        session.set_network_policy(NetworkPolicy::Offline);
    }
    if let Some(policy_path) = &args.execution_policy {
        match load_execution_policy(policy_path, &args.working_directory) {
            Ok(policy) => {
                // Same confinement as `__diff-capture` restricted mode: PERSONAL / PLUS /
                // OLDPLACE resolve inside the private stage home, and every executed source
                // (the entry script included) must be admitted and hash to its pin.
                session.set_ado_sysdirs(AdoSysdirs::from_home(Some(
                    &policy.root().join(STAGE_HOME_DIR),
                )));
                session.set_execution_policy(Some(policy));
            }
            Err(message) => return emit_error("run", 198, message, mode),
        }
    }
    let live = (mode == OutputMode::Text).then(|| LiveOutput::attach(&mut session));
    let result = session.run_do_file(&args.do_file_path);
    let printed = live.map_or(Ok(()), |live| live.finish(result.is_ok()));
    match result {
        Ok(outcome) => {
            if session.mata_vm().collect_counters() {
                let c = session.mata_vm().exec_counters();
                eprintln!(
                    "__RUSTATA_MATA_COUNTERS__={{\"ast_calls\":{},\"bytecode_calls\":{},\"quick_win_ops\":{},\"simd_ops\":{},\"fused_ops\":{},\"lazy_transpose_ops\":{}}}",
                    c.ast_calls,
                    c.bytecode_calls,
                    c.quick_win_ops,
                    c.simd_ops,
                    c.fused_ops,
                    c.lazy_transpose_ops,
                );
            }
            if let Err(err) = append_transcript_entries(
                state_root.path(),
                &session_id,
                session.incarnation_id(),
                session.working_directory(),
                session.transcript(),
            ) {
                return emit_error("run", err.rc(), err.to_string(), mode);
            }
            if let Err(err) = printed {
                return emit_unprinted("run", &err, mode);
            }
            let payload = RunPayload {
                session_id,
                do_file_path: args.do_file_path,
                rc: outcome.rc,
                executed_commands: outcome.executed_commands,
                output: outcome.output,
                execution_trace: session.execution_trace().to_vec(),
            };
            emit_success("run", payload.rc, &payload, mode, |p| {
                // `LiveOutput` has printed it.
                if !p.output.is_empty() {
                    String::new()
                } else {
                    format!(
                        "run: ok (session={}, executed_commands={})",
                        p.session_id, p.executed_commands
                    )
                }
            })
        }
        Err(err) => {
            // Preserve earlier executed output and transcript entries on partial failure.
            if !session.transcript().is_empty() {
                let _ = append_transcript_entries(
                    state_root.path(),
                    &session_id,
                    session.incarnation_id(),
                    session.working_directory(),
                    session.transcript(),
                );
            }
            emit_error("run", err.rc(), err.to_string(), mode)
        }
    }
}
