use std::path::PathBuf;

use clap::Args;
use rustata_kernel::{
    CommunityDispatchPolicy, ExecutionTraceEntry, NetworkPolicy, StataSession, StateRoot,
    append_transcript_entries, load_transcript, reserve_session_sequence, validate_session_id,
};
use serde::Serialize;

use crate::live_output::{LiveOutput, emit_unprinted};
use crate::output::{CliResult, OutputMode, emit_error, emit_success};

#[derive(Debug, Clone, Args)]
pub struct RunCommandArgs {
    #[arg(value_name = "COMMAND_TEXT")]
    pub command_text: String,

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
}

#[derive(Debug, Serialize)]
struct EvalPayload {
    session_id: String,
    command_text: String,
    rc: i32,
    executed_commands: usize,
    output: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    execution_trace: Vec<ExecutionTraceEntry>,
}

pub fn run(args: RunCommandArgs, mode: OutputMode) -> CliResult {
    let state_root = StateRoot::detect_default();
    let session_id = args
        .session_id
        .unwrap_or_else(|| format!("session-{}", reserve_session_sequence(state_root.path())));

    if let Err(err) = validate_session_id(&session_id) {
        return emit_error("eval", err.rc(), err.to_string(), mode);
    }
    // Fail closed before mutating if an existing transcript for `session_id` is corrupt.
    if let Err(err) = load_transcript(state_root.path(), &session_id) {
        return emit_error("eval", err.rc(), err.to_string(), mode);
    }

    let mut session = StataSession::with_id(&session_id, &args.working_directory);
    if let Some(n) = args.threads
        && let Err(err) = session.set_processors(n)
    {
        return emit_error("eval", err.rc(), err.to_string(), mode);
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
    let live = (mode == OutputMode::Text).then(|| LiveOutput::attach(&mut session));
    let result = session.eval(&args.command_text);
    let printed = live.map_or(Ok(()), |live| live.finish(result.is_ok()));
    match result {
        Ok(outcome) => {
            if let Err(err) = append_transcript_entries(
                state_root.path(),
                &session_id,
                session.incarnation_id(),
                session.working_directory(),
                session.transcript(),
            ) {
                return emit_error("eval", err.rc(), err.to_string(), mode);
            }
            if let Err(err) = printed {
                return emit_unprinted("eval", &err, mode);
            }
            let payload = EvalPayload {
                session_id,
                command_text: args.command_text,
                rc: outcome.rc,
                executed_commands: outcome.executed_commands,
                output: outcome.output,
                execution_trace: session.execution_trace().to_vec(),
            };
            // `LiveOutput` has printed the output.
            emit_success("eval", payload.rc, &payload, mode, |_| String::new())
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
            emit_error("eval", err.rc(), err.to_string(), mode)
        }
    }
}
