pub mod build_fingerprint;
pub mod diff_capture;
pub mod inspect_project;
pub mod run_command;
pub mod run_do_file;
pub mod serve;
pub mod session_history;
pub mod session_script;
pub mod validate_do_file;

#[derive(Debug, Clone, clap::Args)]
pub struct MpOptions {
    /// Limit only Rustata/MP additions. Use 1 for upstream behavior, auto for
    /// adaptive scheduling or N for at most N workers within the session limit.
    #[arg(long, value_name = "auto|N", default_value = "auto")]
    pub mp_threads: rustata_kernel::parallel::MpThreads,
}
