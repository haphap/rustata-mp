pub mod build_fingerprint;
pub mod diff_capture;
pub mod inspect_project;
pub mod run_command;
pub mod run_do_file;
pub mod serve;
pub mod session_history;
pub mod session_script;
pub mod validate_do_file;

/// Shared by run, eval, serve and the differential test runner.
#[derive(Debug, Clone, clap::Args)]
pub struct ThreadOptions {
    /// Session CPU limit for all work. 1 runs serially. Auto (the default)
    /// follows RUSTATA_THREADS, RAYON_NUM_THREADS, then the available CPUs.
    #[arg(long, value_name = "auto|N", value_parser = parse_threads)]
    pub threads: Option<usize>,

    // Deprecated compatibility override. Older scripts and differential tests
    // may still cap MP work without changing the upstream worker pool.
    #[arg(long, hide = true, default_value = "auto")]
    pub mp_threads: rustata_kernel::parallel::MpThreads,
}

fn parse_threads(s: &str) -> Result<usize, &'static str> {
    use rustata_kernel::parallel::{default_processors_from_env, host_processors_max};
    if s.eq_ignore_ascii_case("auto") {
        return Ok(default_processors_from_env(host_processors_max()));
    }
    // Let the existing command handlers report 0 as r(198), including in JSON.
    s.parse().map_err(|_| "expected auto or a positive integer")
}
