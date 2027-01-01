//! Domain-consolidated integration test suite: `kernel_core`.

mod data_commands_unit;
mod dataset_core;
mod estimates_estout_exclusions;
mod estimation_prep;
mod glm_exclusions;
mod iv_exclusions;
mod parser_model;
mod project_inventory;
mod regress_exclusions;
mod repeatable_sums;
mod session_runtime;
#[cfg(target_arch = "x86_64")]
mod vector_registers;
