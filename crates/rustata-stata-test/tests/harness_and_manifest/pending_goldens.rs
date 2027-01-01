//! The list of pending goldens: a listed case without a golden runs Rustata alone, and nothing
//! else gets past a missing golden.

use std::fs;
use std::process::Command;

use rustata_stata_test::{
    CapturedObservation, CapturedRun, DiffCase, DifferentialEngine, DifferentialError,
    ExecutionMode, GoldenStore, RustataEngine, ScalarValue, load_run_golden, run_differential_case,
    run_differential_run, run_golden_path, scalar_key,
};
use tempfile::TempDir;

const SCRIPT: &str = "scalar answer = 6 * 7\n* @OBSERVE\n";

/// An empty golden folder next to a list of pending goldens that holds `list`.
fn store_with_list(list: &str) -> (TempDir, GoldenStore) {
    let dir = TempDir::new().unwrap();
    let manifest = dir.path().join("pending_goldens.txt");
    fs::write(&manifest, list).unwrap();
    let store = GoldenStore::new(dir.path().join("golden")).with_pending_manifest(manifest);
    (dir, store)
}

fn single(case_id: &str) -> DiffCase {
    DiffCase::new(case_id, SCRIPT).require_scalars([scalar_key::scalar("answer")])
}

fn workflow(case_id: &str) -> DiffCase {
    let script = format!("{SCRIPT}scalar answer = answer + 1\n* @OBSERVE\n");
    DiffCase::workflow(case_id, script).require_scalars([scalar_key::scalar("answer")])
}

fn offline(case: &DiffCase, store: &GoldenStore) -> Result<CapturedObservation, DifferentialError> {
    let mode = ExecutionMode::GoldenOnly;
    run_differential_case(case, &RustataEngine::new(), None, store, mode, false)
}

fn offline_run(case: &DiffCase, store: &GoldenStore) -> Result<CapturedRun, DifferentialError> {
    let mode = ExecutionMode::GoldenOnly;
    run_differential_run(case, &RustataEngine::new(), None, store, mode, false)
}

fn answer(observation: &CapturedObservation) -> &ScalarValue {
    &observation.scalars[&scalar_key::scalar("answer")]
}

#[test]
fn listed_case_without_golden_runs_rustata_and_returns_its_results() {
    let (_dir, store) =
        store_with_list("# waiting for Stata\n\npending_single\r\n  pending_workflow  \n");

    let observation = offline(&single("pending_single"), &store).unwrap();
    assert_eq!(answer(&observation), &ScalarValue::Float(42.0));

    let run = offline_run(&workflow("pending_workflow"), &store).unwrap();
    let answers: Vec<_> = run.checkpoints.iter().map(answer).collect();
    assert_eq!(
        answers,
        [&ScalarValue::Float(42.0), &ScalarValue::Float(43.0)]
    );

    assert!(!store.root().exists(), "a pending case writes no golden");
}

/// The test runner hides what a passing test prints, and a pending case is a passing test.
#[test]
fn pending_line_is_shown_although_the_test_passes() {
    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "pending_goldens::listed_case_without_golden_runs_rustata_and_returns_its_results",
        ])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    for case_id in ["pending_single", "pending_workflow"] {
        let line = format!("PENDING golden: {case_id} (Rustata ended with r(0);");
        assert!(stderr.contains(&line), "{stderr}");
    }
}

#[test]
fn unlisted_case_without_golden_is_still_an_error() {
    let (_dir, listed_others) = store_with_list("another_case\npending_singl\n");
    let no_list = GoldenStore::new(listed_others.root());
    for store in [&listed_others, &no_list] {
        let err = offline(&single("pending_single"), store).unwrap_err();
        assert!(
            matches!(err, DifferentialError::MissingGolden { .. }),
            "{err}"
        );
        let err = offline_run(&workflow("pending_workflow"), store).unwrap_err();
        assert!(
            matches!(err, DifferentialError::MissingGolden { .. }),
            "{err}"
        );
    }
}

#[test]
fn failure_of_rustata_in_a_pending_case_is_an_error() {
    let (_dir, store) = store_with_list("pending_slow\n");
    let case = DiffCase::new("pending_slow", "sleep 20000\n* @OBSERVE\n").timeout_secs(1);
    let err = offline(&case, &store).unwrap_err();
    assert!(
        matches!(err, DifferentialError::EngineFailure { .. }),
        "{err}"
    );
}

#[test]
fn listed_case_with_a_golden_of_either_kind_is_an_error() {
    let engine = RustataEngine::new();
    let (_dir, store) = store_with_list("has_golden\nhas_run_golden\n");
    let case = single("has_golden");
    let observation = engine.execute(&case).unwrap();
    store
        .save_observation(&case, "recorded", &observation)
        .unwrap();
    let flow = workflow("has_run_golden");
    let run = engine.execute_run(&flow).unwrap();
    store.save_run(&flow, "recorded", &run).unwrap();

    let stale = |err: DifferentialError, golden| {
        assert!(
            matches!(&err, DifferentialError::StalePendingGolden { golden: found, .. } if *found == golden),
            "{err}"
        );
    };
    let golden = store.path_for("has_golden").unwrap();
    stale(offline(&case, &store).unwrap_err(), golden.clone());
    stale(store.load("has_golden").unwrap_err(), golden.clone());
    stale(
        offline_run(&workflow("has_golden"), &store).unwrap_err(),
        golden,
    );
    let golden = run_golden_path(&store, "has_run_golden").unwrap();
    stale(offline_run(&flow, &store).unwrap_err(), golden.clone());
    stale(
        load_run_golden(&store, "has_run_golden").unwrap_err(),
        golden.clone(),
    );
    stale(
        offline(&single("has_run_golden"), &store).unwrap_err(),
        golden,
    );

    // Without the two lines, the same goldens are compared as always.
    let store = GoldenStore::new(store.root());
    offline(&case, &store).unwrap();
    offline_run(&flow, &store).unwrap();
}

#[test]
fn malformed_list_is_an_error_for_every_offline_case() {
    for (list, reason) in [
        ("twice\nother\ntwice\n", "line 3: case_id \"twice\""),
        ("../golden/escape\n", "line 1: case_id"),
        ("# header\nfolder/case\n", "line 2: case_id"),
        ("one two\n", "line 1: case_id"),
        ("pending_single # a note\n", "line 1: case_id"),
    ] {
        let (_dir, store) = store_with_list(list);
        for case_id in ["pending_single", "not_listed"] {
            let err = offline(&single(case_id), &store).unwrap_err();
            assert!(
                matches!(&err, DifferentialError::InvalidPendingManifest { reason: found, .. } if found.starts_with(reason)),
                "{list:?}: {err}"
            );
        }
    }

    let dir = TempDir::new().unwrap();
    let store = GoldenStore::new(dir.path()).with_pending_manifest(dir.path().join("absent.txt"));
    let err = offline(&single("pending_single"), &store).unwrap_err();
    assert!(
        matches!(err, DifferentialError::InvalidPendingManifest { .. }),
        "{err}"
    );
}

#[test]
fn live_mode_ignores_the_list_and_records_the_golden() {
    let (_dir, store) = store_with_list("pending_single\n");
    let case = single("pending_single");
    let engine = RustataEngine::new();
    let live = |reference, update| {
        run_differential_case(
            &case,
            &engine,
            reference,
            &store,
            ExecutionMode::Live,
            update,
        )
    };
    let err = live(None, false).unwrap_err();
    assert!(
        matches!(err, DifferentialError::EngineFailure { .. }),
        "{err}"
    );

    // Rustata stands in for Stata: this is about where the reference comes from, not its numbers.
    live(Some(&engine), true).unwrap();
    assert!(store.path_for("pending_single").unwrap().is_file());
    live(Some(&engine), false).unwrap();
    let err = offline(&case, &store).unwrap_err();
    assert!(
        matches!(err, DifferentialError::StalePendingGolden { .. }),
        "{err}"
    );
}

/// Also finds a bad or old line whose test does not run here. A branch may list pending cases.
#[test]
fn tracked_list_is_valid_and_names_no_recorded_case() {
    let store = GoldenStore::workspace_default();
    for case_id in store.pending_case_ids().unwrap() {
        assert!(store.is_pending(&case_id).unwrap_or_else(|e| panic!("{e}")));
    }
}
