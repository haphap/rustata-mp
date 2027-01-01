//! Deserializes and executes every versioned wire fixture in `tests/protocol_fixtures/`
//! against a live [`ProtocolSession`].

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use rustata_kernel::PlotSpec;
use rustata_kernel::session::AdoSysdirs;
use rustata_protocol::fixture::match_value;
use rustata_protocol::rpc::parse_request_value;
use rustata_protocol::{EventKind, PROTOCOL_VERSION, ProtocolConfig, ProtocolSession, auth};
use serde::Deserialize;
use serde_json::{Map, Value};

const FIXTURE_VERSION: u64 = 1;

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/protocol_fixtures")
}

fn load(name: &str) -> Value {
    let path = fixtures_dir().join(name);
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|err| panic!("cannot read fixture {}: {err}", path.display()));
    serde_json::from_str(&text)
        .unwrap_or_else(|err| panic!("fixture {name} is not valid JSON: {err}"))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    fixture_version: u64,
    protocol_version: String,
    description: String,
    matching: Map<String, Value>,
    fixtures: Vec<ManifestEntry>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ManifestEntry {
    file: String,
    kind: String,
    covers: Vec<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Setup {
    #[serde(default)]
    workspace_dirs: Vec<String>,
    #[serde(default)]
    workspace_files: Map<String, Value>,
    #[serde(default)]
    outside_files: Map<String, Value>,
    #[serde(default)]
    symlinks: Vec<Symlink>,
    #[serde(default)]
    eval: Vec<String>,
    #[serde(default)]
    plots: Vec<Value>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Symlink {
    link: String,
    target: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Step {
    name: String,
    #[serde(default)]
    request: Option<Value>,
    #[serde(default)]
    raw: Option<String>,
    response: Value,
    #[serde(default)]
    cancel_after_ms: Option<u64>,
    #[serde(default)]
    cancel_response: Option<Value>,
    #[serde(default)]
    files_after: Map<String, Value>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RpcFixture {
    fixture_version: u64,
    protocol_version: String,
    name: String,
    description: String,
    #[serde(default)]
    setup: Setup,
    #[serde(default)]
    round_trip: Vec<Value>,
    steps: Vec<Step>,
}

struct Harness {
    session: ProtocolSession,
    workspace: tempfile::TempDir,
    outside: tempfile::TempDir,
}

impl Harness {
    fn workspace_path(&self) -> PathBuf {
        fs::canonicalize(self.workspace.path()).unwrap()
    }

    fn outside_path(&self) -> PathBuf {
        fs::canonicalize(self.outside.path()).unwrap()
    }

    fn substitute(&self, value: &Value) -> Value {
        match value {
            Value::String(text) => Value::String(
                text.replace("{workspace}", &self.workspace_path().display().to_string())
                    .replace("{outside}", &self.outside_path().display().to_string()),
            ),
            Value::Array(items) => Value::Array(items.iter().map(|v| self.substitute(v)).collect()),
            Value::Object(fields) => Value::Object(
                fields
                    .iter()
                    .map(|(k, v)| (k.clone(), self.substitute(v)))
                    .collect(),
            ),
            other => other.clone(),
        }
    }
}

fn write_tree(root: &Path, files: &Map<String, Value>) {
    for (rel, content) in files {
        let path = root.join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let text = content
            .as_str()
            .unwrap_or_else(|| panic!("file content for {rel} must be a string"));
        fs::write(&path, text).unwrap();
    }
}

fn start(setup: &Setup, fixture: &str) -> Harness {
    let workspace = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    for dir in &setup.workspace_dirs {
        fs::create_dir_all(workspace.path().join(dir)).unwrap();
    }
    write_tree(workspace.path(), &setup.workspace_files);
    write_tree(outside.path(), &setup.outside_files);
    let mut config = ProtocolConfig::new(workspace.path());
    config.session_id = format!("fixture-{fixture}");
    config.ado_sysdirs = Some(AdoSysdirs::default());
    let session = ProtocolSession::start(config).expect("start protocol session");
    let harness = Harness {
        session,
        workspace,
        outside,
    };
    for link in &setup.symlinks {
        let target = harness.substitute(&Value::String(link.target.clone()));
        let path = harness.workspace_path().join(&link.link);
        #[cfg(unix)]
        std::os::unix::fs::symlink(target.as_str().unwrap(), &path).unwrap();
        #[cfg(windows)]
        {
            let raw = target.as_str().unwrap();
            let normalized = raw.strip_prefix(r"\\?\").unwrap_or(raw).replace('/', "\\");
            let target_path = PathBuf::from(&normalized);
            let resolved = if target_path.is_absolute() {
                target_path.clone()
            } else {
                path.parent().unwrap_or(Path::new(".")).join(&target_path)
            };
            if resolved.is_dir() {
                std::os::windows::fs::symlink_dir(&target_path, &path).unwrap();
            } else {
                std::os::windows::fs::symlink_file(&target_path, &path).unwrap();
            }
        }
        #[cfg(not(any(unix, windows)))]
        let _ = (target, path);
    }
    // All setup runs as ONE session task, so it publishes at most one `state_changed` event
    // (seq 1, request_id null) plus one `plot_added` event per setup plot.
    let codes = setup.eval.clone();
    let plots: Vec<PlotSpec> = setup
        .plots
        .iter()
        .map(|plot| {
            let plot: PlotSpec = serde_json::from_value(plot.clone())
                .unwrap_or_else(|err| panic!("{fixture}: setup plot does not deserialize: {err}"));
            plot.validate()
                .unwrap_or_else(|err| panic!("{fixture}: setup plot is invalid: {err}"));
            plot
        })
        .collect();
    let failures = harness
        .session
        .run_on_session(move |session| {
            // Setup output is not part of the fixture's event stream.
            let sink = session.output_sink().cloned();
            session.set_output_sink(None);
            let mut failures = Vec::new();
            for code in &codes {
                let rc = match session.eval(code) {
                    Ok(outcome) => outcome.rc,
                    Err(err) => err.rc(),
                };
                if rc != 0 {
                    failures.push(format!("{code:?} -> r({rc})"));
                }
            }
            for plot in plots {
                session.push_plot(plot);
            }
            session.set_output_sink(sink);
            failures
        })
        .unwrap();
    assert!(failures.is_empty(), "{fixture}: setup failed: {failures:?}");
    harness
}

fn run_rpc_fixture(name: &str) {
    let raw = load(name);
    let fixture: RpcFixture = serde_json::from_value(raw)
        .unwrap_or_else(|err| panic!("{name}: fixture does not match the runner schema: {err}"));
    assert_eq!(fixture.fixture_version, FIXTURE_VERSION, "{name}");
    assert_eq!(fixture.protocol_version, PROTOCOL_VERSION, "{name}");
    assert!(!fixture.description.is_empty(), "{name}: description");
    assert!(!fixture.steps.is_empty(), "{name}: no steps");
    for value in &fixture.round_trip {
        let plot: PlotSpec = serde_json::from_value(value.clone()).unwrap_or_else(|err| {
            panic!("{name}: round_trip PlotSpec does not deserialize: {err}")
        });
        plot.validate()
            .unwrap_or_else(|err| panic!("{name}: round_trip PlotSpec invalid: {err}"));
        let back = serde_json::to_value(&plot).unwrap();
        if let Err(diff) = match_value(value, &back) {
            panic!("{name}: PlotSpec does not round-trip exactly: {diff}");
        }
    }
    let harness = start(&fixture.setup, &fixture.name);
    let mut failures = Vec::new();
    for step in &fixture.steps {
        let actual = match (&step.request, &step.raw) {
            (Some(request), None) => {
                let request = harness.substitute(request);
                match step.cancel_after_ms {
                    None => harness.session.handle_value(request),
                    Some(delay) => {
                        let parsed = parse_request_value(request).expect("cancel step request");
                        let mut pending = harness.session.submit(parsed);
                        std::thread::sleep(Duration::from_millis(delay));
                        let cancel = harness.session.handle_value(serde_json::json!({
                            "jsonrpc": "2.0",
                            "id": format!("cancel-{}", step.name),
                            "method": "session.cancel",
                        }));
                        if let Some(expected) = &step.cancel_response
                            && let Err(diff) = match_value(expected, &cancel)
                        {
                            failures.push(format!("{name} / {} (cancel): {diff}", step.name));
                        }
                        let response = pending
                            .wait_timeout(Duration::from_secs(120))
                            .expect("cancelled request did not finish within 120s");
                        response.to_value()
                    }
                }
            }
            (None, Some(raw)) => {
                serde_json::from_str(&harness.session.handle_json(raw)).expect("response JSON")
            }
            _ => panic!("{name} / {}: exactly one of request/raw", step.name),
        };
        if let Err(diff) = match_value(&step.response, &actual) {
            failures.push(format!(
                "{name} / {}: {diff}\n  actual: {}",
                step.name,
                serde_json::to_string(&actual).unwrap()
            ));
        }
        for (rel, expected) in &step.files_after {
            let path = harness.workspace_path().join(rel);
            let ok = match expected {
                Value::Bool(exists) => path.exists() == *exists,
                Value::String(content) => {
                    fs::read_to_string(&path).ok().as_deref() == Some(content)
                }
                other => panic!("{name}: files_after value {other} must be a bool or string"),
            };
            if !ok {
                failures.push(format!(
                    "{name} / {}: files_after {rel} != {expected}",
                    step.name
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "fixture failures:\n{}",
        failures.join("\n")
    );
}

#[test]
fn manifest_lists_every_fixture_exactly_once() {
    let manifest: Manifest =
        serde_json::from_value(load("manifest.json")).expect("manifest schema");
    assert_eq!(manifest.fixture_version, FIXTURE_VERSION);
    assert_eq!(manifest.protocol_version, PROTOCOL_VERSION);
    assert!(!manifest.description.is_empty());
    assert!(manifest.matching.contains_key("sentinels"));
    let listed: BTreeSet<String> = manifest.fixtures.iter().map(|f| f.file.clone()).collect();
    assert_eq!(
        listed.len(),
        manifest.fixtures.len(),
        "duplicate manifest entries"
    );
    let on_disk: BTreeSet<String> = fs::read_dir(fixtures_dir())
        .unwrap()
        .filter_map(|entry| {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            (name.ends_with(".json") && name != "manifest.json").then_some(name)
        })
        .collect();
    assert_eq!(listed, on_disk, "manifest and fixture files differ");
    for entry in &manifest.fixtures {
        assert!(
            matches!(entry.kind.as_str(), "rpc" | "auth_contract"),
            "{}: unknown kind {}",
            entry.file,
            entry.kind
        );
        assert!(!entry.covers.is_empty(), "{}: covers", entry.file);
    }
}

#[test]
fn auth_contract_matches_protocol_constants_and_probe_executes() {
    let contract = load("auth_contract.json");
    assert_eq!(contract["fixture_version"], FIXTURE_VERSION);
    assert_eq!(contract["protocol_version"], PROTOCOL_VERSION);
    let cookie = &contract["cookie"];
    assert_eq!(cookie["name"], auth::SESSION_COOKIE_NAME);
    assert_eq!(cookie["max_age_secs"], auth::SESSION_COOKIE_MAX_AGE_SECS);
    assert_eq!(
        cookie["attributes"],
        serde_json::json!(auth::SESSION_COOKIE_ATTRIBUTES)
    );
    assert_eq!(
        cookie["set_cookie_example"],
        auth::session_cookie_header("{session_id}")
    );
    let endpoints = &contract["endpoints"];
    assert_eq!(endpoints["auth_session"], auth::AUTH_SESSION_PATH);
    assert_eq!(endpoints["rpc"], auth::RPC_PATH);
    assert_eq!(endpoints["ws"], auth::WS_PATH);
    let limits = &contract["limits"];
    assert_eq!(limits["max_rpc_body_bytes"], auth::MAX_RPC_BODY_BYTES);
    assert_eq!(limits["max_ws_message_bytes"], auth::MAX_WS_MESSAGE_BYTES);
    assert_eq!(
        limits["ws_close_message_too_big"],
        auth::WS_CLOSE_MESSAGE_TOO_BIG
    );
    assert_eq!(limits["min_token_bytes"], auth::MIN_TOKEN_BYTES);
    let cases = contract["cases"].as_array().expect("cases");
    assert!(
        cases.len() >= 12,
        "auth contract must enumerate the transport cases"
    );
    let mut names = BTreeSet::new();
    for case in cases {
        let name = case["name"].as_str().expect("case name");
        assert!(names.insert(name.to_string()), "duplicate case {name}");
        let request = &case["request"];
        assert!(request["method"].is_string(), "{name}: request.method");
        assert!(
            request["path"].as_str().is_some_and(|p| p.starts_with('/')),
            "{name}: request.path"
        );
        assert!(request["headers"].is_object(), "{name}: request.headers");
        let expect = &case["expect"];
        assert!(
            expect["status"].is_u64() || expect["ws_close_code"].is_u64(),
            "{name}: expect.status or expect.ws_close_code"
        );
    }
    // The probe request the transport tests send through the authenticated endpoints executes
    // against a live session with the response shape pinned here.
    let harness = start(&Setup::default(), "auth-probe");
    let probe = &contract["rpc_probe"];
    let actual = harness.session.handle_value(probe["request"].clone());
    if let Err(diff) = match_value(&probe["response"], &actual) {
        panic!("auth_contract rpc_probe: {diff}\n  actual: {actual}");
    }
}

macro_rules! rpc_fixture {
    ($test:ident, $file:literal) => {
        #[test]
        fn $test() {
            run_rpc_fixture($file);
        }
    };
}

rpc_fixture!(fixture_session_eval, "session_eval.json");
rpc_fixture!(fixture_session_run_file, "session_run_file.json");
rpc_fixture!(fixture_session_cancel, "session_cancel.json");
rpc_fixture!(fixture_session_inspect, "session_inspect.json");
rpc_fixture!(fixture_dataset_meta, "dataset_meta.json");
rpc_fixture!(fixture_dataset_page, "dataset_page.json");
rpc_fixture!(fixture_dataset_summary, "dataset_summary.json");
rpc_fixture!(fixture_dataset_diagnostics, "dataset_diagnostics.json");
rpc_fixture!(fixture_files, "files.json");
rpc_fixture!(fixture_estimation_card, "estimation_card.json");
rpc_fixture!(fixture_plot_spec, "plot_spec.json");
rpc_fixture!(fixture_events, "events.json");
rpc_fixture!(fixture_errors, "errors.json");

#[test]
fn every_rpc_fixture_in_manifest_has_a_test() {
    let manifest: Manifest = serde_json::from_value(load("manifest.json")).unwrap();
    let source = include_str!("protocol_fixtures.rs");
    for entry in manifest.fixtures.iter().filter(|f| f.kind == "rpc") {
        assert!(
            source.contains(&format!("\"{}\")", entry.file)),
            "{} has no rpc_fixture! test",
            entry.file
        );
    }
}

/// One event per line would overrun the ring long before 20,000 lines are printed, so a reader
/// that comes late (here: after the command) would lose most of them.
#[test]
fn a_command_that_prints_a_lot_loses_no_output() {
    let harness = start(&Setup::default(), "flood");
    let response = harness.session.handle_value(serde_json::json!({
        "jsonrpc": "2.0",
        "id": "flood",
        "method": "session.eval",
        "params": { "code": "forvalues i = 1/20000 {\ndisplay \"line `i' of a loop\"\n}\nerror 459" }
    }));
    assert_eq!(response["result"]["rc"], 459);
    let batch = harness.session.events().since(0, usize::MAX);
    assert!(!batch.dropped);
    let (last, outputs) = batch.events.split_last().unwrap();
    assert_eq!(last.kind, EventKind::Error);
    let text: String = outputs
        .iter()
        .map(|event| {
            assert_eq!(
                (event.kind, &event.request_id),
                (EventKind::Output, &Value::from("flood"))
            );
            event.data["text"].as_str().unwrap()
        })
        .collect();
    let expected: String = (1..=20_000)
        .map(|i| format!("line {i} of a loop\n"))
        .collect();
    assert!(
        text == expected,
        "{} of {} bytes",
        text.len(),
        expected.len()
    );
}

#[test]
fn files_save_and_open_dta_ignore_stale_rc_after_failed_eval() {
    let harness = start(&Setup::default(), "stale-rc");
    let session = &harness.session;
    let setup = session.handle_value(serde_json::json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "session.eval",
        "params": { "code": "clear all\nset obs 3\ngen x = _n" }
    }));
    assert_eq!(setup["result"]["rc"], 0);
    // Trigger an uncaught Stata error that leaves `_rc` non-zero in the session.
    let err_eval = session.handle_value(serde_json::json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "session.eval",
        "params": { "code": "save \"../escape.dta\"" }
    }));
    assert_eq!(err_eval["result"]["rc"], 603);
    // Subsequent valid `files.save_dta` and `files.open_dta` must succeed despite stale `_rc`.
    let saved = session.handle_value(serde_json::json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "files.save_dta",
        "params": { "path": "saved.dta", "replace": true }
    }));
    assert!(
        saved.get("error").is_none(),
        "files.save_dta failed after prior error: {saved}"
    );
    let opened = session.handle_value(serde_json::json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "files.open_dta",
        "params": { "path": "saved.dta" }
    }));
    assert!(
        opened.get("error").is_none(),
        "files.open_dta failed after prior error: {opened}"
    );
    assert_eq!(opened["result"]["n_obs"], 3);
}

#[test]
fn files_import_data_loads_spaced_csv_confines_paths_and_scrubs_host_errors() {
    let harness = start(&Setup::default(), "import-data");
    let ws = harness.workspace_path();
    fs::write(
        ws.join("My Data (Final v2).csv"),
        "id,wage\n1,52000\n2,68500\n3,\n",
    )
    .unwrap();
    fs::write(ws.join("corrupt.dta"), [0xde, 0xad, 0xbe, 0xef, 0x00, 0x01]).unwrap();
    fs::write(harness.outside_path().join("secret.csv"), "a,b\n1,2\n").unwrap();

    let session = &harness.session;
    // Import spaced/parenthesized CSV directly via files.import_data (immune to `cd`).
    let imported = session.handle_value(serde_json::json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "files.import_data",
        "params": { "path": "My Data (Final v2).csv" }
    }));
    assert!(
        imported.get("error").is_none(),
        "files.import_data failed: {imported}"
    );
    assert_eq!(imported["result"]["path"], "My Data (Final v2).csv");
    assert_eq!(imported["result"]["n_obs"], 3);
    assert_eq!(imported["result"]["n_vars"], 2);

    // Confinement denial for outside CSV.
    let escaped = session.handle_value(serde_json::json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "files.import_data",
        "params": { "path": "../secret.csv" }
    }));
    assert_eq!(escaped["error"]["code"], -32001);

    // Reject non-tabular extensions cleanly.
    let bad_ext = session.handle_value(serde_json::json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "files.import_data",
        "params": { "path": "notes.txt" }
    }));
    assert_eq!(bad_ext["error"]["code"], -32602);

    // Corrupt .dta errors must never leak the canonical host workspace directory path.
    let corrupt = session.handle_value(serde_json::json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "files.open_dta",
        "params": { "path": "corrupt.dta" }
    }));
    assert_eq!(corrupt["error"]["code"], -32002);
    let msg = corrupt["error"]["message"].as_str().unwrap_or("");
    let ws_str = ws.display().to_string();
    assert!(
        !msg.contains(&ws_str),
        "corrupt.dta error leaked host path {ws_str:?}: {msg:?}"
    );
    assert!(
        msg.contains("corrupt.dta"),
        "expected relative display path in error message: {msg:?}"
    );
}

#[test]
fn direct_session_supports_locals_missing_tags_merge_counts_and_panel_gaps_without_mutation() {
    use rustata_kernel::MemoryFs;
    use rustata_protocol::DirectProtocolSession;

    let mut direct = DirectProtocolSession::new("direct-diag", MemoryFs::new(), None);
    let setup = direct.handle_value(serde_json::json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "session.eval",
        "params": {
            "code": "set obs 5\n\
                     generate int firm = cond(_n <= 2, 1, 2)\n\
                     generate int year = cond(_n == 1, 2018, cond(_n == 2, 2019, cond(_n == 3, 2018, cond(_n == 4, 2020, 2021))))\n\
                     generate double wage = _n * 10\n\
                     replace wage = . in 2\n\
                     replace wage = .a in 3\n\
                     replace wage = .b in 4\n\
                     generate byte _merge = cond(_n == 1, 1, 3)\n\
                     label variable _merge \"Matching result from merge\"\n\
                     label define _merge 1 \"Master only (1)\" 3 \"Matched (3)\"\n\
                     label values _merge _merge\n\
                     xtset firm year\n\
                     summarize wage\n\
                     local controls \"wage\""
        }
    }));
    assert_eq!(setup["result"]["rc"], 0, "setup failed: {setup}");

    let before_inspect = direct.handle_value(serde_json::json!({
        "jsonrpc": "2.0", "id": 2, "method": "session.inspect"
    }));
    assert_eq!(
        before_inspect["result"]["local_names"],
        serde_json::json!(["controls"])
    );

    let meta = direct.handle_value(serde_json::json!({
        "jsonrpc": "2.0", "id": 3, "method": "dataset.meta"
    }));
    assert_eq!(
        meta["result"]["panel"],
        serde_json::json!({ "panel_var": "firm", "time_var": "year", "delta": 1.0 })
    );
    let wage = meta["result"]["variables"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["name"] == "wage")
        .unwrap();
    assert_eq!(
        wage["summary"]["missing_tags"],
        serde_json::json!([
            { "tag": ".", "count": 1 },
            { "tag": ".a", "count": 1 },
            { "tag": ".b", "count": 1 }
        ])
    );

    let merge = direct.handle_value(serde_json::json!({
        "jsonrpc": "2.0", "id": 4, "method": "dataset.merge_counts", "params": { "var": "_merge" }
    }));
    assert_eq!(merge["result"]["counts"].as_array().unwrap().len(), 2);
    assert_eq!(merge["result"]["counts"][0]["first_obs"], 1);
    assert_eq!(merge["result"]["counts"][1]["first_obs"], 2);

    let gap = direct.handle_value(serde_json::json!({
        "jsonrpc": "2.0", "id": 5, "method": "dataset.first_panel_gap"
    }));
    assert_eq!(gap["result"]["found"], true);
    assert_eq!(gap["result"]["row_1based"], 4);
    assert_eq!(gap["result"]["panel_value"], 2.0);
    assert_eq!(gap["result"]["prev_time"], 2018.0);
    assert_eq!(gap["result"]["next_time"], 2020.0);

    // None of these read-only diagnostics mutate dataset revision, r(), e(), or locals.
    let after_inspect = direct.handle_value(serde_json::json!({
        "jsonrpc": "2.0", "id": 6, "method": "session.inspect"
    }));
    assert_eq!(
        before_inspect["result"]["dataset"],
        after_inspect["result"]["dataset"]
    );
    assert_eq!(before_inspect["result"]["r"], after_inspect["result"]["r"]);
    assert_eq!(before_inspect["result"]["e"], after_inspect["result"]["e"]);
    assert_eq!(
        before_inspect["result"]["local_names"],
        after_inspect["result"]["local_names"]
    );
}

#[test]
fn binary_only_package_refusal_attaches_structured_privacy_safe_diagnostic() {
    let dir = tempfile::tempdir().unwrap();
    let ws = fs::canonicalize(dir.path()).unwrap();
    let pkg_dir = ws.join("pkgsrc");
    fs::create_dir_all(&pkg_dir).unwrap();
    fs::write(
        pkg_dir.join("ranktest.ado"),
        b"program define ranktest\nend\n",
    )
    .unwrap();
    fs::write(
        pkg_dir.join("ranktest.pkg"),
        b"d 'RANKTEST': synthetic plugin pkg\nf ranktest.ado\nf ranktest.plugin\ne\n",
    )
    .unwrap();
    fs::write(
        pkg_dir.join("custombin.ado"),
        b"program define custombin\nend\n",
    )
    .unwrap();
    fs::write(
        pkg_dir.join("custombin.pkg"),
        b"d 'CUSTOMBIN': synthetic mlib pkg\nf custombin.ado\nf lcustombin.mlib\ne\n",
    )
    .unwrap();

    let session = ProtocolSession::start(ProtocolConfig::new(&ws)).unwrap();

    // 1. Plugin package with native equivalent (`ranktest`): attaches structured diagnostic to
    //    both the RPC result and the `error` event, preserving r(199) and leaking zero host paths.
    let resp = session.handle_value(serde_json::json!({
        "jsonrpc": "2.0",
        "id": 10,
        "method": "session.eval",
        "params": { "code": "net install ranktest, from(\"pkgsrc\")" }
    }));
    assert_eq!(resp["result"]["rc"], 199);
    assert_eq!(resp["result"]["ok"], false);
    let err_obj = &resp["result"]["error"];
    assert_eq!(err_obj["rc"], 199);
    let diag = &err_obj["diagnostic"];
    assert_eq!(diag["kind"], "binary_only_package");
    assert_eq!(diag["package"], "ranktest");
    assert_eq!(diag["binary_kind"], "plugin");
    assert_eq!(
        diag["binary_members"],
        serde_json::json!(["ranktest.plugin"])
    );
    assert!(
        diag["native_equivalent"]["commands"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "ranktest")
    );
    assert_eq!(
        diag["source_install_hint"],
        "net install ranktest, from(\"<source_url>\")"
    );
    let ws_str = ws.display().to_string();
    assert!(!err_obj.to_string().contains(&ws_str));

    // Verify `events.poll` carried the same diagnostic on EventKind::Error.
    let polled = session.handle_value(serde_json::json!({
        "jsonrpc": "2.0",
        "id": 11,
        "method": "events.poll",
        "params": { "after": 0, "timeout_ms": 0 }
    }));
    let err_event = polled["result"]["events"]
        .as_array()
        .unwrap()
        .iter()
        .find(|ev| ev["kind"] == "error" && ev["request_id"] == 10)
        .expect("error event must be emitted");
    assert_eq!(err_event["data"]["diagnostic"], *diag);

    // 2. Pure `.mlib` binary-only package without native equivalent (`custombin`).
    let mlib_resp = session.handle_value(serde_json::json!({
        "jsonrpc": "2.0",
        "id": 12,
        "method": "session.eval",
        "params": { "code": "net install custombin, from(\"pkgsrc\")" }
    }));
    assert_eq!(mlib_resp["result"]["rc"], 199);
    let mlib_diag = &mlib_resp["result"]["error"]["diagnostic"];
    assert_eq!(mlib_diag["kind"], "binary_only_package");
    assert_eq!(mlib_diag["package"], "custombin");
    assert_eq!(mlib_diag["binary_kind"], "mlib");
    assert_eq!(
        mlib_diag["binary_members"],
        serde_json::json!(["lcustombin.mlib"])
    );
    assert!(mlib_diag.get("native_equivalent").is_none());

    // 3. Runtime compiled `.mo` lookup and `.mlib` replacement refusal both emit structured
    //    `context = "runtime_library"` diagnostics and scrub host paths from RPC + events.
    fs::write(ws.join("rtfoo.mo"), b"\x00\x01opaque synthetic mo").unwrap();
    let rt_resp = session.handle_value(serde_json::json!({
        "jsonrpc": "2.0",
        "id": 14,
        "method": "session.eval",
        "params": { "code": "mata: rtfoo()" }
    }));
    assert_eq!(rt_resp["result"]["rc"], 199);
    let rt_err = &rt_resp["result"]["error"];
    let rt_diag = &rt_err["diagnostic"];
    assert_eq!(rt_diag["kind"], "binary_only_package");
    assert_eq!(rt_diag["context"], "runtime_library");
    assert_eq!(rt_diag["function"], "rtfoo");
    assert_eq!(rt_diag["binary_members"], serde_json::json!(["rtfoo.mo"]));
    assert!(
        !rt_err["message"]
            .as_str()
            .unwrap()
            .to_ascii_lowercase()
            .contains("nothing was installed")
    );
    assert!(!rt_err.to_string().contains(&ws_str));

    fs::write(ws.join("lrepl.mlib"), b"\x00\x01opaque synthetic mlib").unwrap();
    let repl_resp = session.handle_value(serde_json::json!({
        "jsonrpc": "2.0",
        "id": 15,
        "method": "session.eval",
        "params": { "code": "mata: mata mlib create lrepl, replace" }
    }));
    assert_eq!(repl_resp["result"]["rc"], 199);
    let repl_err = &repl_resp["result"]["error"];
    let repl_diag = &repl_err["diagnostic"];
    assert_eq!(repl_diag["kind"], "binary_only_package");
    assert_eq!(repl_diag["context"], "runtime_library");
    assert_eq!(
        repl_diag["binary_members"],
        serde_json::json!(["lrepl.mlib"])
    );
    assert!(!repl_err.to_string().contains(&ws_str));

    let polled_rt = session.handle_value(serde_json::json!({
        "jsonrpc": "2.0",
        "id": 16,
        "method": "events.poll",
        "params": { "after": 0, "timeout_ms": 0 }
    }));
    for (req_id, expected_diag) in [(14, rt_diag), (15, repl_diag)] {
        let ev = polled_rt["result"]["events"]
            .as_array()
            .unwrap()
            .iter()
            .find(|ev| ev["kind"] == "error" && ev["request_id"] == req_id)
            .expect("runtime error event must be emitted");
        assert_eq!(ev["data"]["diagnostic"], *expected_diag);
        assert!(!ev["data"].to_string().contains(&ws_str));
    }

    // 4. Ordinary `r(199)` error omits `diagnostic` completely (wire backward compatibility).
    let plain_resp = session.handle_value(serde_json::json!({
        "jsonrpc": "2.0",
        "id": 13,
        "method": "session.eval",
        "params": { "code": "nosuchcommand" }
    }));
    assert_eq!(plain_resp["result"]["rc"], 199);
    assert!(plain_resp["result"]["error"].get("diagnostic").is_none());
}

/// A client that names the variable list it holds, as the workbench does after every command.
#[derive(Default)]
struct ListHolder {
    token: String,
    variables: Value,
    left_out: usize,
}

impl ListHolder {
    /// `dataset.meta` as this client sees it, compared with what a client that holds nothing gets.
    fn refresh(&mut self, session: &mut rustata_protocol::DirectProtocolSession, after: &str) {
        let mut meta = |params: Value| {
            let mut reply = session.handle_value(serde_json::json!({
                "jsonrpc": "2.0", "id": 1, "method": "dataset.meta", "params": params
            }));
            let mut result = reply["result"].take();
            result["cached"].take();
            result
        };
        let mut mine = meta(serde_json::json!({ "variables_token": self.token }));
        let whole = meta(serde_json::json!({}));
        let token = mine.as_object_mut().unwrap().remove("variables_token");
        let token = token.expect("a request with a token gets one back");
        if mine["variables"].is_null() {
            assert_eq!(token, self.token, "after {after}");
            mine["variables"] = self.variables.clone();
            self.left_out += 1;
        } else {
            assert_ne!(
                token, self.token,
                "after {after}: the same list was sent again"
            );
            self.variables = mine["variables"].clone();
            self.token = token.as_str().unwrap().to_string();
        }
        assert_eq!(mine, whole, "after {after}");
    }
}

/// Restoring a checkpoint sets the revisions back, so they come up again for other data.
#[test]
fn a_variable_list_is_not_kept_for_other_data_at_the_same_revision() {
    use rustata_kernel::MemoryFs;
    use rustata_protocol::DirectProtocolSession;

    let mut session = DirectProtocolSession::new("list-restore", MemoryFs::new(), None);
    let mut holder = ListHolder::default();
    let mut eval = |session: &mut DirectProtocolSession, code: &str| {
        let reply = session.handle_value(serde_json::json!({
            "jsonrpc": "2.0", "id": 1, "method": "session.eval", "params": { "code": code }
        }));
        assert_eq!(reply["result"]["rc"], 0, "{code}: {reply}");
        holder.refresh(session, code);
        (reply["result"]["dataset_revision"].clone(), holder.left_out)
    };
    eval(&mut session, "set obs 4\ngenerate x = _n");
    let (state, parts) = session.export_checkpoint_json().unwrap();
    let parts: std::collections::BTreeMap<String, Vec<u8>> = parts
        .into_iter()
        .map(|part| (part.clone(), session.export_checkpoint_part(&part).unwrap()))
        .collect();
    let (first, _) = eval(&mut session, "replace x = 10 * _n");
    session
        .restore_checkpoint_json(&state, |part| Ok(parts[part].clone()), None)
        .unwrap();
    let (second, left_out) = eval(&mut session, "replace x = 20 * _n");
    assert_eq!(first, second, "this test needs one revision for two states");
    assert_eq!(left_out, 0);
    let (_, left_out) = eval(&mut session, "display 1");
    assert_eq!(left_out, 1);
}

/// The list with column summaries and the one without have tokens of their own, in any order of
/// questions, and a client that names neither gets the list and no token.
#[test]
fn lists_with_and_without_summaries_are_told_apart() {
    use rustata_kernel::MemoryFs;
    use rustata_protocol::DirectProtocolSession;

    let mut session = DirectProtocolSession::new("list-kinds", MemoryFs::new(), None);
    let mut ask = |method: &str, params: Value| {
        let mut reply = session.handle_value(serde_json::json!({
            "jsonrpc": "2.0", "id": 1, "method": method, "params": params
        }));
        reply["result"].take()
    };
    let code = "set obs 4\ngenerate x = _n";
    assert_eq!(
        ask("session.eval", serde_json::json!({ "code": code }))["rc"],
        0
    );
    let mut meta = |summaries: bool, token: &str| {
        let params = serde_json::json!({ "summaries": summaries, "variables_token": token });
        let reply = ask("dataset.meta", params);
        let token = reply["variables_token"].as_str().unwrap().to_string();
        (token, reply["variables"].clone())
    };
    let (with, whole) = meta(true, "");
    let (without, short) = meta(false, &with);
    assert_ne!(with, without);
    assert!(whole[0]["summary"].is_object() && short[0]["summary"].is_null());
    for _ in 0..2 {
        assert_eq!(meta(true, &with), (with.clone(), Value::Null));
        assert_eq!(meta(true, &without), (with.clone(), whole.clone()));
        assert_eq!(meta(false, &without), (without.clone(), Value::Null));
        assert_eq!(meta(false, &with), (without.clone(), short.clone()));
    }
    let plain = ask("dataset.meta", serde_json::json!({}));
    assert_eq!(plain["variables"], whole);
    assert!(plain.get("variables_token").is_none());
}

/// Whatever ran in between, a client that keeps its list ends with the list of the session.
#[test]
fn a_kept_variable_list_is_right_after_random_commands() {
    use rustata_kernel::MemoryFs;
    use rustata_protocol::DirectProtocolSession;

    const COMMANDS: &[&str] = &[
        "display 1",
        "summarize v#",
        "regress v# v~",
        "count if v# > 1",
        "generate v# = _n + ~",
        "generate str4 v# = \"s~\"",
        "replace v# = ~ in 1/2",
        "replace v# = .a in 2",
        "drop v#",
        "rename v# v~",
        "order v#",
        "sort v#",
        "gsort -v#",
        "set obs 1~",
        "drop in 1",
        "compress",
        "recast double v#",
        "format v# %1~.2f",
        "label variable v# \"label ~\"",
        "label variable v#",
        "label define lbl# ~ \"text\", replace",
        "label values v# lbl~",
        "label drop _all",
        "label data \"data ~\"",
        "notes v#: note ~",
        "char v#[c] ~",
        "xtset v#",
        "preserve",
        "restore",
        "restore, preserve",
        "capture noisily { \nreplace v# = ~\nerror 9\n}",
        "replace v# = v# in 1",
        "mata: st_store(1, 1, ~)",
        "mata: st_view(X=., ., 1); X[1,1] = ~",
        "mata: st_varlabel(1, \"mata ~\")",
        "mata: st_varrename(1, \"v#\")",
        "egen v# = mean(v~)",
        "frame create f#",
        "frame change f#",
        "frame change default",
        "frame drop f#",
        "keep v#",
        "clear\nset obs ~\ngenerate v# = _n",
    ];
    let mut state = 20_261_226_u64;
    let mut random = |below: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as usize % below
    };
    let mut session = DirectProtocolSession::new("list-random", MemoryFs::new(), None);
    let mut holder = ListHolder::default();
    let mut ran = 0;
    for step in 0..1_500 {
        let code = COMMANDS[random(COMMANDS.len())]
            .replace('#', &(1 + random(6)).to_string())
            .replace('~', &(1 + random(6)).to_string());
        let reply = session.handle_value(serde_json::json!({
            "jsonrpc": "2.0", "id": 1, "method": "session.eval", "params": { "code": code }
        }));
        ran += usize::from(reply["result"]["rc"] == 0);
        holder.refresh(&mut session, &format!("step {step}: {code}"));
    }
    // The commands must do something, and both kinds of answer must come up.
    assert!(ran > 500, "only {ran} commands ran");
    assert!(
        (400..1_300).contains(&holder.left_out),
        "{}",
        holder.left_out
    );
}
