//! The desktop shell's IPC contract, without a window or display.
//!
//! - Every versioned wire fixture in `tests/protocol_fixtures/` (the ones
//!   `crates/rustata-protocol/tests/protocol_fixtures.rs` runs against a bare
//!   `ProtocolSession`, and the browser transport is held to) runs here through the real Tauri
//!   command layer, `invoke("rustata_rpc", { request })` on the mock runtime with the app's real
//!   `tauri.conf.json` and capability ACL. Responses must match the same expectations exactly,
//!   except where a `serve` session keeps to its folder ([`CONFINED_ONLY`]).
//! - Files reach the webview from the launch command line and while the app runs, from every
//!   folder of the computer.
//! - Session events stream to the webview as protocol notifications.
//! - `tauri.conf.json`, `capabilities/default.json`, the icons and the native menu model are
//!   checked against `ui/src/protocol/tauri.ts` and the desktop chrome spec.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rustata_app::commands::{
    self, DESKTOP_SESSION_ID, Delivery, DesktopConfig, DesktopState, EVENT_NAME, EventSink,
    IPC_COMMANDS, MENU_ACTION_EVENT, MENU_STATE_COMMAND, OPEN_FILE_EVENT, OpenFile, OpenFileError,
    OpenFileKind, OpenFilePayload, PENDING_OPEN_FILES_COMMAND, QUIT_COMMAND, RPC_COMMAND,
    TelemetryConfigStorage,
};
use rustata_app::menu::{
    self, ACTIONS, ItemKind, ItemUpdate, MenuState, Platforms, Route, ThemeChoice, ids,
};
use rustata_app::update;
use rustata_kernel::PlotSpec;
use rustata_kernel::session::AdoSysdirs;
use rustata_protocol::fixture::match_value;
use rustata_protocol::{PROTOCOL_VERSION, ProtocolSession, paths};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tauri::ipc::{CallbackFn, InvokeBody};
use tauri::test::{INVOKE_KEY, MockRuntime, get_ipc_response, mock_builder};
use tauri::webview::InvokeRequest;
use tauri::{App, Listener, Manager, WebviewUrl, WebviewWindow, WebviewWindowBuilder};

const FIXTURE_VERSION: u64 = 1;

fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn repo_root() -> PathBuf {
    crate_dir().join("../..")
}

fn fixtures_dir() -> PathBuf {
    repo_root().join("tests/protocol_fixtures")
}

fn read_json(path: &Path) -> Value {
    let text = fs::read_to_string(path)
        .unwrap_or_else(|err| panic!("cannot read {}: {err}", path.display()));
    serde_json::from_str(&text)
        .unwrap_or_else(|err| panic!("{} is not valid JSON: {err}", path.display()))
}

fn load_fixture(name: &str) -> Value {
    read_json(&fixtures_dir().join(name))
}

fn canonical(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|err| panic!("canonicalize {}: {err}", path.display()))
}

fn request(id: impl Into<Value>, method: &str, params: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id.into(), "method": method, "params": params })
}

fn eval_request(id: impl Into<Value>, code: &str) -> Value {
    request(id, "session.eval", json!({ "code": code }))
}

// --- channels: commands::handle_rpc and the Tauri command layer -----------------------------------

/// A mock-runtime app built from the real `tauri.conf.json`, capabilities and command set.
fn mock_app(state: DesktopState) -> (App<MockRuntime>, WebviewWindow<MockRuntime>) {
    let app = rustata_app::register_ipc(mock_builder())
        .manage(state)
        .build(rustata_app::context())
        .expect("mock app with the real context");
    let window = match app.get_webview_window(rustata_app::MAIN_WINDOW) {
        Some(window) => window,
        None => WebviewWindowBuilder::new(&app, rustata_app::MAIN_WINDOW, WebviewUrl::default())
            .build()
            .expect("main window"),
    };
    (app, window)
}

/// A mock app over a fresh empty workspace (keep the directory alive with the app).
fn scratch_app(
    name: &str,
) -> (
    tempfile::TempDir,
    App<MockRuntime>,
    WebviewWindow<MockRuntime>,
) {
    let dir = tempfile::tempdir().unwrap();
    let state = DesktopState::start(fixture_config(dir.path(), name)).unwrap();
    let (app, window) = mock_app(state);
    (dir, app, window)
}

/// `invoke(cmd, args)` from the webview, as `@tauri-apps/api/core` sends it.
fn invoke(window: &WebviewWindow<MockRuntime>, cmd: &str, args: Value) -> Result<Value, Value> {
    let url = if cfg!(windows) {
        "http://tauri.localhost"
    } else {
        "tauri://localhost"
    };
    get_ipc_response(
        window,
        InvokeRequest {
            cmd: cmd.into(),
            callback: CallbackFn(0),
            error: CallbackFn(1),
            url: url.parse().unwrap(),
            body: InvokeBody::Json(args),
            headers: Default::default(),
            invoke_key: INVOKE_KEY.to_string(),
        },
    )
    .map(|body| body.deserialize::<Value>().expect("JSON response body"))
}

#[derive(Clone)]
enum Caller {
    /// `commands::handle_rpc`, the function behind the `rustata_rpc` command.
    Direct(Arc<ProtocolSession>),
    /// `invoke("rustata_rpc", { request })`.
    Ipc(Box<WebviewWindow<MockRuntime>>),
}

impl Caller {
    fn rpc(&self, request: Value) -> Value {
        match self {
            Self::Direct(session) => commands::handle_rpc(session, request),
            Self::Ipc(window) => invoke(window, RPC_COMMAND, json!({ "request": request }))
                .unwrap_or_else(|err| panic!("rustata_rpc rejected the invoke: {err}")),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Channel {
    Direct,
    Ipc,
}

fn fixture_config(root: &Path, fixture: &str) -> DesktopConfig {
    let mut config = DesktopConfig::new(root);
    config.session_id = format!("fixture-{fixture}");
    config.ado_sysdirs = Some(AdoSysdirs::default());
    config.telemetry_storage = TelemetryConfigStorage::MemoryOnly;
    config
}

/// A desktop session over a fresh workspace, reachable through one channel.
struct Harness {
    caller: Caller,
    session: Arc<ProtocolSession>,
    workspace: tempfile::TempDir,
    outside: tempfile::TempDir,
    _app: Option<App<MockRuntime>>,
    _state: Option<DesktopState>,
}

impl Harness {
    fn start(channel: Channel, fixture: &str) -> Self {
        let workspace = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let state = DesktopState::start(fixture_config(workspace.path(), fixture))
            .expect("start the desktop session");
        let session = Arc::clone(state.session());
        let (caller, app, state) = match channel {
            Channel::Direct => (Caller::Direct(Arc::clone(&session)), None, Some(state)),
            Channel::Ipc => {
                let (app, window) = mock_app(state);
                (Caller::Ipc(Box::new(window)), Some(app), None)
            }
        };
        Self {
            caller,
            session,
            workspace,
            outside,
            _app: app,
            _state: state,
        }
    }

    fn workspace_path(&self) -> PathBuf {
        canonical(self.workspace.path())
    }

    fn outside_path(&self) -> PathBuf {
        canonical(self.outside.path())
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

// --- the shared wire fixtures ---------------------------------------------------------------------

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

/// The same setup as the protocol fixture runner: one session task, so at most one
/// `state_changed` event (seq 1, request_id null) plus one `plot_added` per setup plot.
fn apply_setup(harness: &Harness, setup: &Setup, fixture: &str) {
    for dir in &setup.workspace_dirs {
        fs::create_dir_all(harness.workspace.path().join(dir)).unwrap();
    }
    write_tree(harness.workspace.path(), &setup.workspace_files);
    write_tree(harness.outside.path(), &setup.outside_files);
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
}

/// Send `request`, then `session.cancel` after `delay`, both through `caller`.
fn cancel_step(harness: &Harness, request: Value, delay: Duration, step: &str) -> (Value, Value) {
    let caller = harness.caller.clone();
    let (tx, rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let _ = tx.send(caller.rpc(request));
    });
    std::thread::sleep(delay);
    let cancel = harness.caller.rpc(json!({
        "jsonrpc": "2.0",
        "id": format!("cancel-{step}"),
        "method": "session.cancel",
    }));
    let response = match rx.recv_timeout(Duration::from_secs(120)) {
        Ok(response) => response,
        Err(_) => {
            harness.session.shutdown();
            panic!("{step}: the cancelled request did not finish within 120s");
        }
    };
    worker.join().unwrap();
    (cancel, response)
}

/// The steps that show how a confined session keeps to its folder. The app opens every file its
/// user can, so there they do not apply; `the_app_reaches_every_folder` shows what it does.
const CONFINED_ONLY: [(&str, &str); 17] = [
    ("files.json", "list_root_hides_escapes"),
    ("files.json", "list_parent_denied"),
    ("files.json", "list_symlinked_dir_denied"),
    ("files.json", "read_do_inner_symlink_reports_target"),
    ("files.json", "read_do_symlink_escape_denied"),
    ("files.json", "read_do_dangling_symlink_denied"),
    ("files.json", "read_do_absolute_outside_denied"),
    ("files.json", "write_do_parent_escape_denied"),
    ("files.json", "write_do_through_symlink_escape_denied"),
    ("files.json", "write_do_into_symlinked_dir_denied"),
    ("files.json", "save_dta_outside_denied"),
    ("files.json", "open_dta_outside_denied"),
    ("files.json", "import_data_outside_denied"),
    ("session_inspect.json", "cd_outside_denied"),
    ("session_run_file.json", "parent_escape_denied"),
    ("session_run_file.json", "symlink_escape_denied"),
    ("session_run_file.json", "kernel_do_escape_is_rc_603"),
];

fn run_rpc_fixture(name: &str, channel: Channel) {
    let fixture: RpcFixture = serde_json::from_value(load_fixture(name))
        .unwrap_or_else(|err| panic!("{name}: fixture does not match the runner schema: {err}"));
    assert_eq!(fixture.fixture_version, FIXTURE_VERSION, "{name}");
    assert_eq!(fixture.protocol_version, PROTOCOL_VERSION, "{name}");
    assert!(!fixture.description.is_empty(), "{name}: description");
    assert!(!fixture.steps.is_empty(), "{name}: no steps");
    for value in &fixture.round_trip {
        let plot: PlotSpec = serde_json::from_value(value.clone())
            .unwrap_or_else(|err| panic!("{name}: round_trip PlotSpec: {err}"));
        plot.validate()
            .unwrap_or_else(|err| panic!("{name}: round_trip PlotSpec invalid: {err}"));
        if let Err(diff) = match_value(value, &serde_json::to_value(&plot).unwrap()) {
            panic!("{name}: PlotSpec does not round-trip exactly: {diff}");
        }
    }
    let harness = Harness::start(channel, &fixture.name);
    apply_setup(&harness, &fixture.setup, &fixture.name);
    let mut failures = Vec::new();
    let confined_only = CONFINED_ONLY.iter().filter(|(file, _)| *file == name);
    let mut confined_only: BTreeSet<&str> = confined_only.map(|(_, step)| *step).collect();
    for step in &fixture.steps {
        if confined_only.remove(step.name.as_str()) {
            continue;
        }
        let actual = match (&step.request, &step.raw) {
            (Some(request), None) => {
                let request = harness.substitute(request);
                match step.cancel_after_ms {
                    None => harness.caller.rpc(request),
                    Some(delay) => {
                        let (cancel, response) = cancel_step(
                            &harness,
                            request,
                            Duration::from_millis(delay),
                            &step.name,
                        );
                        if let Some(expected) = &step.cancel_response
                            && let Err(diff) = match_value(expected, &cancel)
                        {
                            failures.push(format!("{name} / {} (cancel): {diff}", step.name));
                        }
                        response
                    }
                }
            }
            // The transport also accepts the request as JSON text.
            (None, Some(raw)) => harness.caller.rpc(Value::String(raw.clone())),
            _ => panic!("{name} / {}: exactly one of request/raw", step.name),
        };
        if let Err(diff) = match_value(&step.response, &actual) {
            failures.push(format!(
                "{name} / {} via {channel:?}: {diff}\n  actual: {}",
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
    assert!(confined_only.is_empty(), "{name}: no {confined_only:?}");
    assert!(
        failures.is_empty(),
        "fixture failures:\n{}",
        failures.join("\n")
    );
}

macro_rules! ipc_fixture {
    ($ipc:ident, $file:literal) => {
        #[test]
        fn $ipc() {
            run_rpc_fixture($file, Channel::Ipc);
        }
    };
}

ipc_fixture!(session_eval_ipc, "session_eval.json");
ipc_fixture!(session_run_file_ipc, "session_run_file.json");
ipc_fixture!(session_cancel_ipc, "session_cancel.json");
ipc_fixture!(session_inspect_ipc, "session_inspect.json");
ipc_fixture!(dataset_meta_ipc, "dataset_meta.json");
ipc_fixture!(dataset_page_ipc, "dataset_page.json");
ipc_fixture!(dataset_summary_ipc, "dataset_summary.json");
ipc_fixture!(dataset_diagnostics_ipc, "dataset_diagnostics.json");
ipc_fixture!(files_ipc, "files.json");
ipc_fixture!(estimation_card_ipc, "estimation_card.json");
ipc_fixture!(plot_spec_ipc, "plot_spec.json");
ipc_fixture!(events_ipc, "events.json");
ipc_fixture!(errors_ipc, "errors.json");

#[test]
fn manifest_rpc_fixtures_all_run_through_the_shell() {
    let manifest: Manifest =
        serde_json::from_value(load_fixture("manifest.json")).expect("manifest schema");
    assert_eq!(manifest.fixture_version, FIXTURE_VERSION);
    assert_eq!(manifest.protocol_version, PROTOCOL_VERSION);
    assert!(!manifest.description.is_empty());
    assert!(manifest.matching.contains_key("sentinels"));
    // The fixture file named by every `ipc_fixture!(name, "file")` invocation.
    let source = include_str!("ipc_wire_fixtures.rs");
    let invoked: BTreeSet<&str> = source
        .split("\nipc_fixture!(")
        .skip(1)
        .filter_map(|call| call.split(");").next()?.split('"').nth(1))
        .collect();
    let mut rpc = BTreeSet::new();
    for entry in &manifest.fixtures {
        assert!(!entry.covers.is_empty(), "{}: covers", entry.file);
        if entry.kind == "rpc" {
            rpc.insert(entry.file.as_str());
        }
    }
    assert_eq!(invoked, rpc, "every rpc fixture needs an ipc_fixture! test");
}

/// The browser-only auth contract does not apply to IPC, but its RPC probe does.
#[test]
fn auth_contract_rpc_probe_matches_on_both_channels() {
    let contract = load_fixture("auth_contract.json");
    let probe = &contract["rpc_probe"];
    for channel in [Channel::Direct, Channel::Ipc] {
        let harness = Harness::start(channel, "auth-probe");
        let actual = harness.caller.rpc(probe["request"].clone());
        if let Err(diff) = match_value(&probe["response"], &actual) {
            panic!("rpc_probe via {channel:?}: {diff}\n  actual: {actual}");
        }
    }
}

#[test]
fn rpc_accepts_request_objects_and_json_text_alike() {
    let (_dir, app, window) = scratch_app("forms");
    let object = invoke(
        &window,
        RPC_COMMAND,
        json!({ "request": eval_request(7, "display 6*7") }),
    )
    .unwrap();
    let text = invoke(
        &window,
        RPC_COMMAND,
        json!({ "request": eval_request(8, "display 6*7").to_string() }),
    )
    .unwrap();
    assert_eq!(object["id"], 7);
    assert_eq!(text["id"], 8);
    assert_eq!(object["result"]["output"], text["result"]["output"]);
    assert!(object["result"]["output"].as_str().unwrap().contains("42"));
    // session.info answers first, as `TauriIpcTransport.connect()` requires.
    let info = invoke(
        &window,
        RPC_COMMAND,
        json!({ "request": request("i", "session.info", Value::Null) }),
    )
    .unwrap();
    assert_eq!(info["result"]["protocol_version"], PROTOCOL_VERSION);
    // A missing `request` argument is an invoke error, not a protocol response.
    assert!(invoke(&window, RPC_COMMAND, json!({})).is_err());
    drop(app);
}

#[test]
fn capability_acl_grants_only_the_rustata_commands_and_listen() {
    let (_dir, app, window) = scratch_app("acl");
    assert!(invoke(&window, PENDING_OPEN_FILES_COMMAND, json!({})).is_ok());
    assert!(
        invoke(
            &window,
            "plugin:event|listen",
            json!({ "event": EVENT_NAME, "target": { "kind": "Any" }, "handler": 1 }),
        )
        .is_ok()
    );
    for (cmd, args) in [
        (
            "plugin:event|emit",
            json!({ "event": OPEN_FILE_EVENT, "payload": "/etc/passwd.do" }),
        ),
        ("plugin:window|close", json!({ "label": "main" })),
        ("plugin:app|version", json!({})),
        ("plugin:dialog|open", json!({ "options": {} })),
        ("rustata_not_a_command", json!({})),
    ] {
        let response = invoke(&window, cmd, args);
        assert!(response.is_err(), "{cmd} must be refused, got {response:?}");
    }
    drop(app);
}

// --- opening files -----------------------------------------------------------------------------

#[derive(Default)]
struct Recorder {
    events: Mutex<Vec<(String, Value)>>,
}

impl Recorder {
    fn take(&self) -> Vec<(String, Value)> {
        std::mem::take(&mut *self.events.lock().unwrap())
    }
}

impl EventSink for Recorder {
    fn emit_json(&self, event: &str, payload: Value) {
        self.events
            .lock()
            .unwrap()
            .push((event.to_string(), payload));
    }
}

/// Write a 3-observation dataset to `path` with a throwaway desktop session.
fn write_dta(path: &Path) {
    let dir = path.parent().unwrap();
    fs::create_dir_all(dir).unwrap();
    let state = DesktopState::start(fixture_config(dir, "writer")).unwrap();
    for (id, code) in [(1, "set obs 3"), (2, "generate x = _n")] {
        let response = commands::handle_rpc(state.session(), eval_request(id, code));
        assert_eq!(response["result"]["rc"], 0, "{code}: {response}");
    }
    let saved = commands::handle_rpc(
        state.session(),
        request(
            3,
            "files.save_dta",
            json!({ "path": path.file_name().unwrap().to_str().unwrap() }),
        ),
    );
    assert!(saved.get("result").is_some(), "{saved}");
    state.shutdown();
}

struct Tree {
    _base: tempfile::TempDir,
    base: PathBuf,
    home: PathBuf,
    analysis_do: PathBuf,
    three_dta: PathBuf,
    elsewhere_do: PathBuf,
}

/// base/{home/{proj/analysis.do, proj/notes.txt, data/three.dta}, elsewhere/other.do}
fn tree() -> Tree {
    let dir = tempfile::tempdir().unwrap();
    // Paths as the app writes them, on Windows without the `\\?\` of a real path.
    let base = paths::plain(&canonical(dir.path()));
    let at = |rest: &str| paths::plain(&base.join(rest));
    let home = base.join("home");
    fs::create_dir_all(home.join("proj")).unwrap();
    fs::create_dir_all(base.join("elsewhere")).unwrap();
    fs::write(home.join("proj/analysis.do"), "display 2+2\n").unwrap();
    fs::write(home.join("proj/notes.txt"), "not a do-file\n").unwrap();
    fs::write(base.join("elsewhere/other.do"), "display \"other\"\n").unwrap();
    write_dta(&home.join("data/three.dta"));
    Tree {
        analysis_do: at("home/proj/analysis.do"),
        three_dta: at("home/data/three.dta"),
        elsewhere_do: at("elsewhere/other.do"),
        home,
        base,
        _base: dir,
    }
}

fn payload(path: &Path, kind: OpenFileKind) -> OpenFilePayload {
    OpenFilePayload {
        path: path.to_str().unwrap().to_string(),
        kind,
    }
}

/// `path` as results of the session name it: with `/` on every system.
fn in_results(path: &Path) -> String {
    let path = path.to_str().unwrap();
    if cfg!(windows) {
        path.replace('\\', "/")
    } else {
        path.to_string()
    }
}

fn file_uri(path: &Path) -> String {
    tauri::Url::from_file_path(path).unwrap().to_string()
}

fn working_directory(caller: &Caller) -> Value {
    caller.rpc(request("wd", "session.inspect", Value::Null))["result"]["working_directory"].clone()
}

#[test]
fn launch_arguments_select_existing_dta_and_do_files() {
    let tree = tree();
    let args = vec![
        "--some-flag".to_string(),
        "-psn_0_4242".to_string(),
        "proj/analysis.do".to_string(),
        "data/three.dta".to_string(),
        "proj/notes.txt".to_string(),
        "missing.dta".to_string(),
        "proj".to_string(),
        file_uri(&tree.analysis_do),
        "https://example.com/x.dta".to_string(),
    ];
    let files = commands::parse_launch_open_files(&args, &tree.home);
    let found: Vec<(PathBuf, OpenFileKind)> = files
        .iter()
        .map(|file| (file.path().to_path_buf(), file.kind()))
        .collect();
    assert_eq!(
        found,
        vec![
            (tree.analysis_do.clone(), OpenFileKind::Do),
            (tree.three_dta.clone(), OpenFileKind::Dta),
        ]
    );
    // Extensions are matched case-insensitively and .ado / .doh are do-files.
    fs::write(tree.home.join("proj/UPPER.DO"), "* x\n").unwrap();
    fs::write(tree.home.join("proj/prog.ado"), "* x\n").unwrap();
    fs::write(tree.home.join("proj/head.doh"), "* x\n").unwrap();
    let kinds: Vec<OpenFileKind> = commands::parse_launch_open_files(
        ["proj/UPPER.DO", "proj/prog.ado", "proj/head.doh"],
        &tree.home,
    )
    .iter()
    .map(OpenFile::kind)
    .collect();
    assert_eq!(kinds, vec![OpenFileKind::Do; 3]);
}

#[cfg(unix)]
#[test]
fn launch_arguments_keep_the_names_of_links() {
    let tree = tree();
    let link = tree.home.join("proj/link.dta");
    std::os::unix::fs::symlink(&tree.three_dta, &link).unwrap();
    let disguised = tree.home.join("proj/disguised.dta");
    std::os::unix::fs::symlink(tree.home.join("proj/notes.txt"), &disguised).unwrap();
    let files =
        commands::parse_launch_open_files(["proj/link.dta", "proj/disguised.dta"], &tree.home);
    assert_eq!(files.len(), 1);
    assert_eq!(files[0].path(), link);
    assert!(matches!(
        OpenFile::resolve(&disguised, &tree.home),
        Err(OpenFileError::Unsupported(_))
    ));
}

#[test]
fn cold_launch_files_are_queued_drained_once_and_open_through_rpc() {
    let tree = tree();
    let files =
        commands::parse_launch_open_files(["proj/analysis.do", "data/three.dta"], &tree.home);
    let mut config = fixture_config(&tree.home, "cold-launch");
    config.launch_dir = Some(tree.home.clone());
    config.launch_files = files;
    let state = DesktopState::start(config).unwrap();
    assert_eq!(state.root(), tree.home);
    let expected = vec![
        payload(&tree.analysis_do, OpenFileKind::Do),
        payload(&tree.three_dta, OpenFileKind::Dta),
    ];
    assert_eq!(state.pending().queued(), expected);
    assert!(!state.pending().is_listening());

    let (app, window) = mock_app(state);
    let caller = Caller::Ipc(Box::new(window.clone()));
    // Like a double-clicked do-file in Stata, the session starts in the file's folder.
    assert_eq!(working_directory(&caller), "proj");
    let drained = invoke(&window, PENDING_OPEN_FILES_COMMAND, json!({})).unwrap();
    assert_eq!(drained, json!(expected));
    assert_eq!(
        drained,
        json!([
            { "path": tree.analysis_do.to_str().unwrap(), "kind": "do" },
            { "path": tree.three_dta.to_str().unwrap(), "kind": "dta" },
        ])
    );
    assert_eq!(
        invoke(&window, PENDING_OPEN_FILES_COMMAND, json!({})).unwrap(),
        json!([])
    );

    // The webview opens each payload with the request `store.openDesktopFile` sends.
    let read = caller.rpc(commands::open_file_request(&expected[0], "open-1"));
    assert_eq!(
        read["result"],
        json!({
            "path": "proj/analysis.do",
            "content": "display 2+2\n",
            "bytes": 12,
            "lossy": false,
        })
    );
    let opened = caller.rpc(commands::open_file_request(&expected[1], "open-2"));
    let result = &opened["result"];
    assert_eq!(result["path"], "data/three.dta", "{opened}");
    assert_eq!(result["n_obs"], 3);
    assert_eq!(result["n_vars"], 1);
    let meta = caller.rpc(request("m", "dataset.meta", Value::Null));
    assert_eq!(meta["result"]["n_obs"], 3, "{meta}");
    drop(app);
}

/// Like a do-file double-clicked in Stata, wherever it lies.
#[test]
fn the_first_launch_file_sets_the_working_directory_in_every_folder() {
    let tree = tree();
    let folder = tree.base.join("elsewhere");
    let mut config = fixture_config(&tree.home, "cold-elsewhere");
    // A relative argument with `..` names the same folder.
    config.launch_files = commands::parse_launch_open_files(
        ["../elsewhere/other.do", "proj/analysis.do"],
        &tree.home,
    );
    let state = DesktopState::start(config).unwrap();
    let caller = Caller::Direct(Arc::clone(state.session()));
    assert_eq!(working_directory(&caller), in_results(&folder));
    assert_eq!(state.dialog_folder(), tree.home.join("proj"));
    let queued = state.pending().drain();
    assert_eq!(
        queued,
        vec![
            payload(&tree.elsewhere_do, OpenFileKind::Do),
            payload(&tree.analysis_do, OpenFileKind::Do),
        ]
    );
    for (payload, path, content) in [
        (
            &queued[0],
            &*in_results(&tree.elsewhere_do),
            "display \"other\"\n",
        ),
        (&queued[1], "proj/analysis.do", "display 2+2\n"),
    ] {
        let read = commands::dispatch_open_file(state.session(), payload, "read");
        assert_eq!(read["result"]["path"], path, "{read}");
        assert_eq!(read["result"]["content"], content, "{read}");
    }
    state.shutdown();
}

/// An app opened from the dock starts in `/`: that is no place to work.
#[test]
fn without_a_launch_file_the_session_starts_in_the_home_folder_or_below_it() {
    let tree = tree();
    for (launch_dir, expected) in [
        (Some(tree.home.join("proj")), "proj"),
        (Some(PathBuf::from("/")), "."),
        (Some(tree.base.join("elsewhere")), "."),
        (Some(tree.home.join("gone")), "."),
        (None, "."),
    ] {
        let mut config = fixture_config(&tree.home, "launch-dir");
        config.launch_dir.clone_from(&launch_dir);
        let state = DesktopState::start(config).unwrap();
        let caller = Caller::Direct(Arc::clone(state.session()));
        assert_eq!(working_directory(&caller), expected, "{launch_dir:?}");
        assert_eq!(state.dialog_folder(), tree.home);
        state.shutdown();
    }
    #[cfg(unix)]
    {
        let home = tree.base.join("home-link");
        std::os::unix::fs::symlink(&tree.home, &home).unwrap();
        let mut config = fixture_config(&home, "launch-dir");
        config.launch_dir = Some(tree.home.join("proj"));
        let state = DesktopState::start(config).unwrap();
        let caller = Caller::Direct(Arc::clone(state.session()));
        assert_eq!(working_directory(&caller), "proj");
        state.shutdown();
    }
}

#[test]
fn files_opened_while_running_are_emitted_and_open_through_rpc() {
    let tree = tree();
    let state = DesktopState::start(fixture_config(&tree.home, "running")).unwrap();
    let (app, window) = mock_app(state);
    let caller = Caller::Ipc(Box::new(window.clone()));
    let (tx, rx) = mpsc::channel::<Value>();
    app.listen_any(OPEN_FILE_EVENT, move |event| {
        let _ = tx.send(serde_json::from_str(event.payload()).unwrap());
    });
    let state = app.state::<DesktopState>();
    let handle = app.handle().clone();

    // Before the webview drains the launch queue, a file waits in it.
    let early = commands::handle_open_file_event(&state, &tree.analysis_do, &handle).unwrap();
    assert_eq!(early.delivery, Delivery::Queued);
    assert!(rx.try_recv().is_err());
    assert_eq!(
        invoke(&window, PENDING_OPEN_FILES_COMMAND, json!({})).unwrap(),
        json!([payload(&tree.analysis_do, OpenFileKind::Do)])
    );

    // After it, files arrive as `rustata://open-file` events.
    let outcome = commands::handle_open_file_event(&state, &tree.three_dta, &handle).unwrap();
    assert_eq!(outcome.delivery, Delivery::Emitted);
    let emitted = rx.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(
        emitted,
        json!({ "path": tree.three_dta.to_str().unwrap(), "kind": "dta" })
    );
    let delivered: OpenFilePayload = serde_json::from_value(emitted).unwrap();
    let opened = caller.rpc(commands::open_file_request(&delivered, "open-dta"));
    assert_eq!(opened["result"]["n_obs"], 3, "{opened}");

    // Unsupported or missing files are refused and never reach the webview.
    assert!(matches!(
        commands::handle_open_file_event(&state, &tree.home.join("proj/notes.txt"), &handle),
        Err(OpenFileError::Unsupported(_))
    ));
    assert!(matches!(
        commands::handle_open_file_event(&state, &tree.home.join("gone.do"), &handle),
        Err(OpenFileError::NotFound(_))
    ));
    assert!(rx.try_recv().is_err());

    // A page reload queues again until the new page drains.
    state.pending().reset_listener();
    let reloaded = commands::handle_open_file_event(&state, &tree.analysis_do, &handle).unwrap();
    assert_eq!(reloaded.delivery, Delivery::Queued);
    assert!(rx.try_recv().is_err());
    assert_eq!(
        invoke(&window, PENDING_OPEN_FILES_COMMAND, json!({})).unwrap(),
        json!([payload(&tree.analysis_do, OpenFileKind::Do)])
    );
    drop(app);
}

#[test]
fn the_app_reaches_every_folder_and_an_opened_file_changes_nothing_else() {
    let tree = tree();
    let folder = tree.base.join("elsewhere");
    let folder_text = folder.to_str().unwrap();
    let state = DesktopState::start(fixture_config(&tree.home, "elsewhere")).unwrap();
    let recorder = Recorder::default();
    let caller = Caller::Direct(Arc::clone(state.session()));
    state.pending().drain();
    for (id, code) in [(1, "set obs 7"), (2, "generate y = _n"), (3, "cd proj")] {
        let response = caller.rpc(eval_request(id, code));
        assert_eq!(response["result"]["rc"], 0, "{code}: {response}");
    }

    let outcome = commands::handle_open_file_event(&state, &tree.elsewhere_do, &recorder).unwrap();
    assert_eq!(outcome.delivery, Delivery::Emitted);
    assert_eq!(
        recorder.take(),
        vec![(
            OPEN_FILE_EVENT.to_string(),
            json!({ "path": tree.elsewhere_do.to_str().unwrap(), "kind": "do" })
        )]
    );
    let read = commands::dispatch_open_file(state.session(), &outcome.payload, "read");
    assert_eq!(read["result"]["content"], "display \"other\"\n", "{read}");
    // The next file dialog starts where this file was; data, folder and root stay.
    assert_eq!(state.dialog_folder(), folder);
    assert_eq!(state.root(), tree.home);
    let meta = caller.rpc(request("m", "dataset.meta", Value::Null));
    assert_eq!(meta["result"]["n_obs"], 7, "{meta}");
    assert_eq!(working_directory(&caller), "proj");

    // Commands and the Files panel go there without the file being opened first.
    for code in [
        format!("cd \"{folder_text}\""),
        "save seven.dta".to_string(),
        "use seven.dta, clear".to_string(),
        "do other.do".to_string(),
        "erase seven.dta".to_string(),
    ] {
        let response = caller.rpc(eval_request(&*code, &code));
        assert_eq!(response["result"]["rc"], 0, "{code}: {response}");
    }
    assert_eq!(working_directory(&caller), in_results(&folder));
    let list = caller.rpc(request("list", "files.list", json!({ "dir": folder_text })));
    assert_eq!(list["result"]["dir"], in_results(&folder), "{list}");
    assert_eq!(list["result"]["entries"][0]["name"], "other.do", "{list}");

    // The do-file that was open before still saves to its own place.
    let resave = caller.rpc(request(
        "doc-save",
        "files.write_do",
        json!({ "path": "proj/analysis.do", "content": "display 3+3\n" }),
    ));
    assert_eq!(resave["result"]["path"], "proj/analysis.do", "{resave}");
    assert_eq!(
        fs::read_to_string(&tree.analysis_do).unwrap(),
        "display 3+3\n"
    );
    assert!(!folder.join("proj").exists());

    // A file dialog falls back to the home folder when the last one is gone.
    fs::remove_dir_all(&folder).unwrap();
    assert_eq!(state.dialog_folder(), tree.home);
    state.shutdown();
}

#[test]
fn pending_queue_deduplicates_and_drains_once() {
    let pending = commands::PendingOpenFiles::default();
    let recorder = Recorder::default();
    let a = payload(Path::new("/w/a.dta"), OpenFileKind::Dta);
    let b = payload(Path::new("/w/b.do"), OpenFileKind::Do);
    assert_eq!(pending.deliver(a.clone(), &recorder), Delivery::Queued);
    assert_eq!(pending.deliver(a.clone(), &recorder), Delivery::Queued);
    pending.queue(b.clone());
    assert_eq!(pending.drain(), vec![a.clone(), b]);
    assert_eq!(pending.drain(), Vec::<OpenFilePayload>::new());
    assert_eq!(pending.deliver(a.clone(), &recorder), Delivery::Emitted);
    assert_eq!(
        recorder.take(),
        vec![(OPEN_FILE_EVENT.to_string(), json!(a))]
    );
}

// --- events --------------------------------------------------------------------------------------

#[test]
fn session_events_stream_to_the_webview_as_protocol_notifications() {
    let workspace = tempfile::tempdir().unwrap();
    let state = DesktopState::start(fixture_config(workspace.path(), "pump")).unwrap();
    let session = Arc::clone(state.session());
    let (app, window) = mock_app(state);
    let caller = Caller::Ipc(Box::new(window));
    let received = Arc::new(Mutex::new(Vec::<Value>::new()));
    let sink = Arc::clone(&received);
    app.listen_any(EVENT_NAME, move |event| {
        sink.lock()
            .unwrap()
            .push(serde_json::from_str(event.payload()).unwrap());
    });
    app.state::<DesktopState>()
        .start_event_pump(Arc::new(app.handle().clone()))
        .unwrap();

    for (id, code) in [
        (1, "display \"hello\""),
        (2, "set obs 5"),
        (3, "generate x = _n"),
        (4, "generate y = 2*x"),
        (5, "scatter y x"),
        (6, "nosuchcommand"),
    ] {
        caller.rpc(eval_request(id, code));
    }
    let worker = caller.clone();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(worker.rpc(eval_request(7, "mata: while (1) { }")));
    });
    let started = Instant::now();
    while !session.is_busy() && started.elapsed() < Duration::from_secs(10) {
        std::thread::yield_now();
    }
    std::thread::sleep(Duration::from_millis(200));
    let cancel = caller.rpc(request("c", "session.cancel", Value::Null));
    assert_eq!(cancel["result"]["requested"], true, "{cancel}");
    let cancelled = rx.recv_timeout(Duration::from_secs(120)).unwrap();
    assert_eq!(cancelled["result"]["cancelled"], true, "{cancelled}");

    let last = session.events().last_seq();
    let deadline = Instant::now() + Duration::from_secs(10);
    while received.lock().unwrap().len() < usize::try_from(last).unwrap()
        && Instant::now() < deadline
    {
        std::thread::sleep(Duration::from_millis(10));
    }
    let pushed = received.lock().unwrap().clone();
    // Pushed notifications are exactly the polled events, wrapped as the transport expects.
    let polled = caller.rpc(request(
        "poll",
        "events.poll",
        json!({ "after": 0, "max": 1024 }),
    ));
    let polled: Vec<Value> = polled["result"]["events"]
        .as_array()
        .unwrap()
        .iter()
        .map(|event| {
            json!({
                "jsonrpc": "2.0",
                "method": "event",
                "params": {
                    "protocol_version": PROTOCOL_VERSION,
                    "seq": event["seq"],
                    "request_id": event["request_id"],
                    "kind": event["kind"],
                    "data": event["data"],
                },
            })
        })
        .collect();
    assert_eq!(pushed, polled);
    let kinds: BTreeSet<&str> = pushed
        .iter()
        .map(|note| note["params"]["kind"].as_str().unwrap())
        .collect();
    let expected: BTreeSet<&str> = [
        "output",
        "state_changed",
        "plot_added",
        "cancelled",
        "error",
    ]
    .into_iter()
    .collect();
    assert_eq!(kinds, expected, "{pushed:?}");
    let seqs: Vec<u64> = pushed
        .iter()
        .map(|note| note["params"]["seq"].as_u64().unwrap())
        .collect();
    assert_eq!(seqs, (1..=last).collect::<Vec<_>>());
    let hello = pushed
        .iter()
        .find(|note| note["params"]["kind"] == "output")
        .unwrap();
    assert_eq!(hello["params"]["request_id"], 1);
    assert!(
        hello["params"]["data"]["text"]
            .as_str()
            .unwrap()
            .contains("hello")
    );
    app.state::<DesktopState>().shutdown();
    drop(app);
}

// --- tauri.conf.json, capabilities, icons ----------------------------------------------------------

fn tauri_conf() -> Value {
    read_json(&crate_dir().join("tauri.conf.json"))
}

fn workspace_version() -> String {
    let manifest = fs::read_to_string(repo_root().join("Cargo.toml")).unwrap();
    let section = manifest
        .split("[workspace.package]")
        .nth(1)
        .expect("[workspace.package] in the root Cargo.toml");
    section
        .lines()
        .find_map(|line| {
            line.trim()
                .strip_prefix("version = \"")
                .and_then(|rest| rest.strip_suffix('"'))
        })
        .expect("workspace version")
        .to_string()
}

/// The MSI ProductVersion for a semver version: `1.2.3-beta.4` -> `1.2.3.4`.
fn msi_version(version: &str) -> String {
    match version.split_once('-') {
        None => version.to_string(),
        Some((core, pre)) => {
            let build = pre
                .rsplit('.')
                .next()
                .filter(|part| part.chars().all(|c| c.is_ascii_digit()))
                .expect("numeric pre-release suffix");
            format!("{core}.{build}")
        }
    }
}

#[test]
fn tauri_conf_matches_the_desktop_contract() {
    let conf = tauri_conf();
    assert_eq!(conf["build"]["frontendDist"], "../../ui/dist");
    assert_eq!(conf["productName"], "Rustata");
    assert_eq!(conf["identifier"], "org.rustata.workbench");
    let version = workspace_version();
    assert_eq!(conf["version"], version.as_str());
    assert_eq!(env!("CARGO_PKG_VERSION"), version);
    assert_eq!(
        conf["bundle"]["windows"]["wix"]["version"],
        msi_version(&version)
    );

    let windows = conf["app"]["windows"].as_array().unwrap();
    assert_eq!(windows.len(), 1);
    assert_eq!(
        windows[0],
        json!({
            "label": rustata_app::MAIN_WINDOW,
            "title": "Rustata",
            "width": 1440,
            "height": 900,
            "minWidth": 1024,
            "minHeight": 640,
            "center": true,
            "resizable": true,
            "backgroundColor": "#F7F6F2",
            "visible": false,
        })
    );
    let light = menu::LIGHT_BACKGROUND;
    assert_eq!(
        format!("#{:02X}{:02X}{:02X}", light.0, light.1, light.2),
        "#F7F6F2"
    );

    let bundle = &conf["bundle"];
    assert_eq!(bundle["active"], true);
    let targets: BTreeSet<&str> = bundle["targets"]
        .as_array()
        .unwrap()
        .iter()
        .map(|target| target.as_str().unwrap())
        .collect();
    assert_eq!(
        targets,
        ["appimage", "deb", "dmg", "msi"].into_iter().collect()
    );

    let associations = bundle["fileAssociations"].as_array().unwrap();
    let by_ext: BTreeMap<&str, &Value> = associations
        .iter()
        .flat_map(|assoc| {
            assoc["ext"]
                .as_array()
                .unwrap()
                .iter()
                .map(move |ext| (ext.as_str().unwrap(), assoc))
        })
        .collect();
    assert_eq!(
        by_ext.keys().copied().collect::<Vec<_>>(),
        vec!["ado", "do", "doh", "dta"]
    );
    assert_eq!(by_ext["dta"]["name"], "Stata Dataset");
    assert_eq!(by_ext["do"]["name"], "Stata Do-File");
    for (ext, assoc) in &by_ext {
        // Installing Rustata must not take double-click away from an installed Stata.
        assert_eq!(assoc["rank"], "Alternate", "{ext}");
        assert!(assoc["mimeType"].is_string(), "{ext}");
        assert!(
            OpenFileKind::from_path(Path::new(&format!("x.{ext}"))).is_some(),
            "{ext} is associated but the shell would not open it"
        );
    }

    let security = &conf["app"]["security"];
    assert_eq!(security["capabilities"], json!(["default"]));
    let csp = security["csp"].as_object().unwrap();
    assert_eq!(csp["script-src"], "'self'");
    assert_eq!(csp["object-src"], "'none'");
    assert!(
        csp["connect-src"]
            .as_str()
            .unwrap()
            .contains("ipc: http://ipc.localhost")
    );
    for (directive, sources) in csp {
        let sources = sources.as_str().unwrap();
        assert!(!sources.contains("unsafe-eval"), "{directive}");
        assert!(!sources.contains('*'), "{directive}");
        assert!(
            !sources.contains("http:") || directive == "connect-src",
            "{directive}"
        );
    }
    assert_eq!(conf["app"]["withGlobalTauri"], false);
}

/// The `bundle.icon` order: the 256 px PNG first, because Linux takes the window icon from
/// the first PNG listed.
const BUNDLE_ICONS: [&str; 7] = [
    "icons/128x128@2x.png",
    "icons/32x32.png",
    "icons/64x64.png",
    "icons/128x128.png",
    "icons/icon.png",
    "icons/icon.icns",
    "icons/icon.ico",
];

fn png_size(bytes: &[u8]) -> (u32, u32) {
    let be = |at: usize| u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap());
    assert_eq!(&bytes[12..16], b"IHDR");
    (be(16), be(20))
}

#[test]
fn every_declared_icon_exists_with_valid_magic_and_size() {
    let conf = tauri_conf();
    let icons: Vec<&str> = conf["bundle"]["icon"]
        .as_array()
        .unwrap()
        .iter()
        .map(|icon| icon.as_str().unwrap())
        .collect();
    assert_eq!(icons, BUNDLE_ICONS);
    for icon in icons {
        let bytes = fs::read(crate_dir().join(icon)).unwrap_or_else(|err| panic!("{icon}: {err}"));
        if icon.ends_with(".png") {
            assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n", "{icon}");
            let expected = match icon {
                "icons/32x32.png" => 32,
                "icons/64x64.png" => 64,
                "icons/128x128.png" => 128,
                "icons/128x128@2x.png" => 256,
                "icons/icon.png" => 512,
                other => panic!("unexpected icon {other}"),
            };
            assert_eq!(png_size(&bytes), (expected, expected), "{icon}");
        } else if icon.ends_with(".ico") {
            assert_eq!(&bytes[..4], &[0, 0, 1, 0], "{icon}");
            let count = usize::from(u16::from_le_bytes([bytes[4], bytes[5]]));
            assert_eq!(count, 6, "{icon}: 16, 24, 32, 48, 64 and 256 px");
            // A width byte of 0 means 256 px.
            let widths: BTreeSet<u8> = (0..count).map(|i| bytes[6 + 16 * i]).collect();
            assert_eq!(widths, [0, 16, 24, 32, 48, 64].into_iter().collect());
        } else if icon.ends_with(".icns") {
            assert_eq!(&bytes[..4], b"icns", "{icon}");
            let length = u32::from_be_bytes(bytes[4..8].try_into().unwrap());
            assert_eq!(usize::try_from(length).unwrap(), bytes.len(), "{icon}");
        } else {
            panic!("unexpected icon {icon}");
        }
    }
    let on_disk: BTreeSet<String> = fs::read_dir(crate_dir().join("icons"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    let expected: BTreeSet<String> = [
        "128x128.png",
        "128x128@2x.png",
        "32x32.png",
        "64x64.png",
        "icon-macos.svg",
        "icon.icns",
        "icon.ico",
        "icon.png",
        "icon.svg",
    ]
    .into_iter()
    .map(str::to_string)
    .collect();
    assert_eq!(on_disk, expected);
    for svg in ["icon.svg", "icon-macos.svg"] {
        let text = fs::read_to_string(crate_dir().join("icons").join(svg)).unwrap();
        assert!(text.trim_start().starts_with("<svg"), "{svg}");
    }
}

#[test]
fn capability_is_narrow_and_matches_the_registered_commands() {
    let capability = read_json(&crate_dir().join("capabilities/default.json"));
    assert_eq!(capability["identifier"], "default");
    assert_eq!(capability["windows"], json!([rustata_app::MAIN_WINDOW]));
    assert!(capability.get("remote").is_none(), "no remote origins");
    assert!(capability.get("webviews").is_none());
    let permissions: Vec<&str> = capability["permissions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|permission| permission.as_str().expect("plain permission identifiers"))
        .collect();
    assert_eq!(
        permissions,
        vec![
            "core:event:allow-listen",
            "core:event:allow-unlisten",
            "allow-rustata-rpc",
            "allow-rustata-pending-open-files",
            "allow-rustata-menu-state",
            "allow-rustata-quit",
            "allow-rustata-telemetry-state",
            "allow-rustata-telemetry-set",
            "allow-rustata-telemetry-emit",
            "allow-rustata-update-state",
            "allow-rustata-update-start",
            "allow-rustata-update-restart",
            "allow-rustata-update-automatic",
        ]
    );
    for permission in &permissions {
        assert!(!permission.contains('*'), "{permission}");
        for broad in [
            "default", "fs:", "shell:", "http:", "dialog:", "opener:", "process:", "updater:",
            "deny-",
        ] {
            assert!(!permission.contains(broad), "{permission} contains {broad}");
        }
    }
    let app_commands: BTreeSet<String> = permissions
        .iter()
        .filter_map(|permission| permission.strip_prefix("allow-"))
        .map(|command| command.replace('-', "_"))
        .collect();
    let registered: BTreeSet<String> = IPC_COMMANDS.iter().map(|c| (*c).to_string()).collect();
    assert_eq!(app_commands, registered);
    // build.rs declares the same commands to tauri-build's ACL.
    let build = fs::read_to_string(crate_dir().join("build.rs")).unwrap();
    let list = build
        .split("commands(&[")
        .nth(1)
        .and_then(|rest| rest.split("])").next())
        .expect("AppManifest::commands list in build.rs");
    let declared: BTreeSet<String> = list
        .split(',')
        .map(|item| item.trim().trim_matches('"').to_string())
        .filter(|item| !item.is_empty())
        .collect();
    assert_eq!(declared, registered);
    let files: Vec<String> = fs::read_dir(crate_dir().join("capabilities"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(files, vec!["default.json"]);
}

/// The IPC names are `ui/src/protocol/tauri.ts`'s constants, verbatim.
#[test]
fn ipc_names_match_the_webview_transport() {
    let source = fs::read_to_string(repo_root().join("ui/src/protocol/tauri.ts")).unwrap();
    let constants: BTreeMap<&str, &str> = source
        .lines()
        .filter_map(|line| {
            let rest = line.trim().strip_prefix("export const ")?;
            let (name, value) = rest.split_once(" = \"")?;
            Some((name, value.strip_suffix("\";")?))
        })
        .collect();
    assert_eq!(constants.get("TAURI_RPC_COMMAND"), Some(&RPC_COMMAND));
    assert_eq!(constants.get("TAURI_EVENT_NAME"), Some(&EVENT_NAME));
    assert_eq!(
        constants.get("TAURI_OPEN_FILE_EVENT"),
        Some(&OPEN_FILE_EVENT)
    );
    assert_eq!(
        constants.get("TAURI_PENDING_OPEN_FILES_COMMAND"),
        Some(&PENDING_OPEN_FILES_COMMAND)
    );
    for (name, value) in [
        ("TAURI_QUIT_COMMAND", QUIT_COMMAND),
        ("TAURI_UPDATE_EVENT", update::UPDATE_EVENT),
        ("TAURI_UPDATE_STATE_COMMAND", update::UPDATE_STATE_COMMAND),
        ("TAURI_UPDATE_START_COMMAND", update::UPDATE_START_COMMAND),
        (
            "TAURI_UPDATE_RESTART_COMMAND",
            update::UPDATE_RESTART_COMMAND,
        ),
        (
            "TAURI_UPDATE_AUTOMATIC_COMMAND",
            update::UPDATE_AUTOMATIC_COMMAND,
        ),
    ] {
        assert_eq!(constants.get(name), Some(&value), "{name}");
    }
    // `invoke(RPC_COMMAND, { request })`: the command's argument is named `request`.
    assert!(source.contains("this.rpcCommand, { request }"));
    assert_eq!(MENU_ACTION_EVENT, "rustata://menu-action");
    assert_eq!(MENU_STATE_COMMAND, "rustata_menu_state");
    assert_eq!(DESKTOP_SESSION_ID, "desktop");
}

#[test]
fn updates_come_from_rustata_org_and_must_be_signed_for_their_version() {
    let conf = tauri_conf();
    let updater = &conf["plugins"]["updater"];
    assert_eq!(
        updater["endpoints"],
        json!(["https://rustata.org/api/updates/{{target}}/{{arch}}/{{current_version}}"])
    );
    assert_eq!(updater["requireSignedVersion"], true);
    assert!(updater["pubkey"].as_str().unwrap().len() > 100);
    assert!(
        updater.get("dangerousInsecureTransportProtocol").is_none(),
        "https only"
    );
    // A local build has no signing key: only the release workflow merges this file in.
    assert!(conf["bundle"].get("createUpdaterArtifacts").is_none());
    let release = read_json(&crate_dir().join("tauri.release.json"));
    assert_eq!(release["bundle"]["createUpdaterArtifacts"], true);
}

// --- the native menu -----------------------------------------------------------------------------

#[test]
fn menu_items_and_accelerators_follow_the_chrome_spec() {
    let expected: BTreeMap<&str, (Option<&str>, Route, ItemKind)> = [
        (
            ids::FILE_OPEN_DTA,
            (Some("CmdOrCtrl+O"), Route::Shell, ItemKind::Action),
        ),
        (
            ids::FILE_OPEN_DO,
            (Some("CmdOrCtrl+Shift+O"), Route::Shell, ItemKind::Action),
        ),
        (
            ids::FILE_SAVE,
            (Some("CmdOrCtrl+S"), Route::Webview, ItemKind::Action),
        ),
        (
            ids::FILE_EXPORT_LATEX,
            (None, Route::Shell, ItemKind::Action),
        ),
        (
            ids::FILE_EXPORT_MARKDOWN,
            (None, Route::Shell, ItemKind::Action),
        ),
        (ids::FILE_EXPORT_CSV, (None, Route::Shell, ItemKind::Action)),
        (
            ids::FILE_QUIT,
            (
                (!cfg!(target_os = "windows")).then_some("CmdOrCtrl+Q"),
                Route::Shell,
                ItemKind::Action,
            ),
        ),
        (
            ids::EDIT_UNDO,
            (Some("CmdOrCtrl+Z"), Route::Webview, ItemKind::Action),
        ),
        (
            ids::EDIT_REDO,
            (Some("CmdOrCtrl+Shift+Z"), Route::Webview, ItemKind::Action),
        ),
        (
            ids::RUN_SELECTION,
            (Some("CmdOrCtrl+Enter"), Route::Webview, ItemKind::Action),
        ),
        (
            ids::RUN_FILE,
            (
                Some("CmdOrCtrl+Shift+Enter"),
                Route::Webview,
                ItemKind::Action,
            ),
        ),
        (
            ids::RUN_CANCEL,
            (Some("CmdOrCtrl+."), Route::Webview, ItemKind::Action),
        ),
        (
            ids::VIEW_VALUE_LABELS,
            (None, Route::Webview, ItemKind::Check),
        ),
        (ids::VIEW_ESAMPLE, (None, Route::Webview, ItemKind::Check)),
        (
            ids::VIEW_THEME_SYSTEM,
            (None, Route::Webview, ItemKind::Check),
        ),
        (
            ids::VIEW_THEME_LIGHT,
            (None, Route::Webview, ItemKind::Check),
        ),
        (
            ids::VIEW_THEME_DARK,
            (None, Route::Webview, ItemKind::Check),
        ),
        (
            ids::HELP_CHECK_UPDATES,
            (None, Route::Shell, ItemKind::Action),
        ),
        (
            ids::HELP_COMMAND_LINE,
            (None, Route::Shell, ItemKind::Action),
        ),
        (
            ids::HELP_REPORT_PROBLEM,
            (None, Route::Shell, ItemKind::Action),
        ),
        (
            ids::APP_SETTINGS,
            (Some("CmdOrCtrl+,"), Route::Webview, ItemKind::Action),
        ),
    ]
    .into_iter()
    .collect();
    let actual: BTreeMap<&str, (Option<&str>, Route, ItemKind)> = ACTIONS
        .iter()
        .map(|action| (action.id, (action.accelerator, action.route, action.kind)))
        .collect();
    assert_eq!(actual.len(), ACTIONS.len(), "duplicate menu ids");
    assert_eq!(actual, expected);
    for action in ACTIONS {
        let well_formed = action.id.split('.').count() >= 2
            && action.id.split('.').all(|part| {
                !part.is_empty() && part.chars().all(|c| c.is_ascii_lowercase() || c == '_')
            });
        assert!(well_formed, "{}", action.id);
        assert!(!action.label.is_empty());
        if let Some(accelerator) = action.accelerator {
            assert!(
                !accelerator.to_ascii_lowercase().contains("esc"),
                "Escape must stay with the webview"
            );
            muda::accelerator::Accelerator::from_str(accelerator)
                .unwrap_or_else(|err| panic!("{}: {accelerator}: {err}", action.id));
        }
    }
    assert_eq!(
        menu::find_action(ids::FILE_QUIT).unwrap().platforms,
        Platforms::All
    );
    assert_eq!(
        menu::find_action(ids::EDIT_UNDO).unwrap().platforms,
        Platforms::NotMacos
    );
    assert_eq!(
        menu::find_action(ids::HELP_COMMAND_LINE).unwrap().platforms,
        Platforms::NotWindows
    );
    // The only item of the Help menu on a Mac.
    assert_eq!(
        menu::find_action(ids::HELP_REPORT_PROBLEM)
            .unwrap()
            .platforms,
        Platforms::All
    );
    assert!(
        menu::find_action("help.shortcuts").is_none(),
        "ships with its sheet"
    );
}

// Note: `native_menu_builds_with_every_item_for_this_platform` lives in
// `tests/native_menu_main_thread.rs` (`harness = false`) because macOS AppKit / `muda` asserts
// `NSThread.isMainThread` and `libtest` spawns a worker thread even under `--test-threads=1`.

fn find_update(updates: &[ItemUpdate], id: &str) -> ItemUpdate {
    *updates.iter().find(|update| update.id == id).unwrap()
}

#[test]
fn menu_state_maps_onto_item_states() {
    let idle = MenuState {
        connected: true,
        running: false,
        can_save: false,
        unsaved: false,
        data_changed: false,
        doc_empty: true,
        has_estimates: false,
        has_esample: false,
        value_labels: true,
        esample_highlight: false,
        theme: ThemeChoice::System,
    };
    let updates = menu::menu_updates(&idle);
    let enabled = |id: &str| find_update(&updates, id).enabled;
    let checked = |id: &str| find_update(&updates, id).checked;
    assert_eq!(enabled(ids::FILE_OPEN_DTA), Some(true));
    assert_eq!(enabled(ids::FILE_SAVE), Some(false));
    assert_eq!(enabled(ids::FILE_EXPORT), Some(false));
    assert_eq!(enabled(ids::RUN_SELECTION), Some(true));
    assert_eq!(enabled(ids::RUN_FILE), Some(false));
    assert_eq!(enabled(ids::RUN_CANCEL), Some(false));
    assert_eq!(checked(ids::VIEW_VALUE_LABELS), Some(true));
    assert_eq!(enabled(ids::VIEW_ESAMPLE), Some(false));
    assert_eq!(checked(ids::VIEW_THEME_SYSTEM), Some(true));
    assert_eq!(checked(ids::VIEW_THEME_LIGHT), Some(false));

    let running = MenuState {
        running: true,
        doc_empty: false,
        has_estimates: true,
        theme: ThemeChoice::Light,
        ..idle.clone()
    };
    let updates = menu::menu_updates(&running);
    let enabled = |id: &str| find_update(&updates, id).enabled;
    assert_eq!(enabled(ids::FILE_OPEN_DTA), Some(false));
    assert_eq!(enabled(ids::RUN_SELECTION), Some(false));
    assert_eq!(enabled(ids::RUN_FILE), Some(false));
    assert_eq!(enabled(ids::RUN_CANCEL), Some(true));
    assert_eq!(enabled(ids::FILE_EXPORT), Some(true));
    assert_eq!(
        find_update(&updates, ids::VIEW_THEME_LIGHT).checked,
        Some(true)
    );

    let disconnected = MenuState {
        connected: false,
        can_save: true,
        has_estimates: true,
        ..idle
    };
    let updates = menu::menu_updates(&disconnected);
    for id in [
        ids::FILE_OPEN_DTA,
        ids::FILE_SAVE,
        ids::FILE_EXPORT,
        ids::RUN_SELECTION,
    ] {
        assert_eq!(find_update(&updates, id).enabled, Some(false), "{id}");
    }
}

#[test]
fn menu_action_payloads_and_menu_state_round_trip_over_ipc() {
    assert_eq!(
        menu::menu_action_payload(ids::RUN_FILE, None),
        json!({ "action": "run.file" })
    );
    assert_eq!(
        menu::menu_action_payload(ids::VIEW_VALUE_LABELS, Some(false)),
        json!({ "action": "view.value_labels", "checked": false })
    );
    assert_eq!(
        ThemeChoice::from_item_id(ids::VIEW_THEME_DARK),
        Some(ThemeChoice::Dark)
    );
    assert_eq!(ThemeChoice::from_item_id(ids::VIEW_VALUE_LABELS), None);

    let (_dir, app, window) = scratch_app("menu-state");
    let reported = json!({
        "connected": true,
        "running": true,
        "canSave": false,
        "unsaved": false,
        "dataChanged": true,
        "docEmpty": false,
        "hasEstimates": true,
        "hasEsample": true,
        "valueLabels": false,
        "esampleHighlight": true,
        "theme": "dark",
    });
    assert_eq!(
        invoke(&window, MENU_STATE_COMMAND, json!({ "state": reported })).unwrap(),
        Value::Null
    );
    assert_eq!(
        app.state::<DesktopState>().menu_state(),
        Some(MenuState {
            connected: true,
            running: true,
            can_save: false,
            unsaved: false,
            data_changed: true,
            doc_empty: false,
            has_estimates: true,
            has_esample: true,
            value_labels: false,
            esample_highlight: true,
            theme: ThemeChoice::Dark,
        })
    );
    assert!(
        invoke(
            &window,
            MENU_STATE_COMMAND,
            json!({ "state": { "connected": true } })
        )
        .is_err()
    );
    assert!(
        invoke(
            &window,
            MENU_STATE_COMMAND,
            json!({ "state": { "theme": "sepia" } })
        )
        .is_err()
    );
    drop(app);
}

/// Quit and closing the window must not throw away changes in the do-file or the dataset, or a
/// running command.
#[test]
fn quitting_asks_the_workbench_only_while_something_would_be_lost() {
    let (_dir, app, window) = scratch_app("quit");
    let (tx, rx) = mpsc::channel::<Value>();
    app.listen_any(MENU_ACTION_EVENT, move |event| {
        let _ = tx.send(serde_json::from_str(event.payload()).unwrap());
    });
    let report = |unsaved: bool, data_changed: bool, running: bool| {
        let state = json!({
            "connected": true,
            "running": running,
            "canSave": true,
            "unsaved": unsaved,
            "dataChanged": data_changed,
            "docEmpty": false,
            "hasEstimates": false,
            "hasEsample": false,
            "valueLabels": true,
            "esampleHighlight": false,
            "theme": "system",
        });
        invoke(&window, MENU_STATE_COMMAND, json!({ "state": state })).unwrap();
    };

    // Before the page has reported anything there is nothing to lose.
    assert!(!rustata_app::ask_before_quitting(app.handle()));
    report(false, false, false);
    assert!(!rustata_app::ask_before_quitting(app.handle()));
    assert!(rx.try_recv().is_err());

    for (unsaved, data_changed, running) in [
        (true, false, false),
        (false, true, false),
        (false, false, true),
        (true, true, true),
    ] {
        report(unsaved, data_changed, running);
        assert!(rustata_app::ask_before_quitting(app.handle()));
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(5)).unwrap(),
            json!({ "action": ids::FILE_QUIT })
        );
    }

    // A page that went away can no longer answer, so it must not hold the app open.
    app.state::<DesktopState>().forget_menu_state();
    assert!(!rustata_app::ask_before_quitting(app.handle()));
    assert!(rx.try_recv().is_err());
    drop(app);
}

#[test]
fn desktop_telemetry_commands_round_trip_under_strict_csp() {
    let (_dir, app, window) = scratch_app("telemetry-ipc");
    let state = invoke(&window, commands::TELEMETRY_STATE_COMMAND, json!({})).unwrap();
    assert_eq!(state["configured"], false);
    assert_eq!(state["notice_dismissed"], false);

    let updated = invoke(
        &window,
        commands::TELEMETRY_SET_COMMAND,
        json!({ "enabled": false, "noticeDismissed": true }),
    )
    .unwrap();
    assert_eq!(updated["enabled"], false);
    assert_eq!(updated["notice_dismissed"], true);

    let emitted = invoke(
        &window,
        commands::TELEMETRY_EMIT_COMMAND,
        json!({
            "event": "command_executed",
            "properties": { "command_verb": "regress", "rc": 0 }
        }),
    )
    .unwrap();
    assert_eq!(emitted, Value::Null);
    drop(app);
}
