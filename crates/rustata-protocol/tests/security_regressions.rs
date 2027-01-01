//! Regression tests for the protocol findings:
//!
//! - `dataset.page` sends an integral `float` as its exact stored code and looks its value
//!   label up on that code;
//! - a `file open` handle keeps writing to the file it opened even after its directory is
//!   swapped for a symbolic link pointing outside the workspace;
//! - `files.read_do` / `files.list` refuse synthetic StataCorp installation trees;
//! - a desktop grant authorises exactly one file outside the immutable root;
//! - `shutdown()` answers queued requests `SESSION_CLOSED` without executing them;
//! - `files.save_dta` / `files.open_dta` round-trip names Stata command text cannot quote
//!   (`$`, backslashes) through typed kernel paths.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use rustata_kernel::session::AdoSysdirs;
use rustata_protocol::{ProtocolConfig, ProtocolSession, RpcRequest, codes};
use serde_json::{Value, json};

struct Harness {
    session: ProtocolSession,
    _workspace: tempfile::TempDir,
    _outside: tempfile::TempDir,
    root: PathBuf,
    outside: PathBuf,
}

fn start(name: &str) -> Harness {
    let workspace = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let root = fs::canonicalize(workspace.path()).unwrap();
    let outside_path = fs::canonicalize(outside.path()).unwrap();
    let mut config = ProtocolConfig::new(&root);
    config.session_id = format!("regression-{name}");
    config.ado_sysdirs = Some(AdoSysdirs::default());
    Harness {
        session: ProtocolSession::start(config).unwrap(),
        _workspace: workspace,
        _outside: outside,
        root,
        outside: outside_path,
    }
}

impl Harness {
    fn call(&self, method: &str, params: Value) -> Value {
        self.session.handle_value(json!({
            "jsonrpc": "2.0",
            "id": method,
            "method": method,
            "params": params,
        }))
    }

    /// `session.eval`, asserting success.
    fn eval(&self, code: &str) -> Value {
        let response = self.call("session.eval", json!({ "code": code }));
        assert_eq!(response["result"]["rc"], 0, "{code}: {response}");
        response["result"].clone()
    }

    fn eval_rc(&self, code: &str) -> i64 {
        let response = self.call("session.eval", json!({ "code": code }));
        response["result"]["rc"]
            .as_i64()
            .unwrap_or_else(|| panic!("{code}: {response}"))
    }
}

fn error_code(response: &Value) -> i64 {
    response["error"]["code"]
        .as_i64()
        .unwrap_or_else(|| panic!("expected an error: {response}"))
}

// ------------------------------------------------------------------------------------------------
// float precision and value-label lookup
// ------------------------------------------------------------------------------------------------

#[test]
fn dataset_page_sends_integral_floats_and_their_labels_by_the_exact_stored_code() {
    let h = start("float-labels");
    h.eval(
        "set obs 2\n\
         generate float f = 100000008\n\
         replace f = 0.1 in 2\n\
         label define big 100000008 \"eight\" 100000010 \"ten\"\n\
         label values f big\n\
         generate double d = f\n\
         label values d big",
    );
    let page = h.call("dataset.page", json!({ "vars": ["f", "d"] }));
    let rows = &page["result"]["rows"];
    assert_eq!(
        rows[0][0],
        json!({ "value": 100_000_008, "label": "eight" }),
        "{page}"
    );
    assert_eq!(
        rows[0][1],
        json!({ "value": 100_000_008, "label": "eight" }),
        "{page}"
    );
    // A non-integral float keeps its shortest float spelling.
    assert_eq!(rows[1][0], json!(0.1), "{page}");
    // Without labels the wire value is still the exact stored code.
    let bare = h.call(
        "dataset.page",
        json!({ "vars": ["f"], "value_labels": false, "limit": 1 }),
    );
    assert_eq!(bare["result"]["rows"][0][0], json!(100_000_008), "{bare}");
    // The summary agrees with the page.
    let summary = h.call("dataset.summary", json!({ "vars": ["f"] }));
    assert_eq!(summary["result"]["columns"][0]["max"], json!(100_000_008.0));
}

// ------------------------------------------------------------------------------------------------
// Open handles are bound to the object they opened
// ------------------------------------------------------------------------------------------------

#[cfg(unix)]
#[test]
fn a_file_handle_keeps_writing_to_its_file_after_its_directory_is_swapped_for_an_outside_link() {
    let h = start("file-swap");
    fs::create_dir(h.root.join("sub")).unwrap();
    h.eval("file open h using \"sub/out.txt\", write");
    // Swap the authorised directory for a link to a directory outside the workspace.
    fs::rename(h.root.join("sub"), h.root.join("moved")).unwrap();
    std::os::unix::fs::symlink(&h.outside, h.root.join("sub")).unwrap();
    h.eval("file write h \"kept inside\"\nfile close h");
    assert!(
        !h.outside.join("out.txt").exists(),
        "the write was redirected outside the workspace"
    );
    assert_eq!(
        fs::read_to_string(h.root.join("moved/out.txt")).unwrap(),
        "kept inside"
    );
    // A fresh open through the swapped link is refused.
    assert_eq!(h.eval_rc("file open g using \"sub/out2.txt\", write"), 603);
    assert!(!h.outside.join("out2.txt").exists());
}

#[cfg(unix)]
#[test]
fn confined_tempfiles_live_in_a_private_directory() {
    use std::os::unix::fs::PermissionsExt as _;
    let h = start("tempfiles");
    let result = h.eval(
        "tempfile t\n\
         global tpath `\"`t'\"'\n\
         set obs 2\n\
         generate x = _n\n\
         save \"`t'\"\n\
         use \"`t'\", clear\n\
         display \"$tpath\"",
    );
    let output = result["output"].as_str().unwrap();
    let path = PathBuf::from(output.lines().last().unwrap().trim());
    let dir = path.parent().unwrap();
    let system_temp = fs::canonicalize(std::env::temp_dir()).unwrap();
    assert_ne!(dir, system_temp, "tempfiles are not in the shared temp dir");
    assert_eq!(dir.parent(), Some(system_temp.as_path()));
    let mode = fs::metadata(dir).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o700, "{}", dir.display());
    assert!(path.is_file());
}

// ------------------------------------------------------------------------------------------------
// Clean-room guard on editor previews and listings
// ------------------------------------------------------------------------------------------------

#[test]
fn read_do_and_list_refuse_synthetic_stata_installation_trees() {
    let h = start("clean-room");
    // Synthetic (empty, invented) installation layouts INSIDE the workspace root.
    fs::create_dir_all(h.root.join("fakestata/ado/base/r")).unwrap();
    fs::write(
        h.root.join("fakestata/ado/base/r/fake.ado"),
        "* synthetic\n",
    )
    .unwrap();
    fs::create_dir_all(h.root.join("fakeinst/sub")).unwrap();
    fs::write(h.root.join("fakeinst/stata.lic"), "synthetic marker\n").unwrap();
    fs::write(h.root.join("fakeinst/sub/prog.ado"), "* synthetic\n").unwrap();
    fs::write(h.root.join("fakeinst/top.do"), "* synthetic\n").unwrap();
    fs::write(h.root.join("ok.ado"), "* mine\n").unwrap();

    for path in [
        "fakestata/ado/base/r/fake.ado",
        "fakeinst/sub/prog.ado",
        "fakeinst/top.do",
    ] {
        let response = h.call("files.read_do", json!({ "path": path }));
        assert_eq!(error_code(&response), codes::WORKSPACE_DENIED, "{response}");
        assert_eq!(response["error"]["data"]["clean_room"], true, "{response}");
        assert!(
            response["error"]["message"]
                .as_str()
                .unwrap()
                .starts_with("clean-room:"),
            "{response}"
        );
        let run = h.call("session.run_file", json!({ "path": path }));
        assert!(run.get("error").is_some(), "{path}: {run}");
    }
    for dir in ["fakestata/ado/base", "fakestata/ado/base/r", "fakeinst"] {
        let response = h.call("files.list", json!({ "dir": dir }));
        assert_eq!(error_code(&response), codes::WORKSPACE_DENIED, "{response}");
    }
    // A listing of the parent omits the protected subdirectory but keeps everything else.
    let listing = h.call("files.list", json!({ "dir": "fakestata/ado" }));
    assert_eq!(listing["result"]["entries"], json!([]), "{listing}");
    let top = h.call("files.list", json!({}));
    let names: Vec<&str> = top["result"]["entries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["fakestata", "ok.ado"], "{top}");
    // Ordinary do-files still preview.
    let ok = h.call("files.read_do", json!({ "path": "ok.ado" }));
    assert_eq!(ok["result"]["content"], "* mine\n", "{ok}");
}

// ------------------------------------------------------------------------------------------------
// Desktop grants are exact files; the root never changes
// ------------------------------------------------------------------------------------------------

#[test]
fn a_granted_outside_file_opens_and_saves_while_siblings_and_the_root_stay_confined() {
    let h = start("grant");
    fs::create_dir(h.root.join("proj")).unwrap();
    fs::write(h.root.join("proj/analysis.do"), "display 1\n").unwrap();
    fs::write(h.outside.join("picked.do"), "display \"picked\"\n").unwrap();
    fs::write(h.outside.join("sibling.do"), "display \"sibling\"\n").unwrap();
    let picked = h.outside.join("picked.do");
    let picked_text = picked.to_str().unwrap().to_string();
    let sibling_text = h.outside.join("sibling.do").to_str().unwrap().to_string();

    // An already-open root-relative document.
    let before = h.call("files.read_do", json!({ "path": "proj/analysis.do" }));
    assert_eq!(before["result"]["path"], "proj/analysis.do");
    assert_eq!(
        error_code(&h.call("files.read_do", json!({ "path": picked_text }))),
        codes::WORKSPACE_DENIED
    );

    let grant = picked.clone();
    let granted = h
        .session
        .run_on_session(move |kernel| kernel.grant_workspace_file(&grant))
        .unwrap()
        .unwrap();
    assert_eq!(granted, picked);

    let read = h.call("files.read_do", json!({ "path": picked_text }));
    assert_eq!(read["result"]["content"], "display \"picked\"\n", "{read}");
    assert_eq!(read["result"]["path"], picked_text);
    let run = h.call("session.run_file", json!({ "path": picked_text }));
    assert_eq!(run["result"]["rc"], 0, "{run}");
    let saved = h.call(
        "files.write_do",
        json!({ "path": picked_text, "content": "display 2\n" }),
    );
    assert!(saved.get("result").is_some(), "{saved}");
    assert_eq!(fs::read_to_string(&picked).unwrap(), "display 2\n");

    // Siblings, the directory, `/` and traversal stay denied, from RPC and from commands.
    for (method, params) in [
        ("files.read_do", json!({ "path": sibling_text })),
        (
            "files.write_do",
            json!({ "path": sibling_text, "content": "x" }),
        ),
        ("files.list", json!({ "dir": h.outside.to_str().unwrap() })),
        ("files.list", json!({ "dir": "/" })),
        ("files.read_do", json!({ "path": "../escape.do" })),
    ] {
        let response = h.call(method, params.clone());
        assert_eq!(
            error_code(&response),
            codes::WORKSPACE_DENIED,
            "{method} {params}: {response}"
        );
    }
    assert_eq!(
        fs::read_to_string(h.outside.join("sibling.do")).unwrap(),
        "display \"sibling\"\n"
    );
    assert_eq!(h.eval_rc(&format!("do \"{sibling_text}\"")), 603);
    assert_eq!(h.eval_rc("cd /"), 603);

    // The root is unchanged: the earlier root-relative document saves to its original path.
    let info = h.call("session.info", json!({}));
    assert_eq!(
        info["result"]["workspace"],
        h.root.file_name().unwrap().to_str().unwrap()
    );
    let resaved = h.call(
        "files.write_do",
        json!({ "path": "proj/analysis.do", "content": "display 3\n" }),
    );
    assert_eq!(resaved["result"]["path"], "proj/analysis.do", "{resaved}");
    assert_eq!(
        fs::read_to_string(h.root.join("proj/analysis.do")).unwrap(),
        "display 3\n"
    );
    assert!(!h.outside.join("proj").exists());
}

#[test]
fn a_granted_dataset_opens_and_saves_through_rpc_and_commands() {
    let h = start("grant-dta");
    let target = h.outside.join("picked.dta");
    let sibling = h.outside.join("sibling.dta");
    let grant = target.clone();
    h.session
        .run_on_session(move |kernel| kernel.grant_workspace_file(&grant))
        .unwrap()
        .unwrap();
    h.eval("set obs 4\ngenerate x = _n");
    let path = target.to_str().unwrap();
    let saved = h.call("files.save_dta", json!({ "path": path }));
    assert_eq!(saved["result"]["path"], path, "{saved}");
    assert!(target.is_file());
    h.eval("clear");
    let opened = h.call("files.open_dta", json!({ "path": path }));
    assert_eq!(opened["result"]["n_obs"], 4, "{opened}");
    // Commands reach the granted file too, and nothing else beside it.
    h.eval(&format!("use \"{path}\", clear\nsave \"{path}\", replace"));
    assert_eq!(
        h.eval_rc(&format!("save \"{}\"", sibling.to_str().unwrap())),
        603
    );
    assert!(!sibling.exists());
    let denied = h.call(
        "files.save_dta",
        json!({ "path": sibling.to_str().unwrap() }),
    );
    assert_eq!(error_code(&denied), codes::WORKSPACE_DENIED, "{denied}");
}

// ------------------------------------------------------------------------------------------------
// shutdown never executes queued work
// ------------------------------------------------------------------------------------------------

#[test]
fn shutdown_answers_queued_requests_session_closed_without_executing_them() {
    let h = start("shutdown");
    let session = Arc::new(h.session);
    // Job 1 holds the worker until it is cancelled.
    let holder = {
        let session = Arc::clone(&session);
        std::thread::spawn(move || {
            session.run_on_session(|kernel| {
                let deadline = Instant::now() + Duration::from_secs(60);
                while kernel.check_cancelled().is_ok() {
                    assert!(Instant::now() < deadline, "job 1 was never cancelled");
                    std::thread::sleep(Duration::from_millis(1));
                }
                true
            })
        })
    };
    let deadline = Instant::now() + Duration::from_secs(30);
    while !session.is_busy() {
        assert!(Instant::now() < deadline, "job 1 never started");
        std::thread::sleep(Duration::from_millis(1));
    }
    let queued = session.submit(RpcRequest::new(
        375,
        "session.eval",
        json!({ "code": "display 375" }),
    ));
    session.shutdown();
    assert!(session.is_closed());
    let response = queued.wait().to_value();
    assert_eq!(error_code(&response), codes::SESSION_CLOSED, "{response}");
    assert_eq!(response["id"], 375);
    // Job 1 itself was cancelled and returned.
    assert_eq!(holder.join().unwrap(), Ok(true));
    // `display 375` never ran: no output event and no request marker carries it.
    let events = session.events().since(0, 1024);
    for event in &events.events {
        let value = serde_json::to_value(event).unwrap();
        assert!(!value.to_string().contains("375"), "{value}");
    }
    // New submissions and session tasks are refused too.
    let late = session.handle_value(json!({
        "jsonrpc": "2.0", "id": 1, "method": "session.eval", "params": { "code": "display 1" }
    }));
    assert_eq!(error_code(&late), codes::SESSION_CLOSED, "{late}");
    let info = session.handle_value(json!({ "jsonrpc": "2.0", "id": 2, "method": "session.info" }));
    assert_eq!(error_code(&info), codes::SESSION_CLOSED, "{info}");
    let task = session.run_on_session(|_| ());
    assert_eq!(task.unwrap_err().code, codes::SESSION_CLOSED);
}

// ------------------------------------------------------------------------------------------------
// Typed OS paths for files.open_dta / files.save_dta
// ------------------------------------------------------------------------------------------------

fn round_trip(h: &Harness, rel: &str) {
    h.eval("clear\nset obs 3\ngenerate y = 10 * _n");
    let saved = h.call("files.save_dta", json!({ "path": rel }));
    assert_eq!(saved["result"]["path"], rel, "{rel}: {saved}");
    assert!(saved["result"]["bytes"].as_u64().unwrap() > 0);
    assert!(h.root.join(Path::new(rel)).is_file(), "{rel}");
    // Without `replace` the existing file is kept.
    let again = h.call("files.save_dta", json!({ "path": rel }));
    assert_eq!(again["error"]["data"]["rc"], 602, "{rel}: {again}");
    let replaced = h.call("files.save_dta", json!({ "path": rel, "replace": true }));
    assert!(replaced.get("result").is_some(), "{rel}: {replaced}");
    h.eval("clear");
    let opened = h.call("files.open_dta", json!({ "path": rel }));
    assert_eq!(opened["result"]["path"], rel, "{rel}: {opened}");
    assert_eq!(opened["result"]["n_obs"], 3, "{rel}: {opened}");
    assert_eq!(opened["result"]["n_vars"], 1, "{rel}: {opened}");
    let page = h.call("dataset.page", json!({}));
    assert_eq!(page["result"]["rows"], json!([[10], [20], [30]]), "{page}");
}

#[test]
fn save_and_open_dta_round_trip_dollar_names_without_macro_expansion() {
    let h = start("dollar");
    h.eval("global HOME \"/must-not-expand\"");
    round_trip(&h, "cost$2026.dta");
    fs::create_dir(h.root.join("a$HOME")).unwrap();
    round_trip(&h, "a$HOME/cost$2026.dta");
    assert!(!Path::new("/must-not-expand").exists());
}

#[cfg(unix)]
#[test]
fn save_and_open_dta_round_trip_backslash_and_quote_names_on_unix() {
    let h = start("backslash");
    round_trip(&h, "dir_or_back\\slash.dta");
    assert!(h.root.join("dir_or_back\\slash.dta").is_file());
    round_trip(&h, "quote\"and`tick'.dta");
}

#[test]
fn serve_protocol_denies_shell_by_default_and_permits_explicit_opt_in() {
    let h = start("shell-default-denied");
    let marker = h.root.join("pwned.txt");
    for cmd in ["shell touch pwned.txt", "!touch pwned.txt", "sh true"] {
        let resp = h.call("session.eval", json!({ "code": cmd }));
        assert_eq!(
            resp["result"]["rc"],
            i64::from(rustata_kernel::SHELL_DENIED_RC),
            "{cmd}: {resp}"
        );
        let msg = resp["result"]["error"]["message"].as_str().unwrap_or("");
        assert_eq!(
            resp["result"]["error"]["rc"],
            i64::from(rustata_kernel::SHELL_DENIED_RC),
            "{cmd}: {resp}"
        );
        assert!(
            msg.starts_with(rustata_kernel::SHELL_DENIED_PREFIX),
            "{cmd}: {resp}"
        );
    }
    assert!(!marker.exists());

    // Explicit opt-in (`serve --allow-shell`) allows shell in the session.
    let workspace = tempfile::tempdir().unwrap();
    let root = fs::canonicalize(workspace.path()).unwrap();
    let mut config = ProtocolConfig::new(&root);
    config.session_id = "shell-opted-in".to_string();
    config.ado_sysdirs = Some(AdoSysdirs::default());
    config.shell_policy = rustata_kernel::ShellPolicy::Allowed;
    let session = ProtocolSession::start(config).unwrap();
    let resp = session.handle_value(json!({
        "jsonrpc": "2.0",
        "id": "allow-shell",
        "method": "session.eval",
        "params": { "code": "shell echo hello_serve > ok.txt" }
    }));
    assert_eq!(resp["result"]["rc"], 0, "{resp}");
    assert_eq!(
        fs::read_to_string(root.join("ok.txt")).unwrap().trim(),
        "hello_serve"
    );
}

#[test]
fn serve_network_policy_defaults_workspace_plus_and_blocks_ssrf() {
    let workspace = tempfile::tempdir().unwrap();
    let root = fs::canonicalize(workspace.path()).unwrap();

    // 1. Default `ProtocolConfig` keeps network hard-disabled (`r(631)`).
    let default_cfg = ProtocolConfig::new(&root);
    assert_eq!(
        default_cfg.network_policy,
        rustata_kernel::NetworkPolicy::Offline
    );
    let offline_session = ProtocolSession::start(default_cfg).unwrap();
    let resp = offline_session.handle_value(json!({
        "jsonrpc": "2.0",
        "id": "offline-ssc",
        "method": "session.eval",
        "params": { "code": "ssc describe unique" }
    }));
    assert_eq!(resp["result"]["rc"], 631, "{resp}");
    offline_session.shutdown();

    // 2. Opted-in `NetworkPolicy::Allowed` (`serve --allow-network`) automatically points
    //    `PLUS` to `<workspace>/.rustata/ado/plus` so installs stay inside confinement, while
    //    still blocking loopback/private SSRF and Stata global SSC base overrides.
    let pkg_dir = root.join("local_pkg");
    fs::create_dir_all(&pkg_dir).unwrap();
    fs::write(
        pkg_dir.join("wsdemo.pkg"),
        "v 3\nd 'WSDEMO': workspace pkg\nf wsdemo.ado\ne\n",
    )
    .unwrap();
    fs::write(
        pkg_dir.join("wsdemo.ado"),
        "program define wsdemo\n    display \"WSDEMO_OK\"\nend\n",
    )
    .unwrap();

    let mut allowed_cfg = ProtocolConfig::new(&root);
    allowed_cfg.session_id = "network-opted-in".to_string();
    allowed_cfg.network_policy = rustata_kernel::NetworkPolicy::Allowed;
    // Leave `ado_sysdirs` as `None` to verify automatic workspace-local `.rustata/ado/plus`.
    let session = ProtocolSession::start(allowed_cfg).unwrap();

    let install_resp = session.handle_value(json!({
        "jsonrpc": "2.0",
        "id": "ws-install",
        "method": "session.eval",
        "params": { "code": "net install wsdemo, from(\"local_pkg\")\nwsdemo" }
    }));
    assert_eq!(install_resp["result"]["rc"], 0, "{install_resp}");
    assert!(
        root.join(".rustata")
            .join("ado")
            .join("plus")
            .join("w")
            .join("wsdemo.ado")
            .is_file(),
        "expected workspace-local PLUS install under .rustata/ado/plus"
    );

    // Loopback HTTP and private IP targets remain refused even with `--allow-network`.
    for (id, code) in [
        (
            "ssrf-loopback",
            "net describe x, from(\"http://127.0.0.1:18080/repo\")",
        ),
        (
            "ssrf-private",
            "net describe x, from(\"https://10.0.0.1/repo\")",
        ),
        (
            "ssrf-v6mapped",
            "net describe x, from(\"https://[::ffff:127.0.0.1]/repo\")",
        ),
    ] {
        let resp = session.handle_value(json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "session.eval",
            "params": { "code": code }
        }));
        assert_eq!(resp["result"]["rc"], 631, "{id}: {resp}");
    }
    session.shutdown();
}

/// A user ado directory outside the workspace is authorised only when the embedder asks
/// (`grant_ado_sysdirs`, the desktop app); then commands may read it and only package commands
/// may change it.
#[test]
fn user_ado_dirs_outside_the_root_need_a_grant_and_only_package_commands_write_there() {
    let start = |grant: bool| {
        let mut h = start(&format!("ado-grant-{grant}"));
        let pkg = h.root.join("pkg");
        fs::create_dir_all(&pkg).unwrap();
        fs::write(
            pkg.join("adodemo.pkg"),
            "v 3\nd 'ADODEMO': demo\nf adodemo.ado\nF adodemo_aux.do\ne\n",
        )
        .unwrap();
        fs::write(
            pkg.join("adodemo.ado"),
            "program define adodemo\n    display \"ADODEMO_OK\"\nend\n",
        )
        .unwrap();
        fs::write(pkg.join("adodemo_aux.do"), "scalar aux = 7\n").unwrap();
        let mut config = ProtocolConfig::new(&h.root);
        assert!(!config.grant_ado_sysdirs);
        config.grant_ado_sysdirs = grant;
        config.ado_sysdirs = Some(AdoSysdirs::from_ado_root(&h.outside.join("home/ado")));
        h.session = ProtocolSession::start(config).unwrap();
        h
    };

    // `serve`: an outside PLUS is neither installed into nor created.
    let h = start(false);
    assert_eq!(h.eval_rc("net install adodemo, from(pkg)"), 603);
    assert!(!h.outside.join("home").exists());

    let h = start(true);
    let plus = h.outside.join("home/ado/plus");
    let ado = plus.join("a/adodemo.ado");
    h.eval("net install adodemo, from(pkg)");
    let source = fs::read_to_string(&ado).unwrap();
    // The command-line app finds the same lock file, so the two never install at once.
    let lock = h.outside.join("home/ado/.plus.rustata-pkg.lock");
    assert!(lock.is_file());
    // Reading: autoload, `findfile`, running and copying an installed file, listing a directory.
    h.eval("adodemo");
    h.eval("findfile adodemo_aux.do\nrun \"`r(fn)'\"\nassert aux == 7");
    h.eval("copy \"`c(sysdir_plus)'a/adodemo.ado\" copied.ado");
    assert_eq!(
        fs::read_to_string(h.root.join("copied.ado")).unwrap(),
        source
    );
    h.eval("local found : dir \"`c(sysdir_plus)'a\" files \"adodemo*\"\nassert `: word count `found'' == 2");
    // Scripts save and restore PLUS around a project-local one.
    h.eval("local plus \"`c(sysdir_plus)'\"\nmkdir proj\nsysdir set PLUS proj\nsysdir set PLUS \"`plus'\"\nadodemo");

    // Changing anything there, or moving there, takes a package command.
    let (plus_text, ado_text) = (plus.display(), ado.display());
    h.eval("set obs 1\ngenerate x = 1");
    for code in [
        format!("save \"{plus_text}/x.dta\""),
        format!("save \"{ado_text}\", replace"),
        format!("erase \"{ado_text}\""),
        format!("copy copied.ado \"{ado_text}\", replace"),
        format!("export delimited using \"{plus_text}/x.csv\""),
        format!("log using \"{plus_text}/x.log\", text"),
        format!("file open fh using \"{plus_text}/x.txt\", write"),
        format!("mkdir \"{plus_text}/new\""),
        format!("cd \"{plus_text}\""),
        // Everything around it is still outside the workspace.
        format!("cd \"{}\"", h.outside.display()),
        format!("save \"{}/x.dta\"", h.outside.display()),
        format!("save \"{plus_text}/../../../x.dta\""),
        format!("net set ado \"{}\"", h.outside.display()),
        format!("sysdir set PLUS \"{}\"", h.outside.display()),
        "save ../x.dta".to_string(),
        "use ../x.dta, clear".to_string(),
    ] {
        assert_eq!(h.eval_rc(&code), 603, "{code}");
    }
    for (method, params) in [
        ("files.write_do", json!({ "path": ado, "content": "x\n" })),
        ("files.save_dta", json!({ "path": plus.join("x.dta") })),
        ("files.list", json!({ "dir": plus })),
    ] {
        let response = h.call(method, params);
        assert_eq!(error_code(&response), codes::WORKSPACE_DENIED, "{method}");
    }
    // Mata authorises a file before it knows whether it will write, so it gets no file there.
    for code in [
        format!("mata: fopen(\"{ado_text}\", \"r\")"),
        format!("mata: fopen(\"{ado_text}\", \"rw\")"),
        format!("mata: fopen(\"{ado_text}\", \"a\")"),
        format!("mata: fopen(\"{plus_text}/new.ado\", \"w\")"),
        format!("mata: unlink(\"{ado_text}\")"),
        format!("mata: _unlink(\"{plus_text}/stata.trk\")"),
    ] {
        assert_eq!(h.eval_rc(&code), 603, "{code}");
    }
    assert_eq!(fs::read_to_string(&ado).unwrap(), source);
    assert!(plus.join("stata.trk").is_file() && !plus.join("new.ado").exists());

    // A link inside PLUS to a directory or file outside is not loaded, read or installed through.
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let elsewhere = h.outside.join("elsewhere");
        fs::create_dir(&elsewhere).unwrap();
        fs::write(
            elsewhere.join("planted.ado"),
            "program define planted\nend\n",
        )
        .unwrap();
        symlink(&elsewhere, plus.join("p")).unwrap();
        symlink(elsewhere.join("planted.ado"), plus.join("planted.ado")).unwrap();
        for (code, rc) in [
            ("planted".to_string(), 199),
            (format!("run \"{plus_text}/p/planted.ado\""), 603),
            (format!("run \"{plus_text}/planted.ado\""), 603),
            ("net install planted, from(pkg)".to_string(), 603),
        ] {
            fs::write(
                h.root.join("pkg/planted.pkg"),
                "v 3\nd 'P'\nf planted.ado\ne\n",
            )
            .unwrap();
            fs::write(h.root.join("pkg/planted.ado"), "program define planted\n").unwrap();
            assert_eq!(h.eval_rc(&code), rc, "{code}");
        }
        assert_eq!(fs::read_dir(&elsewhere).unwrap().count(), 1);
        fs::remove_file(plus.join("p")).unwrap();
        fs::remove_file(plus.join("planted.ado")).unwrap();
    }

    h.eval("ado uninstall adodemo");
    assert!(!ado.exists());
    // The loaded program stays in memory, as in Stata, until it is discarded.
    assert_eq!(h.eval_rc("discard\nadodemo"), 199);
}

/// A link in the workspace that leads outside is refused however the path to it ends: the system
/// follows a link that a `/` or `/.` comes after.
#[cfg(unix)]
#[test]
fn commands_and_mata_never_follow_an_outside_link_with_a_trailing_slash() {
    use std::os::unix::fs::symlink;
    let h = start("trailing-slash");
    let (secret, new) = (h.outside.join("private.txt"), h.outside.join("new.txt"));
    fs::write(&secret, "private\n").unwrap();
    fs::write(h.root.join("mine.txt"), "mine\n").unwrap();
    symlink(&secret, h.root.join("live")).unwrap();
    symlink(&new, h.root.join("dangling")).unwrap();
    for end in ["", "/", "/."] {
        for code in [
            format!("copy \"live{end}\" stolen.txt"),
            format!("copy mine.txt \"live{end}\", replace"),
            format!("copy mine.txt \"dangling{end}\", replace"),
            format!("mata: cat(\"live{end}\")"),
            format!("mata: fopen(\"live{end}\", \"rw\")"),
            format!("mata: fopen(\"dangling{end}\", \"w\")"),
        ] {
            assert_eq!(h.eval_rc(&code), 603, "{code}");
        }
    }
    assert_eq!(fs::read_to_string(&secret).unwrap(), "private\n");
    assert!(!new.exists() && !h.root.join("stolen.txt").exists());
}
