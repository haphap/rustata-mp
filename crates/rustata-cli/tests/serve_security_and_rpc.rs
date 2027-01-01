//! Live `rustata-cli serve` integration tests.
//!
//! Every test launches the built binary on an ephemeral loopback port against a temporary
//! workspace and a synthetic workbench UI (`index.html`, `assets/app.js`, `assets/style.css`, …)
//! created here, so the suite is pure Rust and needs neither Node nor `ui/dist`. Covered:
//!
//! - the versioned wire fixtures of `tests/protocol_fixtures/` over live `POST /api/rpc` and live
//!   `GET /ws`, and every case of `auth_contract.json`;
//! - the bearer → `HttpOnly; SameSite=Strict` cookie exchange, logout, `401`s, `Host` / `Origin`
//!   `403`s, query-string tokens, static asset MIME types and asset-path confinement;
//! - the non-loopback bind policy and fail-fast startup without `index.html`;
//! - the `413` body cap on every `/api/*` route (the bearer-header token exchange included) and
//!   the `1009` WebSocket frame/message cap (with their exact-limit boundaries);
//! - revoked and evicted session cookies receive no further WebSocket frame and are closed
//!   promptly (`1008`);
//! - static assets are never served through a directory swapped for an outside symlink;
//! - unified `--workspace-root` confinement of `files.*` methods and evaluated Stata commands;
//! - out-of-band cancellation over WebSocket and HTTP;
//! - the 1,000,000-row × 10-column viewport benchmark over live RPC (run with `--nocapture` to
//!   print the timings).

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::time::{Duration, Instant};

use futures_util::{SinkExt, StreamExt};
use rustata_protocol::auth;
use rustata_protocol::fixture::match_value;
use serde_json::{Map, Value, json};
use tempfile::TempDir;
use tokio_tungstenite::tungstenite;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::protocol::WebSocketConfig;

const LISTENING_PREFIX: &str = "rustata serve listening on ";
const TOKEN_LINE_PREFIX: &str = "rustata serve: access token: ";
/// End of the last line `serve` writes to stderr before it announces its URL on stdout.
const STARTUP_LINE_SUFFIX: &str = "(Ctrl-C stops the server)";
const WS_KEY: &str = "dGhlIHNhbXBsZSBub25jZQ==";
const IO_TIMEOUT: Duration = Duration::from_secs(180);

/// The latency benchmark takes this exclusively; every other test shares it, so the benchmark
/// never competes with concurrently running servers of this test binary.
static EXCLUSIVE: RwLock<()> = RwLock::new(());

fn shared() -> std::sync::RwLockReadGuard<'static, ()> {
    EXCLUSIVE.read().unwrap_or_else(PoisonError::into_inner)
}

fn cli_bin() -> &'static str {
    env!("CARGO_BIN_EXE_rustata-cli")
}

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/protocol_fixtures")
}

fn load_fixture(name: &str) -> Value {
    let path = fixtures_dir().join(name);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|err| panic!("cannot read fixture {}: {err}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|err| panic!("fixture {name}: {err}"))
}

fn canonical(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap()
}

// ------------------------------------------------------------------------------------------------
// server harness
// ------------------------------------------------------------------------------------------------

/// A synthetic built UI plus a file next to it that must never be served.
struct Assets {
    parent: TempDir,
}

impl Assets {
    fn new() -> Self {
        let parent = tempfile::tempdir().unwrap();
        let dir = parent.path().join("ui");
        std::fs::create_dir_all(dir.join("assets")).unwrap();
        std::fs::write(
            dir.join("index.html"),
            "<!doctype html><html><head><title>Rustata test UI</title>\
             <script type=\"module\" src=\"./assets/app.js\"></script>\
             <link rel=\"stylesheet\" href=\"./assets/style.css\"></head>\
             <body><div id=\"root\"></div></body></html>",
        )
        .unwrap();
        std::fs::write(dir.join("assets/app.js"), "export const ready = true;\n").unwrap();
        std::fs::write(dir.join("assets/style.css"), "body { margin: 0; }\n").unwrap();
        std::fs::write(
            dir.join("favicon.svg"),
            "<svg xmlns=\"http://www.w3.org/2000/svg\"/>",
        )
        .unwrap();
        std::fs::write(dir.join("assets/font.woff2"), b"wOF2fake").unwrap();
        std::fs::write(parent.path().join("secret.txt"), "never served").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(
            parent.path().join("secret.txt"),
            dir.join("assets/escape.js"),
        )
        .unwrap();
        Self { parent }
    }

    fn dir(&self) -> PathBuf {
        self.parent.path().join("ui")
    }
}

#[derive(Default)]
struct Launch<'a> {
    bind: Option<&'a str>,
    extra: Vec<String>,
    /// An explicit `--auth-token`; otherwise the generated token is read from stderr.
    token: Option<String>,
}

#[test]
fn served_session_keeps_mp_threads_separate_from_processors() {
    let _shared = shared();
    let workspace = tempfile::tempdir().unwrap();
    let server = Server::launch_with(
        workspace.path(),
        Launch {
            extra: ["--threads", "8", "--mp-threads", "1"]
                .into_iter()
                .map(String::from)
                .collect(),
            ..Launch::default()
        },
    );
    let cookie = server.login();
    let cpu = rustata_kernel::parallel::host_processors_max().min(8);
    let show = r#"display c(processors) "/" c(mpthreads) "/" c(mpthreads_setting)"#;
    assert_eq!(
        server.eval(&cookie, "initial", show)["output"],
        format!("{cpu}/1/1\n")
    );
    assert_eq!(
        server.eval(&cookie, "change", "set mpthreads auto")["rc"],
        0
    );
    assert_eq!(
        server.eval(&cookie, "after", show)["output"],
        format!("{cpu}/{cpu}/auto\n")
    );
}

struct Server {
    child: Child,
    addr: SocketAddr,
    token: String,
    workspace: PathBuf,
    stderr: Arc<Mutex<String>>,
    _assets: Assets,
    _home: TempDir,
}

enum Startup {
    Url(String),
    Token(String),
    StderrRead,
    StdoutClosed,
}

impl Server {
    fn launch(workspace: &Path) -> Self {
        Self::launch_with(workspace, Launch::default())
    }

    fn launch_with(workspace: &Path, launch: Launch<'_>) -> Self {
        let assets = Assets::new();
        let home = tempfile::tempdir().unwrap();
        let mut command = Command::new(cli_bin());
        command
            .args(["serve", "--bind", launch.bind.unwrap_or("127.0.0.1:0")])
            .arg("--assets-dir")
            .arg(assets.dir())
            .arg("--workspace-root")
            .arg(workspace)
            .args(&launch.extra)
            // Hermetic ado sysdirs: no user `~/ado` packages.
            .env("HOME", home.path())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(token) = &launch.token {
            command.args(["--auth-token", token]);
        }
        let mut child = command.spawn().expect("spawn rustata-cli serve");
        let (tx, rx) = mpsc::channel();
        let stdout = child.stdout.take().unwrap();
        let tx_out = tx.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if let Some(url) = line.strip_prefix(LISTENING_PREFIX) {
                    let _ = tx_out.send(Startup::Url(url.to_string()));
                }
            }
            let _ = tx_out.send(Startup::StdoutClosed);
        });
        let stderr_text = Arc::new(Mutex::new(String::new()));
        let stderr = child.stderr.take().unwrap();
        let sink = Arc::clone(&stderr_text);
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                if let Some(token) = line.strip_prefix(TOKEN_LINE_PREFIX) {
                    let _ = tx.send(Startup::Token(token.to_string()));
                }
                let mut text = sink.lock().unwrap_or_else(PoisonError::into_inner);
                text.push_str(&line);
                text.push('\n');
                drop(text);
                if line.ends_with(STARTUP_LINE_SUFFIX) {
                    let _ = tx.send(Startup::StderrRead);
                }
            }
        });
        let deadline = Instant::now() + Duration::from_secs(60);
        let (mut url, mut token) = (None, launch.token.clone());
        // Two threads read the pipes, so the URL can get here before the stderr lines that the
        // server wrote ahead of it. Tests check those through `stderr()`.
        let mut stderr_read = false;
        while url.is_none() || token.is_none() || !stderr_read {
            let remaining = deadline.saturating_duration_since(Instant::now());
            match rx.recv_timeout(remaining) {
                Ok(Startup::Url(found)) => url = Some(found),
                Ok(Startup::Token(found)) => token = Some(found),
                Ok(Startup::StderrRead) => stderr_read = true,
                Ok(Startup::StdoutClosed) | Err(_) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    std::thread::sleep(Duration::from_millis(100));
                    panic!(
                        "serve did not start:\n{}",
                        stderr_text.lock().unwrap_or_else(PoisonError::into_inner)
                    );
                }
            }
        }
        let url = url.unwrap();
        let authority = url
            .strip_prefix("http://")
            .and_then(|rest| rest.strip_suffix('/'))
            .unwrap_or_else(|| panic!("unexpected listening URL {url}"));
        Self {
            child,
            addr: authority.parse().unwrap(),
            token: token.unwrap(),
            workspace: canonical(workspace),
            stderr: stderr_text,
            _assets: assets,
            _home: home,
        }
    }

    fn host(&self) -> String {
        self.addr.to_string()
    }

    fn origin(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// Exchange the token for a session cookie (browser-style: same-origin `Origin`).
    fn login(&self) -> String {
        let response = http(
            self.addr,
            "POST",
            auth::AUTH_SESSION_PATH,
            &[
                ("Host", &self.host()),
                ("Origin", &self.origin()),
                ("Authorization", &format!("Bearer {}", self.token)),
            ],
            None,
        );
        assert_eq!(response.status, 200, "login: {}", response.text());
        session_cookie(&response).expect("login sets the session cookie")
    }

    /// Cookie + `Origin` authenticated `POST /api/rpc`.
    fn rpc(&self, cookie: &str, request: &Value) -> Value {
        let body = request.to_string();
        self.rpc_text(cookie, &body)
    }

    fn rpc_text(&self, cookie: &str, body: &str) -> Value {
        let response = http(
            self.addr,
            "POST",
            auth::RPC_PATH,
            &self.cookie_headers(cookie),
            Some(body.as_bytes()),
        );
        assert_eq!(response.status, 200, "rpc: {}", response.text());
        assert!(
            response
                .header("content-type")
                .is_some_and(|value| value.starts_with("application/json")),
            "rpc responses are JSON"
        );
        response.json()
    }

    fn cookie_headers(&self, cookie: &str) -> Vec<(&'static str, String)> {
        vec![
            ("Host", self.host()),
            ("Origin", self.origin()),
            ("Cookie", format!("{}={cookie}", auth::SESSION_COOKIE_NAME)),
            ("Content-Type", "application/json".to_string()),
        ]
    }

    fn eval(&self, cookie: &str, id: &str, code: &str) -> Value {
        let response = self.rpc(
            cookie,
            &json!({ "jsonrpc": "2.0", "id": id, "method": "session.eval", "params": { "code": code } }),
        );
        response["result"].clone()
    }

    /// Wait until the server is executing request `id`.
    fn wait_until_running(&self, cookie: &str, id: &Value) {
        let info = json!({ "jsonrpc": "2.0", "id": "running", "method": "session.info" });
        let deadline = Instant::now() + IO_TIMEOUT;
        while &self.rpc(cookie, &info)["result"]["request_id"] != id {
            assert!(Instant::now() < deadline, "{id} never started");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Everything read from the server's stderr, all of its startup lines included.
    fn stderr(&self) -> String {
        self.stderr
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn session_cookie(response: &HttpResponse) -> Option<String> {
    let set_cookie = response.header("set-cookie")?;
    let (pair, _) = set_cookie.split_once(';')?;
    let (name, value) = pair.split_once('=')?;
    (name == auth::SESSION_COOKIE_NAME).then(|| value.to_string())
}

// ------------------------------------------------------------------------------------------------
// raw HTTP/1.1 client (exact control over Host / Origin / Cookie headers)
// ------------------------------------------------------------------------------------------------

struct HttpResponse {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl HttpResponse {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|err| panic!("response is not JSON ({err}): {}", self.text()))
    }
}

fn http<K: AsRef<str>, V: AsRef<str>>(
    addr: SocketAddr,
    method: &str,
    target: &str,
    headers: &[(K, V)],
    body: Option<&[u8]>,
) -> HttpResponse {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream.set_read_timeout(Some(IO_TIMEOUT)).unwrap();
    let mut head = format!("{method} {target} HTTP/1.1\r\n");
    for (name, value) in headers {
        head.push_str(&format!("{}: {}\r\n", name.as_ref(), value.as_ref()));
    }
    if let Some(body) = body {
        head.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    head.push_str("Connection: close\r\n\r\n");
    // The server may answer (and close) before reading everything; the response still arrives.
    let _ = stream.write_all(head.as_bytes());
    if let Some(body) = body {
        let _ = stream.write_all(body);
    }
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    let status: u16 = line
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse().ok())
        .unwrap_or_else(|| panic!("bad status line {line:?}"));
    let mut response_headers = Vec::new();
    loop {
        line.clear();
        reader.read_line(&mut line).unwrap();
        let trimmed = line.trim_end();
        if trimmed.is_empty() {
            break;
        }
        let (name, value) = trimmed.split_once(':').unwrap();
        response_headers.push((name.trim().to_ascii_lowercase(), value.trim().to_string()));
    }
    let mut response = HttpResponse {
        status,
        headers: response_headers,
        body: Vec::new(),
    };
    if status == 101 || method == "HEAD" {
        return response;
    }
    if let Some(length) = response.header("content-length") {
        let mut body = vec![0u8; length.parse().unwrap()];
        reader.read_exact(&mut body).unwrap();
        response.body = body;
    } else if response
        .header("transfer-encoding")
        .is_some_and(|value| value.contains("chunked"))
    {
        loop {
            line.clear();
            reader.read_line(&mut line).unwrap();
            let size = usize::from_str_radix(line.trim(), 16).unwrap();
            let mut chunk = vec![0u8; size + 2];
            reader.read_exact(&mut chunk).unwrap();
            if size == 0 {
                break;
            }
            response.body.extend_from_slice(&chunk[..size]);
        }
    } else {
        let _ = reader.read_to_end(&mut response.body);
    }
    response
}

/// A JSON-RPC `session.eval` request padded to exactly `size` bytes.
fn padded_request(size: usize) -> Vec<u8> {
    let prefix = r#"{"jsonrpc":"2.0","id":"pad","method":"session.eval","params":{"code":"display length(\""#;
    let suffix = r#"\")"}}"#;
    let fill = size - prefix.len() - suffix.len();
    let mut body = Vec::with_capacity(size);
    body.extend_from_slice(prefix.as_bytes());
    body.resize(prefix.len() + fill, b'x');
    body.extend_from_slice(suffix.as_bytes());
    assert_eq!(body.len(), size);
    body
}

// ------------------------------------------------------------------------------------------------
// WebSocket client
// ------------------------------------------------------------------------------------------------

type Socket =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
}

fn ws_request(
    addr: SocketAddr,
    path: &str,
    headers: &[(&str, String)],
) -> tungstenite::handshake::client::Request {
    let mut request = format!("ws://{addr}{path}").into_client_request().unwrap();
    for (name, value) in headers {
        request.headers_mut().insert(
            http::HeaderName::from_bytes(name.as_bytes()).unwrap(),
            http::HeaderValue::from_str(value).unwrap(),
        );
    }
    request
}

/// Connect, returning the socket or the HTTP status of the refused upgrade.
async fn ws_connect(
    addr: SocketAddr,
    path: &str,
    headers: &[(&str, String)],
) -> Result<Socket, u16> {
    let config = WebSocketConfig::default()
        .max_message_size(Some(64 << 20))
        .max_frame_size(Some(64 << 20));
    match tokio_tungstenite::connect_async_with_config(
        ws_request(addr, path, headers),
        Some(config),
        false,
    )
    .await
    {
        Ok((socket, response)) => {
            assert_eq!(response.status(), 101);
            Ok(socket)
        }
        Err(tungstenite::Error::Http(response)) => Err(response.status().as_u16()),
        Err(other) => panic!("websocket connect failed: {other}"),
    }
}

struct WsClient {
    socket: Socket,
    /// Responses read while waiting for another id.
    buffered: VecDeque<Value>,
    /// Every pushed event notification, in arrival order.
    events: Vec<Value>,
}

impl WsClient {
    async fn connect(server: &Server, cookie: &str) -> Self {
        let socket = ws_connect(
            server.addr,
            auth::WS_PATH,
            &[
                ("Host", server.host()),
                ("Origin", server.origin()),
                ("Cookie", format!("{}={cookie}", auth::SESSION_COOKIE_NAME)),
            ],
        )
        .await
        .expect("cookie-authenticated websocket upgrade");
        Self {
            socket,
            buffered: VecDeque::new(),
            events: Vec::new(),
        }
    }

    async fn send_text(&mut self, text: String) {
        self.socket
            .send(tungstenite::Message::text(text))
            .await
            .unwrap();
    }

    async fn send(&mut self, request: &Value) {
        self.send_text(request.to_string()).await;
    }

    /// The next frame, or the close code when the server closed the socket.
    async fn next_frame(&mut self) -> Result<Value, Option<u16>> {
        loop {
            let message = tokio::time::timeout(IO_TIMEOUT, self.socket.next())
                .await
                .expect("websocket frame within the timeout");
            match message {
                Some(Ok(tungstenite::Message::Text(text))) => {
                    return Ok(serde_json::from_str(text.as_str()).unwrap());
                }
                Some(Ok(tungstenite::Message::Close(frame))) => {
                    return Err(frame.map(|frame| u16::from(frame.code)));
                }
                Some(Ok(_)) => {}
                Some(Err(_)) | None => return Err(None),
            }
        }
    }

    /// The next response whose id equals `id` (`None`: the next response of any id).
    async fn response(&mut self, id: Option<&Value>) -> Value {
        if let Some(index) = self
            .buffered
            .iter()
            .position(|response| id.is_none_or(|id| &response["id"] == id))
        {
            return self.buffered.remove(index).unwrap();
        }
        loop {
            let frame = self
                .next_frame()
                .await
                .unwrap_or_else(|code| panic!("socket closed ({code:?}) awaiting {id:?}"));
            if frame["method"] == "event" {
                assert!(frame.get("id").is_none(), "notifications carry no id");
                self.events.push(frame);
                continue;
            }
            if id.is_none_or(|id| &frame["id"] == id) {
                return frame;
            }
            self.buffered.push_back(frame);
        }
    }

    async fn call(&mut self, request: &Value) -> Value {
        self.send(request).await;
        self.response(Some(&request["id"])).await
    }

    /// Cancel request `id`, which never ends by itself, `delay` after the server started to
    /// execute it, and return the response to `cancel`. That it is answered at all shows that a
    /// cancel does not queue behind the request it interrupts. The request then answers from
    /// another task of the server, so its response may arrive first.
    async fn cancel_running(&mut self, id: &Value, delay: Duration, cancel: &Value) -> Value {
        let info = json!({ "jsonrpc": "2.0", "id": "running", "method": "session.info" });
        let deadline = Instant::now() + IO_TIMEOUT;
        while &self.call(&info).await["result"]["request_id"] != id {
            assert!(Instant::now() < deadline, "{id} never started");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        tokio::time::sleep(delay).await;
        assert_eq!(&self.call(&info).await["result"]["request_id"], id);
        assert!(
            self.buffered.is_empty(),
            "{id} was answered before the cancel"
        );
        let response = self.call(cancel).await;
        assert_eq!(response["result"]["requested"], true, "{response}");
        assert_eq!(&response["result"]["request_id"], id);
        assert!(
            self.buffered.iter().all(|response| &response["id"] == id),
            "only {id} was running: {:?}",
            self.buffered
        );
        response
    }

    /// Read until the server closes the socket; the close code.
    async fn close_code(&mut self) -> Option<u16> {
        loop {
            match self.next_frame().await {
                Ok(frame) => {
                    if frame["method"] == "event" {
                        self.events.push(frame);
                    }
                }
                Err(code) => return code,
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// wire fixtures over live HTTP and WebSocket
// ------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Transport {
    Http,
    Ws,
}

/// RPC fixtures that cannot run over a transport, with the reason.
const TRANSPORT_SKIPPED: [(&str, &str); 1] = [(
    "plot_spec.json",
    "its setup injects a PlotSpec straight into the kernel session, which no protocol method can \
     do; recorded plots over the wire are covered by session_eval.json",
)];

fn substitute(value: &Value, pairs: &[(String, String)]) -> Value {
    match value {
        Value::String(text) => {
            let mut text = text.clone();
            for (from, to) in pairs {
                text = text.replace(from, to);
            }
            Value::String(text)
        }
        Value::Array(items) => Value::Array(items.iter().map(|v| substitute(v, pairs)).collect()),
        Value::Object(fields) => Value::Object(
            fields
                .iter()
                .map(|(k, v)| (k.clone(), substitute(v, pairs)))
                .collect(),
        ),
        other => other.clone(),
    }
}

fn write_tree(root: &Path, files: Option<&Map<String, Value>>) {
    for (rel, content) in files.into_iter().flatten() {
        let path = root.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, content.as_str().unwrap()).unwrap();
    }
}

enum Client<'a> {
    Http {
        server: &'a Server,
        cookie: String,
    },
    Ws {
        server: &'a Server,
        runtime: tokio::runtime::Runtime,
        client: Box<WsClient>,
    },
}

impl Client<'_> {
    fn call(&mut self, request: &Value) -> Value {
        match self {
            Client::Http { server, cookie } => server.rpc(cookie, request),
            Client::Ws {
                runtime, client, ..
            } => runtime.block_on(client.call(request)),
        }
    }

    fn call_raw(&mut self, raw: &str) -> Value {
        match self {
            Client::Http { server, cookie } => server.rpc_text(cookie, raw),
            Client::Ws {
                runtime, client, ..
            } => runtime.block_on(async {
                client.send_text(raw.to_string()).await;
                client.response(None).await
            }),
        }
    }

    /// Send `request`, cancel it out of band once it has run for `delay` (HTTP: a second request;
    /// WebSocket: a second message on the same socket), and return `(cancel response, response)`.
    fn call_cancelled(
        &mut self,
        request: &Value,
        delay: Duration,
        cancel_id: &str,
    ) -> (Value, Value) {
        let cancel = json!({ "jsonrpc": "2.0", "id": cancel_id, "method": "session.cancel" });
        match self {
            Client::Http { server, cookie } => std::thread::scope(|scope| {
                let (server, cookie): (&Server, &str) = (server, cookie);
                let running = scope.spawn(|| server.rpc(cookie, request));
                server.wait_until_running(cookie, &request["id"]);
                std::thread::sleep(delay);
                let cancel_response = server.rpc(cookie, &cancel);
                (cancel_response, running.join().unwrap())
            }),
            Client::Ws {
                runtime, client, ..
            } => runtime.block_on(async {
                client.send(request).await;
                let id = &request["id"];
                let cancel_response = client.cancel_running(id, delay, &cancel).await;
                (cancel_response, client.response(Some(id)).await)
            }),
        }
    }

    fn server(&self) -> &Server {
        match self {
            Client::Http { server, .. } | Client::Ws { server, .. } => server,
        }
    }
}

fn run_rpc_fixture(name: &str, transport: Transport) {
    let _shared = shared();
    let fixture = load_fixture(name);
    assert_eq!(fixture["fixture_version"], 1, "{name}");
    let fixture_name = fixture["name"].as_str().unwrap().to_string();
    let setup = &fixture["setup"];
    let workspace = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    for dir in setup["workspace_dirs"].as_array().into_iter().flatten() {
        std::fs::create_dir_all(workspace.path().join(dir.as_str().unwrap())).unwrap();
    }
    write_tree(workspace.path(), setup["workspace_files"].as_object());
    write_tree(outside.path(), setup["outside_files"].as_object());
    let server = Server::launch(workspace.path());
    let pairs = vec![
        (
            "{workspace}".to_string(),
            server.workspace.display().to_string(),
        ),
        (
            "{outside}".to_string(),
            canonical(outside.path()).display().to_string(),
        ),
    ];
    for link in setup["symlinks"].as_array().into_iter().flatten() {
        let target = substitute(&link["target"], &pairs);
        #[cfg(unix)]
        std::os::unix::fs::symlink(
            target.as_str().unwrap(),
            server.workspace.join(link["link"].as_str().unwrap()),
        )
        .unwrap();
        #[cfg(not(unix))]
        let _ = target;
    }
    let cookie = server.login();
    // Setup runs as ONE quiet request, so it publishes exactly one `state_changed` event (seq 1)
    // like the in-process harness's single setup task.
    let setup_codes: Vec<&str> = setup["eval"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|code| code.as_str().unwrap())
        .collect();
    if !setup_codes.is_empty() {
        let code = format!("quietly {{\n{}\n}}", setup_codes.join("\n"));
        let result = server.eval(&cookie, "fixture-setup", &code);
        assert_eq!(result["rc"], 0, "{name}: setup failed: {result}");
    }
    let info = server.rpc(
        &cookie,
        &json!({ "jsonrpc": "2.0", "id": "info", "method": "session.info" }),
    );
    let session_id = info["result"]["session_id"].as_str().unwrap().to_string();
    // The in-process harness names its session `fixture-<name>`; serve mints its own id.
    let expected_pairs = vec![(format!("fixture-{fixture_name}"), session_id)];

    let mut client = match transport {
        Transport::Http => Client::Http {
            server: &server,
            cookie,
        },
        Transport::Ws => {
            let runtime = runtime();
            let client = Box::new(runtime.block_on(WsClient::connect(&server, &cookie)));
            Client::Ws {
                server: &server,
                runtime,
                client,
            }
        }
    };
    let mut failures = Vec::new();
    for step in fixture["steps"].as_array().unwrap() {
        let step_name = step["name"].as_str().unwrap();
        let actual = if let Some(raw) = step["raw"].as_str() {
            client.call_raw(raw)
        } else {
            let request = substitute(&step["request"], &pairs);
            match step["cancel_after_ms"].as_u64() {
                None => client.call(&request),
                Some(delay) => {
                    let (cancel, response) = client.call_cancelled(
                        &request,
                        Duration::from_millis(delay),
                        &format!("cancel-{step_name}"),
                    );
                    if let Some(expected) = step.get("cancel_response")
                        && let Err(diff) = match_value(expected, &cancel)
                    {
                        failures.push(format!("{name} / {step_name} (cancel): {diff}"));
                    }
                    response
                }
            }
        };
        let expected = substitute(&step["response"], &expected_pairs);
        if let Err(diff) = match_value(&expected, &actual) {
            failures.push(format!("{name} / {step_name}: {diff}\n  actual: {actual}"));
        }
        for (rel, expected) in step["files_after"].as_object().into_iter().flatten() {
            let path = client.server().workspace.join(rel);
            let ok = match expected {
                Value::Bool(exists) => path.exists() == *exists,
                Value::String(content) => {
                    std::fs::read_to_string(&path).ok().as_deref() == Some(content)
                }
                other => panic!("{name}: files_after value {other}"),
            };
            if !ok {
                failures.push(format!(
                    "{name} / {step_name}: files_after {rel} != {expected}"
                ));
            }
        }
    }
    if let Client::Ws { client, .. } = &client {
        // Every pushed notification is a well-formed protocol 1.0 event, in seq order.
        let seqs: Vec<u64> = client
            .events
            .iter()
            .map(|event| {
                assert_eq!(event["jsonrpc"], "2.0");
                assert_eq!(event["params"]["protocol_version"], "1.0");
                event["params"]["seq"].as_u64().unwrap()
            })
            .collect();
        assert!(
            seqs.windows(2).all(|pair| pair[0] < pair[1]),
            "{name}: pushed events out of order: {seqs:?}"
        );
    }
    assert!(
        failures.is_empty(),
        "{name} over {transport:?}:\n{}",
        failures.join("\n")
    );
}

macro_rules! transport_fixture {
    ($http:ident, $ws:ident, $file:literal) => {
        #[test]
        fn $http() {
            run_rpc_fixture($file, Transport::Http);
        }

        #[test]
        fn $ws() {
            run_rpc_fixture($file, Transport::Ws);
        }
    };
}

transport_fixture!(
    http_fixture_session_eval,
    ws_fixture_session_eval,
    "session_eval.json"
);
transport_fixture!(
    http_fixture_session_run_file,
    ws_fixture_session_run_file,
    "session_run_file.json"
);
transport_fixture!(
    http_fixture_session_cancel,
    ws_fixture_session_cancel,
    "session_cancel.json"
);
transport_fixture!(
    http_fixture_session_inspect,
    ws_fixture_session_inspect,
    "session_inspect.json"
);
transport_fixture!(
    http_fixture_dataset_meta,
    ws_fixture_dataset_meta,
    "dataset_meta.json"
);
transport_fixture!(
    http_fixture_dataset_page,
    ws_fixture_dataset_page,
    "dataset_page.json"
);
transport_fixture!(
    http_fixture_dataset_summary,
    ws_fixture_dataset_summary,
    "dataset_summary.json"
);
transport_fixture!(
    http_fixture_dataset_diagnostics,
    ws_fixture_dataset_diagnostics,
    "dataset_diagnostics.json"
);
transport_fixture!(http_fixture_files, ws_fixture_files, "files.json");
transport_fixture!(
    http_fixture_estimation_card,
    ws_fixture_estimation_card,
    "estimation_card.json"
);
transport_fixture!(http_fixture_events, ws_fixture_events, "events.json");
transport_fixture!(http_fixture_errors, ws_fixture_errors, "errors.json");

#[test]
fn every_rpc_fixture_runs_over_both_transports_or_is_explicitly_skipped() {
    let manifest = load_fixture("manifest.json");
    let source = include_str!("serve_security_and_rpc.rs");
    for entry in manifest["fixtures"].as_array().unwrap() {
        if entry["kind"] != "rpc" {
            continue;
        }
        let file = entry["file"].as_str().unwrap();
        let skipped = TRANSPORT_SKIPPED.iter().any(|(skip, _)| *skip == file);
        let covered = source.contains(&format!("\"{file}\"\n);"))
            || source.contains(&format!("\"{file}\");"));
        assert!(
            skipped ^ covered,
            "{file}: add a transport_fixture! entry or a TRANSPORT_SKIPPED reason (not both)"
        );
    }
}

// ------------------------------------------------------------------------------------------------
// auth contract
// ------------------------------------------------------------------------------------------------

struct ContractContext {
    token: String,
    bad_token: String,
    session_cookie: String,
    host: String,
    origin: String,
    bad_origin: String,
}

impl ContractContext {
    fn fill(&self, text: &str) -> String {
        text.replace("{token}", &self.token)
            .replace("{bad_token}", &self.bad_token)
            .replace("{session_cookie}", &self.session_cookie)
            .replace("{host}", &self.host)
            .replace("{origin}", &self.origin)
            .replace("{bad_origin}", &self.bad_origin)
    }
}

#[test]
fn auth_contract_cases_hold_over_live_http_and_websocket() {
    let _shared = shared();
    let contract = load_fixture("auth_contract.json");
    let limits = &contract["limits"];
    assert_eq!(limits["max_rpc_body_bytes"], auth::MAX_RPC_BODY_BYTES);
    assert_eq!(limits["max_ws_message_bytes"], auth::MAX_WS_MESSAGE_BYTES);
    let workspace = tempfile::tempdir().unwrap();
    let server = Server::launch(workspace.path());
    assert!(
        server.token.len() >= 2 * auth::MIN_TOKEN_BYTES,
        "generated tokens carry >= 32 bytes"
    );
    let context = ContractContext {
        token: server.token.clone(),
        bad_token: "0".repeat(server.token.len()),
        session_cookie: server.login(),
        host: server.host(),
        origin: server.origin(),
        // Same site, different port: a disallowed origin a browser would treat as same-site.
        bad_origin: format!("http://127.0.0.1:{}", server.addr.port() ^ 1),
    };
    let probe = &contract["rpc_probe"];
    let runtime = runtime();
    let mut failures = Vec::new();
    for case in contract["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let request = &case["request"];
        let method = request["method"].as_str().unwrap();
        let path = context.fill(request["path"].as_str().unwrap());
        let mut headers: Vec<(String, String)> = request["headers"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), context.fill(v.as_str().unwrap())))
            .collect();
        let body: Option<Vec<u8>> = match &request["body"] {
            Value::Null => None,
            Value::String(probe_name) if probe_name == "rpc_probe" => {
                Some(probe["request"].to_string().into_bytes())
            }
            Value::Object(fields) if fields.contains_key("oversize_bytes") => Some(padded_request(
                fields["oversize_bytes"].as_u64().unwrap() as usize,
            )),
            other => Some(context.fill(&other.to_string()).into_bytes()),
        };
        let expect = &case["expect"];
        if method == "WS" {
            let code = runtime.block_on(async {
                let ws_headers: Vec<(&str, String)> = headers
                    .iter()
                    .map(|(k, v)| (k.as_str(), v.clone()))
                    .collect();
                let mut socket = ws_connect(server.addr, &path, &ws_headers)
                    .await
                    .expect("upgrade");
                // The server refuses an oversized frame at its header and closes, which can cut off
                // the rest of the send. The case is decided by the close code.
                let _ = socket
                    .send(tungstenite::Message::binary(body.unwrap()))
                    .await;
                let mut client = WsClient {
                    socket,
                    buffered: VecDeque::new(),
                    events: Vec::new(),
                };
                client.close_code().await
            });
            if code.map(u64::from) != expect["ws_close_code"].as_u64() {
                failures.push(format!("{name}: close code {code:?}, expected {expect}"));
            }
            continue;
        }
        if headers
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case("upgrade"))
        {
            headers.push(("Sec-WebSocket-Version".to_string(), "13".to_string()));
            headers.push(("Sec-WebSocket-Key".to_string(), WS_KEY.to_string()));
        }
        let response = http(server.addr, method, &path, &headers, body.as_deref());
        let status = u64::from(response.status);
        if Some(status) != expect["status"].as_u64() {
            failures.push(format!(
                "{name}: status {status}, expected {} ({})",
                expect["status"],
                response.text()
            ));
            continue;
        }
        if let Some(wants_cookie) = expect["set_cookie"].as_bool() {
            let cookie = response.header("set-cookie");
            if cookie.is_some() != wants_cookie {
                failures.push(format!("{name}: set-cookie {cookie:?}"));
            }
            if let Some(cookie) = cookie {
                for attribute in auth::SESSION_COOKIE_ATTRIBUTES {
                    if !cookie.split("; ").any(|part| part == attribute) {
                        failures.push(format!("{name}: cookie lacks {attribute}: {cookie}"));
                    }
                }
                if !cookie.ends_with(&format!("Max-Age={}", auth::SESSION_COOKIE_MAX_AGE_SECS)) {
                    failures.push(format!("{name}: cookie Max-Age: {cookie}"));
                }
            }
        }
        if expect["body"] == "rpc_probe.response"
            && let Err(diff) = match_value(&probe["response"], &response.json())
        {
            failures.push(format!("{name}: {diff}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

// ------------------------------------------------------------------------------------------------
// authentication, Host / Origin, static assets
// ------------------------------------------------------------------------------------------------

#[test]
fn bearer_exchange_sets_strict_cookie_that_authenticates_rpc_and_websocket() {
    let _shared = shared();
    let workspace = tempfile::tempdir().unwrap();
    let server = Server::launch(workspace.path());
    let (host, origin) = (server.host(), server.origin());

    // JSON-body exchange (the header variant is `Server::login`).
    let body = json!({ "token": server.token }).to_string();
    let exchange = http(
        server.addr,
        "POST",
        "/api/auth/session",
        &[
            ("Host", host.as_str()),
            ("Origin", origin.as_str()),
            ("Content-Type", "application/json"),
        ],
        Some(body.as_bytes()),
    );
    assert_eq!(exchange.status, 200, "{}", exchange.text());
    assert_eq!(exchange.json()["ok"], true);
    assert_eq!(exchange.header("cache-control"), Some("no-store"));
    let set_cookie = exchange.header("set-cookie").unwrap().to_string();
    let cookie = session_cookie(&exchange).unwrap();
    assert_eq!(
        set_cookie,
        format!("rustata_session={cookie}; HttpOnly; SameSite=Strict; Path=/; Max-Age=43200")
    );
    assert_eq!(cookie.len(), 64, "session ids carry 32 random bytes");
    assert!(cookie.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_ne!(cookie, server.token, "the cookie is not the bearer token");
    assert_ne!(
        cookie,
        server.login(),
        "every exchange mints a fresh session"
    );

    let info = server.rpc(
        &cookie,
        &json!({ "jsonrpc": "2.0", "id": 1, "method": "session.info" }),
    );
    assert_eq!(info["result"]["protocol_version"], "1.0");
    assert_eq!(
        info["result"]["workspace"],
        server.workspace.file_name().unwrap().to_str().unwrap()
    );

    runtime().block_on(async {
        let mut ws = WsClient::connect(&server, &cookie).await;
        let response = ws
            .call(&json!({ "jsonrpc": "2.0", "id": "w1", "method": "session.eval", "params": { "code": "display 6*7" } }))
            .await;
        assert_eq!(response["result"]["output"], "42\n");
        // The output also arrives as a pushed event notification.
        while !ws.events.iter().any(|event| {
            event["params"]["kind"] == "output" && event["params"]["data"]["text"] == "42\n"
        }) {
            let frame = ws.next_frame().await.expect("pushed output event");
            assert_eq!(frame["method"], "event");
            ws.events.push(frame);
        }
        let event = ws.events.last().unwrap();
        assert_eq!(event["params"]["request_id"], "w1");
        assert!(event["params"]["seq"].as_u64().unwrap() >= 1);
    });

    // Logout revokes the session and clears the cookie.
    let logout = http(
        server.addr,
        "DELETE",
        "/api/auth/session",
        &server.cookie_headers(&cookie),
        None,
    );
    assert_eq!(logout.status, 200);
    assert!(
        logout
            .header("set-cookie")
            .unwrap()
            .starts_with("rustata_session=; ")
    );
    assert!(logout.header("set-cookie").unwrap().contains("Max-Age=0"));
    let after = http(
        server.addr,
        "POST",
        "/api/rpc",
        &server.cookie_headers(&cookie),
        Some(br#"{"jsonrpc":"2.0","id":1,"method":"session.info"}"#),
    );
    assert_eq!(after.status, 401);
}

/// The workbench settles a stream entry from its response and appends any later `output` event,
/// so over one socket a request's events must never trail its response.
#[test]
fn websocket_pushes_a_requests_events_before_its_response() {
    let _shared = shared();
    let workspace = tempfile::tempdir().unwrap();
    let server = Server::launch(workspace.path());
    let cookie = server.login();
    let events_for = |events: &[Value], id: &Value, kind: &str| -> Vec<Value> {
        events
            .iter()
            .filter(|event| event["params"]["request_id"] == *id && event["params"]["kind"] == kind)
            .map(|event| event["params"]["data"].clone())
            .collect()
    };
    runtime().block_on(async {
        let mut ws = WsClient::connect(&server, &cookie).await;
        for round in 0..60 {
            let id = json!(format!("order-{round}"));
            let response = ws
                .call(&json!({ "jsonrpc": "2.0", "id": id, "method": "session.eval", "params": { "code": format!("display {round} + 1000") } }))
                .await;
            let expected = format!("{}\n", round + 1000);
            assert_eq!(response["result"]["output"], expected.as_str());
            let outputs = events_for(&ws.events, &id, "output");
            assert_eq!(
                outputs,
                vec![json!({ "text": expected })],
                "round {round}: the output event arrived before the response, exactly once"
            );
        }

        // Failure and state-change events precede the response too.
        let failed = json!("order-error");
        let response = ws
            .call(&json!({ "jsonrpc": "2.0", "id": failed, "method": "session.eval", "params": { "code": "error 459" } }))
            .await;
        assert_eq!(response["result"]["rc"], 459);
        let errors = events_for(&ws.events, &failed, "error");
        assert_eq!(errors.len(), 1, "{:?}", ws.events);
        assert_eq!(errors[0]["rc"], 459);

        let changed = json!("order-state");
        ws.call(&json!({ "jsonrpc": "2.0", "id": changed, "method": "session.eval", "params": { "code": "quietly set obs 3" } }))
            .await;
        let states = events_for(&ws.events, &changed, "state_changed");
        assert_eq!(states.len(), 1, "{:?}", ws.events);
        assert_eq!(states[0]["n_obs"], 3);

        // Sequence numbers are strictly increasing on the wire.
        let seqs: Vec<u64> = ws
            .events
            .iter()
            .map(|event| event["params"]["seq"].as_u64().unwrap())
            .collect();
        assert!(seqs.windows(2).all(|pair| pair[0] < pair[1]), "{seqs:?}");
    });
}

/// While statements follow each other, the program keeps what they free for the next one. A session
/// that waits for its user gives it back.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[test]
fn a_waiting_session_gives_the_memory_of_a_cleared_dataset_back() {
    let _shared = shared();
    let workspace = tempfile::tempdir().unwrap();
    let server = Server::launch(workspace.path());
    let cookie = server.login();
    let resident_mb = || -> u64 {
        let status = std::fs::read_to_string(format!("/proc/{}/status", server.child.id()));
        let status = status.expect("the server runs");
        let line = status.lines().find_map(|line| line.strip_prefix("VmRSS:"));
        let kb = line.and_then(|line| line.trim().strip_suffix(" kB"));
        kb.unwrap().parse::<u64>().unwrap() / 1024
    };
    let columns = "set obs 1000000\nforvalues i = 1/12 {\ngenerate double v`i' = _n\n}";
    assert_eq!(server.eval(&cookie, "columns", columns)["rc"], 0);
    let full = resident_mb();
    assert!(full > 90, "twelve columns of 8 MB, resident: {full} MB");
    assert_eq!(server.eval(&cookie, "clear", "clear")["rc"], 0);
    let deadline = Instant::now() + Duration::from_secs(60);
    while resident_mb() > full - 80 {
        let now = resident_mb();
        assert!(Instant::now() < deadline, "{full} MB, then {now} MB");
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// A reply over 256 KB is cut short, and the workbench then shows what was pushed: nothing may be
/// missing there, even if the client does not read for a while.
#[test]
fn websocket_delivers_all_output_of_a_command_that_prints_a_lot() {
    let _shared = shared();
    let workspace = tempfile::tempdir().unwrap();
    let server = Server::launch(workspace.path());
    let cookie = server.login();
    let id = json!("flood");
    let request = json!({ "jsonrpc": "2.0", "id": id, "method": "session.eval", "params": {
        "code": "forvalues i = 1/40000 {\ndisplay \"line `i' of a loop that prints a lot\"\n}"
    } });
    let expected: String = (1..=40_000)
        .map(|i| format!("line {i} of a loop that prints a lot\n"))
        .collect();
    runtime().block_on(async {
        let mut ws = WsClient::connect(&server, &cookie).await;
        ws.send(&request).await;
        // Commands run one at a time, so this returns when the loop is over. Only then does the
        // client start to read.
        server.eval(&cookie, "next", "display 1");
        let response = ws.response(Some(&id)).await;
        assert_eq!(response["result"]["output_truncated"], true);
        let text: String = ws
            .events
            .iter()
            .map(|event| &event["params"])
            .filter(|event| event["kind"] == "output" && event["request_id"] == id)
            .map(|event| event["data"]["text"].as_str().unwrap())
            .collect();
        assert!(
            text == expected,
            "{} of {} bytes",
            text.len(),
            expected.len()
        );
    });
}

#[test]
fn unauthenticated_and_query_token_requests_are_401() {
    let _shared = shared();
    let workspace = tempfile::tempdir().unwrap();
    let server = Server::launch(workspace.path());
    let (host, origin) = (server.host(), server.origin());
    let cookie = server.login();
    let probe = br#"{"jsonrpc":"2.0","id":1,"method":"session.info"}"#;
    let ws_headers = |extra: &[(&'static str, String)]| -> Vec<(&'static str, String)> {
        let mut headers = vec![
            ("Host", host.clone()),
            ("Origin", origin.clone()),
            ("Upgrade", "websocket".to_string()),
            ("Connection", "Upgrade".to_string()),
            ("Sec-WebSocket-Version", "13".to_string()),
            ("Sec-WebSocket-Key", WS_KEY.to_string()),
        ];
        headers.extend_from_slice(extra);
        headers
    };

    // No credentials at all.
    let rpc = http(
        server.addr,
        "POST",
        "/api/rpc",
        &[("Host", host.as_str()), ("Origin", origin.as_str())],
        Some(probe),
    );
    assert_eq!(rpc.status, 401);
    assert!(rpc.header("www-authenticate").is_some());
    assert_eq!(
        http(server.addr, "GET", "/ws", &ws_headers(&[]), None).status,
        401
    );

    // Tokens in query strings never authenticate, and are refused even next to a valid cookie.
    let cookie_header = ("Cookie", format!("rustata_session={cookie}"));
    for target in [
        format!("/ws?token={}", server.token),
        format!("/ws?access_token={}", server.token),
        format!("/ws?x=1&%74oken={}", server.token),
    ] {
        assert_eq!(
            http(server.addr, "GET", &target, &ws_headers(&[]), None).status,
            401,
            "{target}"
        );
        assert_eq!(
            http(
                server.addr,
                "GET",
                &target,
                &ws_headers(std::slice::from_ref(&cookie_header)),
                None
            )
            .status,
            401,
            "{target} with a cookie"
        );
    }
    let query_rpc = http(
        server.addr,
        "POST",
        &format!("/api/rpc?token={}", server.token),
        &[("Host", host.as_str()), ("Origin", origin.as_str())],
        Some(probe),
    );
    assert_eq!(query_rpc.status, 401);
    let query_exchange = http(
        server.addr,
        "POST",
        &format!("/api/auth/session?token={}", server.token),
        &[("Host", host.as_str()), ("Origin", origin.as_str())],
        None,
    );
    assert_eq!(query_exchange.status, 401);
    assert!(query_exchange.header("set-cookie").is_none());

    // Forged or malformed credentials.
    for authorization in [
        "Bearer wrong".to_string(),
        format!("Basic {}", server.token),
        "Bearer".to_string(),
        format!("Bearer {}x", server.token),
    ] {
        let response = http(
            server.addr,
            "POST",
            "/api/rpc",
            &[
                ("Host", host.as_str()),
                ("Authorization", authorization.as_str()),
            ],
            Some(probe),
        );
        assert_eq!(response.status, 401, "{authorization}");
        let exchange = http(
            server.addr,
            "POST",
            "/api/auth/session",
            &[
                ("Host", host.as_str()),
                ("Origin", origin.as_str()),
                ("Authorization", authorization.as_str()),
            ],
            None,
        );
        assert_eq!(exchange.status, 401, "exchange {authorization}");
        assert!(exchange.header("set-cookie").is_none());
    }
    let wrong_json = http(
        server.addr,
        "POST",
        "/api/auth/session",
        &[("Host", host.as_str()), ("Origin", origin.as_str())],
        Some(br#"{"token":"nope"}"#),
    );
    assert_eq!(wrong_json.status, 401);
    assert_eq!(
        http(
            server.addr,
            "POST",
            "/api/auth/session",
            &[("Host", host.as_str()), ("Origin", origin.as_str())],
            None
        )
        .status,
        401,
        "an empty exchange"
    );
}

#[test]
fn host_and_origin_are_enforced_and_static_assets_need_neither_credentials_nor_origin() {
    let _shared = shared();
    let workspace = tempfile::tempdir().unwrap();
    let server = Server::launch(workspace.path());
    let (host, origin) = (server.host(), server.origin());
    let cookie = server.login();
    let probe = br#"{"jsonrpc":"2.0","id":1,"method":"session.info"}"#;
    let bearer = format!("Bearer {}", server.token);
    let port = server.addr.port();

    // Top-level navigation and assets: valid Host, no Origin, no credentials.
    for (path, content_type) in [
        ("/", "text/html"),
        ("/index.html", "text/html"),
        ("/assets/app.js", "text/javascript"),
        ("/assets/style.css", "text/css"),
        ("/favicon.svg", "image/svg+xml"),
        ("/assets/font.woff2", "font/woff2"),
        ("/?token=bootstrap-link-is-scrubbed-by-the-ui", "text/html"),
    ] {
        let response = http(server.addr, "GET", path, &[("Host", host.as_str())], None);
        assert_eq!(response.status, 200, "{path}");
        assert!(
            response
                .header("content-type")
                .is_some_and(|value| value.starts_with(content_type)),
            "{path}: {:?}",
            response.header("content-type")
        );
        assert_eq!(response.header("x-content-type-options"), Some("nosniff"));
        assert!(
            response
                .header("content-security-policy")
                .is_some_and(|csp| csp.contains("frame-ancestors 'none'"))
        );
    }
    let index = http(server.addr, "GET", "/", &[("Host", host.as_str())], None);
    assert!(index.text().contains("Rustata test UI"));
    for alias in [format!("localhost:{port}"), format!("LOCALHOST:{port}")] {
        assert_eq!(
            http(server.addr, "GET", "/", &[("Host", alias.as_str())], None).status,
            200,
            "{alias}"
        );
    }
    let head = http(server.addr, "HEAD", "/", &[("Host", host.as_str())], None);
    assert_eq!(head.status, 200);

    // Asset paths cannot leave the assets directory (traversal, encoded traversal, symlinks).
    for path in [
        "/../secret.txt",
        "/assets/../../secret.txt",
        "/%2e%2e/secret.txt",
        "/assets/%2e%2e%2f%2e%2e%2fsecret.txt",
        "/assets/escape.js",
        "/assets/",
        "/missing.js",
        "/.hidden",
    ] {
        let response = http(server.addr, "GET", path, &[("Host", host.as_str())], None);
        assert_eq!(response.status, 404, "{path}");
        assert!(!response.text().contains("never served"), "{path}");
    }
    let post_static = http(
        server.addr,
        "POST",
        "/",
        &[("Host", host.as_str())],
        Some(b"x"),
    );
    assert_eq!(post_static.status, 405);

    // A bad, missing, repeated or mismatched Host is refused on EVERY route, before anything else.
    let other_port = format!("127.0.0.1:{}", port ^ 1);
    for bad_host in [
        Some("evil.example"),
        Some("evil.example:80"),
        Some(other_port.as_str()),
        Some("127.0.0.1"),
        Some("127.0.0.1.nip.io"),
        None,
    ] {
        let mut headers: Vec<(&str, &str)> = vec![("Origin", origin.as_str())];
        if let Some(bad_host) = bad_host {
            headers.push(("Host", bad_host));
        }
        for (method, path) in [
            ("GET", "/"),
            ("GET", "/assets/app.js"),
            ("GET", "/missing"),
            ("POST", "/api/auth/session"),
            ("POST", "/api/rpc"),
            ("GET", "/ws"),
        ] {
            let mut headers = headers.clone();
            headers.push(("Authorization", bearer.as_str()));
            let response = http(server.addr, method, path, &headers, None);
            assert_eq!(
                response.status, 403,
                "{method} {path} with Host {bad_host:?}"
            );
            assert!(response.header("set-cookie").is_none());
        }
    }
    let doubled = http(
        server.addr,
        "GET",
        "/",
        &[("Host", host.as_str()), ("Host", "evil.example")],
        None,
    );
    assert_eq!(doubled.status, 403, "repeated Host");
    let absolute = http(
        server.addr,
        "GET",
        "http://evil.example/",
        &[("Host", host.as_str())],
        None,
    );
    assert_eq!(
        absolute.status, 403,
        "absolute-form target naming another host"
    );

    // Disallowed origins: 403 on the exchange, RPC and WebSocket, even with valid credentials.
    let cookie_value = format!("rustata_session={cookie}");
    for bad_origin in [
        format!("http://127.0.0.1:{}", port ^ 1),
        format!("http://localhost:{}", port ^ 1),
        "https://evil.example".to_string(),
        "null".to_string(),
        format!("https://127.0.0.1:{port}"),
    ] {
        let exchange = http(
            server.addr,
            "POST",
            "/api/auth/session",
            &[
                ("Host", host.as_str()),
                ("Origin", bad_origin.as_str()),
                ("Authorization", bearer.as_str()),
            ],
            None,
        );
        assert_eq!(exchange.status, 403, "exchange from {bad_origin}");
        assert!(exchange.header("set-cookie").is_none());
        let rpc = http(
            server.addr,
            "POST",
            "/api/rpc",
            &[
                ("Host", host.as_str()),
                ("Origin", bad_origin.as_str()),
                ("Cookie", cookie_value.as_str()),
            ],
            Some(probe),
        );
        assert_eq!(rpc.status, 403, "rpc from {bad_origin}");
        let ws = runtime().block_on(ws_connect(
            server.addr,
            "/ws",
            &[
                ("Host", host.clone()),
                ("Origin", bad_origin.clone()),
                ("Cookie", cookie_value.clone()),
            ],
        ));
        assert_eq!(ws.err(), Some(403), "ws from {bad_origin}");
    }
    // Cookie-authenticated requests must carry an Origin; bearer ones may omit it.
    let ws_without_origin = runtime().block_on(ws_connect(
        server.addr,
        "/ws",
        &[("Host", host.clone()), ("Cookie", cookie_value.clone())],
    ));
    assert_eq!(ws_without_origin.err(), Some(403));
    let ws_bearer = runtime().block_on(ws_connect(
        server.addr,
        "/ws",
        &[("Host", host.clone()), ("Authorization", bearer.clone())],
    ));
    assert!(ws_bearer.is_ok(), "bearer websocket without Origin");
    // The server's own loopback aliases are allowed origins.
    for alias in [
        format!("http://localhost:{port}"),
        format!("http://[::1]:{port}"),
    ] {
        let rpc = http(
            server.addr,
            "POST",
            "/api/rpc",
            &[
                ("Host", host.as_str()),
                ("Origin", alias.as_str()),
                ("Cookie", cookie_value.as_str()),
            ],
            Some(probe),
        );
        assert_eq!(rpc.status, 200, "{alias}");
    }
}

/// Assets are compressed for clients that accept gzip, revalidated by `ETag`, and kept for good
/// only when their name contains a hash of the content. Nothing else about them changes.
#[test]
fn static_assets_are_compressed_and_sent_again_only_after_a_change() {
    let _shared = shared();
    let workspace = tempfile::tempdir().unwrap();
    let server = Server::launch(workspace.path());
    let host = server.host();
    let script = "export const line = \"the same text again and again\";\n".repeat(400);
    let hashed = server._assets.dir().join("assets/index-D-dOO396.js");
    std::fs::write(&hashed, &script).unwrap();
    let request = |method: &str, path: &str, extra: &[(&str, &str)]| {
        let mut headers = vec![("Host", host.as_str())];
        headers.extend_from_slice(extra);
        http(server.addr, method, path, &headers, None)
    };
    let gzip = ("Accept-Encoding", "gzip, deflate, br");
    let assert_secured = |response: &HttpResponse| {
        assert_eq!(response.header("x-content-type-options"), Some("nosniff"));
        assert_eq!(response.header("x-frame-options"), Some("DENY"));
        assert!(response.header("content-security-policy").is_some());
    };

    let path = "/assets/index-D-dOO396.js";
    let packed = request("GET", path, &[gzip]);
    assert_eq!(packed.status, 200);
    assert_eq!(packed.header("content-encoding"), Some("gzip"));
    assert_eq!(packed.header("vary"), Some("Accept-Encoding"));
    assert_eq!(
        packed.header("content-type"),
        Some("text/javascript; charset=utf-8")
    );
    assert_eq!(
        packed.header("cache-control"),
        Some("public, max-age=31536000, immutable")
    );
    assert_secured(&packed);
    assert!(packed.body.len() * 10 < script.len());
    let mut unpacked = String::new();
    flate2::read::GzDecoder::new(packed.body.as_slice())
        .read_to_string(&mut unpacked)
        .unwrap();
    assert_eq!(unpacked, script);

    let head = request("HEAD", path, &[gzip]);
    assert_eq!(head.status, 200);
    for name in ["content-encoding", "content-length", "etag", "vary"] {
        assert_eq!(head.header(name), packed.header(name), "{name}");
        assert!(head.header(name).is_some(), "{name}");
    }

    for refused in [&[][..], &[("Accept-Encoding", "gzip;q=0")]] {
        let plain = request("GET", path, refused);
        assert_eq!(plain.header("content-encoding"), None);
        assert_eq!(plain.header("vary"), Some("Accept-Encoding"));
        assert_eq!(plain.header("etag"), packed.header("etag"));
        assert_eq!(plain.text(), script);
    }

    let index = request("GET", "/", &[]);
    assert_eq!(index.header("cache-control"), Some("no-cache"));
    let etag = index.header("etag").unwrap().to_string();
    for (method, path, etag) in [
        ("GET", "/", etag.as_str()),
        ("HEAD", "/index.html", etag.as_str()),
        ("GET", path, packed.header("etag").unwrap()),
    ] {
        let unchanged = request(method, path, &[gzip, ("If-None-Match", etag)]);
        assert_eq!(unchanged.status, 304, "{method} {path}");
        assert_eq!(unchanged.header("etag"), Some(etag));
        assert!(unchanged.body.is_empty());
        assert_secured(&unchanged);
    }

    // A changed file is sent, whatever the client has.
    let page = server._assets.dir().join("index.html");
    let changed = std::fs::read_to_string(&page)
        .unwrap()
        .replace("Rustata test UI", "Rustata next UI");
    std::fs::write(&page, &changed).unwrap();
    let next = request("GET", "/", &[("If-None-Match", &etag)]);
    assert_eq!((next.status, next.text()), (200, changed));
    assert_ne!(next.header("etag"), Some(etag.as_str()));

    // Names without a content hash are asked for again; fonts are compressed already.
    for (path, vary) in [
        ("/assets/app.js", Some("Accept-Encoding")),
        ("/assets/font.woff2", None),
    ] {
        let response = request("GET", path, &[gzip]);
        assert_eq!(response.header("cache-control"), Some("no-cache"), "{path}");
        assert_eq!(response.header("content-encoding"), None, "{path}");
        assert_eq!(response.header("vary"), vary, "{path}");
        assert!(response.header("etag").is_some(), "{path}");
    }

    // The conditional headers open nothing: wrong paths, methods and hosts answer as before.
    let any = [gzip, ("If-None-Match", "*")];
    for path in [
        "/missing-D-dOO396.js",
        "/assets/escape.js",
        "/../secret.txt",
    ] {
        let missing = request("GET", path, &any);
        assert_eq!(missing.status, 404, "{path}");
        assert_eq!(missing.header("cache-control"), Some("no-store"), "{path}");
        assert_eq!(missing.header("etag"), None, "{path}");
    }
    assert_eq!(request("DELETE", "/", &any).status, 405);
    let evil = [("Host", "evil.example"), any[0], any[1]];
    assert_eq!(http(server.addr, "GET", "/", &evil, None).status, 403);
}

// ------------------------------------------------------------------------------------------------
// startup policy
// ------------------------------------------------------------------------------------------------

/// Run `rustata-cli` to completion (failing the test if it is still running after 30 s).
fn run_to_exit(args: &[&str], cwd: &Path) -> (i32, String, String) {
    let home = tempfile::tempdir().unwrap();
    let mut child = Command::new(cli_bin())
        .args(args)
        .current_dir(cwd)
        .env("HOME", home.path())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            let mut stdout = String::new();
            let mut stderr = String::new();
            child
                .stdout
                .take()
                .unwrap()
                .read_to_string(&mut stdout)
                .unwrap();
            child
                .stderr
                .take()
                .unwrap()
                .read_to_string(&mut stderr)
                .unwrap();
            return (status.code().unwrap_or(-1), stdout, stderr);
        }
        if Instant::now() > deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("rustata-cli {args:?} kept running: it must fail fast");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn non_loopback_bind_requires_remote_opt_in_explicit_token_and_allowed_origin() {
    let _shared = shared();
    let workspace = tempfile::tempdir().unwrap();
    let assets = Assets::new();
    let ws = workspace.path().to_str().unwrap().to_string();
    let assets_dir = assets.dir().to_str().unwrap().to_string();
    let token = "t".repeat(48);
    let base = [
        "serve",
        "--bind",
        "0.0.0.0:0",
        "--assets-dir",
        assets_dir.as_str(),
        "--workspace-root",
        ws.as_str(),
    ];
    for (extra, missing) in [
        (vec![], "--allow-remote"),
        (
            vec![
                "--allow-remote",
                "--allowed-origin",
                "https://hpc.example.org",
            ],
            "--auth-token or --token-file",
        ),
        (
            vec![
                "--auth-token",
                token.as_str(),
                "--allowed-origin",
                "https://hpc.example.org",
            ],
            "--allow-remote",
        ),
        (vec!["--auth-token", token.as_str()], "--allowed-origin"),
    ] {
        let args: Vec<&str> = base.iter().copied().chain(extra.iter().copied()).collect();
        let (code, _, stderr) = run_to_exit(&args, workspace.path());
        assert_ne!(code, 0, "{extra:?}");
        assert!(
            stderr.contains("refusing to listen on non-loopback address"),
            "{stderr}"
        );
        assert!(stderr.contains(missing), "{extra:?}: {stderr}");
    }
    // `--allow-remote` alone is a usage error (it requires an origin).
    let (code, _, _) = run_to_exit(
        &["serve", "--bind", "0.0.0.0:0", "--allow-remote"],
        workspace.path(),
    );
    assert_eq!(code, 2);
    // A LAN address is just as non-loopback as the wildcard.
    let (code, _, stderr) = run_to_exit(
        &[
            "serve",
            "--bind",
            "192.0.2.10:0",
            "--assets-dir",
            assets_dir.as_str(),
        ],
        workspace.path(),
    );
    assert_ne!(code, 0);
    assert!(stderr.contains("refusing to listen"), "{stderr}");
    // Explicit tokens must be strong.
    let (code, _, stderr) = run_to_exit(
        &[
            "serve",
            "--bind",
            "0.0.0.0:0",
            "--allow-remote",
            "--auth-token",
            "short",
            "--allowed-origin",
            "https://hpc.example.org",
            "--assets-dir",
            assets_dir.as_str(),
            "--workspace-root",
            ws.as_str(),
        ],
        workspace.path(),
    );
    assert_ne!(code, 0);
    assert!(stderr.contains("too short"), "{stderr}");
    // Invalid allowed origins are refused.
    let (code, _, stderr) = run_to_exit(
        &[
            "serve",
            "--allowed-origin",
            "https://hpc.example.org/path",
            "--assets-dir",
            assets_dir.as_str(),
        ],
        workspace.path(),
    );
    assert_ne!(code, 0);
    assert!(stderr.contains("is not an origin"), "{stderr}");

    // With all three, the wildcard bind serves: loopback Hosts and the allowed origin's host.
    let server = Server::launch_with(
        workspace.path(),
        Launch {
            bind: Some("0.0.0.0:0"),
            extra: vec![
                "--allow-remote".to_string(),
                "--allowed-origin".to_string(),
                "https://hpc.example.org".to_string(),
            ],
            token: Some(token.clone()),
        },
    );
    assert!(
        server
            .stderr()
            .contains("allowed origins https://hpc.example.org")
    );
    assert!(
        !server.stderr().contains(&token),
        "an explicit token is never echoed"
    );
    let loopback = SocketAddr::from(([127, 0, 0, 1], server.addr.port()));
    let loopback_host = loopback.to_string();
    let bearer = format!("Bearer {token}");
    for host in [
        loopback_host.as_str(),
        "hpc.example.org",
        "HPC.example.org:443",
    ] {
        assert_eq!(
            http(loopback, "GET", "/", &[("Host", host)], None).status,
            200,
            "{host}"
        );
    }
    for host in [
        "evil.example",
        "hpc.example.org:80",
        "hpc.example.org.evil.example",
    ] {
        assert_eq!(
            http(loopback, "GET", "/", &[("Host", host)], None).status,
            403,
            "{host}"
        );
    }
    let probe = br#"{"jsonrpc":"2.0","id":1,"method":"session.info"}"#;
    let remote_rpc = http(
        loopback,
        "POST",
        "/api/rpc",
        &[
            ("Host", "hpc.example.org"),
            ("Origin", "https://hpc.example.org"),
            ("Authorization", bearer.as_str()),
        ],
        Some(probe),
    );
    assert_eq!(remote_rpc.status, 200, "{}", remote_rpc.text());
    let foreign = http(
        loopback,
        "POST",
        "/api/rpc",
        &[
            ("Host", "hpc.example.org"),
            ("Origin", "https://evil.example"),
            ("Authorization", bearer.as_str()),
        ],
        Some(probe),
    );
    assert_eq!(foreign.status, 403);
}

#[test]
fn missing_ui_assets_or_workspace_root_fail_fast() {
    let _shared = shared();
    let cwd = tempfile::tempdir().unwrap();
    let empty_assets = tempfile::tempdir().unwrap();
    let assets = Assets::new();
    let assets_dir = assets.dir().to_str().unwrap().to_string();

    // No --assets-dir: only `<exe dir>/../share/rustata/ui/index.html` is considered (never the
    // working directory, even when it holds an index.html).
    std::fs::write(cwd.path().join("index.html"), "<!doctype html>").unwrap();
    std::fs::create_dir_all(cwd.path().join("ui/dist")).unwrap();
    std::fs::write(cwd.path().join("ui/dist/index.html"), "<!doctype html>").unwrap();
    let installed = Path::new(cli_bin())
        .parent()
        .unwrap()
        .join("../share/rustata/ui/index.html");
    if !installed.exists() {
        let (code, stdout, stderr) = run_to_exit(&["serve"], cwd.path());
        assert_ne!(code, 0);
        assert!(stdout.is_empty(), "nothing is announced: {stdout}");
        assert!(stderr.contains("workbench UI not found"), "{stderr}");
        assert!(stderr.contains("index.html"), "{stderr}");
        let (code, stdout, _) = run_to_exit(&["--json", "serve"], cwd.path());
        assert_ne!(code, 0);
        let envelope: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(envelope["ok"], false);
        assert_eq!(envelope["operation"], "serve");
        assert_eq!(envelope["rc"], 601);
    }

    // --assets-dir without index.html, missing, or with an index.html symlinked out of it.
    let empty = empty_assets.path().to_str().unwrap().to_string();
    let missing_dir = cwd.path().join("nope").to_str().unwrap().to_string();
    let escaping = tempfile::tempdir().unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(
        cwd.path().join("index.html"),
        escaping.path().join("index.html"),
    )
    .unwrap();
    let escaping_dir = escaping.path().to_str().unwrap().to_string();
    for dir in [&empty, &missing_dir, &escaping_dir] {
        let (code, stdout, stderr) =
            run_to_exit(&["serve", "--assets-dir", dir.as_str()], cwd.path());
        assert_ne!(code, 0, "{dir}");
        assert!(stdout.is_empty());
        assert!(stderr.contains("index.html"), "{dir}: {stderr}");
    }

    // A missing or non-directory workspace root.
    let file = cwd.path().join("file.txt");
    std::fs::write(&file, "x").unwrap();
    for root in [cwd.path().join("absent"), file] {
        let root = root.to_str().unwrap().to_string();
        let (code, _, stderr) = run_to_exit(
            &[
                "serve",
                "--assets-dir",
                assets_dir.as_str(),
                "--workspace-root",
                root.as_str(),
            ],
            cwd.path(),
        );
        assert_ne!(code, 0, "{root}");
        assert!(stderr.contains("workspace root"), "{stderr}");
    }
}

#[test]
fn default_workspace_root_is_the_canonical_startup_directory_and_token_files_are_private() {
    let _shared = shared();
    let cwd = tempfile::tempdir().unwrap();
    let assets = Assets::new();
    let token_dir = tempfile::tempdir().unwrap();
    let token_path = token_dir.path().join("serve.token");
    let mut child = Command::new(cli_bin())
        .args(["--json", "serve", "--assets-dir"])
        .arg(assets.dir())
        .arg("--token-file")
        .arg(&token_path)
        .current_dir(cwd.path())
        .env("HOME", cwd.path())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut line = String::new();
    BufReader::new(child.stdout.take().unwrap())
        .read_line(&mut line)
        .unwrap();
    let _ = child.kill();
    let _ = child.wait();
    let announced: Value = serde_json::from_str(&line).unwrap();
    assert_eq!(announced["ok"], true);
    let payload = &announced["payload"];
    assert_eq!(
        payload["workspace_root"],
        canonical(cwd.path()).display().to_string()
    );
    assert_eq!(payload["token_source"], "file");
    assert!(
        payload["url"]
            .as_str()
            .unwrap()
            .starts_with("http://127.0.0.1:")
    );
    let token = std::fs::read_to_string(&token_path).unwrap();
    assert_eq!(token.trim().len(), 64);
    assert!(
        !line.contains(token.trim()),
        "the token never reaches stdout"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&token_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }
}

// ------------------------------------------------------------------------------------------------
// size caps
// ------------------------------------------------------------------------------------------------

#[test]
fn bodies_over_one_mib_are_413_and_websocket_messages_over_one_mib_close_1009() {
    let _shared = shared();
    let workspace = tempfile::tempdir().unwrap();
    let server = Server::launch(workspace.path());
    let cookie = server.login();
    let headers = server.cookie_headers(&cookie);

    // Exactly at the limit: accepted and executed.
    let exact = padded_request(auth::MAX_RPC_BODY_BYTES);
    let response = http(server.addr, "POST", "/api/rpc", &headers, Some(&exact));
    assert_eq!(response.status, 200);
    assert_eq!(response.json()["result"]["rc"], 0);
    // One byte over, and far over (refused without reading the whole body).
    for size in [auth::MAX_RPC_BODY_BYTES + 1, 3 * auth::MAX_RPC_BODY_BYTES] {
        let response = http(
            server.addr,
            "POST",
            "/api/rpc",
            &headers,
            Some(&padded_request(size)),
        );
        assert_eq!(response.status, 413, "{size} bytes");
        assert_eq!(response.json()["error"]["status"], 413);
    }
    // The exchange endpoint shares the cap.
    let oversized_exchange = http(
        server.addr,
        "POST",
        "/api/auth/session",
        &[("Host", server.host()), ("Origin", server.origin())],
        Some(&padded_request(auth::MAX_RPC_BODY_BYTES + 1)),
    );
    assert_eq!(oversized_exchange.status, 413);
    // The server keeps serving.
    assert_eq!(server.eval(&cookie, "after", "display 1")["rc"], 0);

    runtime().block_on(async {
        // Exactly at the limit over the WebSocket: executed.
        let mut ws = WsClient::connect(&server, &cookie).await;
        let exact = String::from_utf8(padded_request(auth::MAX_WS_MESSAGE_BYTES)).unwrap();
        ws.send_text(exact).await;
        let response = ws.response(Some(&json!("pad"))).await;
        assert_eq!(response["result"]["rc"], 0);
        // One byte over, text and binary, and far over: close 1009.
        for (size, binary) in [
            (auth::MAX_WS_MESSAGE_BYTES + 1, false),
            (auth::MAX_WS_MESSAGE_BYTES + 1, true),
            (3 * auth::MAX_WS_MESSAGE_BYTES, false),
        ] {
            let mut ws = WsClient::connect(&server, &cookie).await;
            let payload = padded_request(size);
            let message = if binary {
                tungstenite::Message::binary(payload)
            } else {
                tungstenite::Message::text(String::from_utf8(payload).unwrap())
            };
            // The server's decoder refuses the frame at its header (it never buffers more than
            // 1 MiB), so the rest of the send may be cut off; the 1009 close is queued first.
            let _ = ws.socket.send(message).await;
            assert_eq!(
                ws.close_code().await,
                Some(auth::WS_CLOSE_MESSAGE_TOO_BIG),
                "{size} bytes (binary: {binary})"
            );
        }
        // A fragmented message whose frames are each under the limit but whose total is over it
        // is refused once the reassembled message would pass 1 MiB.
        let mut ws = WsClient::connect(&server, &cookie).await;
        let half = vec![b'x'; auth::MAX_WS_MESSAGE_BYTES / 2 + 1];
        let first = tungstenite::protocol::frame::Frame::message(
            half.clone(),
            tungstenite::protocol::frame::coding::OpCode::Data(
                tungstenite::protocol::frame::coding::Data::Text,
            ),
            false,
        );
        let second = tungstenite::protocol::frame::Frame::message(
            half,
            tungstenite::protocol::frame::coding::OpCode::Data(
                tungstenite::protocol::frame::coding::Data::Continue,
            ),
            true,
        );
        let _ = ws.socket.send(tungstenite::Message::Frame(first)).await;
        let _ = ws.socket.send(tungstenite::Message::Frame(second)).await;
        assert_eq!(
            ws.close_code().await,
            Some(auth::WS_CLOSE_MESSAGE_TOO_BIG),
            "fragmented message over 1 MiB"
        );
    });
    assert_eq!(server.eval(&cookie, "still", "display 2")["rc"], 0);
}

#[test]
fn every_api_route_caps_bodies_even_with_a_bearer_header() {
    let _shared = shared();
    let workspace = tempfile::tempdir().unwrap();
    let server = Server::launch(workspace.path());
    let bearer = format!("Bearer {}", server.token);
    let oversized = padded_request(auth::MAX_RPC_BODY_BYTES + 1);
    // The bearer-header token exchange never reads its body, yet an oversized one is `413`.
    for (method, path) in [
        ("POST", auth::AUTH_SESSION_PATH),
        ("DELETE", auth::AUTH_SESSION_PATH),
        ("POST", auth::RPC_PATH),
    ] {
        let response = http(
            server.addr,
            method,
            path,
            &[
                ("Host", server.host()),
                ("Origin", server.origin()),
                ("Authorization", bearer.clone()),
            ],
            Some(&oversized),
        );
        assert_eq!(response.status, 413, "{method} {path}");
        assert!(
            session_cookie(&response).is_none(),
            "{method} {path} minted a cookie"
        );
        let huge = http(
            server.addr,
            method,
            path,
            &[
                ("Host", server.host()),
                ("Authorization", bearer.clone()),
                ("Content-Length", "1073741824".to_string()),
            ],
            None,
        );
        assert_eq!(huge.status, 413, "{method} {path}: declared 1 GiB");
    }
    // At the limit the bearer exchange still works.
    let exact = vec![b' '; auth::MAX_RPC_BODY_BYTES];
    let response = http(
        server.addr,
        "POST",
        auth::AUTH_SESSION_PATH,
        &[
            ("Host", server.host()),
            ("Origin", server.origin()),
            ("Authorization", bearer),
        ],
        Some(&exact),
    );
    assert_eq!(response.status, 200);
    assert!(session_cookie(&response).is_some());
}

// ------------------------------------------------------------------------------------------------
// revocation
// ------------------------------------------------------------------------------------------------

/// Read frames until the server closes the socket (`IO_TIMEOUT` at most): the event frames
/// received, the close code, and how long it took.
async fn drain_until_close(ws: &mut WsClient) -> (Vec<Value>, Option<u16>, Duration) {
    let started = Instant::now();
    let mut events = Vec::new();
    loop {
        match ws.next_frame().await {
            Ok(frame) => {
                if frame["method"] == "event" {
                    events.push(frame);
                }
            }
            Err(code) => return (events, code, started.elapsed()),
        }
    }
}

#[test]
fn revoked_and_evicted_websocket_sessions_receive_no_new_output_and_close_promptly() {
    let _shared = shared();
    let workspace = tempfile::tempdir().unwrap();
    let server = Server::launch(workspace.path());
    let cookie_a = server.login();
    let cookie_b = server.login();
    runtime().block_on(async {
        // Client A subscribes and sees its own events.
        let mut ws_a = WsClient::connect(&server, &cookie_a).await;
        let first = ws_a
            .call(&json!({
                "jsonrpc": "2.0", "id": "a1", "method": "session.eval",
                "params": { "code": "display \"before-logout\"" }
            }))
            .await;
        assert_eq!(first["result"]["rc"], 0, "{first}");
        assert!(
            ws_a.events
                .iter()
                .any(|event| event.to_string().contains("before-logout")),
            "A is subscribed: {:?}",
            ws_a.events
        );

        // A logs out; B (still valid) keeps producing output.
        let logout = http(
            server.addr,
            "DELETE",
            auth::AUTH_SESSION_PATH,
            &server.cookie_headers(&cookie_a),
            None,
        );
        assert_eq!(logout.status, 200);
        for id in ["b1", "b2", "b3"] {
            let result = server.eval(&cookie_b, id, "display \"after-logout\"");
            assert_eq!(result["rc"], 0, "{result}");
        }
        let (events, code, elapsed) = drain_until_close(&mut ws_a).await;
        assert!(
            events.is_empty(),
            "a revoked session received new output: {events:?}"
        );
        assert_eq!(code, Some(1008));
        assert!(
            elapsed < Duration::from_secs(10),
            "closed only after {elapsed:?}"
        );
        // The revoked cookie can no longer reconnect.
        let refused = ws_connect(
            server.addr,
            auth::WS_PATH,
            &[
                ("Host", server.host()),
                ("Origin", server.origin()),
                (
                    "Cookie",
                    format!("{}={cookie_a}", auth::SESSION_COOKIE_NAME),
                ),
            ],
        )
        .await;
        assert_eq!(refused.err(), Some(401));
    });

    // Eviction: the oldest session is evicted once the cap is exceeded.
    let workspace = tempfile::tempdir().unwrap();
    let server = Server::launch(workspace.path());
    let cookie_c = server.login();
    runtime().block_on(async {
        let mut ws_c = WsClient::connect(&server, &cookie_c).await;
        let ready = ws_c
            .call(&json!({
                "jsonrpc": "2.0", "id": "c1", "method": "session.eval",
                "params": { "code": "display 1" }
            }))
            .await;
        assert_eq!(ready["result"]["rc"], 0, "{ready}");
        let mut newest = String::new();
        for _ in 0..64 {
            newest = server.login();
        }
        for id in ["n1", "n2"] {
            let result = server.eval(&newest, id, "display \"after-eviction\"");
            assert_eq!(result["rc"], 0, "{result}");
        }
        let (events, code, elapsed) = drain_until_close(&mut ws_c).await;
        assert!(
            events.is_empty(),
            "an evicted session received new output: {events:?}"
        );
        assert_eq!(code, Some(1008));
        assert!(
            elapsed < Duration::from_secs(10),
            "closed only after {elapsed:?}"
        );
    });
}

// ------------------------------------------------------------------------------------------------
// static asset confinement
// ------------------------------------------------------------------------------------------------

#[cfg(unix)]
#[test]
fn static_assets_are_never_served_through_a_directory_or_file_swapped_for_an_outside_link() {
    let _shared = shared();
    let workspace = tempfile::tempdir().unwrap();
    let server = Server::launch(workspace.path());
    let ui = server._assets.dir();
    let outside = tempfile::tempdir().unwrap();
    std::fs::create_dir(ui.join("chunks")).unwrap();
    std::fs::write(ui.join("chunks/app.js"), "export const inside = 1;\n").unwrap();
    std::fs::write(ui.join("leaf.js"), "export const leaf = 1;\n").unwrap();
    std::fs::write(outside.path().join("app.js"), "export const leaked = 1;\n").unwrap();
    let get = |path: &str| http(server.addr, "GET", path, &[("Host", server.host())], None);

    let inside = get("/chunks/app.js");
    assert_eq!(inside.status, 200);
    assert!(inside.text().contains("inside"));
    assert_eq!(get("/leaf.js").status, 200);

    // The served directory is swapped for a link to an outside directory holding the same name.
    std::fs::rename(ui.join("chunks"), ui.join("chunks-moved")).unwrap();
    std::os::unix::fs::symlink(outside.path(), ui.join("chunks")).unwrap();
    let swapped = get("/chunks/app.js");
    assert_eq!(swapped.status, 404);
    assert!(!swapped.text().contains("leaked"));
    // The served file is swapped for a link to an outside file.
    std::fs::remove_file(ui.join("leaf.js")).unwrap();
    std::os::unix::fs::symlink(outside.path().join("app.js"), ui.join("leaf.js")).unwrap();
    let leaf = get("/leaf.js");
    assert_eq!(leaf.status, 404);
    assert!(!leaf.text().contains("leaked"));
    // Links that stay inside the assets directory still serve.
    std::os::unix::fs::symlink(ui.join("chunks-moved"), ui.join("alias")).unwrap();
    let alias = get("/alias/app.js");
    assert_eq!(alias.status, 200);
    assert!(alias.text().contains("inside"));
}

// ------------------------------------------------------------------------------------------------
// workspace confinement
// ------------------------------------------------------------------------------------------------

#[test]
fn files_methods_and_evaluated_commands_share_workspace_confinement() {
    let _shared = shared();
    let workspace = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let outside_dir = canonical(outside.path());
    std::fs::create_dir_all(workspace.path().join("sub")).unwrap();
    std::fs::write(outside_dir.join("secret.do"), "display \"secret\"\n").unwrap();
    std::fs::write(outside_dir.join("data.csv"), "x\n1\n").unwrap();
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&outside_dir, workspace.path().join("link_out")).unwrap();
        std::os::unix::fs::symlink(
            outside_dir.join("secret.do"),
            workspace.path().join("escape.do"),
        )
        .unwrap();
    }
    let server = Server::launch(workspace.path());
    let cookie = server.login();
    let setup = server.eval(
        &cookie,
        "setup",
        "quietly {\nset obs 3\ngenerate x = _n\ngenerate y = 2*x\nsave sub/base\n}",
    );
    assert_eq!(setup["rc"], 0, "{setup}");
    // A dataset outside the workspace to try to read (written there directly by the test).
    std::fs::copy(
        server.workspace.join("sub/base.dta"),
        outside_dir.join("outside.dta"),
    )
    .unwrap();
    let before: Vec<_> = std::fs::read_dir(&outside_dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    let out = outside_dir.display().to_string();

    // A valid confined write through files.save_dta. (It runs before any failing command: the
    // protocol's files.save_dta / files.open_dta currently report a stale `_rc` left by an
    // earlier uncaught error as their own failure.)
    let saved = server.rpc(
        &cookie,
        &json!({ "jsonrpc": "2.0", "id": "save", "method": "files.save_dta", "params": { "path": "sub/rpc_out" } }),
    );
    assert_eq!(saved["result"]["path"], "sub/rpc_out.dta", "{saved}");
    assert!(server.workspace.join("sub/rpc_out.dta").is_file());

    // files.* methods.
    for (method, params) in [
        ("files.list", json!({ "dir": ".." })),
        ("files.list", json!({ "dir": "link_out" })),
        ("files.read_do", json!({ "path": "../secret.do" })),
        ("files.read_do", json!({ "path": "escape.do" })),
        (
            "files.read_do",
            json!({ "path": format!("{out}/secret.do") }),
        ),
        (
            "files.write_do",
            json!({ "path": "../new.do", "content": "x" }),
        ),
        (
            "files.write_do",
            json!({ "path": "link_out/new.do", "content": "x" }),
        ),
        ("files.open_dta", json!({ "path": "../outside.dta" })),
        ("files.open_dta", json!({ "path": "link_out/outside.dta" })),
        ("files.save_dta", json!({ "path": "../escape.dta" })),
        ("files.save_dta", json!({ "path": "link_out/evil.dta" })),
    ] {
        let response = server.rpc(
            &cookie,
            &json!({ "jsonrpc": "2.0", "id": method, "method": method, "params": params }),
        );
        assert_eq!(
            response["error"]["code"],
            rustata_protocol::codes::WORKSPACE_DENIED,
            "{method} {params}: {response}"
        );
    }

    // Evaluated Stata commands: identical confinement (r(603) "workspace root violation").
    let denied = [
        "use \"../outside.dta\", clear".to_string(),
        "use link_out/outside.dta, clear".to_string(),
        format!("use \"{out}/outside.dta\", clear"),
        "save \"../escape.dta\"".to_string(),
        "save \"link_out/evil.dta\"".to_string(),
        "merge 1:1 x using \"../outside.dta\"".to_string(),
        "merge 1:1 x using link_out/outside.dta".to_string(),
        "append using \"../outside.dta\"".to_string(),
        "append using link_out/outside.dta".to_string(),
        format!("adopath + \"{out}\""),
        "adopath ++ \"..\"".to_string(),
        "adopath + link_out".to_string(),
        "mkdir \"../newdir\"".to_string(),
        "mkdir link_out/newdir".to_string(),
        "erase \"../outside.dta\"".to_string(),
        "erase link_out/outside.dta".to_string(),
        "do \"../secret.do\"".to_string(),
        "do escape.do".to_string(),
        "cd ..".to_string(),
        "cd link_out".to_string(),
        "import delimited using \"../data.csv\", clear".to_string(),
        "export delimited using \"../export.csv\", replace".to_string(),
        "local files : dir \"..\" files \"*\"".to_string(),
        "twoway scatter y x\ngraph export \"../plot.svg\"".to_string(),
        "twoway scatter y x\ngraph export link_out/plot.svg".to_string(),
    ];
    for code in &denied {
        let result = server.eval(&cookie, "denied", code);
        assert_eq!(result["rc"], 603, "{code}: {result}");
        assert!(
            result["error"]["message"]
                .as_str()
                .unwrap()
                .contains("workspace root violation"),
            "{code}: {result}"
        );
    }
    let after: Vec<_> = std::fs::read_dir(&outside_dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(before, after, "nothing outside the workspace changed");

    // Valid outputs inside an authorized subdirectory succeed.
    for code in [
        "save sub/out",
        "use sub/out, clear",
        "merge 1:1 x using sub/base, nogenerate",
        "append using sub/base",
        "mkdir sub/made",
        "adopath + sub",
        "twoway scatter y x, title(\"Confined plot\")\ngraph export sub/plot.svg",
        "erase sub/out.dta",
        "save sub/out",
        "cd sub",
        "cd ..",
    ] {
        let result = server.eval(&cookie, "allowed", code);
        assert_eq!(result["rc"], 0, "{code}: {result}");
    }
    assert!(server.workspace.join("sub/out.dta").is_file());
    assert!(server.workspace.join("sub/made").is_dir());
    let svg = std::fs::read_to_string(server.workspace.join("sub/plot.svg")).unwrap();
    assert!(svg.contains("<svg") && svg.contains("Confined plot"));
}

// ------------------------------------------------------------------------------------------------
// cancellation
// ------------------------------------------------------------------------------------------------

#[test]
fn mid_loop_cancel_over_websocket_and_http_breaks_with_rc_1_and_the_session_continues() {
    let _shared = shared();
    let workspace = tempfile::tempdir().unwrap();
    let server = Server::launch(workspace.path());
    let cookie = server.login();
    assert_eq!(
        server.eval(&cookie, "setup", "quietly {\nset obs 5\ngenerate x = _n\n}")["rc"],
        0
    );
    let cancelled = |response: &Value| {
        let result = &response["result"];
        assert_eq!(result["rc"], 1, "{response}");
        assert_eq!(result["cancelled"], true);
        assert_eq!(result["error"]["rc"], 1);
        assert_eq!(result["error"]["message"], "--Break--");
    };

    runtime().block_on(async {
        let mut ws = WsClient::connect(&server, &cookie).await;
        for (id, code) in [
            ("mata-loop", "mata: while (1) { }"),
            ("stata-loop", "local i = 0\nwhile 1 {\n    local i = `i' + 1\n}"),
        ] {
            ws.send(&json!({ "jsonrpc": "2.0", "id": id, "method": "session.eval", "params": { "code": code } }))
                .await;
            let cancel = json!({ "jsonrpc": "2.0", "id": format!("cancel-{id}"), "method": "session.cancel" });
            ws.cancel_running(&json!(id), Duration::from_millis(400), &cancel)
                .await;
            cancelled(&ws.response(Some(&json!(id))).await);
            let next = ws
                .call(&json!({ "jsonrpc": "2.0", "id": format!("next-{id}"), "method": "session.eval", "params": { "code": "display _N" } }))
                .await;
            assert_eq!(next["result"]["rc"], 0);
            assert_eq!(next["result"]["output"], "5\n");
        }
        // The cancellation was pushed as an event.
        while !ws.events.iter().any(|e| e["params"]["kind"] == "cancelled") {
            let frame = ws.next_frame().await.expect("pushed cancelled event");
            ws.events.push(frame);
        }
    });

    // Over HTTP: the long request on one connection, the cancel on another.
    std::thread::scope(|scope| {
        let running = scope.spawn(|| server.eval(&cookie, "http-loop", "mata: while (1) { }"));
        server.wait_until_running(&cookie, &json!("http-loop"));
        std::thread::sleep(Duration::from_millis(400));
        let cancel = server.rpc(
            &cookie,
            &json!({ "jsonrpc": "2.0", "id": "cancel-http", "method": "session.cancel" }),
        );
        assert_eq!(cancel["result"]["requested"], true, "{cancel}");
        let result = running.join().unwrap();
        cancelled(&json!({ "result": result }));
    });
    let next = server.eval(&cookie, "after-http", "display 1+1");
    assert_eq!(
        (next["rc"].clone(), next["output"].clone()),
        (json!(0), json!("2\n"))
    );
    // Idle cancel is a no-op.
    let idle = server.rpc(
        &cookie,
        &json!({ "jsonrpc": "2.0", "id": "idle", "method": "session.cancel" }),
    );
    assert_eq!(idle["result"]["requested"], false);
}

// ------------------------------------------------------------------------------------------------
// 1M-row viewport benchmark
// ------------------------------------------------------------------------------------------------

const BENCH_ROWS: usize = 1_000_000;
const BENCH_VARS: usize = 10;
const CACHED_META_LIMIT: Duration = Duration::from_millis(20);
const PAGE_LIMIT: Duration = Duration::from_millis(50);

/// Ten numeric columns of every numeric storage type, with system- and extended-missing cells.
fn bench_build_code() -> String {
    let mut code = format!("set obs {BENCH_ROWS}\n");
    for k in 0..BENCH_VARS {
        let storage = ["double", "double", "float", "long", "int"][k % 5];
        let value = format!("mod(_n * {}, 9973) / 7 + {k}", k + 3);
        let value = if matches!(storage, "long" | "int") {
            format!("floor({value})")
        } else {
            value
        };
        code.push_str(&format!(
            "generate {storage} v{k} = cond(mod(_n, {}) == 0, cond(mod(_n, 2) == 0, ., .a), {value})\n",
            101 + k
        ));
    }
    code
}

/// The cost of a call: the smallest of its times, as other processes can only add to them.
fn fastest(samples: &[Duration]) -> Duration {
    *samples.iter().min().expect("at least one sample")
}

/// True while a call has to be timed again: five times at least, then until one time is within
/// `limit`. A call that really costs more than that never gets there.
fn measure_again(samples: &[Duration], limit: Duration) -> bool {
    if samples.len() < 5 {
        return true;
    }
    if samples.len() == 40 || fastest(samples) < limit {
        return false;
    }
    // Let the busy moment pass.
    std::thread::sleep(Duration::from_millis(100));
    true
}

#[test]
fn million_row_viewport_over_live_serve_meets_latency_targets_without_rescans() {
    let _exclusive = EXCLUSIVE.write().unwrap_or_else(PoisonError::into_inner);
    let workspace = tempfile::tempdir().unwrap();
    let server = Server::launch(workspace.path());
    let cookie = server.login();
    let started = Instant::now();
    let built = server.eval(&cookie, "build", &bench_build_code());
    let build_time = started.elapsed();
    assert_eq!(built["rc"], 0, "{built}");
    assert_eq!(
        (built["n_obs"].as_u64(), built["n_vars"].as_u64()),
        (Some(BENCH_ROWS as u64), Some(BENCH_VARS as u64))
    );
    let inspect_builds = |id: &str| {
        server.rpc(
            &cookie,
            &json!({ "jsonrpc": "2.0", "id": id, "method": "session.inspect" }),
        )["result"]["histogram_build_count"]
            .as_u64()
            .unwrap()
    };
    assert_eq!(inspect_builds("inspect-0"), 0, "nothing scanned yet");

    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let url = format!("http://{}/api/rpc", server.addr);
    let runtime = runtime();
    let timed_http = |request: Value| -> (Value, Duration) {
        runtime.block_on(async {
            let started = Instant::now();
            let response = client
                .post(&url)
                .header("Origin", server.origin())
                .header("Cookie", format!("rustata_session={cookie}"))
                .header("Content-Type", "application/json")
                .body(request.to_string())
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), 200);
            let bytes = response.bytes().await.unwrap();
            let elapsed = started.elapsed();
            let value: Value = serde_json::from_slice(&bytes).unwrap();
            assert!(value.get("error").is_none(), "{value}");
            (value["result"].clone(), elapsed)
        })
    };

    // 1. First dataset.meta builds every column summary in one scan.
    let (meta, initial) =
        timed_http(json!({ "jsonrpc": "2.0", "id": 1, "method": "dataset.meta" }));
    assert_eq!(meta["n_obs"], BENCH_ROWS);
    assert_eq!(meta["cached"], false);
    assert_eq!(meta["histogram_build_count"], 1);
    let revision = meta["dataset_revision"].clone();
    for variable in meta["variables"].as_array().unwrap() {
        let summary = &variable["summary"];
        let missing = summary["missing_count"].as_u64().unwrap()
            + summary["extended_missing_count"].as_u64().unwrap();
        assert!(missing > 0, "{}: missing cells counted", variable["name"]);
        assert_eq!(
            summary["non_missing_count"].as_u64().unwrap() + missing,
            BENCH_ROWS as u64
        );
    }

    // 2. Repeated dataset.meta (HTTP): cached, no rescan.
    let mut cached = Vec::new();
    while measure_again(&cached, CACHED_META_LIMIT) {
        let (meta, elapsed) =
            timed_http(json!({ "jsonrpc": "2.0", "id": 10, "method": "dataset.meta" }));
        assert_eq!(meta["cached"], true);
        assert_eq!(meta["histogram_build_count"], 1);
        assert_eq!(meta["dataset_revision"], revision);
        cached.push(elapsed);
    }
    // 3. dataset.page (HTTP) over the largest window at several offsets: no rescan.
    let offsets = [0, 250_000, 500_000, 999_500, BENCH_ROWS - 17];
    let mut pages = Vec::new();
    for offset in offsets {
        let mut samples = Vec::new();
        while measure_again(&samples, PAGE_LIMIT) {
            let (page, elapsed) = timed_http(json!({
                "jsonrpc": "2.0", "id": 20, "method": "dataset.page",
                "params": { "offset": offset, "limit": rustata_protocol::MAX_PAGE_LIMIT }
            }));
            assert_eq!(page["offset"], offset);
            assert_eq!(page["dataset_revision"], revision);
            let rows = page["rows"].as_array().unwrap();
            assert_eq!(
                rows.len(),
                rustata_protocol::MAX_PAGE_LIMIT.min(BENCH_ROWS - offset)
            );
            assert_eq!(rows[0].as_array().unwrap().len(), BENCH_VARS);
            samples.push(elapsed);
        }
        pages.push(fastest(&samples));
    }

    // 4. The same over the WebSocket.
    let (ws_cached, ws_pages) = runtime.block_on(async {
        let mut ws = WsClient::connect(&server, &cookie).await;
        let mut ws_cached = Vec::new();
        while measure_again(&ws_cached, CACHED_META_LIMIT) {
            let started = Instant::now();
            let response = ws
                .call(&json!({ "jsonrpc": "2.0", "id": 30, "method": "dataset.meta" }))
                .await;
            ws_cached.push(started.elapsed());
            assert_eq!(response["result"]["cached"], true);
            assert_eq!(response["result"]["histogram_build_count"], 1);
        }
        let mut ws_pages = Vec::new();
        for offset in offsets {
            let mut samples = Vec::new();
            while measure_again(&samples, PAGE_LIMIT) {
                let started = Instant::now();
                let response = ws
                    .call(&json!({
                        "jsonrpc": "2.0", "id": 40, "method": "dataset.page",
                        "params": { "offset": offset, "limit": rustata_protocol::MAX_PAGE_LIMIT }
                    }))
                    .await;
                samples.push(started.elapsed());
                assert_eq!(response["result"]["offset"], offset);
            }
            ws_pages.push(fastest(&samples));
        }
        (ws_cached, ws_pages)
    });
    let builds_after = inspect_builds("inspect-1");
    assert_eq!(
        builds_after, 1,
        "repeated dataset.meta / dataset.page never rescan (0 rescans after the first build)"
    );

    eprintln!(
        "serve viewport benchmark ({BENCH_ROWS} rows x {BENCH_VARS} numeric columns, {} \
         rustata-cli, live loopback RPC): build via session.eval {build_time:?}; initial \
         dataset.meta {initial:?}; HTTP cached dataset.meta {cached:?}; HTTP dataset.page[500] by \
         offset {pages:?}; WS cached dataset.meta {ws_cached:?}; WS dataset.page[500] by offset \
         {ws_pages:?}; \
         histogram_build_count after all repeats = {builds_after} (0 rescans)",
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
    );
    for (label, samples) in [("HTTP", &cached), ("WS", &ws_cached)] {
        assert!(
            fastest(samples) < CACHED_META_LIMIT,
            "{label} cached dataset.meta: {samples:?} (limit {CACHED_META_LIMIT:?})"
        );
    }
    for (label, by_offset) in [("HTTP", &pages), ("WS", &ws_pages)] {
        assert!(
            by_offset.iter().all(|page| *page < PAGE_LIMIT),
            "{label} dataset.page by offset: {by_offset:?} (limit {PAGE_LIMIT:?})"
        );
    }
}

#[test]
fn served_session_unified_threads_follow_processors() {
    let _shared = shared();
    let workspace = tempfile::tempdir().unwrap();
    let server = Server::launch_with(
        workspace.path(),
        Launch {
            extra: vec!["--threads".to_string(), "auto".to_string()],
            ..Launch::default()
        },
    );
    let cookie = server.login();
    let show = r#"display c(processors) "/" c(mpthreads)"#;
    for n in [1, 8] {
        let cmd = format!("set processors {n}");
        assert_eq!(server.eval(&cookie, &format!("set-{n}"), &cmd)["rc"], 0);
        let effective = rustata_kernel::parallel::host_processors_max().min(n);
        assert_eq!(
            server.eval(&cookie, &format!("show-{n}"), show)["output"],
            format!("{effective}/{effective}\n")
        );
    }
}
