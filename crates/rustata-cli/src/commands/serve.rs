//! `rustata-cli serve`: the browser workbench transport (W4).
//!
//! `serve` exposes one `rustata-protocol` session over Axum HTTP (JSON-RPC) and WebSocket
//! (request + event stream), and serves the built workbench UI (`ui/dist`) from disk at runtime:
//! `--assets-dir`, or the installed sibling `../share/rustata/ui` next to the executable. The UI
//! is never embedded, so building `rustata-cli` needs no Node toolchain or `ui/dist`
//! (`docs/adr/2026-12-07-desktop-workbench-tauri.md`). Startup fails fast when `index.html` is
//! absent; it never searches the working directory or a checkout.
//!
//! Client authority contract (`tests/protocol_fixtures/auth_contract.json`):
//!
//! - a per-launch bearer token (`--auth-token`, `--token-file`, or 32 random bytes) that clients
//!   exchange at `POST /api/auth/session` for a short-lived `HttpOnly; SameSite=Strict` session
//!   cookie; tokens are compared in constant time and never accepted in query strings;
//! - `Host` validation on every route (DNS-rebinding defence), and `Origin` validation on the
//!   token exchange, `POST /api/rpc` and the `/ws` upgrade: cookie-authenticated requests must
//!   carry an allowed `Origin`, bearer-authenticated ones may omit it;
//! - request bodies over 1 MiB are refused with `413` on every `/api/*` route (the bearer
//!   header token exchange included); WebSocket frames and messages over 1 MiB are refused by
//!   the transport's own decoder limits (never buffered past 1 MiB) and close the socket with
//!   `1009`;
//! - a revoked, evicted or expired session cookie receives no further WebSocket frame: every
//!   outbound frame is re-validated just before it is written, and a revocation or eviction
//!   closes the socket (`1008`) at once;
//! - a loopback-only default bind; a non-loopback `--bind` needs `--allow-remote`, an explicit
//!   token and at least one `--allowed-origin`;
//! - `--workspace-root` confinement (default: the canonicalized startup directory) of every file
//!   path, applied by the protocol session to RPC file methods and evaluated Stata commands
//!   alike.
//!
//! Requests run on the protocol session's worker thread; `session.cancel`, `session.info` and
//! `events.poll` answer out of band, so a cancel sent over HTTP or the WebSocket interrupts a
//! running `session.eval` immediately. Session events are pushed to every connected WebSocket as
//! JSON-RPC `event` notifications.

use std::ffi::OsStr;
use std::hash::{DefaultHasher, Hasher as _};
use std::io::{Read as _, Write as _};
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::extract::ws::rejection::WebSocketUpgradeRejection;
use axum::extract::ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade};
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::serve::ListenerExt as _;
use clap::Args;
use flate2::{Compression, write::GzEncoder};
use futures_util::{SinkExt, StreamExt};
use http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, Uri, header};
use rustata_kernel::{CommunityDispatchPolicy, NetworkPolicy, ShellPolicy, WorkspaceRootPolicy};
use rustata_protocol::{ProtocolConfig, ProtocolSession, RpcError, RpcResponse, auth, codes};
use serde_json::{Value, json};
use subtle::{Choice, ConstantTimeEq};
use tokio::sync::{Mutex as AsyncMutex, Notify, mpsc, watch};

use crate::output::{CliResult, OutputMode, emit_error};

/// Default `--bind`: loopback, with an OS-assigned free port.
pub const DEFAULT_BIND: &str = "127.0.0.1:0";

/// Prefix of the one stdout line announcing the listening URL (text mode).
pub const LISTENING_PREFIX: &str = "rustata serve listening on ";

/// Prefix of the stderr line carrying a generated access token.
pub const TOKEN_LINE_PREFIX: &str = "rustata serve: access token: ";

/// Return code of startup failures caused by invalid flags or an unsafe configuration.
const RC_INVALID: i32 = 198;
/// Return code when a required file or directory (UI assets, workspace root) is missing.
const RC_NOT_FOUND: i32 = 601;
/// Return code of I/O failures at startup (binding, token file, session worker).
const RC_IO: i32 = 603;

/// Oversized HTTP bodies up to this size are drained before answering `413`, so browsers see
/// the response instead of a connection reset; larger declared bodies are refused unread.
const BODY_DRAIN_LIMIT: usize = 8 * auth::MAX_RPC_BODY_BYTES;
/// Largest static asset served.
const MAX_ASSET_BYTES: u64 = 64 * 1024 * 1024;
/// Text assets below this size fit in one packet and are sent as they are.
const MIN_GZIP_BYTES: usize = 1024;
/// Most concurrently valid session cookies; minting another evicts the oldest.
const MAX_COOKIE_SESSIONS: usize = 64;
/// How often an idle WebSocket re-checks that its session cookie has not EXPIRED (revocation
/// and eviction close it immediately; every outbound frame is re-validated regardless).
const WS_REAUTH_INTERVAL: Duration = Duration::from_secs(30);
/// How long a closing WebSocket waits for the peer's close reply.
const WS_CLOSE_GRACE: Duration = Duration::from_secs(5);
/// Messages queued for one WebSocket, and events read from the ring at once. An output event can
/// hold 32 KB, and on a slow connection a reply waits for everything taken before it.
const WS_QUEUE: usize = 4;
/// WebSocket close code: policy violation (the session cookie expired or was revoked).
const WS_CLOSE_POLICY: u16 = 1008;
/// Query parameters that would carry a credential; requests naming one are refused.
const QUERY_TOKEN_PARAMS: [&str; 4] = ["token", "access_token", "auth_token", "session"];

/// Content Security Policy of every response: same-origin scripts, styles, fonts and
/// connections (including the WebSocket), no framing.
const CONTENT_SECURITY_POLICY: &str = "default-src 'self'; script-src 'self'; \
    style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self' data:; \
    connect-src 'self'; object-src 'none'; base-uri 'self'; form-action 'self'; \
    frame-ancestors 'none'";

/// `rustata-cli serve` flags.
#[derive(Debug, Clone, Args)]
pub struct ServeArgs {
    /// Socket address to listen on; the default picks a free loopback port. A non-loopback
    /// address also needs `--allow-remote`, an explicit token and an `--allowed-origin`.
    #[arg(long, value_name = "ADDR", default_value = DEFAULT_BIND)]
    pub bind: SocketAddr,

    /// Directory holding the built workbench UI (`index.html` and its assets); defaults to
    /// `../share/rustata/ui` relative to the executable. Startup fails if `index.html` is absent.
    #[arg(long, value_name = "PATH")]
    pub assets_dir: Option<PathBuf>,

    /// Directory every file operation is confined to (RPC file methods and evaluated Stata
    /// commands alike); defaults to the canonicalized startup directory.
    #[arg(long, value_name = "DIR")]
    pub workspace_root: Option<PathBuf>,

    /// Bearer token clients exchange for a session cookie (default: a random per-launch token).
    /// Prefer `--token-file`: command-line arguments are visible to other local users.
    #[arg(long, value_name = "TOKEN", conflicts_with = "token_file")]
    pub auth_token: Option<String>,

    /// Read the bearer token from this file (it must not be readable by other users); when the
    /// file does not exist, a random token is written to it with mode 0600.
    #[arg(long, value_name = "PATH")]
    pub token_file: Option<PathBuf>,

    /// Permit a non-loopback `--bind` address. Requires at least one `--allowed-origin`.
    #[arg(long, requires = "allowed_origins")]
    pub allow_remote: bool,

    /// Additional browser origin (`scheme://host[:port]`) allowed to call the authenticated RPC
    /// and WebSocket endpoints; repeatable. The server's own origin is always allowed.
    #[arg(long = "allowed-origin", value_name = "ORIGIN")]
    pub allowed_origins: Vec<String>,

    /// Prefer any non-stub disk `.ado` file on `adopath` (including `PLUS`) ahead of native
    /// Rustata community fast paths.
    #[arg(long, conflicts_with = "prefer_native")]
    pub prefer_ado: bool,

    /// Force native Rustata community fast paths even when a project-local `.ado` exists on
    /// `adopath` (emits a diagnostic warning naming the shadowed local file).
    #[arg(long, conflicts_with = "prefer_ado")]
    pub prefer_native: bool,

    /// Permit Stata `shell` / `!` subprocess execution inside this `serve` session.
    /// Hard-disabled by default for security.
    #[arg(long)]
    pub allow_shell: bool,

    /// Permit live HTTPS `ssc` / `net` package downloads inside this `serve` session.
    /// Hard-disabled by default for security.
    #[arg(long)]
    pub allow_network: bool,

    /// Number of CPU worker threads (`c(processors)`, clamped to host CPU count; overrides
    /// `RUSTATA_THREADS` and `RAYON_NUM_THREADS`).
    #[arg(long, value_name = "N")]
    pub threads: Option<usize>,

    #[command(flatten)]
    pub mp: super::MpOptions,
}

/// Run `rustata-cli serve` until the process is terminated.
pub fn run(args: &ServeArgs, mode: OutputMode) -> CliResult {
    let config = match ServeConfig::resolve(args) {
        Ok(config) => config,
        Err(error) => return emit_error("serve", error.rc, error.message, mode),
    };
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_name("rustata-serve")
        .build()
    {
        Ok(runtime) => runtime,
        Err(err) => {
            return emit_error(
                "serve",
                RC_IO,
                format!("cannot start the async runtime: {err}"),
                mode,
            );
        }
    };
    match runtime.block_on(serve(config, mode)) {
        Ok(()) => Ok(()),
        Err(error) => emit_error("serve", error.rc, error.message, mode),
    }
}

// ------------------------------------------------------------------------------------------------
// startup configuration
// ------------------------------------------------------------------------------------------------

#[derive(Debug)]
struct StartupError {
    rc: i32,
    message: String,
}

impl StartupError {
    fn new(rc: i32, message: impl Into<String>) -> Self {
        Self {
            rc,
            message: message.into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TokenSource {
    Generated,
    Argument,
    File { path: PathBuf, created: bool },
}

#[derive(Debug)]
struct ServeConfig {
    bind: SocketAddr,
    assets_dir: PathBuf,
    workspace_root: PathBuf,
    token: String,
    token_source: TokenSource,
    extra_origins: Vec<Origin>,
    community_dispatch_policy: CommunityDispatchPolicy,
    shell_policy: ShellPolicy,
    network_policy: NetworkPolicy,
    threads: Option<usize>,
    mp_threads: rustata_kernel::parallel::MpThreads,
}

impl ServeConfig {
    /// Validate every flag. Nothing is created on disk unless all other checks pass.
    fn resolve(args: &ServeArgs) -> Result<Self, StartupError> {
        let extra_origins = args
            .allowed_origins
            .iter()
            .map(|raw| {
                Origin::parse(raw).ok_or_else(|| {
                    StartupError::new(
                        RC_INVALID,
                        format!(
                            "--allowed-origin {raw:?} is not an origin; expected \
                             http(s)://host[:port] with no path, query or credentials"
                        ),
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        check_bind_policy(args)?;
        let workspace_root = resolve_workspace_root(args.workspace_root.as_deref())?;
        let assets_dir = resolve_assets_dir(args.assets_dir.as_deref())?;
        let (token, token_source) = resolve_token(args)?;
        let community_dispatch_policy = if args.prefer_ado {
            CommunityDispatchPolicy::PreferAdo
        } else if args.prefer_native {
            CommunityDispatchPolicy::PreferNative
        } else {
            CommunityDispatchPolicy::Auto
        };
        if args.threads == Some(0) {
            return Err(StartupError::new(
                RC_INVALID,
                "--threads must be a positive integer",
            ));
        }
        let shell_policy = if args.allow_shell {
            ShellPolicy::Allowed
        } else {
            ShellPolicy::Denied
        };
        let network_policy = if args.allow_network {
            NetworkPolicy::Allowed
        } else {
            NetworkPolicy::Offline
        };
        Ok(Self {
            bind: args.bind,
            assets_dir,
            workspace_root,
            token,
            token_source,
            extra_origins,
            community_dispatch_policy,
            shell_policy,
            network_policy,
            threads: args.threads,
            mp_threads: args.mp.mp_threads,
        })
    }
}

/// A non-loopback bind needs `--allow-remote`, an explicit token and an allowed origin.
fn check_bind_policy(args: &ServeArgs) -> Result<(), StartupError> {
    if args.bind.ip().is_loopback() {
        return Ok(());
    }
    let mut missing = Vec::new();
    if !args.allow_remote {
        missing.push("--allow-remote");
    }
    if args.auth_token.is_none() && args.token_file.is_none() {
        missing.push("an explicit --auth-token or --token-file");
    }
    if args.allowed_origins.is_empty() {
        missing.push("at least one --allowed-origin");
    }
    if missing.is_empty() {
        return Ok(());
    }
    Err(StartupError::new(
        RC_INVALID,
        format!(
            "refusing to listen on non-loopback address {} without {}",
            args.bind,
            missing.join(", ")
        ),
    ))
}

fn resolve_workspace_root(arg: Option<&Path>) -> Result<PathBuf, StartupError> {
    let raw = match arg {
        Some(path) => path.to_path_buf(),
        None => std::env::current_dir().map_err(|err| {
            StartupError::new(
                RC_IO,
                format!("cannot determine the current directory: {err}"),
            )
        })?,
    };
    let canonical = std::fs::canonicalize(&raw).map_err(|err| {
        StartupError::new(
            RC_NOT_FOUND,
            format!("workspace root {} is not accessible: {err}", raw.display()),
        )
    })?;
    if !canonical.is_dir() {
        return Err(StartupError::new(
            RC_INVALID,
            format!("workspace root {} is not a directory", raw.display()),
        ));
    }
    Ok(canonical)
}

fn resolve_assets_dir(arg: Option<&Path>) -> Result<PathBuf, StartupError> {
    let (dir, source) = match arg {
        Some(path) => (path.to_path_buf(), "--assets-dir"),
        None => {
            let exe = std::env::current_exe().map_err(|err| {
                StartupError::new(RC_IO, format!("cannot locate the executable: {err}"))
            })?;
            let exe_dir = exe.parent().unwrap_or_else(|| Path::new("."));
            (
                exe_dir.join("..").join("share").join("rustata").join("ui"),
                "the default ../share/rustata/ui next to the executable",
            )
        }
    };
    let missing = || {
        StartupError::new(
            RC_NOT_FOUND,
            format!(
                "workbench UI not found: {} has no index.html ({source}); build it with \
                 `cd ui && npm ci && npm run build` and pass --assets-dir ui/dist",
                dir.display()
            ),
        )
    };
    let canonical = std::fs::canonicalize(&dir).map_err(|_| missing())?;
    let index = std::fs::canonicalize(canonical.join("index.html")).map_err(|_| missing())?;
    if !index.starts_with(&canonical) || !index.is_file() {
        return Err(missing());
    }
    Ok(canonical)
}

/// The access token and where it came from.
fn resolve_token(args: &ServeArgs) -> Result<(String, TokenSource), StartupError> {
    if let Some(token) = &args.auth_token {
        let token = token.trim();
        validate_token(token, "--auth-token")?;
        return Ok((token.to_string(), TokenSource::Argument));
    }
    let Some(path) = &args.token_file else {
        return Ok((generate_secret()?, TokenSource::Generated));
    };
    match std::fs::metadata(path) {
        Ok(metadata) => {
            if !metadata.is_file() {
                return Err(StartupError::new(
                    RC_INVALID,
                    format!("token file {} is not a regular file", path.display()),
                ));
            }
            check_token_file_mode(path, &metadata)?;
            let text = std::fs::read_to_string(path).map_err(|err| {
                StartupError::new(
                    RC_IO,
                    format!("cannot read token file {}: {err}", path.display()),
                )
            })?;
            let token = text.trim();
            validate_token(token, &format!("token file {}", path.display()))?;
            Ok((
                token.to_string(),
                TokenSource::File {
                    path: path.clone(),
                    created: false,
                },
            ))
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            let token = generate_secret()?;
            write_token_file(path, &token)?;
            Ok((
                token,
                TokenSource::File {
                    path: path.clone(),
                    created: true,
                },
            ))
        }
        Err(err) => Err(StartupError::new(
            RC_IO,
            format!("cannot access token file {}: {err}", path.display()),
        )),
    }
}

fn validate_token(token: &str, source: &str) -> Result<(), StartupError> {
    if token.len() < auth::MIN_TOKEN_BYTES {
        return Err(StartupError::new(
            RC_INVALID,
            format!(
                "the access token from {source} is too short: use at least {} characters",
                auth::MIN_TOKEN_BYTES
            ),
        ));
    }
    if !token.bytes().all(|byte| byte.is_ascii_graphic()) {
        return Err(StartupError::new(
            RC_INVALID,
            format!("the access token from {source} must be printable ASCII without spaces"),
        ));
    }
    Ok(())
}

#[cfg(unix)]
fn check_token_file_mode(path: &Path, metadata: &std::fs::Metadata) -> Result<(), StartupError> {
    use std::os::unix::fs::PermissionsExt;
    let mode = metadata.permissions().mode() & 0o777;
    if mode & 0o077 != 0 {
        return Err(StartupError::new(
            RC_INVALID,
            format!(
                "token file {} is accessible by other users (mode {mode:03o}); run `chmod 600` on it",
                path.display()
            ),
        ));
    }
    Ok(())
}

#[cfg(not(unix))]
fn check_token_file_mode(_path: &Path, _metadata: &std::fs::Metadata) -> Result<(), StartupError> {
    Ok(())
}

fn write_token_file(path: &Path, token: &str) -> Result<(), StartupError> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let io_error = |err: std::io::Error| {
        StartupError::new(
            RC_IO,
            format!("cannot write token file {}: {err}", path.display()),
        )
    };
    let mut file = options.open(path).map_err(io_error)?;
    file.write_all(format!("{token}\n").as_bytes())
        .and_then(|()| file.sync_all())
        .map_err(io_error)
}

/// 32 bytes of OS randomness, hex encoded.
fn generate_secret() -> Result<String, StartupError> {
    random_hex()
        .map_err(|err| StartupError::new(RC_IO, format!("cannot read OS randomness: {err}")))
}

fn random_hex() -> Result<String, getrandom::Error> {
    let mut bytes = [0u8; auth::MIN_TOKEN_BYTES];
    getrandom::fill(&mut bytes)?;
    Ok(hex(&bytes))
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(char::from(DIGITS[usize::from(byte >> 4)]));
        out.push(char::from(DIGITS[usize::from(byte & 0x0f)]));
    }
    out
}

// ------------------------------------------------------------------------------------------------
// origins and hosts
// ------------------------------------------------------------------------------------------------

/// A normalized `http(s)://host[:port]` origin.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Origin {
    scheme: &'static str,
    /// Lowercase host; IPv6 literals keep their brackets.
    host: String,
    port: u16,
}

impl Origin {
    /// Parse an origin as browsers serialize it (also accepting a trailing `/` and an explicit
    /// default port). `null`, paths, queries, fragments and credentials are rejected.
    fn parse(raw: &str) -> Option<Self> {
        let (scheme, authority) = raw.trim().split_once("://")?;
        let scheme = match scheme.to_ascii_lowercase().as_str() {
            "http" => "http",
            "https" => "https",
            _ => return None,
        };
        let authority = authority.strip_suffix('/').unwrap_or(authority);
        let (host, port) = split_host_port(authority)?;
        Some(Self {
            scheme,
            host,
            port: port.unwrap_or_else(|| default_port(scheme)),
        })
    }

    fn http(host: &str, port: u16) -> Self {
        Self {
            scheme: "http",
            host: host.to_ascii_lowercase(),
            port,
        }
    }

    fn default_port(&self) -> u16 {
        default_port(self.scheme)
    }

    /// Whether a `Host` header naming `host` / `port` reaches this origin.
    fn matches_host(&self, host: &str, port: Option<u16>) -> bool {
        self.host == host && port.unwrap_or_else(|| self.default_port()) == self.port
    }
}

impl std::fmt::Display for Origin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.port == self.default_port() {
            write!(f, "{}://{}", self.scheme, self.host)
        } else {
            write!(f, "{}://{}:{}", self.scheme, self.host, self.port)
        }
    }
}

fn default_port(scheme: &str) -> u16 {
    if scheme == "https" { 443 } else { 80 }
}

/// Split `host[:port]` (IPv6 literals in brackets) into a lowercase host and optional port.
fn split_host_port(authority: &str) -> Option<(String, Option<u16>)> {
    if authority.is_empty() {
        return None;
    }
    let (host, port) = if let Some(rest) = authority.strip_prefix('[') {
        let (inner, after) = rest.split_once(']')?;
        if inner.is_empty() || !inner.chars().all(|c| c.is_ascii_hexdigit() || c == ':') {
            return None;
        }
        let port = match after {
            "" => None,
            _ => Some(after.strip_prefix(':')?),
        };
        (format!("[{inner}]"), port)
    } else {
        let (host, port) = match authority.split_once(':') {
            Some((host, port)) => (host, Some(port)),
            None => (authority, None),
        };
        if host.is_empty()
            || !host
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '.')
        {
            return None;
        }
        (host.to_string(), port)
    };
    let port = match port {
        None => None,
        Some(digits) if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) => {
            Some(digits.parse::<u16>().ok()?)
        }
        Some(_) => return None,
    };
    Some((host.to_ascii_lowercase(), port))
}

/// Origins (and therefore `Host` values) of the server itself for a listener on `local`.
fn self_origins(local: SocketAddr) -> Vec<Origin> {
    let port = local.port();
    let mut origins = Vec::new();
    let ip = local.ip();
    if ip.is_loopback() || ip.is_unspecified() {
        for host in ["127.0.0.1", "localhost", "[::1]"] {
            origins.push(Origin::http(host, port));
        }
    }
    if !ip.is_loopback() && !ip.is_unspecified() {
        let host = match ip {
            IpAddr::V4(v4) => v4.to_string(),
            IpAddr::V6(v6) => format!("[{v6}]"),
        };
        origins.push(Origin::http(&host, port));
    }
    origins
}

// ------------------------------------------------------------------------------------------------
// request credentials
// ------------------------------------------------------------------------------------------------

/// How a request authenticated.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Credential {
    Bearer,
    Cookie(String),
}

/// In-memory session cookies with expiry.
struct CookieSessions {
    entries: Mutex<Vec<(String, Instant)>>,
    /// Bumped whenever a session is revoked (logout) or evicted (cap), so every WebSocket
    /// re-validates its cookie at once instead of on its next timer tick.
    revocations: watch::Sender<u64>,
}

impl Default for CookieSessions {
    fn default() -> Self {
        Self {
            entries: Mutex::new(Vec::new()),
            revocations: watch::channel(0).0,
        }
    }
}

impl CookieSessions {
    fn lock(&self) -> MutexGuard<'_, Vec<(String, Instant)>> {
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A receiver that changes whenever a session is revoked or evicted.
    fn subscribe(&self) -> watch::Receiver<u64> {
        self.revocations.subscribe()
    }

    fn announce_revocation(&self) {
        self.revocations
            .send_modify(|generation| *generation = generation.wrapping_add(1));
    }

    fn mint(&self) -> Result<String, getrandom::Error> {
        let id = random_hex()?;
        let now = Instant::now();
        let mut entries = self.lock();
        entries.retain(|(_, expires)| *expires > now);
        let mut evicted = false;
        if entries.len() >= MAX_COOKIE_SESSIONS {
            entries.sort_by_key(|(_, expires)| *expires);
            let excess = entries.len() + 1 - MAX_COOKIE_SESSIONS;
            entries.drain(..excess);
            evicted = true;
        }
        entries.push((
            id.clone(),
            now + Duration::from_secs(auth::SESSION_COOKIE_MAX_AGE_SECS),
        ));
        drop(entries);
        if evicted {
            self.announce_revocation();
        }
        Ok(id)
    }

    /// Constant-time membership test of an unexpired session id.
    fn is_valid(&self, id: &str) -> bool {
        let now = Instant::now();
        let mut entries = self.lock();
        entries.retain(|(_, expires)| *expires > now);
        let mut found = Choice::from(0);
        for (known, _) in entries.iter() {
            found |= known.as_bytes().ct_eq(id.as_bytes());
        }
        bool::from(found)
    }

    fn revoke(&self, id: &str) {
        let mut entries = self.lock();
        let before = entries.len();
        entries.retain(|(known, _)| !bool::from(known.as_bytes().ct_eq(id.as_bytes())));
        let revoked = entries.len() != before;
        drop(entries);
        if revoked {
            self.announce_revocation();
        }
    }
}

/// The single value of `name`; `Err` when the header is repeated or not visible ASCII.
fn single_header<'a>(headers: &'a HeaderMap, name: &HeaderName) -> Result<Option<&'a str>, ()> {
    let mut values = headers.get_all(name).iter();
    let Some(first) = values.next() else {
        return Ok(None);
    };
    if values.next().is_some() {
        return Err(());
    }
    first.to_str().map(Some).map_err(|_| ())
}

/// `Authorization: Bearer <token>`: `None` without the header, `Err` when it is malformed.
fn bearer_token(headers: &HeaderMap) -> Option<Result<&str, ()>> {
    let value = match single_header(headers, &header::AUTHORIZATION) {
        Ok(None) => return None,
        Ok(Some(value)) => value,
        Err(()) => return Some(Err(())),
    };
    let token = value
        .split_once(' ')
        .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
        .map(|(_, token)| token.trim())
        .filter(|token| !token.is_empty());
    Some(token.ok_or(()))
}

/// Every `rustata_session` value in the `Cookie` headers.
fn session_cookies(headers: &HeaderMap) -> Vec<&str> {
    headers
        .get_all(header::COOKIE)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(';'))
        .filter_map(|pair| {
            let (name, value) = pair.trim().split_once('=')?;
            (name.trim() == auth::SESSION_COOKIE_NAME).then(|| value.trim().trim_matches('"'))
        })
        .filter(|value| !value.is_empty())
        .collect()
}

/// Whether the query string names a credential parameter (never accepted).
fn query_carries_token(uri: &Uri) -> bool {
    uri.query().is_some_and(|query| {
        query.split('&').any(|pair| {
            let name = pair.split_once('=').map_or(pair, |(name, _)| name);
            let name = percent_decode(name).unwrap_or_else(|| name.to_string());
            QUERY_TOKEN_PARAMS
                .iter()
                .any(|param| name.trim().eq_ignore_ascii_case(param))
        })
    })
}

fn percent_decode(input: &str) -> Option<String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let hex = bytes.get(i + 1..i + 3)?;
            if !hex.iter().all(u8::is_ascii_hexdigit) {
                return None;
            }
            let text = std::str::from_utf8(hex).ok()?;
            out.push(u8::from_str_radix(text, 16).ok()?);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

// ------------------------------------------------------------------------------------------------
// server state
// ------------------------------------------------------------------------------------------------

struct ServerState {
    session: Arc<ProtocolSession>,
    token: String,
    sessions: CookieSessions,
    /// The server's own origins plus `--allowed-origin` values; `Host` must name one of them.
    origins: Vec<Origin>,
    /// Confinement of static assets to the (canonical) assets directory: assets are opened by a
    /// descriptor walk that never follows a symbolic link, then read from that descriptor.
    assets: WorkspaceRootPolicy,
    /// Latest event `seq`, published by the event pump to every WebSocket.
    event_seq: watch::Receiver<u64>,
}

impl ServerState {
    fn token_matches(&self, presented: &str) -> bool {
        bool::from(self.token.as_bytes().ct_eq(presented.as_bytes()))
    }

    fn origin_allowed(&self, raw: &str) -> bool {
        Origin::parse(raw).is_some_and(|origin| self.origins.contains(&origin))
    }

    /// `Host` (or the HTTP/2 authority) must name the bound address or an allowed origin.
    fn check_host(&self, headers: &HeaderMap, uri: &Uri) -> Result<(), &'static str> {
        let host = match single_header(headers, &header::HOST) {
            Err(()) => return Err("the Host header is repeated or malformed"),
            Ok(Some(host)) => {
                if let Some(authority) = uri.authority()
                    && !authority.as_str().eq_ignore_ascii_case(host)
                {
                    return Err("the request target and the Host header disagree");
                }
                host
            }
            Ok(None) => match uri.authority() {
                Some(authority) => authority.as_str(),
                None => return Err("the Host header is missing"),
            },
        };
        let Some((name, port)) = split_host_port(host) else {
            return Err("the Host header is not a valid host");
        };
        if self
            .origins
            .iter()
            .any(|origin| origin.matches_host(&name, port))
        {
            Ok(())
        } else {
            Err("this server does not answer to that Host; open the URL rustata serve printed")
        }
    }

    /// Authenticate an RPC / WebSocket request (see the module documentation for the rules).
    fn authenticate(&self, headers: &HeaderMap, uri: &Uri) -> Result<Credential, Response> {
        if query_carries_token(uri) {
            return Err(unauthorized(
                "credentials are never accepted in query strings",
            ));
        }
        let origin = self.check_origin(headers)?;
        match bearer_token(headers) {
            Some(Ok(token)) if self.token_matches(token) => Ok(Credential::Bearer),
            Some(_) => Err(unauthorized("the bearer token was not accepted")),
            None => {
                let cookies = session_cookies(headers);
                if cookies.is_empty() {
                    return Err(unauthorized("authentication required"));
                }
                let Some(id) = cookies.into_iter().find(|id| self.sessions.is_valid(id)) else {
                    return Err(unauthorized("the session expired or is not valid"));
                };
                if origin.is_none() {
                    return Err(forbidden(
                        "cookie-authenticated requests must carry an allowed Origin",
                    ));
                }
                Ok(Credential::Cookie(id.to_string()))
            }
        }
    }

    /// The `Origin` header, which must be allowed when present.
    fn check_origin<'a>(&self, headers: &'a HeaderMap) -> Result<Option<&'a str>, Response> {
        match single_header(headers, &header::ORIGIN) {
            Err(()) => Err(forbidden("the Origin header is repeated or malformed")),
            Ok(Some(origin)) if !self.origin_allowed(origin) => {
                Err(forbidden("this browser origin is not allowed"))
            }
            Ok(origin) => Ok(origin),
        }
    }

    fn credential_valid(&self, credential: &Credential) -> bool {
        match credential {
            Credential::Bearer => true,
            Credential::Cookie(id) => self.sessions.is_valid(id),
        }
    }
}

// ------------------------------------------------------------------------------------------------
// server
// ------------------------------------------------------------------------------------------------

async fn serve(config: ServeConfig, mode: OutputMode) -> Result<(), StartupError> {
    let listener = tokio::net::TcpListener::bind(config.bind)
        .await
        .map_err(|err| {
            StartupError::new(RC_IO, format!("cannot listen on {}: {err}", config.bind))
        })?;
    let local = listener
        .local_addr()
        .map_err(|err| StartupError::new(RC_IO, format!("cannot read the bound address: {err}")))?;
    let mut protocol = ProtocolConfig::new(&config.workspace_root);
    protocol.session_id = format!("serve-{}", &generate_secret()?[..12]);
    protocol.community_dispatch_policy = config.community_dispatch_policy;
    protocol.shell_policy = config.shell_policy;
    protocol.network_policy = config.network_policy;
    protocol.threads = config.threads;
    protocol.mp_threads = config.mp_threads;
    let session = Arc::new(ProtocolSession::start(protocol).map_err(|err| {
        StartupError::new(
            RC_IO,
            format!(
                "cannot start a session confined to {}: {err}",
                config.workspace_root.display()
            ),
        )
    })?);
    let mut origins = self_origins(local);
    for origin in &config.extra_origins {
        if !origins.contains(origin) {
            origins.push(origin.clone());
        }
    }
    let assets = WorkspaceRootPolicy::confined(&config.assets_dir).map_err(|err| {
        StartupError::new(
            RC_NOT_FOUND,
            format!(
                "workbench UI not found: {} ({err})",
                config.assets_dir.display()
            ),
        )
    })?;
    let state = Arc::new(ServerState {
        event_seq: spawn_event_pump(&session),
        session,
        token: config.token.clone(),
        sessions: CookieSessions::default(),
        origins,
        assets,
    });
    announce(&config, local, mode);
    // Otherwise the second of two small frames waits about 40 ms for the client's delayed ACK.
    let listener = listener.tap_io(|stream| {
        let _ = stream.set_nodelay(true);
    });
    axum::serve(listener, router(state))
        .await
        .map_err(|err| StartupError::new(RC_IO, format!("server error: {err}")))
}

fn router(state: Arc<ServerState>) -> Router {
    Router::new()
        .route(
            auth::AUTH_SESSION_PATH,
            post(auth_exchange).delete(auth_logout),
        )
        .route(auth::RPC_PATH, post(rpc))
        .route(auth::WS_PATH, axum::routing::get(ws_upgrade))
        .fallback(static_asset)
        .layer(DefaultBodyLimit::max(auth::MAX_RPC_BODY_BYTES))
        .layer(middleware::from_fn(api_body_limit))
        .layer(middleware::from_fn_with_state(Arc::clone(&state), guard))
        .with_state(state)
}

/// Every `/api/*` request body is read through [`read_body`] BEFORE its handler runs (whatever
/// credential it carries, the `Authorization: Bearer` token exchange included): over 1 MiB is
/// `413`, otherwise the handler receives the buffered body.
async fn api_body_limit(request: Request, next: Next) -> Response {
    if !request.uri().path().starts_with("/api/") {
        return next.run(request).await;
    }
    let (parts, body) = request.into_parts();
    match read_body(&parts.headers, body).await {
        Ok(bytes) => {
            next.run(Request::from_parts(parts, Body::from(bytes)))
                .await
        }
        Err(response) => response,
    }
}

/// Print the listening URL (one stdout line) and how to authenticate (stderr).
fn announce(config: &ServeConfig, local: SocketAddr, mode: OutputMode) {
    let url = format!("http://{local}/");
    eprintln!(
        "rustata serve: workspace root {}",
        config.workspace_root.display()
    );
    eprintln!(
        "rustata serve: workbench UI {}",
        config.assets_dir.display()
    );
    match &config.token_source {
        TokenSource::Generated => eprintln!("{TOKEN_LINE_PREFIX}{}", config.token),
        TokenSource::Argument => eprintln!("rustata serve: access token from --auth-token"),
        TokenSource::File {
            path,
            created: true,
        } => eprintln!(
            "rustata serve: wrote a new access token to {} (mode 0600)",
            path.display()
        ),
        TokenSource::File {
            path,
            created: false,
        } => eprintln!("rustata serve: access token from {}", path.display()),
    }
    if !config.extra_origins.is_empty() {
        let origins: Vec<String> = config.extra_origins.iter().map(Origin::to_string).collect();
        eprintln!("rustata serve: allowed origins {}", origins.join(", "));
    }
    eprintln!("rustata serve: open {url} and enter the access token (Ctrl-C stops the server)");
    let mut stdout = std::io::stdout().lock();
    let line = match mode {
        OutputMode::Text => format!("{LISTENING_PREFIX}{url}"),
        OutputMode::Json => {
            let (source, file) = match &config.token_source {
                TokenSource::Generated => ("generated", None),
                TokenSource::Argument => ("argument", None),
                TokenSource::File { path, .. } => ("file", Some(path.display().to_string())),
            };
            json!({
                "ok": true,
                "operation": "serve",
                "rc": 0,
                "payload": {
                    "url": url,
                    "address": local.to_string(),
                    "workspace_root": config.workspace_root.display().to_string(),
                    "assets_dir": config.assets_dir.display().to_string(),
                    "token_source": source,
                    "token_file": file,
                    "allowed_origins": config
                        .extra_origins
                        .iter()
                        .map(Origin::to_string)
                        .collect::<Vec<_>>(),
                }
            })
            .to_string()
        }
    };
    let _ = writeln!(stdout, "{line}");
    let _ = stdout.flush();
}

/// One thread waits on the session's event ring and publishes the newest `seq`; each WebSocket
/// then reads the events after its own cursor.
fn spawn_event_pump(session: &Arc<ProtocolSession>) -> watch::Receiver<u64> {
    let initial = session.events().last_seq();
    let (tx, rx) = watch::channel(initial);
    let weak = Arc::downgrade(session);
    let spawned = std::thread::Builder::new()
        .name("rustata-serve-events".to_string())
        .spawn(move || {
            let mut seen = initial;
            while let Some(session) = weak.upgrade() {
                let last = session
                    .events()
                    .wait_newer(seen, Duration::from_millis(500));
                drop(session);
                if last != seen {
                    seen = last;
                    tx.send_replace(last);
                }
            }
        });
    if let Err(err) = spawned {
        eprintln!("rustata serve: event push disabled ({err}); clients fall back to polling");
    }
    rx
}

// ------------------------------------------------------------------------------------------------
// responses
// ------------------------------------------------------------------------------------------------

fn json_response(status: StatusCode, body: String) -> Response {
    (
        status,
        [
            (header::CONTENT_TYPE, "application/json"),
            (header::CACHE_CONTROL, "no-store"),
        ],
        body,
    )
        .into_response()
}

fn error_response(status: StatusCode, message: &str) -> Response {
    json_response(
        status,
        json!({ "error": { "status": status.as_u16(), "message": message } }).to_string(),
    )
}

fn unauthorized(message: &str) -> Response {
    let mut response = error_response(StatusCode::UNAUTHORIZED, message);
    response.headers_mut().insert(
        header::WWW_AUTHENTICATE,
        HeaderValue::from_static("Bearer realm=\"rustata\""),
    );
    response
}

fn forbidden(message: &str) -> Response {
    error_response(StatusCode::FORBIDDEN, message)
}

fn payload_too_large(close: bool) -> Response {
    let mut response = error_response(
        StatusCode::PAYLOAD_TOO_LARGE,
        &format!(
            "request bodies are limited to {} bytes",
            auth::MAX_RPC_BODY_BYTES
        ),
    );
    if close {
        response
            .headers_mut()
            .insert(header::CONNECTION, HeaderValue::from_static("close"));
    }
    response
}

fn apply_security_headers(headers: &mut HeaderMap) {
    let fixed = [
        (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
        (header::REFERRER_POLICY, "no-referrer"),
        (header::X_FRAME_OPTIONS, "DENY"),
        (header::CONTENT_SECURITY_POLICY, CONTENT_SECURITY_POLICY),
    ];
    for (name, value) in fixed {
        headers.insert(name, HeaderValue::from_static(value));
    }
    headers.insert(
        HeaderName::from_static("cross-origin-resource-policy"),
        HeaderValue::from_static("same-origin"),
    );
    headers.insert(
        HeaderName::from_static("cross-origin-opener-policy"),
        HeaderValue::from_static("same-origin"),
    );
}

/// Every route: `Host` validation first, security headers on every response.
async fn guard(State(state): State<Arc<ServerState>>, request: Request, next: Next) -> Response {
    let mut response = match state.check_host(request.headers(), request.uri()) {
        Ok(()) => next.run(request).await,
        Err(reason) => forbidden(reason),
    };
    apply_security_headers(response.headers_mut());
    response
}

/// Read a request body of at most [`auth::MAX_RPC_BODY_BYTES`]; larger bodies are drained (up to
/// [`BODY_DRAIN_LIMIT`]) and answered with `413`.
async fn read_body(headers: &HeaderMap, body: Body) -> Result<Vec<u8>, Response> {
    let limit = auth::MAX_RPC_BODY_BYTES;
    let declared = headers
        .get(header::CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.trim().parse::<u64>().ok());
    if declared.is_some_and(|len| len > BODY_DRAIN_LIMIT as u64) {
        return Err(payload_too_large(true));
    }
    let mut stream = body.into_data_stream();
    let mut buffer = Vec::new();
    let mut total = 0usize;
    while let Some(chunk) = stream.next().await {
        let chunk =
            chunk.map_err(|_| error_response(StatusCode::BAD_REQUEST, "unreadable body"))?;
        total = total.saturating_add(chunk.len());
        if total <= limit {
            buffer.extend_from_slice(&chunk);
        } else if total > BODY_DRAIN_LIMIT {
            return Err(payload_too_large(true));
        }
    }
    if total > limit {
        return Err(payload_too_large(false));
    }
    Ok(buffer)
}

fn parse_error_json(message: &str) -> String {
    RpcResponse::failure(
        Value::Null,
        RpcError::new(codes::PARSE_ERROR, format!("parse error: {message}")),
    )
    .to_json()
}

/// Execute one JSON-RPC request text on the session (blocking until it completes).
async fn execute(session: Arc<ProtocolSession>, text: Vec<u8>) -> String {
    tokio::task::spawn_blocking(move || match std::str::from_utf8(&text) {
        Ok(text) => session.handle_json(text),
        Err(_) => parse_error_json("the request is not valid UTF-8"),
    })
    .await
    .unwrap_or_else(|_| {
        RpcResponse::failure(
            Value::Null,
            RpcError::internal("the request handler failed"),
        )
        .to_json()
    })
}

// ------------------------------------------------------------------------------------------------
// handlers
// ------------------------------------------------------------------------------------------------

/// `POST /api/auth/session`: exchange the bearer token (header or `{"token": ...}` body) for a
/// session cookie.
async fn auth_exchange(State(state): State<Arc<ServerState>>, request: Request) -> Response {
    let (parts, body) = request.into_parts();
    if query_carries_token(&parts.uri) {
        return unauthorized("credentials are never accepted in query strings");
    }
    if let Err(response) = state.check_origin(&parts.headers) {
        return response;
    }
    let presented = match bearer_token(&parts.headers) {
        Some(Ok(token)) => Some(token.to_string()),
        Some(Err(())) => None,
        None => {
            let bytes = match read_body(&parts.headers, body).await {
                Ok(bytes) => bytes,
                Err(response) => return response,
            };
            serde_json::from_slice::<Value>(&bytes)
                .ok()
                .and_then(|value| Some(value.get("token")?.as_str()?.trim().to_string()))
        }
    };
    if !presented.is_some_and(|token| state.token_matches(&token)) {
        return unauthorized("the access token was not accepted");
    }
    let id = match state.sessions.mint() {
        Ok(id) => id,
        Err(err) => {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("cannot mint a session: {err}"),
            );
        }
    };
    let mut response = json_response(
        StatusCode::OK,
        json!({
            "ok": true,
            "protocol_version": rustata_protocol::PROTOCOL_VERSION,
            "cookie": auth::SESSION_COOKIE_NAME,
            "max_age_secs": auth::SESSION_COOKIE_MAX_AGE_SECS,
        })
        .to_string(),
    );
    match HeaderValue::from_str(&auth::session_cookie_header(&id)) {
        Ok(cookie) => {
            response.headers_mut().insert(header::SET_COOKIE, cookie);
            response
        }
        Err(_) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "invalid session cookie"),
    }
}

/// `DELETE /api/auth/session`: revoke the presented session cookie and clear it.
async fn auth_logout(
    State(state): State<Arc<ServerState>>,
    headers: HeaderMap,
    uri: Uri,
) -> Response {
    let credential = match state.authenticate(&headers, &uri) {
        Ok(credential) => credential,
        Err(response) => return response,
    };
    if let Credential::Cookie(id) = &credential {
        state.sessions.revoke(id);
    }
    let mut response = json_response(StatusCode::OK, json!({ "ok": true }).to_string());
    let cleared = format!(
        "{}=; {}; Max-Age=0",
        auth::SESSION_COOKIE_NAME,
        auth::SESSION_COOKIE_ATTRIBUTES.join("; ")
    );
    if let Ok(cleared) = HeaderValue::from_str(&cleared) {
        response.headers_mut().insert(header::SET_COOKIE, cleared);
    }
    response
}

/// `POST /api/rpc`: one JSON-RPC request per body (JSON-RPC errors are still HTTP 200).
async fn rpc(State(state): State<Arc<ServerState>>, request: Request) -> Response {
    let (parts, body) = request.into_parts();
    if let Err(response) = state.authenticate(&parts.headers, &parts.uri) {
        return response;
    }
    let bytes = match read_body(&parts.headers, body).await {
        Ok(bytes) => bytes,
        Err(response) => return response,
    };
    json_response(
        StatusCode::OK,
        execute(Arc::clone(&state.session), bytes).await,
    )
}

/// `GET /ws`: authenticate first, then upgrade.
async fn ws_upgrade(
    State(state): State<Arc<ServerState>>,
    headers: HeaderMap,
    uri: Uri,
    upgrade: Result<WebSocketUpgrade, WebSocketUpgradeRejection>,
) -> Response {
    let credential = match state.authenticate(&headers, &uri) {
        Ok(credential) => credential,
        Err(response) => return response,
    };
    match upgrade {
        // The decoder itself enforces the 1 MiB limit: a frame header announcing more is refused
        // before its payload is buffered, and a fragmented message stops growing at 1 MiB.
        Ok(upgrade) => upgrade
            .max_message_size(auth::MAX_WS_MESSAGE_BYTES)
            .max_frame_size(auth::MAX_WS_MESSAGE_BYTES)
            .on_upgrade(move |socket| ws_session(state, credential, socket)),
        Err(rejection) => rejection.into_response(),
    }
}

fn close_message(code: u16, reason: &str) -> Message {
    Message::Close(Some(CloseFrame {
        code,
        reason: reason.into(),
    }))
}

/// Whether a WebSocket read error is the transport's own size cap.
fn is_capacity_error(error: &axum::Error) -> bool {
    let text = error.to_string();
    text.contains("Space limit exceeded") || text.contains("too long")
}

/// Resolves [`WS_CLOSE_GRACE`] after the writer reports that it sent a close frame (never when
/// it did not), bounding how long the reader waits for the peer's close reply.
async fn closed_then_grace(mut closed: watch::Receiver<bool>) {
    if closed.wait_for(|sent| *sent).await.is_err() {
        std::future::pending::<()>().await;
    }
    tokio::time::sleep(WS_CLOSE_GRACE).await;
}

/// One WebSocket connection: concurrent JSON-RPC requests in, responses and pushed events out.
async fn ws_session(state: Arc<ServerState>, credential: Credential, socket: WebSocket) {
    let (mut sink, mut stream) = socket.split();
    let (out_tx, mut out_rx) = mpsc::channel::<Message>(WS_QUEUE);
    let shutdown = Arc::new(Notify::new());
    let (closed_tx, closed_rx) = watch::channel(false);

    let writer = tokio::spawn({
        let shutdown = Arc::clone(&shutdown);
        let state = Arc::clone(&state);
        let credential = credential.clone();
        let mut revocations = state.sessions.subscribe();
        async move {
            loop {
                let message = tokio::select! {
                    biased;
                    changed = revocations.changed() => {
                        if changed.is_ok() && state.credential_valid(&credential) {
                            continue;
                        }
                        // Logged out or evicted: close now, with nothing else sent first.
                        close_message(WS_CLOSE_POLICY, "session expired")
                    }
                    message = out_rx.recv() => match message {
                        Some(message) => message,
                        None => break,
                    },
                    () = shutdown.notified() => break,
                };
                // The last gate before the wire: once the cookie is revoked, evicted or expired,
                // no queued event or reply is written; the socket is closed instead.
                let message = if matches!(message, Message::Close(_))
                    || state.credential_valid(&credential)
                {
                    message
                } else {
                    close_message(WS_CLOSE_POLICY, "session expired")
                };
                let closing = matches!(message, Message::Close(_));
                if sink.send(message).await.is_err() || closing {
                    break;
                }
            }
            let _ = closed_tx.send(true);
            let _ = tokio::time::timeout(Duration::from_secs(1), sink.close()).await;
        }
    });

    // Events that predate the connection are not replayed (the client catches up by polling).
    let cursor: SharedCursor = Arc::new(AsyncMutex::new(state.session.events().last_seq()));
    let forwarder = tokio::spawn(forward_events(
        Arc::clone(&state),
        credential.clone(),
        out_tx.clone(),
        Arc::clone(&cursor),
    ));

    let mut closing = false;
    let grace = closed_then_grace(closed_rx);
    tokio::pin!(grace);
    loop {
        let next = tokio::select! {
            next = stream.next() => next,
            () = &mut grace => break,
        };
        let Some(next) = next else {
            break;
        };
        let message = match next {
            Ok(message) => message,
            Err(error) => {
                if !closing && is_capacity_error(&error) {
                    let _ = out_tx
                        .send(close_message(
                            auth::WS_CLOSE_MESSAGE_TOO_BIG,
                            "message too big",
                        ))
                        .await;
                }
                break;
            }
        };
        if closing {
            // Waiting for the peer's close reply; everything else is discarded.
            if matches!(message, Message::Close(_)) {
                break;
            }
            continue;
        }
        let payload = match message {
            Message::Text(text) => Vec::from(text.as_str().as_bytes()),
            Message::Binary(bytes) => bytes.to_vec(),
            Message::Close(_) => break,
            Message::Ping(_) | Message::Pong(_) => continue,
        };
        let close = if payload.len() > auth::MAX_WS_MESSAGE_BYTES {
            Some(close_message(
                auth::WS_CLOSE_MESSAGE_TOO_BIG,
                "message too big",
            ))
        } else if !state.credential_valid(&credential) {
            Some(close_message(WS_CLOSE_POLICY, "session expired"))
        } else {
            None
        };
        if let Some(close) = close {
            closing = true;
            if out_tx.send(close).await.is_err() {
                break;
            }
            continue;
        }
        let state = Arc::clone(&state);
        let cursor = Arc::clone(&cursor);
        let reply_to = out_tx.clone();
        let credential = credential.clone();
        tokio::spawn(async move {
            let reply = execute(Arc::clone(&state.session), payload).await;
            // A request's events reach the ring before its response is built; queue them ahead of
            // the response (under the cursor lock) so a client never sees output after "done".
            let mut cursor = cursor.lock().await;
            if queue_events(&state, &credential, &mut cursor, &reply_to)
                .await
                .is_ok()
                && state.credential_valid(&credential)
            {
                let _ = reply_to.send(Message::Text(reply.into())).await;
            }
        });
    }
    // `closing` loops end on the peer's reply or a transport error; bound the wait anyway.
    forwarder.abort();
    shutdown.notify_one();
    drop(out_tx);
    let _ = tokio::time::timeout(WS_CLOSE_GRACE, writer).await;
}

/// One connection's event cursor. Whoever holds the lock is the only one queueing events, so
/// events and responses enter the (FIFO) writer queue in sequence order.
type SharedCursor = Arc<AsyncMutex<u64>>;

/// Queue every ring event after `cursor` for one socket, advancing it. `Err` once the socket is
/// gone or its cookie is no longer valid (re-checked for every event).
async fn queue_events(
    state: &ServerState,
    credential: &Credential,
    cursor: &mut u64,
    out: &mpsc::Sender<Message>,
) -> Result<(), ()> {
    loop {
        let batch = state.session.events().since(*cursor, WS_QUEUE);
        if batch.events.is_empty() {
            *cursor = (*cursor).max(batch.next_after);
            return Ok(());
        }
        *cursor = batch.next_after;
        for event in batch.events {
            if !state.credential_valid(credential) {
                return Err(());
            }
            let text = event.to_notification().to_string();
            out.send(Message::Text(text.into())).await.map_err(|_| ())?;
        }
    }
}

/// Push every event after `cursor` to one WebSocket; re-check a cookie credential periodically.
async fn forward_events(
    state: Arc<ServerState>,
    credential: Credential,
    out: mpsc::Sender<Message>,
    cursor: SharedCursor,
) {
    let mut seq = state.event_seq.clone();
    let mut reauth = tokio::time::interval(WS_REAUTH_INTERVAL);
    reauth.tick().await;
    loop {
        tokio::select! {
            changed = seq.changed() => {
                if changed.is_err() {
                    return;
                }
            }
            _ = reauth.tick() => {
                if !state.credential_valid(&credential) {
                    let _ = out.send(close_message(WS_CLOSE_POLICY, "session expired")).await;
                    return;
                }
                continue;
            }
        }
        let mut cursor = cursor.lock().await;
        if queue_events(&state, &credential, &mut cursor, &out)
            .await
            .is_err()
        {
            return;
        }
    }
}

/// Static workbench assets: `GET`/`HEAD` only, no credentials, confined to the assets directory.
///
/// Every asset has an `ETag`, and the files whose name contains a hash of their content are never
/// asked for again. Text is compressed for clients that accept gzip.
async fn static_asset(
    State(state): State<Arc<ServerState>>,
    method: Method,
    uri: Uri,
    request_headers: HeaderMap,
) -> Response {
    if method != Method::GET && method != Method::HEAD {
        let mut response = error_response(StatusCode::METHOD_NOT_ALLOWED, "method not allowed");
        response
            .headers_mut()
            .insert(header::ALLOW, HeaderValue::from_static("GET, HEAD"));
        return response;
    }
    let Some(relative) = asset_relative_path(uri.path()) else {
        return error_response(StatusCode::NOT_FOUND, "not found");
    };
    let content_type = content_type_for(&relative);
    let cache_control = if has_hashed_name(&relative) {
        "public, max-age=31536000, immutable"
    } else {
        "no-cache"
    };
    let text = content_type.starts_with("text/")
        || matches!(content_type, "image/svg+xml" | "application/json");
    let gzip = text && accepts_gzip(&request_headers);
    let asset = tokio::task::spawn_blocking(move || {
        let bytes = read_asset(&state.assets, &relative)?;
        let etag = etag_of(&bytes);
        if names_etag(&request_headers, &etag) {
            return Some((etag, None, None));
        }
        if gzip && bytes.len() >= MIN_GZIP_BYTES {
            return Some((etag, Some("gzip"), Some(gzip_bytes(&bytes).ok()?)));
        }
        Some((etag, None, Some(bytes)))
    })
    .await
    .ok()
    .flatten();
    let Some((etag, encoding, body)) = asset else {
        return error_response(StatusCode::NOT_FOUND, "not found");
    };
    let mut response = match body {
        Some(bytes) => ([(header::CONTENT_TYPE, content_type)], bytes).into_response(),
        None => StatusCode::NOT_MODIFIED.into_response(),
    };
    let headers = response.headers_mut();
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static(cache_control),
    );
    if let Ok(etag) = HeaderValue::from_str(&etag) {
        headers.insert(header::ETAG, etag);
    }
    if text {
        headers.insert(header::VARY, HeaderValue::from_static("Accept-Encoding"));
    }
    if let Some(encoding) = encoding {
        headers.insert(header::CONTENT_ENCODING, HeaderValue::from_static(encoding));
    }
    response
}

/// Whether this is a file of `assets/` that the UI build named after its content
/// (`index-D-dOO396.js`): eight characters of URL-safe base64 after a `-`. Changed content gets
/// another name. An all-lowercase ending can be a word (`app-settings.js`) and does not count.
fn has_hashed_name(relative: &Path) -> bool {
    let Some(stem) = relative.file_stem().and_then(OsStr::to_str) else {
        return false;
    };
    let Some((name, hash)) = stem
        .len()
        .checked_sub(8)
        .and_then(|at| stem.split_at_checked(at))
    else {
        return false;
    };
    relative.starts_with("assets")
        && name.ends_with('-')
        && hash
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        && hash
            .bytes()
            .any(|b| b.is_ascii_digit() || b.is_ascii_uppercase())
}

/// A weak validator, because the compressed and the plain body share it.
fn etag_of(bytes: &[u8]) -> String {
    let mut hasher = DefaultHasher::new();
    hasher.write(bytes);
    format!("W/\"{:x}-{:016x}\"", bytes.len(), hasher.finish())
}

/// The comma-separated elements of every `name` header.
fn header_elements(headers: &HeaderMap, name: HeaderName) -> impl Iterator<Item = &str> {
    headers
        .get_all(name)
        .into_iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .map(str::trim)
}

/// Whether `If-None-Match` names `etag`: the client already has this content.
fn names_etag(headers: &HeaderMap, etag: &str) -> bool {
    let opaque = etag.trim_start_matches("W/");
    header_elements(headers, header::IF_NONE_MATCH)
        .any(|known| known == "*" || known.trim_start_matches("W/") == opaque)
}

/// Whether `Accept-Encoding` names gzip and does not refuse it (`gzip;q=0`).
fn accepts_gzip(headers: &HeaderMap) -> bool {
    header_elements(headers, header::ACCEPT_ENCODING).any(|coding| {
        let (name, parameters) = coding.split_once(';').unwrap_or((coding, ""));
        let refused = parameters.split_once('=').is_some_and(|(key, weight)| {
            key.trim().eq_ignore_ascii_case("q") && weight.trim().parse() == Ok(0.0f32)
        });
        name.trim().eq_ignore_ascii_case("gzip") && !refused
    })
}

fn gzip_bytes(bytes: &[u8]) -> std::io::Result<Vec<u8>> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(bytes)?;
    encoder.finish()
}

/// The asset path relative to the assets directory: percent-decoded plain segments only (no
/// `.`/`..`, hidden files, backslashes or NULs); `/` maps to `index.html`.
fn asset_relative_path(path: &str) -> Option<PathBuf> {
    let decoded = percent_decode(path)?;
    let mut relative = PathBuf::new();
    for segment in decoded.split('/') {
        if segment.is_empty() {
            continue;
        }
        if segment.starts_with('.') || segment.contains(['\\', '\0', ':']) {
            return None;
        }
        relative.push(segment);
    }
    if relative.as_os_str().is_empty() {
        relative.push("index.html");
    }
    Some(relative)
}

/// Read a regular file beneath the assets directory: its canonical path must stay beneath the
/// directory (symbolic links may not escape), and it is opened by a descriptor walk of that
/// canonical path that never follows a symbolic link, then `fstat`ed and read from the same
/// descriptor, so swapping a directory or the file for a link after the check cannot redirect
/// the read.
fn read_asset(assets: &WorkspaceRootPolicy, relative: &Path) -> Option<Vec<u8>> {
    let root = assets.root()?;
    let opened = assets.open_confined_read(&root.join(relative)).ok()?;
    let metadata = opened.file.metadata().ok()?;
    if !metadata.is_file() || metadata.len() > MAX_ASSET_BYTES {
        return None;
    }
    let mut bytes = Vec::new();
    opened
        .file
        .take(MAX_ASSET_BYTES + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    (bytes.len() as u64 <= MAX_ASSET_BYTES).then_some(bytes)
}

fn content_type_for(path: &Path) -> &'static str {
    let extension = path
        .extension()
        .and_then(OsStr::to_str)
        .map(str::to_ascii_lowercase);
    match extension.as_deref() {
        Some("html" | "htm") => "text/html; charset=utf-8",
        Some("js" | "mjs") => "text/javascript; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("svg") => "image/svg+xml",
        Some("json" | "map") => "application/json",
        Some("woff2") => "font/woff2",
        Some("woff") => "font/woff",
        Some("ttf") => "font/ttf",
        Some("otf") => "font/otf",
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("gif") => "image/gif",
        Some("webp") => "image/webp",
        Some("ico") => "image/x-icon",
        Some("txt") => "text/plain; charset=utf-8",
        Some("wasm") => "application/wasm",
        _ => "application/octet-stream",
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    #[derive(Debug, Parser)]
    struct Wrapper {
        #[command(flatten)]
        serve: ServeArgs,
    }

    fn parse(args: &[&str]) -> Result<ServeArgs, clap::Error> {
        Wrapper::try_parse_from(std::iter::once("serve").chain(args.iter().copied()))
            .map(|w| w.serve)
    }

    #[test]
    fn flags_parse_with_loopback_defaults_and_documented_constraints() {
        let defaults = parse(&[]).unwrap();
        assert_eq!(defaults.bind, DEFAULT_BIND.parse::<SocketAddr>().unwrap());
        assert!(defaults.bind.ip().is_loopback());
        assert_eq!(defaults.assets_dir, None);
        assert_eq!(defaults.workspace_root, None);
        assert_eq!((defaults.auth_token, defaults.token_file), (None, None));
        assert!(!defaults.allow_remote && defaults.allowed_origins.is_empty());
        assert!(!defaults.allow_shell);
        assert!(!defaults.allow_network);

        let full = parse(&[
            "--bind",
            "0.0.0.0:8787",
            "--assets-dir",
            "share/rustata/ui",
            "--workspace-root",
            "/data/project",
            "--token-file",
            "token.txt",
            "--allow-remote",
            "--allow-shell",
            "--allow-network",
            "--allowed-origin",
            "https://hpc.example.org",
            "--allowed-origin",
            "http://localhost:5173",
        ])
        .unwrap();
        assert_eq!(full.bind.port(), 8787);
        assert_eq!(full.assets_dir, Some(PathBuf::from("share/rustata/ui")));
        assert_eq!(full.workspace_root, Some(PathBuf::from("/data/project")));
        assert_eq!(full.token_file, Some(PathBuf::from("token.txt")));
        assert!(full.allow_remote);
        assert!(full.allow_shell);
        assert!(full.allow_network);
        assert_eq!(
            full.allowed_origins,
            ["https://hpc.example.org", "http://localhost:5173"]
        );
        assert!(check_bind_policy(&full).is_ok());

        // `--auth-token` and `--token-file` are exclusive; `--allow-remote` needs an origin.
        assert!(parse(&["--auth-token", "a", "--token-file", "t"]).is_err());
        assert!(parse(&["--allow-remote"]).is_err());
        assert!(parse(&["--bind", "not-an-address"]).is_err());
    }

    #[test]
    fn non_loopback_bind_needs_remote_opt_in_token_and_origin() {
        let token = "x".repeat(40);
        for (args, missing) in [
            (vec!["--bind", "0.0.0.0:0"], 3),
            (
                vec![
                    "--bind",
                    "0.0.0.0:0",
                    "--allowed-origin",
                    "https://a.example",
                ],
                2,
            ),
            (
                vec![
                    "--bind",
                    "192.168.1.5:0",
                    "--allow-remote",
                    "--allowed-origin",
                    "https://a.example",
                ],
                1,
            ),
            (vec!["--bind", "0.0.0.0:0", "--auth-token", &token], 2),
        ] {
            let parsed = parse(&args).unwrap();
            let error = check_bind_policy(&parsed).unwrap_err();
            assert_eq!(error.rc, RC_INVALID);
            assert!(error.message.contains("refusing to listen"), "{args:?}");
            assert_eq!(
                error.message.matches(", ").count() + 1,
                missing,
                "{args:?}: {}",
                error.message
            );
        }
        let remote = parse(&[
            "--bind",
            "0.0.0.0:0",
            "--allow-remote",
            "--auth-token",
            &token,
            "--allowed-origin",
            "https://a.example",
        ])
        .unwrap();
        assert!(check_bind_policy(&remote).is_ok());
        for loopback in ["127.0.0.1:0", "[::1]:0", "127.0.0.2:9"] {
            assert!(check_bind_policy(&parse(&["--bind", loopback]).unwrap()).is_ok());
        }
    }

    #[test]
    fn origins_normalize_like_browsers_and_reject_non_origins() {
        let origin = Origin::parse("HTTPS://HPC.Example.org:443/").unwrap();
        assert_eq!(origin.to_string(), "https://hpc.example.org");
        assert_eq!(
            Origin::parse("http://127.0.0.1:8787").unwrap(),
            Origin::http("127.0.0.1", 8787)
        );
        assert_eq!(
            Origin::parse("http://[::1]:9000").unwrap().to_string(),
            "http://[::1]:9000"
        );
        assert_eq!(
            Origin::parse("http://localhost").unwrap().to_string(),
            "http://localhost"
        );
        for bad in [
            "null",
            "",
            "file:///etc",
            "http://",
            "http://a.example/path",
            "http://user@a.example",
            "http://a.example?x=1",
            "http://a.example:99999",
            "http://a.example:",
            "http://a b",
            "ws://a.example",
            "http://[zz]:1",
        ] {
            assert!(Origin::parse(bad).is_none(), "{bad:?} is not an origin");
        }
    }

    #[test]
    fn hosts_match_bound_loopback_names_and_allowed_origins() {
        let local: SocketAddr = "127.0.0.1:4321".parse().unwrap();
        let origins = self_origins(local);
        let matches = |host: &str| {
            let (name, port) = split_host_port(host).unwrap();
            origins
                .iter()
                .any(|origin| origin.matches_host(&name, port))
        };
        for good in ["127.0.0.1:4321", "LOCALHOST:4321", "[::1]:4321"] {
            assert!(matches(good), "{good}");
        }
        for bad in [
            "127.0.0.1:4322",
            "127.0.0.1",
            "evil.example:4321",
            "127.0.0.2:4321",
        ] {
            assert!(!matches(bad), "{bad}");
        }
        assert!(split_host_port("evil.example:4321/x").is_none());

        let remote = Origin::parse("https://hpc.example.org").unwrap();
        assert!(remote.matches_host("hpc.example.org", None));
        assert!(remote.matches_host("hpc.example.org", Some(443)));
        assert!(!remote.matches_host("hpc.example.org", Some(80)));

        let lan: SocketAddr = "192.168.1.5:80".parse().unwrap();
        let lan_origins = self_origins(lan);
        assert_eq!(lan_origins, vec![Origin::http("192.168.1.5", 80)]);
        assert!(lan_origins[0].matches_host("192.168.1.5", None));
        let any: SocketAddr = "0.0.0.0:8787".parse().unwrap();
        assert_eq!(self_origins(any).len(), 3);
    }

    #[test]
    fn credentials_parse_from_headers_but_never_from_queries() {
        let mut headers = HeaderMap::new();
        assert!(bearer_token(&headers).is_none());
        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer abc"),
        );
        assert_eq!(bearer_token(&headers), Some(Ok("abc")));
        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("bearer  xyz "),
        );
        assert_eq!(bearer_token(&headers), Some(Ok("xyz")));
        for bad in ["Basic abc", "Bearer", "Bearer ", "abc"] {
            headers.insert(header::AUTHORIZATION, HeaderValue::from_static(bad));
            assert_eq!(bearer_token(&headers), Some(Err(())), "{bad}");
        }
        headers.append(header::AUTHORIZATION, HeaderValue::from_static("Bearer a"));
        assert_eq!(bearer_token(&headers), Some(Err(())), "repeated header");

        let mut cookies = HeaderMap::new();
        cookies.insert(
            header::COOKIE,
            HeaderValue::from_static("theme=dark; rustata_session=s1 ; other=x"),
        );
        cookies.append(
            header::COOKIE,
            HeaderValue::from_static("rustata_session=\"s2\""),
        );
        assert_eq!(session_cookies(&cookies), vec!["s1", "s2"]);

        for (uri, carries) in [
            ("/ws?token=abc", true),
            ("/ws?x=1&TOKEN=abc", true),
            ("/ws?%74oken=abc", true),
            ("/api/rpc?access_token=1", true),
            ("/ws?tokens=1", false),
            ("/ws?x=token", false),
            ("/ws", false),
        ] {
            let uri: Uri = uri.parse().unwrap();
            assert_eq!(query_carries_token(&uri), carries, "{uri}");
        }
    }

    #[test]
    fn cookie_sessions_mint_validate_revoke_and_cap() {
        let sessions = CookieSessions::default();
        let id = sessions.mint().unwrap();
        assert_eq!(id.len(), 2 * auth::MIN_TOKEN_BYTES);
        assert!(sessions.is_valid(&id));
        assert!(!sessions.is_valid("forged"));
        assert!(!sessions.is_valid(""));
        sessions.revoke(&id);
        assert!(!sessions.is_valid(&id));
        let first = sessions.mint().unwrap();
        for _ in 0..MAX_COOKIE_SESSIONS {
            sessions.mint().unwrap();
        }
        assert_eq!(sessions.lock().len(), MAX_COOKIE_SESSIONS);
        assert!(!sessions.is_valid(&first), "the oldest session is evicted");
    }

    #[test]
    fn asset_paths_are_confined_plain_segments() {
        assert_eq!(asset_relative_path("/"), Some(PathBuf::from("index.html")));
        assert_eq!(
            asset_relative_path("/assets/app.js"),
            Some(PathBuf::from("assets/app.js"))
        );
        assert_eq!(
            asset_relative_path("//assets//a%20b.css"),
            Some(PathBuf::from("assets/a b.css"))
        );
        for bad in [
            "/../secret",
            "/assets/../../secret",
            "/%2e%2e/secret",
            "/%2E%2E%2Fsecret",
            "/.env",
            "/assets/..%5c..%5csecret",
            "/a%00b",
            "/%zz",
            "/C:/x",
        ] {
            assert_eq!(asset_relative_path(bad), None, "{bad}");
        }
        assert_eq!(
            content_type_for(Path::new("index.html")),
            "text/html; charset=utf-8"
        );
        assert!(content_type_for(Path::new("a/b.JS")).starts_with("text/javascript"));
        assert!(content_type_for(Path::new("x.mjs")).starts_with("text/javascript"));
        assert!(content_type_for(Path::new("s.css")).starts_with("text/css"));
        assert_eq!(content_type_for(Path::new("f.svg")), "image/svg+xml");
        assert_eq!(content_type_for(Path::new("f.woff2")), "font/woff2");
        assert_eq!(
            content_type_for(Path::new("blob")),
            "application/octet-stream"
        );
    }

    #[test]
    fn only_names_with_a_content_hash_are_cached_for_good() {
        for hashed in [
            "assets/index-D-dOO396.js",
            "assets/style-J-ZKmzvt.css",
            "assets/inter-greek-wght-normal-CkhJZR-_.woff2",
            "assets/inter-vietnamese-wght-normal-CBcvBZtf.woff2",
        ] {
            assert!(has_hashed_name(Path::new(hashed)), "{hashed}");
        }
        for plain in [
            "index.html",
            "index-D-dOO396.js",
            "assets/app.js",
            "assets/app-settings.js",
            "assets/D-dOO396.js",
            "assets/index-D.dOO396.js",
            "assets/\u{e9}\u{e9}\u{e9}\u{e9}a-1234567.js",
        ] {
            assert!(!has_hashed_name(Path::new(plain)), "{plain}");
        }
    }

    #[test]
    fn request_headers_decide_encoding_and_revalidation() {
        let headers = |name: HeaderName, value: &'static str| {
            HeaderMap::from_iter([(name, HeaderValue::from_static(value))])
        };
        for (value, accepted) in [
            ("gzip, deflate, br, zstd", true),
            ("br;q=1.0, GZIP;q=0.5", true),
            ("gzip;q=0", false),
            ("gzip; q=0.000, br", false),
            ("identity", false),
            ("*", false),
            ("", false),
        ] {
            let headers = headers(header::ACCEPT_ENCODING, value);
            assert_eq!(accepts_gzip(&headers), accepted, "{value:?}");
        }
        assert!(!accepts_gzip(&HeaderMap::new()));
        for (value, known) in [
            ("W/\"5-ab\"", true),
            ("\"5-ab\"", true),
            ("\"x\", W/\"5-ab\"", true),
            ("*", true),
            ("W/\"5-ac\"", false),
            ("5-ab", false),
        ] {
            let headers = headers(header::IF_NONE_MATCH, value);
            assert_eq!(names_etag(&headers, "W/\"5-ab\""), known, "{value:?}");
        }
    }

    #[test]
    fn tokens_must_be_long_printable_and_token_files_private() {
        assert!(validate_token(&"a".repeat(auth::MIN_TOKEN_BYTES), "t").is_ok());
        assert!(validate_token(&"a".repeat(auth::MIN_TOKEN_BYTES - 1), "t").is_err());
        assert!(validate_token(&format!("{} b", "a".repeat(40)), "t").is_err());
        let generated = generate_secret().unwrap();
        assert_eq!(generated.len(), 64);
        assert!(generated.bytes().all(|b| b.is_ascii_hexdigit()));
        assert_ne!(generated, generate_secret().unwrap());
        assert_eq!(hex(&[0x00, 0xab, 0xff]), "00abff");

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("token");
        let args = parse(&["--token-file", path.to_str().unwrap()]).unwrap();
        let (token, source) = resolve_token(&args).unwrap();
        assert_eq!(
            source,
            TokenSource::File {
                path: path.clone(),
                created: true
            }
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap().trim(), token);
        let (again, source) = resolve_token(&args).unwrap();
        assert_eq!(again, token);
        assert!(matches!(source, TokenSource::File { created: false, .. }));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
            let error = resolve_token(&args).unwrap_err();
            assert!(error.message.contains("chmod 600"), "{}", error.message);
        }
    }
}
