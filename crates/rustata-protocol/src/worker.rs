//! The per-session worker thread and the thread-safe [`ProtocolSession`] handle.
//!
//! One worker thread owns the [`StataSession`] and executes queued requests strictly in
//! arrival order. `session.cancel`, `session.info` and `events.poll` never queue: they are
//! answered on the caller's thread, so a cancel reaches a running request immediately through
//! the shared kernel [`CancelToken`].

use std::collections::BTreeSet;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::Duration;

use rustata_kernel::session::AdoSysdirs;
use rustata_kernel::{
    CancelToken, MemoryFs, OutputSink, SessionCheckpoint, SessionError, StataSession,
    WorkspaceRootPolicy,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::events::{Event, EventKind, EventRing};
use crate::handlers::{self, OUT_OF_BAND_METHODS, StateMark, WORKER_METHODS};
use crate::heap;
use crate::paths;
use crate::rpc::{
    Params, RpcError, RpcRequest, RpcResponse, parse_request_text, parse_request_value,
};
use crate::{DEFAULT_EVENT_CAPACITY, DEFAULT_MAX_OUTPUT_BYTES, PROTOCOL_VERSION, codes};

/// Largest `events.poll` batch.
pub const MAX_POLL_EVENTS: u64 = 1024;
/// Longest `events.poll` wait.
pub const MAX_POLL_TIMEOUT_MS: u64 = 30_000;

/// Requests that follow each other faster than this use the memory that the last one freed.
const IDLE_BEFORE_RELEASE: Duration = Duration::from_millis(200);

/// Which files the commands and the file methods of a session reach.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum FileAccess {
    /// Only what lies beneath [`ProtocolConfig::workspace_root`]. `serve` always runs like this:
    /// whoever has its link and token must not get the rest of the disk.
    #[default]
    Workspace,
    /// Every file the user of this process reaches, as with `rustata run`. For the desktop app,
    /// where the person at the window is that user. The root is then only where the relative
    /// paths of the file methods start.
    Everywhere,
}

/// Configuration of one protocol session.
#[derive(Debug, Clone)]
pub struct ProtocolConfig {
    /// Directory the session is confined to (canonicalized at start); with
    /// [`FileAccess::Everywhere`], the directory it starts in.
    pub workspace_root: PathBuf,
    pub file_access: FileAccess,
    pub session_id: String,
    /// Ado system directories; `None` keeps the kernel defaults derived from `HOME`.
    pub ado_sysdirs: Option<AdoSysdirs>,
    /// Authorise the session's user ado directories (`ado_sysdirs`, else
    /// [`AdoSysdirs::from_env`]) even when they lie outside `workspace_root`: commands may read
    /// there and package commands (`ssc`, `net install`, `ado uninstall`) may install there (see
    /// [`WorkspaceRootPolicy::grant_ado_dirs`]). Off by default and in `serve`; without effect
    /// where every file is within reach.
    pub grant_ado_sysdirs: bool,
    /// Dispatch priority between native community fast paths and disk `.ado` files.
    pub community_dispatch_policy: rustata_kernel::CommunityDispatchPolicy,
    /// Policy controlling OS subprocess execution (`shell` / `!`). Hard-disabled by default for
    /// `serve` and desktop sessions unless explicitly opted in.
    pub shell_policy: rustata_kernel::ShellPolicy,
    /// Policy controlling live network package fetches (`ssc` / `net` over HTTPS). Hard-disabled
    /// by default, so `serve` needs `--allow-network`; the desktop app opts in.
    pub network_policy: rustata_kernel::NetworkPolicy,
    /// Optional explicit CPU processor limit (`set processors <N>` / `--threads <N>`).
    /// `None` uses the kernel's `RUSTATA_THREADS` / `RAYON_NUM_THREADS` / host CPU default.
    pub threads: Option<usize>,
    /// Additional Rustata/MP work is bounded by the session processor limit.
    pub mp_threads: rustata_kernel::parallel::MpThreads,
    pub event_capacity: usize,
    pub max_output_bytes: usize,
    /// Stack size of the worker thread (deeply nested programs recurse).
    pub worker_stack_bytes: usize,
}

impl ProtocolConfig {
    #[must_use]
    pub fn new(workspace_root: impl Into<PathBuf>) -> Self {
        Self {
            workspace_root: workspace_root.into(),
            file_access: FileAccess::default(),
            session_id: "session-1".to_string(),
            ado_sysdirs: None,
            grant_ado_sysdirs: false,
            community_dispatch_policy: rustata_kernel::CommunityDispatchPolicy::Auto,
            shell_policy: rustata_kernel::ShellPolicy::Denied,
            network_policy: rustata_kernel::NetworkPolicy::Offline,
            threads: None,
            mp_threads: rustata_kernel::parallel::MpThreads::Auto,
            event_capacity: DEFAULT_EVENT_CAPACITY,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            worker_stack_bytes: 64 * 1024 * 1024,
        }
    }
}

/// State shared between the worker thread and callers.
pub(crate) struct Shared {
    pub(crate) events: EventRing,
    pub(crate) cancel: CancelToken,
    /// Id of the request the worker is executing (`Some(Null)` for a session task).
    running: Mutex<Option<Value>>,
    /// Set (under the `running` lock) by [`ProtocolSession::shutdown`] before it cancels the
    /// in-flight job: every job the worker dequeues afterwards is answered `SESSION_CLOSED`
    /// without executing, and every new submission is refused.
    closed: AtomicBool,
    pub(crate) max_output_bytes: usize,
    session_id: String,
    workspace_name: String,
    /// The root of a session with [`FileAccess::Everywhere`].
    open_root: Option<PathBuf>,
}

impl Shared {
    /// Where relative paths start in a session that may open every file, `None` in others.
    pub(crate) fn open_root(&self) -> Option<&Path> {
        self.open_root.as_deref()
    }

    fn running(&self) -> MutexGuard<'_, Option<Value>> {
        self.running.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Mark `id` as executing, unless the session is closed (`false`: do not execute). Checked
    /// under the `running` lock, so a concurrent [`ProtocolSession::shutdown`] either sees this
    /// job running (and cancels it) or this job sees the session closed.
    fn begin(&self, id: &Value) -> bool {
        let mut running = self.running();
        if self.is_closed() {
            return false;
        }
        *running = Some(id.clone());
        true
    }

    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    /// Publish the rest of the request's output, then clear the in-flight marker and re-arm the
    /// cancel token atomically with respect to `session.cancel`, so a late cancel can never leak
    /// into the next request.
    fn finish(&self) {
        self.events.end_output();
        let mut running = self.running();
        *running = None;
        self.cancel.reset();
    }

    fn info_json(&self) -> Value {
        let mut methods: Vec<&str> = WORKER_METHODS
            .iter()
            .chain(OUT_OF_BAND_METHODS.iter())
            .copied()
            .collect();
        methods.sort_unstable();
        let running = self.running().clone();
        json!({
            "protocol_version": PROTOCOL_VERSION,
            "session_id": self.session_id,
            "workspace": self.workspace_name,
            "busy": running.is_some(),
            "request_id": running.unwrap_or(Value::Null),
            "last_event_seq": self.events.last_seq(),
            "event_capacity": self.events.capacity(),
            "methods": methods,
        })
    }

    fn poll_events_json_inner(&self, params: &Value, allow_wait: bool) -> Result<Value, RpcError> {
        let params = Params::new(params);
        let after = params.u64_or("after", 0)?;
        let max = params.u64_or("max", 256)?;
        if max == 0 || max > MAX_POLL_EVENTS {
            return Err(RpcError::invalid_params(format!(
                "params.max must be between 1 and {MAX_POLL_EVENTS}"
            )));
        }
        let timeout_ms = params.u64_or("timeout_ms", 0)?;
        if timeout_ms > MAX_POLL_TIMEOUT_MS {
            return Err(RpcError::invalid_params(format!(
                "params.timeout_ms must be at most {MAX_POLL_TIMEOUT_MS}"
            )));
        }
        let max = usize::try_from(max).unwrap_or(usize::MAX);
        let batch = if !allow_wait || timeout_ms == 0 {
            self.events.since(after, max)
        } else {
            self.events
                .wait_since(after, max, Duration::from_millis(timeout_ms))
        };
        serde_json::to_value(batch).map_err(|err| RpcError::internal(err.to_string()))
    }

    fn poll_events_json(&self, params: &Value) -> Result<Value, RpcError> {
        self.poll_events_json_inner(params, true)
    }

    fn poll_events_nowait_json(&self, params: &Value) -> Result<Value, RpcError> {
        self.poll_events_json_inner(params, false)
    }

    fn current_id(&self) -> Value {
        self.running().clone().unwrap_or(Value::Null)
    }
}

/// Delivers a task's result to its caller (run after the task's events are published).
type Deliver = Box<dyn FnOnce() + Send>;
type SessionTask = Box<dyn FnOnce(&mut StataSession) -> Deliver + Send>;

enum Job {
    Rpc {
        request: RpcRequest,
        reply: Sender<RpcResponse>,
    },
    Task(SessionTask),
}

enum Pending {
    Ready(RpcResponse),
    Waiting {
        id: Value,
        rx: Receiver<RpcResponse>,
    },
}

/// A response that may still be executing on the worker.
pub struct PendingResponse {
    inner: Option<Pending>,
}

impl PendingResponse {
    fn ready(response: RpcResponse) -> Self {
        Self {
            inner: Some(Pending::Ready(response)),
        }
    }

    /// Block until the response is available.
    #[must_use]
    pub fn wait(mut self) -> RpcResponse {
        match self.inner.take() {
            Some(Pending::Ready(response)) => response,
            Some(Pending::Waiting { id, rx }) => rx.recv().unwrap_or_else(|_| closed(id)),
            None => closed(Value::Null),
        }
    }

    /// Wait at most `timeout`; `None` means still running (call again later).
    pub fn wait_timeout(&mut self, timeout: Duration) -> Option<RpcResponse> {
        match self.inner.take()? {
            Pending::Ready(response) => Some(response),
            Pending::Waiting { id, rx } => match rx.recv_timeout(timeout) {
                Ok(response) => Some(response),
                Err(RecvTimeoutError::Disconnected) => Some(closed(id)),
                Err(RecvTimeoutError::Timeout) => {
                    self.inner = Some(Pending::Waiting { id, rx });
                    None
                }
            },
        }
    }
}

fn closed_error() -> RpcError {
    RpcError::new(codes::SESSION_CLOSED, "session is closed")
}

fn closed(id: Value) -> RpcResponse {
    RpcResponse::failure(id, closed_error())
}

/// Thread-safe handle to one serialized kernel session.
pub struct ProtocolSession {
    shared: Arc<Shared>,
    jobs: Mutex<Option<Sender<Job>>>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl ProtocolSession {
    /// Start the worker thread for a session on `config.workspace_root`.
    pub fn start(config: ProtocolConfig) -> std::io::Result<Self> {
        if config.threads == Some(0) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "threads must be a positive integer",
            ));
        }
        let (mut policy, root, open_root) = match config.file_access {
            FileAccess::Workspace => {
                let policy = WorkspaceRootPolicy::confined(&config.workspace_root)?;
                let root = policy
                    .root()
                    .map_or_else(|| config.workspace_root.clone(), PathBuf::from);
                (policy, root, None)
            }
            FileAccess::Everywhere => {
                let root = paths::plain(&config.workspace_root);
                if !std::fs::metadata(&root)?.is_dir() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::NotADirectory,
                        format!("{} is not a directory", root.display()),
                    ));
                }
                (WorkspaceRootPolicy::Unrestricted, root.clone(), Some(root))
            }
        };
        let workspace_name = root
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "/".to_string());
        let shared = Arc::new(Shared {
            events: EventRing::new(config.event_capacity),
            cancel: CancelToken::new(),
            running: Mutex::new(None),
            closed: AtomicBool::new(false),
            max_output_bytes: config.max_output_bytes.max(1),
            session_id: config.session_id.clone(),
            workspace_name,
            open_root,
        });
        let (jobs_tx, jobs_rx) = mpsc::channel::<Job>();
        let worker_shared = Arc::clone(&shared);
        let session_id = config.session_id.clone();
        let sysdirs = config.ado_sysdirs.clone().or_else(|| {
            if config.grant_ado_sysdirs {
                Some(AdoSysdirs::from_env())
            } else if config.network_policy == rustata_kernel::NetworkPolicy::Allowed {
                let ws_ado = root.join(".rustata").join("ado");
                Some(rustata_kernel::session::AdoSysdirs {
                    personal: Some(ws_ado.join("personal")),
                    plus: Some(ws_ado.join("plus")),
                    oldplace: Some(ws_ado),
                })
            } else {
                None
            }
        });
        if let Some(dirs) = sysdirs.as_ref().filter(|_| config.grant_ado_sysdirs) {
            let dirs = [&dirs.personal, &dirs.plus, &dirs.oldplace];
            policy.grant_ado_dirs(dirs.into_iter().flatten().map(PathBuf::as_path));
        }
        let community_dispatch_policy = config.community_dispatch_policy;
        let shell_policy = config.shell_policy;
        let network_policy = config.network_policy;
        let threads = config.threads;
        let mp_threads = config.mp_threads;
        let worker = std::thread::Builder::new()
            .name(format!("rustata-session-{session_id}"))
            .stack_size(config.worker_stack_bytes.max(2 * 1024 * 1024))
            .spawn(move || {
                let mut session = StataSession::with_id(&session_id, &root);
                session.set_workspace_policy(policy);
                session.set_cancel_token(worker_shared.cancel.clone());
                session.set_community_dispatch_policy(community_dispatch_policy);
                session.set_shell_policy(shell_policy);
                session.set_network_policy(network_policy);
                session.set_shows_windows(true);
                session.set_mp_threads(mp_threads);
                if let Some(n) = threads {
                    let _ = session.set_processors(n.max(1));
                }
                if let Some(sysdirs) = sysdirs {
                    session.set_ado_sysdirs(sysdirs);
                }
                let sink_shared = Arc::clone(&worker_shared);
                session.set_output_sink(Some(OutputSink::new(move |text| {
                    sink_shared
                        .events
                        .push_output(sink_shared.current_id(), text);
                })));
                worker_loop(&mut session, &worker_shared, &jobs_rx);
            })?;
        Ok(Self {
            shared,
            jobs: Mutex::new(Some(jobs_tx)),
            worker: Mutex::new(Some(worker)),
        })
    }

    #[must_use]
    pub fn session_id(&self) -> &str {
        &self.shared.session_id
    }

    /// The session's event ring (transports push or poll from it).
    #[must_use]
    pub fn events(&self) -> &EventRing {
        &self.shared.events
    }

    /// True while the worker is executing a request or task.
    #[must_use]
    pub fn is_busy(&self) -> bool {
        self.shared.running().is_some()
    }

    fn send(&self, job: Job) -> Result<(), RpcError> {
        let jobs = self.jobs.lock().unwrap_or_else(PoisonError::into_inner);
        let sender = jobs.as_ref().ok_or_else(closed_error)?;
        sender.send(job).map_err(|_| closed_error())
    }

    /// Whether [`Self::shutdown`] has closed the session.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.shared.is_closed()
    }

    /// Route a decoded request: out-of-band methods answer now, worker methods queue. A closed
    /// session answers every request `SESSION_CLOSED`.
    #[must_use]
    pub fn submit(&self, request: RpcRequest) -> PendingResponse {
        let id = request.id.clone();
        if self.shared.is_closed() {
            return PendingResponse::ready(closed(id));
        }
        let method = request.method.as_str();
        if OUT_OF_BAND_METHODS.contains(&method) {
            let result = match method {
                "session.cancel" => Ok(self.cancel()),
                "session.info" => Ok(self.info()),
                _ => self.poll_events(&request.params),
            };
            return PendingResponse::ready(match result {
                Ok(value) => RpcResponse::success(id, value),
                Err(error) => RpcResponse::failure(id, error),
            });
        }
        if !WORKER_METHODS.contains(&method) {
            return PendingResponse::ready(RpcResponse::failure(
                id,
                RpcError::new(
                    codes::METHOD_NOT_FOUND,
                    format!("method not found: {method}"),
                ),
            ));
        }
        let (reply, rx) = mpsc::channel();
        match self.send(Job::Rpc { request, reply }) {
            Ok(()) => PendingResponse {
                inner: Some(Pending::Waiting { id, rx }),
            },
            Err(error) => PendingResponse::ready(RpcResponse::failure(id, error)),
        }
    }

    /// Execute a decoded request and wait for its response.
    #[must_use]
    pub fn handle(&self, request: RpcRequest) -> RpcResponse {
        self.submit(request).wait()
    }

    /// Execute a JSON value request (validating the envelope first).
    #[must_use]
    pub fn handle_value(&self, value: Value) -> Value {
        match parse_request_value(value) {
            Ok(request) => self.handle(request).to_value(),
            Err(response) => response.to_value(),
        }
    }

    /// Execute JSON request text and return JSON response text.
    #[must_use]
    pub fn handle_json(&self, text: &str) -> String {
        match parse_request_text(text) {
            Ok(request) => self.handle(request).to_json(),
            Err(response) => response.to_json(),
        }
    }

    /// Request cancellation of the in-flight request (no effect when idle).
    pub fn cancel(&self) -> Value {
        let running = self.shared.running();
        match &*running {
            Some(id) => {
                self.shared.cancel.cancel();
                json!({ "requested": true, "request_id": id })
            }
            None => json!({ "requested": false, "request_id": Value::Null }),
        }
    }

    fn info(&self) -> Value {
        self.shared.info_json()
    }

    fn poll_events(&self, params: &Value) -> Result<Value, RpcError> {
        self.shared.poll_events_json(params)
    }

    /// Run `task` on the worker thread with exclusive access to the session (serialized with
    /// requests; state changes publish events like any request).
    pub fn run_on_session<R, F>(&self, task: F) -> Result<R, RpcError>
    where
        F: FnOnce(&mut StataSession) -> R + Send + 'static,
        R: Send + 'static,
    {
        if self.shared.is_closed() {
            return Err(closed_error());
        }
        let (tx, rx) = mpsc::channel();
        self.send(Job::Task(Box::new(move |session| {
            let result = task(session);
            Box::new(move || {
                let _ = tx.send(result);
            })
        })))?;
        rx.recv().map_err(|_| {
            if self.shared.is_closed() {
                closed_error()
            } else {
                RpcError::internal("session task did not complete (it panicked)")
            }
        })
    }

    /// Close the session: refuse new requests, cancel the in-flight one, answer every queued
    /// request `SESSION_CLOSED` WITHOUT executing it, and join the worker.
    pub fn shutdown(&self) {
        let sender = self
            .jobs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if sender.is_none() {
            return;
        }
        {
            // `closed` is set under the `running` lock BEFORE the in-flight job is cancelled, so
            // no queued job can start after this point (see `Shared::begin`).
            let running = self.shared.running();
            self.shared.closed.store(true, Ordering::Release);
            if running.is_some() {
                self.shared.cancel.cancel();
            }
        }
        drop(sender);
        let worker = self
            .worker
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(worker) = worker {
            let _ = worker.join();
        }
    }
}

impl Drop for ProtocolSession {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|text| (*text).to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".to_string())
}

/// The next job. Without one for [`IDLE_BEFORE_RELEASE`], the session gives its free memory back.
fn next_job(session: &mut StataSession, jobs: &Receiver<Job>) -> Option<Job> {
    match jobs.recv_timeout(IDLE_BEFORE_RELEASE) {
        Err(RecvTimeoutError::Timeout) => {
            session.release_spare_room();
            heap::release_freed_memory();
            jobs.recv().ok()
        }
        job => job.ok(),
    }
}

fn worker_loop(session: &mut StataSession, shared: &Shared, jobs: &Receiver<Job>) {
    while let Some(job) = next_job(session, jobs) {
        match job {
            Job::Rpc { request, reply } => {
                if !shared.begin(&request.id) {
                    let _ = reply.send(closed(request.id));
                    continue;
                }
                session.clear_output();
                let mark = StateMark::take(session);
                let result = catch_unwind(AssertUnwindSafe(|| {
                    handlers::dispatch(session, shared, &request)
                }));
                mark.publish_changes(session, shared, &request.id);
                shared.finish();
                let response = match result {
                    Ok(Ok(value)) => RpcResponse::success(request.id, value),
                    Ok(Err(error)) => RpcResponse::failure(request.id, error),
                    Err(payload) => RpcResponse::failure(
                        request.id,
                        RpcError::internal(format!(
                            "kernel panicked: {}",
                            panic_message(payload.as_ref())
                        )),
                    ),
                };
                let _ = reply.send(response);
            }
            Job::Task(task) => {
                if !shared.begin(&Value::Null) {
                    // Dropping the task drops its reply sender: the caller sees SESSION_CLOSED.
                    drop(task);
                    continue;
                }
                let mark = StateMark::take(session);
                let deliver = catch_unwind(AssertUnwindSafe(|| task(session)));
                session.clear_output();
                mark.publish_changes(session, shared, &Value::Null);
                shared.finish();
                if let Ok(deliver) = deliver {
                    deliver();
                }
            }
        }
    }
}

/// Wire form of a [`DirectProtocolSession`] checkpoint.
#[derive(Serialize, Deserialize)]
struct CheckpointState {
    session: SessionCheckpoint,
    last_event_seq: u64,
}

/// Callback invoked for every emitted protocol [`Event`] on a [`DirectProtocolSession`].
pub type EventCallback = Arc<dyn Fn(&Event) + Send + Sync>;

/// Single-threaded, zero-OS-thread JSON-RPC session backed by an in-memory [`MemoryFs`].
///
/// Speaks the exact same JSON-RPC 2.0 protocol (`1.0`) as [`ProtocolSession`], without spawning
/// a background OS thread — designed to run inside a browser Web Worker (`rustata-wasm`) and
/// in native unit tests.
pub struct DirectProtocolSession {
    session: StataSession,
    shared: Arc<Shared>,
    memory_fs: MemoryFs,
    on_event: Option<EventCallback>,
    last_emitted_seq: Arc<Mutex<u64>>,
}

impl DirectProtocolSession {
    /// Start a direct in-memory session with an optional live event callback.
    #[must_use]
    pub fn new(
        session_id: impl Into<String>,
        memory_fs: MemoryFs,
        on_event: Option<EventCallback>,
    ) -> Self {
        let session_id = session_id.into();
        let shared = Arc::new(Shared {
            events: EventRing::new(DEFAULT_EVENT_CAPACITY),
            cancel: CancelToken::new(),
            running: Mutex::new(None),
            closed: AtomicBool::new(false),
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            session_id: session_id.clone(),
            workspace_name: "workspace".to_string(),
            open_root: None,
        });
        let last_emitted_seq = Arc::new(Mutex::new(0u64));
        let mut session = StataSession::with_memory_fs(&session_id, memory_fs.clone());
        session.set_cancel_token(shared.cancel.clone());
        session.set_shows_windows(true);
        let sink_shared = Arc::clone(&shared);
        let sink_cb = on_event.clone();
        let sink_seq = Arc::clone(&last_emitted_seq);
        session.set_output_sink(Some(OutputSink::new(move |text| {
            let seq = sink_shared.events.push(
                EventKind::Output,
                sink_shared.current_id(),
                json!({ "text": text }),
            );
            if let Some(cb) = &sink_cb {
                emit_pending_events(&sink_shared.events, &sink_seq, cb, seq);
            }
        })));
        Self {
            session,
            shared,
            memory_fs,
            on_event,
            last_emitted_seq,
        }
    }

    #[must_use]
    pub fn memory_fs(&self) -> &MemoryFs {
        &self.memory_fs
    }

    /// Export committed session state and the event cursor as JSON, and the names of the parts it
    /// refers to: the datasets and large results. A name always stands for the same contents, so a
    /// host asks only for parts it does not hold yet.
    pub fn export_checkpoint_json(&self) -> Result<(String, BTreeSet<String>), String> {
        let session = self.session.export_checkpoint();
        let parts = session.parts();
        let state = CheckpointState {
            session,
            last_event_seq: self.shared.events.last_seq(),
        };
        let state = serde_json::to_string(&state).map_err(|err| err.to_string())?;
        Ok((state, parts))
    }

    /// The bytes of a part that [`Self::export_checkpoint_json`] would name now.
    pub fn export_checkpoint_part(&self, part: &str) -> Result<Vec<u8>, String> {
        self.session
            .export_checkpoint_part(part)
            .map_err(|err| err.to_string())
    }

    /// Restore a previously exported checkpoint, whose parts `load_part` returns, and
    /// optionally push a `cancelled` event for an interrupted request (preserving dataset, `e()`,
    /// `r()`, `s()`, plots, revisions, and event sequence across WASM worker cancellation).
    pub fn restore_checkpoint_json(
        &mut self,
        checkpoint_json: &str,
        mut load_part: impl FnMut(&str) -> Result<Vec<u8>, String>,
        cancelled_request_id: Option<Value>,
    ) -> Result<Value, String> {
        let CheckpointState {
            session,
            last_event_seq,
        } = serde_json::from_str(checkpoint_json).map_err(|err| err.to_string())?;
        self.session
            .restore_checkpoint(session, |part| {
                load_part(part).map_err(|message| SessionError::IoError { message, rc: 603 })
            })
            .map_err(|err| err.to_string())?;
        self.shared.events.restore_last_seq(last_event_seq);
        *self
            .last_emitted_seq
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = last_event_seq;
        let cancelled_seq = if let Some(req_id) = cancelled_request_id {
            let seq = self.shared.events.push(
                crate::events::EventKind::Cancelled,
                req_id,
                json!({ "rc": 1, "message": "--Break--" }),
            );
            self.flush_events();
            Some(seq)
        } else {
            None
        };
        Ok(json!({
            "dataset_revision": self.session.dataset_revision(),
            "structural_revision": self.session.structural_revision(),
            "n_obs": self.session.dataset().n_obs(),
            "n_vars": self.session.dataset().n_vars(),
            "cancelled_seq": cancelled_seq,
        }))
    }

    /// Import a workspace-rooted CSV/TSV/Excel file directly (bypassing `cd` and command-line
    /// quoting) and emit `state_changed` events cleanly.
    pub fn import_workspace_data_file(&mut self, rel_path: &str) -> Result<Value, String> {
        let canonical = self
            .memory_fs
            .resolve_workspace(std::path::Path::new(rel_path))
            .map_err(|err| err.to_string())?;
        let display = self
            .memory_fs
            .display_relative(&canonical)
            .unwrap_or_else(|| rel_path.to_string());
        let ext = canonical
            .extension()
            .map(|e| e.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        let mark = StateMark::take(&self.session);
        let res = match ext.as_str() {
            "csv" | "tsv" => self.session.import_delimited_path(&canonical, true),
            "xlsx" | "xls" => self.session.import_excel_path(&canonical, true, true),
            _ => {
                return Err(format!(
                    "unsupported import extension for {display} (expected csv, tsv, xlsx, or xls)"
                ));
            }
        };
        if let Err(err) = res {
            return Err(err.to_string());
        }
        mark.publish_changes(&self.session, &self.shared, &Value::Null);
        self.flush_events();
        Ok(json!({
            "path": display,
            "n_obs": self.session.dataset().n_obs(),
            "n_vars": self.session.dataset().n_vars(),
            "dataset_revision": self.session.dataset_revision(),
            "structural_revision": self.session.structural_revision(),
        }))
    }

    /// Execute one decoded JSON-RPC request synchronously.
    #[must_use]
    pub fn handle(&mut self, request: RpcRequest) -> RpcResponse {
        let id = request.id.clone();
        if self.shared.is_closed() {
            return closed(id);
        }
        let method = request.method.as_str();
        if OUT_OF_BAND_METHODS.contains(&method) {
            let result = match method {
                "session.cancel" => Ok(json!({ "requested": false, "request_id": Value::Null })),
                "session.info" => Ok(self.shared.info_json()),
                _ => self.shared.poll_events_nowait_json(&request.params),
            };
            return match result {
                Ok(value) => RpcResponse::success(id, value),
                Err(error) => RpcResponse::failure(id, error),
            };
        }
        if !WORKER_METHODS.contains(&method) {
            return RpcResponse::failure(
                id,
                RpcError::new(
                    codes::METHOD_NOT_FOUND,
                    format!("method not found: {method}"),
                ),
            );
        }
        if !self.shared.begin(&request.id) {
            return closed(request.id);
        }
        self.session.clear_output();
        let mark = StateMark::take(&self.session);
        let result = catch_unwind(AssertUnwindSafe(|| {
            handlers::dispatch(&mut self.session, &self.shared, &request)
        }));
        mark.publish_changes(&self.session, &self.shared, &request.id);
        self.flush_events();
        self.shared.finish();
        match result {
            Ok(Ok(value)) => RpcResponse::success(request.id, value),
            Ok(Err(error)) => RpcResponse::failure(request.id, error),
            Err(payload) => RpcResponse::failure(
                request.id,
                RpcError::internal(format!(
                    "kernel panicked: {}",
                    panic_message(payload.as_ref())
                )),
            ),
        }
    }

    /// Execute JSON request text and return JSON response text.
    #[must_use]
    pub fn handle_json(&mut self, text: &str) -> String {
        match parse_request_text(text) {
            Ok(request) => self.handle(request).to_json(),
            Err(response) => response.to_json(),
        }
    }

    /// Execute a JSON value request and return a JSON value response.
    #[must_use]
    pub fn handle_value(&mut self, value: Value) -> Value {
        match parse_request_value(value) {
            Ok(request) => self.handle(request).to_value(),
            Err(response) => response.to_value(),
        }
    }

    fn flush_events(&self) {
        if let Some(cb) = &self.on_event {
            let latest = self.shared.events.last_seq();
            emit_pending_events(&self.shared.events, &self.last_emitted_seq, cb, latest);
        }
    }
}

fn emit_pending_events(ring: &EventRing, cursor: &Mutex<u64>, cb: &EventCallback, up_to_seq: u64) {
    let batch = {
        let mut last = cursor.lock().unwrap_or_else(PoisonError::into_inner);
        if *last >= up_to_seq {
            return;
        }
        let batch = ring.since(*last, ring.capacity());
        *last = batch.next_after;
        batch
    };
    for event in &batch.events {
        cb(event);
    }
}
