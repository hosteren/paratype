//! Opt-in loopback-only HTTP/1.1 API (`127.0.0.1`) reusing the warm daemon model.
//!
//! Hardcodes `Ipv4Addr::LOCALHOST` so non-loopback binds are unrepresentable.
//! Auto-generates a 32-byte random bearer token when none is configured and
//! writes an owner-only (`0o600`) discovery file at `local-api.json` (removed
//! on clean shutdown). Also exposes `/v1/streams` for live 16 kHz mono PCM input.

use std::collections::HashMap;
use std::fs::{self, DirBuilder, OpenOptions};
use std::io::{Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::history;
use crate::recordings;

pub const DEFAULT_LOCAL_API_PORT: u16 = 47_733;
const MAX_BODY_BYTES: usize = 25 * 1024 * 1024;
const MAX_CONCURRENT_CONNS: usize = 32;
const MAX_BOUNDARY_LEN: usize = 70;
const MAX_LAST_TEXT_BYTES: usize = 64 * 1024;
const IO_TIMEOUT: Duration = Duration::from_secs(15);
const MAX_STREAMS: usize = 8;
const MAX_STREAM_SAMPLES: usize = 16_000 * 300;
const STREAM_IDLE_SECS: u64 = 60;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct LocalApiConfig {
    pub enabled: bool,
    pub port: u16,
    /// Optional bearer token (mode 0600 in config.toml; redacted in CLI output).
    pub token: String,
    /// Optional env var holding bearer token (wins over `token`).
    pub token_env: String,
    /// When false, transcription & stream endpoints refuse remote API profiles with 403.
    pub allow_remote: bool,
}

impl Default for LocalApiConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            port: DEFAULT_LOCAL_API_PORT,
            token: String::new(),
            token_env: String::new(),
            allow_remote: false,
        }
    }
}

impl LocalApiConfig {
    pub fn resolved_token(&self) -> Option<String> {
        let env_val = Some(self.token_env.trim())
            .filter(|n| !n.is_empty())
            .and_then(|n| std::env::var(n).ok());
        env_val
            .into_iter()
            .chain(Some(self.token.clone()))
            .map(|s| s.trim().to_string())
            .find(|s| !s.is_empty())
    }
}

pub fn discovery_path() -> PathBuf {
    dirs::data_dir()
        .unwrap_or_else(|| PathBuf::from(".local/share"))
        .join("paratype/local-api.json")
}

fn truncate_utf8_boundary(s: &str, max_bytes: usize) -> usize {
    if max_bytes >= s.len() {
        return s.len();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    end
}

pub fn generate_random_token(n_bytes: usize) -> Result<String, String> {
    let mut bytes = vec![0u8; n_bytes];
    fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut bytes))
        .map_err(|e| format!("failed to read OS entropy (/dev/urandom): {e}"))?;
    let mut out = String::with_capacity(n_bytes * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(out, "{b:02x}");
    }
    Ok(out)
}

pub struct HealthSnapshot {
    pub profile: String,
    pub model_loaded: bool,
    pub recording: bool,
    pub history_enabled: bool,
    pub is_remote_profile: bool,
}

#[derive(Debug, Clone, Default)]
pub struct StreamChunkOutcome {
    pub partial: String,
    pub finalized: String,
    pub eou: bool,
}

/// Optional incremental streaming session (backed by native Parakeet streaming when supported).
pub trait LiveStreamSession: Send {
    fn feed(&mut self, samples: &[f32], sample_rate: u32) -> Result<StreamChunkOutcome, String>;
    fn finalize(self: Box<Self>) -> Result<String, String>;
}

pub type TranscribeFn =
    Arc<dyn Fn(&[f32], u32, Option<&str>) -> Result<String, String> + Send + Sync>;
pub type StreamFactoryFn =
    Arc<dyn Fn(Option<&str>) -> Option<Box<dyn LiveStreamSession>> + Send + Sync>;

pub struct ApiBackend {
    pub cfg: LocalApiConfig,
    pub health: Arc<dyn Fn() -> HealthSnapshot + Send + Sync>,
    pub transcribe: TranscribeFn,
    pub stream_factory: Option<StreamFactoryFn>,
    pub history_path: PathBuf,
    pub discovery_path: Option<PathBuf>,
}

struct StreamEntry {
    token: String,
    language: Option<String>,
    samples: Vec<f32>,
    fed_samples: usize,
    last_text: String,
    live: Option<Box<dyn LiveStreamSession>>,
    last_touch: Instant,
}

#[derive(Default)]
struct StreamStore {
    sessions: HashMap<String, Arc<Mutex<StreamEntry>>>,
}

impl StreamStore {
    fn prune_expired(&mut self) {
        let limit = Duration::from_secs(STREAM_IDLE_SECS);
        self.sessions.retain(|_, entry| {
            entry
                .try_lock()
                .map_or(true, |e| e.last_touch.elapsed() < limit)
        });
    }
}

pub struct LocalApiHandle {
    stop: Arc<AtomicBool>,
    #[cfg_attr(not(test), allow(dead_code))]
    pub addr: SocketAddr,
    discovery: Option<PathBuf>,
    pid: u32,
    thread: Option<JoinHandle<()>>,
}

impl Drop for LocalApiHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
        if let Some(path) = &self.discovery {
            // Only remove the file if it still points to our own process.
            let ours = fs::read(path)
                .ok()
                .and_then(|raw| serde_json::from_slice::<serde_json::Value>(&raw).ok())
                .and_then(|v| v.get("pid").and_then(|p| p.as_u64()))
                .is_some_and(|p| p == u64::from(self.pid));
            if ours {
                let _ = fs::remove_file(path);
            }
        }
    }
}

fn write_discovery_file(path: &Path, port: u16, token: &str, pid: u32) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(parent)?;
    }
    let payload = json!({
        "apiVersion": 1,
        "host": "127.0.0.1",
        "port": port,
        "token": token,
        "pid": pid,
    });
    let bytes = serde_json::to_vec_pretty(&payload).map_err(std::io::Error::other)?;
    let temp = path.with_extension(format!("json.tmp-{pid}"));
    let res = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(&temp)
        .and_then(|mut f| {
            f.write_all(&bytes)?;
            f.sync_all()
        })
        .and_then(|()| fs::rename(&temp, path));
    if res.is_err() {
        let _ = fs::remove_file(&temp);
    }
    res
}

struct RunningState {
    backend: ApiBackend,
    token: String,
    streams: Mutex<StreamStore>,
    active_conns: Arc<AtomicUsize>,
}

fn is_loopback_host(host: &str) -> bool {
    let trimmed = host.trim();
    if trimmed.starts_with('[') {
        if let Some(end) = trimmed.find(']') {
            let inner = &trimmed[1..end];
            let rest = &trimmed[end + 1..];
            return inner == "::1"
                && (rest.is_empty()
                    || rest
                        .strip_prefix(':')
                        .is_some_and(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit())));
        }
        return false;
    }
    let name = match trimmed.split_once(':') {
        Some((h, port)) => {
            if port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
                return false;
            }
            h
        }
        None => trimmed,
    };
    name == "127.0.0.1" || name.eq_ignore_ascii_case("localhost")
}

pub fn spawn_local_api(backend: ApiBackend) -> Result<LocalApiHandle, String> {
    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, backend.cfg.port));
    let listener = TcpListener::bind(addr).map_err(|e| format!("local_api bind {addr}: {e}"))?;
    let bound_addr = listener.local_addr().map_err(|e| e.to_string())?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("local_api nonblocking: {e}"))?;

    let pid = std::process::id();
    let effective_token = match backend.cfg.resolved_token() {
        Some(t) => t,
        None => generate_random_token(32)?,
    };

    let discovery = backend.discovery_path.clone();
    if let Some(path) = &discovery {
        if let Err(err) = write_discovery_file(path, bound_addr.port(), &effective_token, pid) {
            eprintln!("[paratype] local_api discovery write failed: {err}");
        }
    }

    let stop = Arc::new(AtomicBool::new(false));
    let stop_flag = Arc::clone(&stop);
    let active_conns = Arc::new(AtomicUsize::new(0));
    let shared = Arc::new(RunningState {
        backend,
        token: effective_token,
        streams: Mutex::new(StreamStore::default()),
        active_conns: Arc::clone(&active_conns),
    });
    eprintln!("[paratype] local_api listening on http://{bound_addr}");

    let handle = thread::spawn(move || {
        while !stop_flag.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let cur = shared.active_conns.fetch_add(1, Ordering::AcqRel);
                    if cur >= MAX_CONCURRENT_CONNS {
                        shared.active_conns.fetch_sub(1, Ordering::AcqRel);
                        let _ = write_json(
                            &mut stream,
                            503,
                            "Service Unavailable",
                            &json!({ "error": "too many concurrent connections" }),
                        );
                        continue;
                    }
                    let s = Arc::clone(&shared);
                    thread::spawn(move || {
                        struct ConnGuard(Arc<AtomicUsize>);
                        impl Drop for ConnGuard {
                            fn drop(&mut self) {
                                self.0.fetch_sub(1, Ordering::AcqRel);
                            }
                        }
                        let _guard = ConnGuard(Arc::clone(&s.active_conns));
                        let _ = handle_connection(stream, &s);
                    });
                }
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(25));
                }
                Err(_) => break,
            }
        }
    });

    Ok(LocalApiHandle {
        stop,
        addr: bound_addr,
        discovery,
        pid,
        thread: Some(handle),
    })
}

/// Constant-time equality comparison for bearer tokens.
fn ct_eq(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() != bb.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in ab.iter().zip(bb.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn check_auth(expected: &str, auth_header: Option<&str>) -> bool {
    let Some(header) = auth_header else {
        return false;
    };
    let Some(token) = header
        .strip_prefix("Bearer ")
        .or_else(|| header.strip_prefix("bearer "))
    else {
        return false;
    };
    ct_eq(token.trim(), expected)
}

fn decode_pcm(bytes: &[u8], format: &str) -> Result<Vec<f32>, &'static str> {
    if format.eq_ignore_ascii_case("i16") {
        if !bytes.len().is_multiple_of(2) {
            return Err("i16 PCM body length must be a multiple of 2");
        }
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f32::from(i16::from_le_bytes(b)) / 32_768.0)
            .collect())
    } else {
        if !bytes.len().is_multiple_of(4) {
            return Err("f32 PCM body length must be a multiple of 4");
        }
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| {
                let v = f32::from_le_bytes(b);
                if v.is_finite() {
                    v.clamp(-1.0, 1.0)
                } else {
                    0.0
                }
            })
            .collect())
    }
}

fn handle_connection(mut stream: TcpStream, state: &RunningState) -> std::io::Result<()> {
    let backend = &state.backend;
    let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(IO_TIMEOUT));

    let mut buf = Vec::with_capacity(4096);
    let mut temp = [0u8; 4096];
    let header_end = loop {
        match stream.read(&mut temp) {
            Ok(0) => return Ok(()),
            Ok(n) => {
                buf.extend_from_slice(&temp[..n]);
                if let Some(pos) = find_subseq(&buf, b"\r\n\r\n") {
                    break pos + 4;
                }
                if buf.len() > 64 * 1024 {
                    return write_json(
                        &mut stream,
                        431,
                        "Header Too Large",
                        &json!({ "error": "headers too large" }),
                    );
                }
            }
            Err(_) => return Ok(()),
        }
    };

    let head = String::from_utf8_lossy(&buf[..header_end]);
    let mut lines = head.lines();
    let req_line = lines.next().unwrap_or_default();
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or_default();
    let target = parts.next().unwrap_or_default();
    let (path, query) = target.split_once('?').unwrap_or((target, ""));

    let mut content_length = 0usize;
    let mut content_type = String::new();
    let mut auth_header: Option<String> = None;
    let mut host_header: Option<String> = None;
    let mut stream_token_header: Option<String> = None;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            match key.as_str() {
                "content-length" => {
                    content_length = match val.parse::<usize>() {
                        Ok(n) => n,
                        Err(_) => {
                            return write_json(
                                &mut stream,
                                400,
                                "Bad Request",
                                &json!({ "error": "invalid Content-Length" }),
                            );
                        }
                    };
                }
                "content-type" => content_type = val.to_string(),
                "authorization" => auth_header = Some(val.to_string()),
                "host" => host_header = Some(val.to_string()),
                "x-paratype-stream-token" => stream_token_header = Some(val.to_string()),
                _ => {}
            }
        }
    }

    if let Some(host) = host_header.as_deref() {
        if !is_loopback_host(host) {
            return write_json(
                &mut stream,
                403,
                "Forbidden",
                &json!({ "error": "non-loopback Host header rejected" }),
            );
        }
    }

    if content_length > MAX_BODY_BYTES {
        return write_json(
            &mut stream,
            413,
            "Payload Too Large",
            &json!({ "error": "request body exceeds 25 MiB limit" }),
        );
    }

    if !check_auth(&state.token, auth_header.as_deref()) {
        return write_json(
            &mut stream,
            401,
            "Unauthorized",
            &json!({ "error": "missing or invalid bearer token" }),
        );
    }

    let mut body = buf[header_end..].to_vec();
    while body.len() < content_length {
        match stream.read(&mut temp) {
            Ok(0) => break,
            Ok(n) => body.extend_from_slice(&temp[..n]),
            Err(_) => return Ok(()),
        }
    }
    body.truncate(content_length);

    match (method, path) {
        ("GET", "/v1/health") => {
            let snap = (backend.health)();
            write_json(
                &mut stream,
                200,
                "OK",
                &json!({
                    "status": "ok",
                    "version": env!("CARGO_PKG_VERSION"),
                    "profile": snap.profile,
                    "model_loaded": snap.model_loaded,
                    "recording": snap.recording,
                    "history_enabled": snap.history_enabled,
                }),
            )
        }
        ("GET", "/v1/history") => {
            let snap = (backend.health)();
            if !snap.history_enabled {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &json!({ "error": "local history is disabled in Settings" }),
                );
            }
            let q = query_param(query, "q").unwrap_or_default();
            let limit = query_param(query, "limit")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(50)
                .min(500);
            let entries = history::load_all(&backend.history_path);
            let hits = history::search(&entries, &q, limit);
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::to_value(&hits).unwrap_or_else(|_| json!([])),
            )
        }
        ("POST", "/v1/streams") => {
            let snap = (backend.health)();
            if snap.is_remote_profile && !backend.cfg.allow_remote {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &json!({ "error": "active profile is remote; enable local_api.allow_remote to proxy" }),
                );
            }
            let lang = serde_json::from_slice::<serde_json::Value>(&body)
                .ok()
                .and_then(|v| {
                    v.get("language")
                        .and_then(|l| l.as_str())
                        .map(|s| s.trim().to_string())
                })
                .filter(|s| !s.is_empty());

            let mut store = state
                .streams
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            store.prune_expired();
            if store.sessions.len() >= MAX_STREAMS {
                return write_json(
                    &mut stream,
                    429,
                    "Too Many Requests",
                    &json!({ "error": "too many active streams" }),
                );
            }
            let id = match generate_random_token(12) {
                Ok(v) => v,
                Err(err) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &json!({ "error": err }),
                    );
                }
            };
            let stream_token = match generate_random_token(16) {
                Ok(v) => v,
                Err(err) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &json!({ "error": err }),
                    );
                }
            };
            let live = backend
                .stream_factory
                .as_ref()
                .and_then(|f| f(lang.as_deref()));
            store.sessions.insert(
                id.clone(),
                Arc::new(Mutex::new(StreamEntry {
                    token: stream_token.clone(),
                    language: lang,
                    samples: Vec::new(),
                    fed_samples: 0,
                    last_text: String::new(),
                    live,
                    last_touch: Instant::now(),
                })),
            );
            write_json(
                &mut stream,
                200,
                "OK",
                &json!({ "id": id, "stream_token": stream_token }),
            )
        }
        ("POST", p) if p.starts_with("/v1/streams/") && p.ends_with("/audio") => {
            let snap = (backend.health)();
            if snap.is_remote_profile && !backend.cfg.allow_remote {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &json!({ "error": "active profile is remote; enable local_api.allow_remote to proxy" }),
                );
            }
            let id = &p["/v1/streams/".len()..p.len() - "/audio".len()];
            let format = query_param(query, "format").unwrap_or_else(|| "f32".to_string());
            let pcm = match decode_pcm(&body, &format) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(&mut stream, 400, "Bad Request", &json!({ "error": msg }));
                }
            };
            let entry_arc = {
                let mut store = state
                    .streams
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                store.prune_expired();
                let Some(arc) = store.sessions.get(id).cloned() else {
                    return write_json(
                        &mut stream,
                        404,
                        "Not Found",
                        &json!({ "error": "unknown stream id" }),
                    );
                };
                arc
            };
            let mut entry = entry_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let provided = stream_token_header.as_deref().unwrap_or_default();
            if !ct_eq(provided, &entry.token) {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &json!({ "error": "invalid X-Paratype-Stream-Token" }),
                );
            }
            if entry.fed_samples.saturating_add(pcm.len()) > MAX_STREAM_SAMPLES {
                return write_json(
                    &mut stream,
                    413,
                    "Payload Too Large",
                    &json!({ "error": "stream exceeded 5 minute limit" }),
                );
            }
            entry.fed_samples += pcm.len();
            entry.last_touch = Instant::now();
            if let Some(live) = entry.live.as_mut() {
                match live.feed(&pcm, 16_000) {
                    Ok(out) => {
                        if !out.partial.is_empty() {
                            entry.last_text = out.partial.clone();
                        } else if !out.finalized.is_empty() {
                            let avail = MAX_LAST_TEXT_BYTES.saturating_sub(entry.last_text.len());
                            if avail > 0 {
                                let take = truncate_utf8_boundary(
                                    &out.finalized,
                                    avail.min(out.finalized.len()),
                                );
                                entry.last_text.push_str(&out.finalized[..take]);
                            }
                        }
                        if entry.last_text.len() > MAX_LAST_TEXT_BYTES {
                            let cut = truncate_utf8_boundary(&entry.last_text, MAX_LAST_TEXT_BYTES);
                            entry.last_text.truncate(cut);
                        }
                        return write_json(
                            &mut stream,
                            200,
                            "OK",
                            &json!({
                                "partial": out.partial,
                                "finalized": out.finalized,
                                "eou": out.eou,
                            }),
                        );
                    }
                    Err(err) => {
                        return write_json(
                            &mut stream,
                            500,
                            "Internal Server Error",
                            &json!({ "error": err }),
                        );
                    }
                }
            }
            entry.samples.extend_from_slice(&pcm);
            let samples_copy = entry.samples.clone();
            let lang_copy = entry.language.clone();
            drop(entry);
            let text = match (backend.transcribe)(&samples_copy, 16_000, lang_copy.as_deref()) {
                Ok(t) => t,
                Err(err) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &json!({ "error": err }),
                    );
                }
            };
            if let Ok(mut e) = entry_arc.lock() {
                e.last_text = text.clone();
            }
            write_json(
                &mut stream,
                200,
                "OK",
                &json!({ "partial": text, "finalized": "", "eou": false }),
            )
        }
        ("POST", p) if p.starts_with("/v1/streams/") && p.ends_with("/finish") => {
            let id = &p["/v1/streams/".len()..p.len() - "/finish".len()];
            let entry_arc = {
                let mut store = state
                    .streams
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                store.prune_expired();
                let Some(existing_arc) = store.sessions.get(id).cloned() else {
                    return write_json(
                        &mut stream,
                        404,
                        "Not Found",
                        &json!({ "error": "unknown stream id" }),
                    );
                };
                {
                    let existing = existing_arc
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let provided = stream_token_header.as_deref().unwrap_or_default();
                    if !ct_eq(provided, &existing.token) {
                        return write_json(
                            &mut stream,
                            403,
                            "Forbidden",
                            &json!({ "error": "invalid X-Paratype-Stream-Token" }),
                        );
                    }
                }
                let snap = (backend.health)();
                if snap.is_remote_profile && !backend.cfg.allow_remote {
                    return write_json(
                        &mut stream,
                        403,
                        "Forbidden",
                        &json!({ "error": "active profile is remote; enable local_api.allow_remote to proxy" }),
                    );
                }
                store.sessions.remove(id).unwrap_or(existing_arc)
            };
            let mut entry = entry_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let result = if let Some(live) = entry.live.take() {
                live.finalize().map(|tail| {
                    let mut full = std::mem::take(&mut entry.last_text);
                    if !tail.trim().is_empty() {
                        if !full.is_empty() && !full.ends_with(' ') {
                            full.push(' ');
                        }
                        full.push_str(tail.trim());
                    }
                    full
                })
            } else if entry.samples.is_empty() {
                Ok(std::mem::take(&mut entry.last_text))
            } else {
                (backend.transcribe)(&entry.samples, 16_000, entry.language.as_deref())
            };
            match result {
                Ok(text) => write_json(&mut stream, 200, "OK", &json!({ "text": text })),
                Err(err) => write_json(
                    &mut stream,
                    500,
                    "Internal Server Error",
                    &json!({ "error": err }),
                ),
            }
        }
        ("DELETE", p) if p.starts_with("/v1/streams/") => {
            let id = &p["/v1/streams/".len()..];
            let mut store = state
                .streams
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(existing_arc) = store.sessions.get(id).cloned() else {
                return write_json(
                    &mut stream,
                    404,
                    "Not Found",
                    &json!({ "error": "unknown stream id" }),
                );
            };
            let provided = stream_token_header.as_deref().unwrap_or_default();
            let valid = existing_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .token
                .clone();
            if !ct_eq(provided, &valid) {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &json!({ "error": "invalid X-Paratype-Stream-Token" }),
                );
            }
            store.sessions.remove(id);
            write_json(&mut stream, 200, "OK", &json!({ "deleted": true }))
        }
        ("POST", "/v1/audio/transcriptions") => {
            let snap = (backend.health)();
            if snap.is_remote_profile && !backend.cfg.allow_remote {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &json!({ "error": "active profile is remote; enable local_api.allow_remote to proxy" }),
                );
            }
            let Some(boundary) = parse_boundary(&content_type) else {
                return write_json(
                    &mut stream,
                    400,
                    "Bad Request",
                    &json!({ "error": "expected multipart/form-data with boundary" }),
                );
            };
            let fields = parse_multipart(&body, &boundary);
            let Some(wav_bytes) = fields
                .iter()
                .find(|(k, _)| k == "file")
                .map(|(_, v)| v.as_slice())
            else {
                return write_json(
                    &mut stream,
                    400,
                    "Bad Request",
                    &json!({ "error": "missing multipart field 'file'" }),
                );
            };
            let lang = fields
                .iter()
                .find(|(k, _)| k == "language")
                .and_then(|(_, v)| std::str::from_utf8(v).ok())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());

            let decoded = recordings::load_wav_bytes(wav_bytes);

            let (samples, rate) = match decoded {
                Ok(v) => v,
                Err(err) => {
                    return write_json(&mut stream, 400, "Bad Request", &json!({ "error": err }));
                }
            };
            match (backend.transcribe)(&samples, rate, lang.as_deref()) {
                Ok(text) => write_json(&mut stream, 200, "OK", &json!({ "text": text })),
                Err(err) => write_json(
                    &mut stream,
                    500,
                    "Internal Server Error",
                    &json!({ "error": err }),
                ),
            }
        }
        _ => write_json(
            &mut stream,
            404,
            "Not Found",
            &json!({ "error": "unknown endpoint" }),
        ),
    }
}

fn write_json(
    stream: &mut TcpStream,
    code: u16,
    reason: &str,
    payload: &serde_json::Value,
) -> std::io::Result<()> {
    let body = serde_json::to_vec(payload).unwrap_or_else(|_| b"{}".to_vec());
    let header = format!(
        "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(&body)?;
    stream.flush()
}

fn find_subseq(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn query_param(query: &str, key: &str) -> Option<String> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                return Some(v.replace('+', " "));
            }
        }
    }
    None
}

fn parse_boundary(content_type: &str) -> Option<String> {
    for part in content_type.split(';') {
        let p = part.trim();
        if let Some(rest) = p.strip_prefix("boundary=") {
            let b = rest.trim().trim_matches('"');
            if !b.is_empty() && b.len() <= MAX_BOUNDARY_LEN {
                return Some(b.to_string());
            }
        }
    }
    None
}

fn parse_multipart(body: &[u8], boundary: &str) -> Vec<(String, Vec<u8>)> {
    let delim = format!("--{boundary}");
    let delim_bytes = delim.as_bytes();
    let mut out = Vec::new();
    let mut cursor = 0usize;

    while let Some(rel) = find_subseq(&body[cursor..], delim_bytes) {
        let start = cursor + rel + delim_bytes.len();
        if start + 2 <= body.len() && &body[start..start + 2] == b"--" {
            break;
        }
        let after = if start + 2 <= body.len() && &body[start..start + 2] == b"\r\n" {
            start + 2
        } else {
            start
        };
        let Some(next_rel) = find_subseq(&body[after..], delim_bytes) else {
            break;
        };
        let part = &body[after..after + next_rel];
        let part = part.strip_suffix(b"\r\n").unwrap_or(part);
        if let Some(h_end) = find_subseq(part, b"\r\n\r\n") {
            let headers = String::from_utf8_lossy(&part[..h_end]);
            let data = part[h_end + 4..].to_vec();
            if let Some(name) = parse_disposition_name(&headers) {
                out.push((name, data));
            }
        }
        cursor = after + next_rel;
    }
    out
}

fn parse_disposition_name(headers: &str) -> Option<String> {
    for line in headers.lines() {
        if line
            .to_ascii_lowercase()
            .starts_with("content-disposition:")
        {
            for seg in line.split(';') {
                let s = seg.trim();
                if let Some(val) = s.strip_prefix("name=") {
                    return Some(val.trim().trim_matches('"').to_string());
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn raw_http(addr: SocketAddr, req: &[u8]) -> String {
        let mut sock = TcpStream::connect(addr).unwrap();
        sock.write_all(req).unwrap();
        sock.flush().unwrap();
        let mut resp = String::new();
        sock.read_to_string(&mut resp).unwrap();
        resp
    }

    fn backend(
        cfg: LocalApiConfig,
        history_enabled: bool,
        is_remote: bool,
        disc: Option<PathBuf>,
    ) -> ApiBackend {
        ApiBackend {
            cfg,
            health: Arc::new(move || HealthSnapshot {
                profile: "EU·Parakeet".to_string(),
                model_loaded: true,
                recording: false,
                history_enabled,
                is_remote_profile: is_remote,
            }),
            transcribe: Arc::new(|samples, rate, lang| {
                Ok(format!(
                    "ok:{}:{}:{}",
                    samples.len(),
                    rate,
                    lang.unwrap_or("auto")
                ))
            }),
            stream_factory: None,
            history_path: std::env::temp_dir().join(format!(
                "paratype-api-hist-none-{}.jsonl",
                std::process::id()
            )),
            discovery_path: disc,
        }
    }

    fn json_body(resp: &str) -> serde_json::Value {
        let (_, body) = resp.split_once("\r\n\r\n").unwrap();
        serde_json::from_str(body).unwrap()
    }

    #[test]
    fn health_auth_and_history_guard_work_on_loopback() {
        let cfg = LocalApiConfig {
            enabled: true,
            port: 0,
            token: "secret-tok".to_string(),
            token_env: String::new(),
            allow_remote: false,
        };
        let srv = spawn_local_api(backend(cfg, false, false, None)).unwrap();

        let unauth = raw_http(
            srv.addr,
            b"GET /v1/health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        );
        assert!(unauth.starts_with("HTTP/1.1 401"), "{unauth}");

        let ok = raw_http(
            srv.addr,
            b"GET /v1/health HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer secret-tok\r\n\r\n",
        );
        assert!(ok.starts_with("HTTP/1.1 200"), "{ok}");
        assert!(ok.contains("EU·Parakeet"));

        let hist_denied = raw_http(
            srv.addr,
            b"GET /v1/history HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer secret-tok\r\n\r\n",
        );
        assert!(hist_denied.starts_with("HTTP/1.1 403"), "{hist_denied}");
    }

    #[test]
    fn discovery_file_auto_token_and_streams_roundtrip() {
        let disc_dir = std::env::temp_dir().join(format!("paratype-disc-{}", std::process::id()));
        let _ = fs::remove_dir_all(&disc_dir);
        let disc = disc_dir.join("local-api.json");

        let srv = spawn_local_api(backend(
            LocalApiConfig {
                enabled: true,
                port: 0,
                ..LocalApiConfig::default()
            },
            false,
            false,
            Some(disc.clone()),
        ))
        .unwrap();

        assert_eq!(
            fs::metadata(&disc).unwrap().permissions().mode() & 0o777,
            0o600
        );
        let meta: serde_json::Value = serde_json::from_slice(&fs::read(&disc).unwrap()).unwrap();
        let token = meta["token"].as_str().unwrap().to_string();
        assert!(token.len() >= 64);

        // Create stream
        let create_req = format!(
            "POST /v1/streams HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: 17\r\n\r\n{{\"language\":\"da\"}}"
        );
        let created = raw_http(srv.addr, create_req.as_bytes());
        assert!(created.starts_with("HTTP/1.1 200"), "{created}");
        let cv = json_body(&created);
        let sid = cv["id"].as_str().unwrap();
        let stoken = cv["stream_token"].as_str().unwrap();

        // Wrong stream token -> 403
        let bad_feed = format!(
            "POST /v1/streams/{sid}/audio HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\nX-Paratype-Stream-Token: wrong\r\nContent-Length: 8\r\n\r\n\0\0\0\0\0\0\0\0"
        );
        assert!(raw_http(srv.addr, bad_feed.as_bytes()).starts_with("HTTP/1.1 403"));

        // Feed 2 f32 samples then 2 i16 samples
        let mut feed_f32 = format!(
            "POST /v1/streams/{sid}/audio?format=f32 HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\nX-Paratype-Stream-Token: {stoken}\r\nContent-Length: 8\r\n\r\n"
        )
        .into_bytes();
        feed_f32.extend_from_slice(&0.25f32.to_le_bytes());
        feed_f32.extend_from_slice(&(-0.25f32).to_le_bytes());
        let r1 = raw_http(srv.addr, &feed_f32);
        assert!(r1.starts_with("HTTP/1.1 200"), "{r1}");
        assert!(r1.contains("ok:2:16000:da"), "{r1}");

        let mut feed_i16 = format!(
            "POST /v1/streams/{sid}/audio?format=i16 HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\nX-Paratype-Stream-Token: {stoken}\r\nContent-Length: 4\r\n\r\n"
        )
        .into_bytes();
        feed_i16.extend_from_slice(&1000i16.to_le_bytes());
        feed_i16.extend_from_slice(&(-1000i16).to_le_bytes());
        let r2 = raw_http(srv.addr, &feed_i16);
        assert!(r2.contains("ok:4:16000:da"), "{r2}");

        // Finish returns final text and deletes session
        let fin_req = format!(
            "POST /v1/streams/{sid}/finish HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\nX-Paratype-Stream-Token: {stoken}\r\nContent-Length: 0\r\n\r\n"
        );
        let fin = raw_http(srv.addr, fin_req.as_bytes());
        assert!(fin.starts_with("HTTP/1.1 200"), "{fin}");
        assert!(fin.contains("ok:4:16000:da"), "{fin}");
        assert!(raw_http(srv.addr, fin_req.as_bytes()).starts_with("HTTP/1.1 404"));

        let addr = srv.addr;
        let _ = addr;
        drop(srv);
        assert!(!disc.exists(), "discovery file must be cleaned up on drop");
        let _ = fs::remove_dir_all(&disc_dir);
    }

    #[test]
    fn transcribes_multipart_wav_and_blocks_unapproved_remote() {
        let wav = paratype_inject::encode_wav_pcm16(&[0.0, 0.25, -0.25, 0.1], 16_000);
        let boundary = "----ptbound";
        let mut body = Vec::new();
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nen\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(
            format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n")
                .as_bytes(),
        );
        body.extend_from_slice(&wav);
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

        let local_srv = spawn_local_api(backend(
            LocalApiConfig {
                enabled: true,
                port: 0,
                token: "t".to_string(),
                ..LocalApiConfig::default()
            },
            false,
            false,
            None,
        ))
        .unwrap();
        let mut req = format!(
            "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer t\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {}\r\n\r\n",
            body.len()
        )
        .into_bytes();
        req.extend_from_slice(&body);
        let resp = raw_http(local_srv.addr, &req);
        assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");
        assert!(resp.contains("\"ok:4:16000:en\""), "{resp}");

        let remote_srv = spawn_local_api(backend(
            LocalApiConfig {
                enabled: true,
                port: 0,
                token: "t".to_string(),
                allow_remote: false,
                ..LocalApiConfig::default()
            },
            false,
            true,
            None,
        ))
        .unwrap();
        let blocked = raw_http(remote_srv.addr, &req);
        assert!(blocked.starts_with("HTTP/1.1 403"), "{blocked}");
    }
}
