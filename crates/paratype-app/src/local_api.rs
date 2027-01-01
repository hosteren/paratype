//! Opt-in loopback-only HTTP/1.1 API (`127.0.0.1`) reusing the warm daemon model.
//!
//! Hardcodes `Ipv4Addr::LOCALHOST` so non-loopback binds are unrepresentable.
//! Refuses to proxy to remote STT profiles unless `allow_remote = true`, and
//! refuses `/v1/history` unless `save_history = true`.

use std::io::{Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::history;
use crate::recordings;

pub const DEFAULT_LOCAL_API_PORT: u16 = 47_733;
const MAX_BODY_BYTES: usize = 25 * 1024 * 1024;
const IO_TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct LocalApiConfig {
    pub enabled: bool,
    pub port: u16,
    /// Optional bearer token (mode 0600 in config.toml; redacted in CLI output).
    pub token: String,
    /// Optional env var holding bearer token (wins over `token`).
    pub token_env: String,
    /// When false, `/v1/audio/transcriptions` refuses remote API profiles with 403.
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

pub struct HealthSnapshot {
    pub profile: String,
    pub model_loaded: bool,
    pub recording: bool,
    pub history_enabled: bool,
    pub is_remote_profile: bool,
}

pub type TranscribeFn =
    Arc<dyn Fn(&[f32], u32, Option<&str>) -> Result<String, String> + Send + Sync>;

pub struct ApiBackend {
    pub cfg: LocalApiConfig,
    pub health: Arc<dyn Fn() -> HealthSnapshot + Send + Sync>,
    pub transcribe: TranscribeFn,
    pub history_path: std::path::PathBuf,
}

pub struct LocalApiHandle {
    stop: Arc<AtomicBool>,
    #[cfg_attr(not(test), allow(dead_code))]
    pub addr: SocketAddr,
    thread: Option<JoinHandle<()>>,
}

impl Drop for LocalApiHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

pub fn spawn_local_api(backend: ApiBackend) -> Result<LocalApiHandle, String> {
    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, backend.cfg.port));
    let listener = TcpListener::bind(addr).map_err(|e| format!("local_api bind {addr}: {e}"))?;
    let bound_addr = listener.local_addr().map_err(|e| e.to_string())?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("local_api nonblocking: {e}"))?;

    let stop = Arc::new(AtomicBool::new(false));
    let stop_flag = Arc::clone(&stop);
    let backend = Arc::new(backend);
    eprintln!("[paratype] local_api listening on http://{bound_addr}");

    let handle = thread::spawn(move || {
        while !stop_flag.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((stream, _)) => {
                    let b = Arc::clone(&backend);
                    thread::spawn(move || {
                        let _ = handle_connection(stream, &b);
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

fn check_auth(cfg: &LocalApiConfig, auth_header: Option<&str>) -> bool {
    let Some(expected) = cfg.resolved_token() else {
        return true;
    };
    let Some(header) = auth_header else {
        return false;
    };
    let Some(token) = header
        .strip_prefix("Bearer ")
        .or_else(|| header.strip_prefix("bearer "))
    else {
        return false;
    };
    ct_eq(token.trim(), &expected)
}

fn handle_connection(mut stream: TcpStream, backend: &ApiBackend) -> std::io::Result<()> {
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
                _ => {}
            }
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

    if !check_auth(&backend.cfg, auth_header.as_deref()) {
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

            let temp_wav = std::env::temp_dir().join(format!(
                "paratype-api-{}-{}.wav",
                std::process::id(),
                history::next_id()
            ));
            if std::fs::write(&temp_wav, wav_bytes).is_err() {
                return write_json(
                    &mut stream,
                    500,
                    "Internal Server Error",
                    &json!({ "error": "could not buffer uploaded WAV" }),
                );
            }
            let decoded = recordings::load_wav(&temp_wav);
            let _ = std::fs::remove_file(&temp_wav);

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
            if !b.is_empty() {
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

    fn raw_http(addr: SocketAddr, req: &[u8]) -> String {
        let mut sock = TcpStream::connect(addr).unwrap();
        sock.write_all(req).unwrap();
        sock.flush().unwrap();
        let mut resp = String::new();
        sock.read_to_string(&mut resp).unwrap();
        resp
    }

    fn backend(cfg: LocalApiConfig, history_enabled: bool, is_remote: bool) -> ApiBackend {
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
            history_path: std::env::temp_dir().join(format!(
                "paratype-api-hist-none-{}.jsonl",
                std::process::id()
            )),
        }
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
        let srv = spawn_local_api(backend(cfg, false, false)).unwrap();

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

        let mut req = format!(
            "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {}\r\n\r\n",
            body.len()
        )
        .into_bytes();
        req.extend_from_slice(&body);

        let local_srv = spawn_local_api(backend(
            LocalApiConfig {
                enabled: true,
                port: 0,
                ..LocalApiConfig::default()
            },
            false,
            false,
        ))
        .unwrap();
        let resp = raw_http(local_srv.addr, &req);
        assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");
        assert!(resp.contains("\"ok:4:16000:en\""), "{resp}");

        let remote_srv = spawn_local_api(backend(
            LocalApiConfig {
                enabled: true,
                port: 0,
                allow_remote: false,
                ..LocalApiConfig::default()
            },
            false,
            true,
        ))
        .unwrap();
        let blocked = raw_http(remote_srv.addr, &req);
        assert!(blocked.starts_with("HTTP/1.1 403"), "{blocked}");
    }
}
