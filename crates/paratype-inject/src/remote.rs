//! OpenAI-compatible voice API (`/v1/audio/transcriptions`) and URL/key helpers
//! shared with the HTTP Flow cleanup backend.

use std::env;
use std::time::Duration;

use reqwest::blocking::multipart::{Form, Part};
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};

use crate::{encode_wav_pcm16, InjectError};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SttProvider {
    /// On-device model. No audio leaves the machine.
    #[default]
    Local,
    /// Any server that speaks the OpenAI transcription API.
    Api,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SttConfig {
    pub provider: SttProvider,
    /// Base URL, with or without a trailing `/v1`.
    pub url: String,
    pub model: String,
    /// Key stored in config.toml (file mode 0600). Prefer `api_key_env`.
    pub api_key: String,
    /// Name of an environment variable holding the key; wins over `api_key`.
    pub api_key_env: String,
    pub timeout_ms: u64,
}

impl Default for SttConfig {
    fn default() -> Self {
        Self {
            provider: SttProvider::Local,
            url: "https://api.openai.com/v1".to_string(),
            model: "whisper-1".to_string(),
            api_key: String::new(),
            api_key_env: String::new(),
            timeout_ms: 15_000,
        }
    }
}

pub fn resolve_api_key(api_key: &str, api_key_env: &str) -> Option<String> {
    let from_env = Some(api_key_env.trim())
        .filter(|name| !name.is_empty())
        .and_then(|name| env::var(name).ok());
    from_env
        .into_iter()
        .chain(Some(api_key.to_string()))
        .map(|k| k.trim().to_string())
        .find(|k| !k.is_empty())
}

/// `base` + `/v1/` + `path`. A base that already names a version (`/v1`, or Google's
/// `/v1beta/openai`) is used as it is.
pub fn api_url(base: &str, path: &str) -> String {
    let base = base.trim().trim_end_matches('/');
    let after_host = base.split_once("://").map_or(base, |(_, rest)| rest);
    let versioned = after_host.split('/').skip(1).any(|part| {
        part.strip_prefix('v')
            .is_some_and(|v| v.starts_with(|c: char| c.is_ascii_digit()))
    });
    if versioned {
        format!("{base}/{path}")
    } else {
        format!("{base}/v1/{path}")
    }
}

/// True unless the address is certainly this computer.
pub fn leaves_this_machine(url: &str) -> bool {
    !reqwest::Url::parse(url.trim()).is_ok_and(|url| is_this_machine(&url))
}

fn is_this_machine(url: &reqwest::Url) -> bool {
    let host = url.host_str().unwrap_or_default();
    let host = host.trim_start_matches('[').trim_end_matches(']');
    host == "localhost"
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// True when audio or text would cross the network unencrypted.
pub fn is_cleartext_remote(url: &str) -> bool {
    // Parsed exactly as the request will be: the scheme may be upper case, and
    // `user@host` must not be mistaken for the host.
    let Ok(url) = reqwest::Url::parse(url.trim()) else {
        return false;
    };
    url.scheme() == "http" && !is_this_machine(&url)
}

pub fn transcribe_via_api(
    cfg: &SttConfig,
    samples: &[f32],
    sample_rate: u32,
    lang: Option<&str>,
) -> Result<String, InjectError> {
    let part = Part::bytes(encode_wav_pcm16(samples, sample_rate))
        .file_name("dictation.wav")
        .mime_str("audio/wav")
        .map_err(|e| InjectError::Http(e.to_string()))?;
    let mut form = Form::new()
        .part("file", part)
        .text("model", cfg.model.clone());
    if let Some(l) = lang.filter(|s| !s.trim().is_empty()) {
        form = form.text("language", l.trim().to_string());
    }

    let client = Client::builder()
        .timeout(Duration::from_millis(cfg.timeout_ms.max(1000)))
        .build()
        .map_err(|e| InjectError::Http(e.to_string()))?;
    let mut req = client
        .post(api_url(&cfg.url, "audio/transcriptions"))
        .multipart(form);
    if let Some(key) = resolve_api_key(&cfg.api_key, &cfg.api_key_env) {
        req = req.bearer_auth(key);
    }
    let resp = req.send().map_err(|e| crate::cloud::unreachable(&e))?;
    if !resp.status().is_success() {
        return Err(crate::cloud::refused(resp.status().as_u16()));
    }
    let body: serde_json::Value = resp.json().map_err(|e| InjectError::Http(e.to_string()))?;
    body["text"]
        .as_str()
        .map(|t| t.trim().to_string())
        .ok_or_else(|| InjectError::Http("voice API reply has no \"text\" field".to_string()))
}
