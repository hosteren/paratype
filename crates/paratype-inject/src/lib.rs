use std::env;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use reqwest::blocking::multipart::{Form, Part};
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use serde_json::json;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum InjectError {
    #[error(
        "no typing or clipboard tool found in PATH (install wtype/wl-clipboard or xdotool/xsel)"
    )]
    NoBackendAvailable,
    #[error("command execution failed: {0}")]
    CommandFailed(String),
    #[error("http error: {0}")]
    Http(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DisplayServer {
    Wayland,
    X11,
    Unknown,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CleanupMode {
    #[default]
    Off,
    Clean,
    Concise,
    Code,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlowConfig {
    pub mode: CleanupMode,
    pub endpoint: String,
    pub model: String,
    pub timeout_ms: u64,
    pub vocabulary: Vec<String>,
}

impl Default for FlowConfig {
    fn default() -> Self {
        Self {
            mode: CleanupMode::Off,
            endpoint: "http://127.0.0.1:8080".to_string(),
            model: "Ternary-Bonsai-2-2B".to_string(),
            timeout_ms: 2500,
            vocabulary: vec!["Paratype".to_string(), "Larynx".to_string()],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LarynxConfig {
    pub enabled: bool,
    pub endpoint: String,
    pub api_key: String,
    pub model: String,
    pub timeout_ms: u64,
}

impl Default for LarynxConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            endpoint: "http://127.0.0.1:8000".to_string(),
            api_key: String::new(),
            model: "parakeet".to_string(),
            timeout_ms: 10_000,
        }
    }
}

#[derive(Debug, Clone)]
pub struct InjectDoctorReport {
    pub display_server: DisplayServer,
    pub has_wl_copy: bool,
    pub has_wl_paste: bool,
    pub has_wtype: bool,
    pub has_ydotool: bool,
    pub has_xsel: bool,
    pub has_xdotool: bool,
}

#[derive(Debug, Clone)]
pub struct FlowOutcome {
    pub text: String,
    pub cleaned: bool,
    pub elapsed_ms: f64,
    pub fallback_reason: Option<String>,
}

pub fn detect_display_server() -> DisplayServer {
    let wayland = env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty());
    if wayland {
        return DisplayServer::Wayland;
    }
    let x11 = env::var_os("DISPLAY").is_some_and(|v| !v.is_empty());
    if x11 {
        return DisplayServer::X11;
    }
    DisplayServer::Unknown
}

fn command_exists(bin: &str) -> bool {
    let Some(path_var) = env::var_os("PATH") else {
        return false;
    };
    env::split_paths(&path_var).any(|dir| {
        let candidate = dir.join(bin);
        is_executable(&candidate)
    })
}

fn is_executable(path: &Path) -> bool {
    path.is_file()
}

pub fn diagnose_inject() -> InjectDoctorReport {
    InjectDoctorReport {
        display_server: detect_display_server(),
        has_wl_copy: command_exists("wl-copy"),
        has_wl_paste: command_exists("wl-paste"),
        has_wtype: command_exists("wtype"),
        has_ydotool: command_exists("ydotool"),
        has_xsel: command_exists("xsel"),
        has_xdotool: command_exists("xdotool"),
    }
}

pub fn inject_text(text: &str, preserve_clipboard: bool) -> Result<&'static str, InjectError> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok("empty");
    }

    let doc = diagnose_inject();
    match doc.display_server {
        DisplayServer::Wayland => inject_wayland(trimmed, preserve_clipboard, &doc),
        DisplayServer::X11 => inject_x11(trimmed, preserve_clipboard, &doc),
        DisplayServer::Unknown => {
            if doc.has_wtype {
                run_with_stdin("wtype", &["-"], trimmed)?;
                return Ok("wtype");
            }
            if doc.has_xdotool {
                run_args(
                    "xdotool",
                    &["type", "--clearmodifiers", "--delay", "0", trimmed],
                )?;
                return Ok("xdotool");
            }
            Err(InjectError::NoBackendAvailable)
        }
    }
}

pub fn select_wayland_strategy(doc: &InjectDoctorReport) -> &'static str {
    if doc.has_wtype {
        "wtype"
    } else if doc.has_wl_copy && doc.has_ydotool {
        "wl-copy+ydotool"
    } else if doc.has_wl_copy {
        "wl-copy"
    } else if doc.has_ydotool {
        "ydotool"
    } else {
        "none"
    }
}

fn inject_wayland(
    text: &str,
    preserve_clipboard: bool,
    doc: &InjectDoctorReport,
) -> Result<&'static str, InjectError> {
    if doc.has_wtype && text.len() <= 200 && run_args("wtype", &["--", text]).is_ok() {
        return Ok("wtype");
    }

    if doc.has_wl_copy {
        let prev = if preserve_clipboard && doc.has_wl_paste {
            read_stdout("wl-paste", &["-n"]).ok()
        } else {
            None
        };
        run_with_stdin("wl-copy", &[], text)?;
        if doc.has_wtype && run_args("wtype", &["-M", "ctrl", "-k", "v", "-m", "ctrl"]).is_ok() {
            if let Some(old) = prev {
                std::thread::sleep(Duration::from_millis(80));
                let _ = run_with_stdin("wl-copy", &[], &old);
            }
            return Ok("wl-copy+wtype");
        }
        if doc.has_ydotool && run_args("ydotool", &["key", "29:1", "47:1", "47:0", "29:0"]).is_ok()
        {
            if let Some(old) = prev {
                std::thread::sleep(Duration::from_millis(80));
                let _ = run_with_stdin("wl-copy", &[], &old);
            }
            return Ok("wl-copy+ydotool");
        }
        return Ok("wl-copy");
    }

    if doc.has_ydotool {
        run_args("ydotool", &["type", "--", text])?;
        return Ok("ydotool");
    }

    Err(InjectError::NoBackendAvailable)
}

fn inject_x11(
    text: &str,
    preserve_clipboard: bool,
    doc: &InjectDoctorReport,
) -> Result<&'static str, InjectError> {
    if doc.has_xdotool
        && text.len() <= 200
        && run_args(
            "xdotool",
            &["type", "--clearmodifiers", "--delay", "0", text],
        )
        .is_ok()
    {
        return Ok("xdotool");
    }

    if doc.has_xsel {
        let prev = if preserve_clipboard {
            read_stdout("xsel", &["-ob"]).ok()
        } else {
            None
        };
        run_with_stdin("xsel", &["-ib"], text)?;
        if doc.has_xdotool {
            let _ = run_args("xdotool", &["key", "--clearmodifiers", "ctrl+v"]);
            if let Some(old) = prev {
                std::thread::sleep(Duration::from_millis(80));
                let _ = run_with_stdin("xsel", &["-ib"], &old);
            }
            return Ok("xsel+xdotool");
        }
        return Ok("xsel");
    }

    Err(InjectError::NoBackendAvailable)
}

fn run_args(bin: &str, args: &[&str]) -> Result<(), InjectError> {
    let status = Command::new(bin)
        .args(args)
        .status()
        .map_err(|e| InjectError::CommandFailed(format!("{bin}: {e}")))?;
    if !status.success() {
        return Err(InjectError::CommandFailed(format!(
            "{bin} exited with {status}"
        )));
    }
    Ok(())
}

fn run_with_stdin(bin: &str, args: &[&str], input: &str) -> Result<(), InjectError> {
    let mut child = Command::new(bin)
        .args(args)
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|e| InjectError::CommandFailed(format!("{bin}: {e}")))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(input.as_bytes())
            .map_err(|e| InjectError::CommandFailed(format!("{bin} stdin: {e}")))?;
    }
    let status = child
        .wait()
        .map_err(|e| InjectError::CommandFailed(format!("{bin}: {e}")))?;
    if !status.success() {
        return Err(InjectError::CommandFailed(format!(
            "{bin} exited with {status}"
        )));
    }
    Ok(())
}

fn read_stdout(bin: &str, args: &[&str]) -> Result<String, InjectError> {
    let out = Command::new(bin)
        .args(args)
        .output()
        .map_err(|e| InjectError::CommandFailed(format!("{bin}: {e}")))?;
    if !out.status.success() {
        return Err(InjectError::CommandFailed(format!(
            "{bin} exited with {}",
            out.status
        )));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

pub fn strip_thinking_blocks(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(start) = rest.find("<think>") {
        out.push_str(&rest[..start]);
        let after = &rest[start + "<think>".len()..];
        if let Some(end) = after.find("</think>") {
            rest = &after[end + "</think>".len()..];
        } else {
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    out.replace("</think>", "").trim().to_string()
}

pub fn build_flow_system_prompt(mode: CleanupMode, vocabulary: &[String]) -> String {
    let base = match mode {
        CleanupMode::Off => return String::new(),
        CleanupMode::Clean => {
            "You are a speech cleanup editor. Fix punctuation and capitalization, delete filler words (um, uh, eh, alltså, liksom, so yeah), and keep only the final intended words when the speaker corrects themselves. Keep the same language. Reply only with the cleaned text."
        }
        CleanupMode::Concise => {
            "Tighten dictated speech into crisp, grammatical prose without filler words or repetition, honoring speaker self-corrections. Keep the original language and intent unchanged. Reply only with the final text."
        }
        CleanupMode::Code => {
            "Convert dictated speech into clean technical prose or commands. Fix punctuation and formatting. Output only the cleaned text."
        }
    };

    if vocabulary.is_empty() {
        base.to_string()
    } else {
        format!("{base} Preferred spelling: {}.", vocabulary.join(", "))
    }
}

pub fn clean_with_flow_fail_open(cfg: &FlowConfig, raw_text: &str) -> FlowOutcome {
    let trimmed = raw_text.trim();
    if trimmed.is_empty() || cfg.mode == CleanupMode::Off {
        return FlowOutcome {
            text: trimmed.to_string(),
            cleaned: false,
            elapsed_ms: 0.0,
            fallback_reason: None,
        };
    }

    let t0 = Instant::now();
    match call_flow_endpoint(cfg, trimmed) {
        Ok(cleaned) if !cleaned.is_empty() => FlowOutcome {
            text: cleaned,
            cleaned: true,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            fallback_reason: None,
        },
        Ok(_) => FlowOutcome {
            text: trimmed.to_string(),
            cleaned: false,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            fallback_reason: Some("empty cleanup response".to_string()),
        },
        Err(err) => FlowOutcome {
            text: trimmed.to_string(),
            cleaned: false,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            fallback_reason: Some(err.to_string()),
        },
    }
}

fn call_flow_endpoint(cfg: &FlowConfig, raw_text: &str) -> Result<String, InjectError> {
    let url = format!("{}/v1/chat/completions", cfg.endpoint.trim_end_matches('/'));
    let client = Client::builder()
        .timeout(Duration::from_millis(cfg.timeout_ms.max(300)))
        .build()
        .map_err(|e| InjectError::Http(e.to_string()))?;

    let payload = json!({
        "model": cfg.model,
        "temperature": 0.2,
        "min_p": 0.0,
        "max_tokens": 512,
        "chat_template_kwargs": { "enable_thinking": false },
        "messages": [
            { "role": "system", "content": build_flow_system_prompt(cfg.mode, &cfg.vocabulary) },
            { "role": "user", "content": raw_text }
        ]
    });

    let resp = client
        .post(&url)
        .json(&payload)
        .send()
        .map_err(|e| InjectError::Http(e.to_string()))?;
    if !resp.status().is_success() {
        return Err(InjectError::Http(format!("status {}", resp.status())));
    }
    let body: serde_json::Value = resp.json().map_err(|e| InjectError::Http(e.to_string()))?;
    let content = body["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default();
    Ok(strip_thinking_blocks(content))
}

pub fn encode_wav_pcm16(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let num_samples = samples.len() as u32;
    let data_bytes = num_samples * 2;
    let riff_size = 36 + data_bytes;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&1u16.to_le_bytes()); // mono
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let clamped = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
        buf.extend_from_slice(&clamped.to_le_bytes());
    }
    buf
}

pub fn transcribe_via_larynx(
    cfg: &LarynxConfig,
    samples: &[f32],
    sample_rate: u32,
    lang: Option<&str>,
) -> Result<String, InjectError> {
    let wav = encode_wav_pcm16(samples, sample_rate);
    let part = Part::bytes(wav)
        .file_name("dictation.wav")
        .mime_str("audio/wav")
        .map_err(|e| InjectError::Http(e.to_string()))?;

    let mut form = Form::new()
        .part("file", part)
        .text("model", cfg.model.clone());
    if let Some(l) = lang.filter(|s| !s.trim().is_empty()) {
        form = form.text("language", l.trim().to_string());
    }

    let url = format!(
        "{}/v1/audio/transcriptions",
        cfg.endpoint.trim_end_matches('/')
    );
    let client = Client::builder()
        .timeout(Duration::from_millis(cfg.timeout_ms.max(1000)))
        .build()
        .map_err(|e| InjectError::Http(e.to_string()))?;

    let mut req = client.post(&url).multipart(form);
    if !cfg.api_key.trim().is_empty() {
        req = req.bearer_auth(cfg.api_key.trim());
    }

    let resp = req.send().map_err(|e| InjectError::Http(e.to_string()))?;
    if !resp.status().is_success() {
        return Err(InjectError::Http(format!("larynx HTTP {}", resp.status())));
    }
    let body: serde_json::Value = resp.json().map_err(|e| InjectError::Http(e.to_string()))?;
    Ok(body["text"].as_str().unwrap_or_default().trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_think_blocks_cleanly() {
        let raw = "<think>reasoning step</think>\nHello, world!";
        assert_eq!(strip_thinking_blocks(raw), "Hello, world!");

        let stray = "</think>Hi there";
        assert_eq!(strip_thinking_blocks(stray), "Hi there");
    }

    #[test]
    fn flow_mode_off_passes_through_without_network() {
        let cfg = FlowConfig::default();
        let res = clean_with_flow_fail_open(&cfg, "  hello paratype  ");
        assert_eq!(res.text, "hello paratype");
        assert!(!res.cleaned);
        assert!(res.fallback_reason.is_none());
    }

    #[test]
    fn flow_fails_open_when_loopback_port_closed() {
        let cfg = FlowConfig {
            mode: CleanupMode::Clean,
            endpoint: "http://127.0.0.1:59999".to_string(),
            timeout_ms: 350,
            ..FlowConfig::default()
        };
        let res = clean_with_flow_fail_open(&cfg, "raw fallback sentence");
        assert_eq!(res.text, "raw fallback sentence");
        assert!(!res.cleaned);
        assert!(res.fallback_reason.is_some());
    }

    #[test]
    fn encodes_valid_riff_wav_header() {
        let wav = encode_wav_pcm16(&[0.0, 0.5, -0.5], 16_000);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(wav.len(), 44 + 6);
    }

    #[test]
    fn wayland_strategy_prefers_wtype_then_wl_copy_plus_ydotool() {
        let base = InjectDoctorReport {
            display_server: DisplayServer::Wayland,
            has_wl_copy: false,
            has_wl_paste: false,
            has_wtype: false,
            has_ydotool: false,
            has_xsel: false,
            has_xdotool: false,
        };
        assert_eq!(select_wayland_strategy(&base), "none");

        let with_wtype = InjectDoctorReport {
            has_wtype: true,
            has_wl_copy: true,
            ..base.clone()
        };
        assert_eq!(select_wayland_strategy(&with_wtype), "wtype");

        let kde_plasma = InjectDoctorReport {
            has_wl_copy: true,
            has_ydotool: true,
            ..base.clone()
        };
        assert_eq!(select_wayland_strategy(&kde_plasma), "wl-copy+ydotool");

        let clipboard_only = InjectDoctorReport {
            has_wl_copy: true,
            ..base.clone()
        };
        assert_eq!(select_wayland_strategy(&clipboard_only), "wl-copy");

        let ydotool_only = InjectDoctorReport {
            has_ydotool: true,
            ..base
        };
        assert_eq!(select_wayland_strategy(&ydotool_only), "ydotool");
    }
}
