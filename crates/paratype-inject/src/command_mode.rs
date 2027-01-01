//! Default-OFF experiment: transform the primary selection with a command.
//! Reuses the Flow HTTP prompt backend (`cloud::chat`) and the existing
//! clipboard/injection tools, so the normal dictation path is untouched.

use std::time::Instant;

use crate::{
    cloud, compute_flow_max_tokens, diagnose_inject, inject_text, log_text, read_stdout,
    strip_thinking_blocks, DisplayServer, FlowConfig, FlowPromptPack, InjectDoctorReport,
    InjectError,
};

/// Longest selection sent to the model, matching the Flow prompt budget.
pub const MAX_SELECTION_CHARS: usize = 4000;

#[derive(Debug, Clone)]
pub struct CommandOutcome {
    pub text: String,
    pub elapsed_ms: f64,
}

/// Reads the primary selection without touching the clipboard.
pub fn read_primary_selection() -> Result<String, InjectError> {
    read_selection(false)
}

/// Reads the primary selection, optionally falling back to the standard clipboard
/// when explicitly requested (e.g. via CLI `--from-clipboard`).
pub fn read_selection(allow_clipboard_fallback: bool) -> Result<String, InjectError> {
    let doc = diagnose_inject();
    let raw = match read_primary_raw(&doc) {
        Ok(bytes) => bytes,
        Err(err) if allow_clipboard_fallback => read_clipboard_raw(&doc).map_err(|_| err)?,
        Err(err) => return Err(err),
    };
    let text = String::from_utf8(raw)
        .map_err(|_| InjectError::Server("the primary selection is not UTF-8 text".to_string()))?;
    validate_selection(&text)
}

fn read_clipboard_raw(doc: &InjectDoctorReport) -> Result<Vec<u8>, InjectError> {
    let x11 = doc.display_server == DisplayServer::X11;
    if !x11 && doc.has_wl_paste {
        return read_stdout("wl-paste", &["-n"])
            .map_err(|_| InjectError::Server("the clipboard is not available".to_string()));
    }
    if doc.has_xsel {
        return read_stdout("xsel", &["-ob"])
            .map_err(|_| InjectError::Server("the clipboard is not available".to_string()));
    }
    Err(InjectError::NoBackendAvailable)
}

fn read_primary_raw(doc: &InjectDoctorReport) -> Result<Vec<u8>, InjectError> {
    let x11 = doc.display_server == DisplayServer::X11;
    if !x11 && doc.has_wl_paste {
        return read_stdout("wl-paste", &["--primary", "-n"]).map_err(|_| {
            InjectError::Server("the primary selection is not available".to_string())
        });
    }
    if doc.has_xsel {
        return read_stdout("xsel", &["-op"]).map_err(|_| {
            InjectError::Server("the primary selection is not available".to_string())
        });
    }
    Err(InjectError::NoBackendAvailable)
}

pub fn validate_selection(text: &str) -> Result<String, InjectError> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(InjectError::Server("no text is selected".to_string()));
    }
    let chars = trimmed.chars().count();
    if chars > MAX_SELECTION_CHARS {
        return Err(InjectError::Server(format!(
            "the selection is too long ({chars} characters, limit {MAX_SELECTION_CHARS})"
        )));
    }
    Ok(trimmed.to_string())
}

pub fn rewrite_prompt_pack(command: &str) -> FlowPromptPack {
    FlowPromptPack {
        system: format!(
            "You edit the selected text according to the command. Reply with only the edited text, no quotes or explanation.\nCommand: {command}"
        ),
        examples: Vec::new(),
    }
}

pub fn finalize_rewrite(raw: &str) -> Result<String, InjectError> {
    let text = strip_thinking_blocks(raw).trim().to_string();
    if text.is_empty() {
        return Err(InjectError::Server(
            "the model returned no text".to_string(),
        ));
    }
    Ok(text)
}

/// Sends the selection and command through the configured Flow HTTP backend
/// (local llama-server or any OpenAI-compatible chat endpoint).
pub fn transform_selection(
    cfg: &FlowConfig,
    selection: &str,
    command: &str,
) -> Result<CommandOutcome, InjectError> {
    let selection = validate_selection(selection)?;
    let command = command.trim();
    if command.is_empty() {
        return Err(InjectError::Server("no command was given".to_string()));
    }
    let max_tokens = compute_flow_max_tokens(cfg, &selection);
    let t0 = Instant::now();
    let raw = cloud::chat(cfg, &rewrite_prompt_pack(command), &selection, max_tokens)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let text = finalize_rewrite(&raw)?;
    Ok(CommandOutcome { text, elapsed_ms })
}

/// Full experiment path, gated by `flow.command_mode`: read the primary
/// selection, transform it, then paste the result over the selection.
pub fn run_command(
    cfg: &FlowConfig,
    command: &str,
    preserve_clipboard: bool,
) -> Result<CommandOutcome, InjectError> {
    if !cfg.command_mode {
        return Err(InjectError::Server("command mode is off".to_string()));
    }
    let selection = read_primary_selection()?;
    let out = transform_selection(cfg, &selection, command).inspect_err(|err| {
        eprintln!("[paratype] command_mode failed: {err}");
    })?;
    inject_text(&out.text, preserve_clipboard)?;
    eprintln!(
        "[paratype] command_mode ms={:.1} chars={} text={}",
        out.elapsed_ms,
        out.text.chars().count(),
        log_text(&out.text)
    );
    Ok(out)
}

#[cfg(test)]
mod command_mode_tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::path::PathBuf;
    use std::sync::mpsc::{channel, Receiver};
    use std::thread::{self, JoinHandle};

    use serde_json::{json, Value};

    struct Seen {
        head: String,
        command: String,
        selection: String,
    }

    /// Deterministic stand-in for a model, so fixture plumbing is testable offline.
    fn toy_transform(command: &str, text: &str) -> String {
        match command {
            "summarize" => {
                let first = text
                    .split('.')
                    .next()
                    .unwrap_or(text)
                    .trim()
                    .trim_end_matches('.');
                format!("{first}.")
            }
            "fix grammar" => {
                let mut out = text.trim().to_string();
                if let Some(first) = out.chars().next() {
                    let upper = first.to_uppercase().to_string();
                    out.replace_range(0..first.len_utf8(), &upper);
                }
                if !out.ends_with(['.', '!', '?']) {
                    out.push('.');
                }
                out
            }
            "title case" => text
                .split_whitespace()
                .map(|word| {
                    let mut chars = word.chars();
                    match chars.next() {
                        Some(first) => {
                            first.to_uppercase().collect::<String>()
                                + &chars.as_str().to_lowercase()
                        }
                        None => String::new(),
                    }
                })
                .collect::<Vec<_>>()
                .join(" "),
            _ => text.to_string(),
        }
    }

    fn stub_server(count: usize) -> (String, Receiver<Seen>, JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let (tx, rx) = channel();
        let handle = thread::spawn(move || {
            for _ in 0..count {
                let (sock, _) = listener.accept().unwrap();
                let mut sock = BufReader::new(sock);
                let (mut head, mut length) = (String::new(), 0usize);
                loop {
                    let mut line = String::new();
                    sock.read_line(&mut line).unwrap();
                    if let Some(n) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        length = n.trim().parse().unwrap();
                    }
                    if line.trim().is_empty() {
                        break;
                    }
                    head.push_str(&line);
                }
                let mut raw = vec![0u8; length];
                sock.read_exact(&mut raw).unwrap();
                let body: Value = serde_json::from_slice(&raw).unwrap();
                let messages = body["messages"].as_array().unwrap();
                let system = messages[0]["content"].as_str().unwrap();
                let selection = messages.last().unwrap()["content"]
                    .as_str()
                    .unwrap()
                    .to_string();
                let command = system
                    .rsplit_once("Command: ")
                    .map(|(_, c)| c.trim().to_string())
                    .unwrap_or_default();
                let reply = json!({
                    "choices": [{
                        "message": { "content": toy_transform(&command, &selection) },
                        "finish_reason": "stop"
                    }]
                })
                .to_string();
                write!(
                    sock.get_mut(),
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                    reply.len()
                )
                .unwrap();
                let _ = tx.send(Seen {
                    head,
                    command,
                    selection,
                });
            }
        });
        (url, rx, handle)
    }

    fn ms(value: f64) -> f64 {
        (value * 10.0).round() / 10.0
    }

    #[test]
    fn command_mode_flag_defaults_off_and_roundtrips() {
        let cfg = FlowConfig::default();
        assert!(!cfg.command_mode);
        let text = toml::to_string(&FlowConfig {
            command_mode: true,
            ..cfg
        })
        .expect("serialize");
        let back: FlowConfig = toml::from_str(&text).expect("deserialize");
        assert!(back.command_mode);
        let partial: FlowConfig = toml::from_str("mode = \"clean\"\n").expect("partial");
        assert!(!partial.command_mode);
    }

    #[test]
    fn command_mode_fixture_transforms_and_report() {
        const FIXTURES: [&str; 5] = [
            "the quarterly report is due friday and we should send it to the board before noon",
            "we are going to refactor the audio pipeline next sprint",
            "mødet er på torsdag klokken ti i mødelokalet",
            "please review the pull request when you have a moment",
            "the server crashed twice last night because the disk was full",
        ];
        const COMMANDS: [&str; 3] = ["summarize", "fix grammar", "title case"];

        let total = FIXTURES.len() * COMMANDS.len();
        let (url, seen, server) = stub_server(total);
        let cfg = FlowConfig {
            command_mode: true,
            endpoint: url,
            ..FlowConfig::default()
        };

        let mut rows = Vec::new();
        for fixture in FIXTURES {
            for command in COMMANDS {
                let out = transform_selection(&cfg, fixture, command).expect("fixture transform");
                assert_eq!(out.text, toy_transform(command, fixture));
                rows.push((fixture, command, out.text, out.elapsed_ms));
            }
        }
        server.join().unwrap();
        let seen: Vec<Seen> = seen.try_iter().collect();
        assert_eq!(seen.len(), total);
        assert!(seen[0].head.starts_with("POST /v1/chat/completions "));
        for (req, (fixture, command, _, _)) in seen.iter().zip(&rows) {
            assert_eq!(req.selection, *fixture);
            assert_eq!(req.command, *command);
        }

        // Failure modes that must fail closed before any network call.
        let no_selection = transform_selection(&cfg, "   \n", "summarize")
            .expect_err("empty selection")
            .to_string();
        assert!(
            no_selection.contains("no text is selected"),
            "{no_selection}"
        );
        let long_text = "word ".repeat(1000);
        let too_long = transform_selection(&cfg, &long_text, "summarize")
            .expect_err("long selection")
            .to_string();
        assert!(too_long.contains("too long"), "{too_long}");
        let no_command = transform_selection(&cfg, "hello there", "  ")
            .expect_err("empty command")
            .to_string();
        assert!(no_command.contains("no command"), "{no_command}");
        let flag_off = run_command(&FlowConfig::default(), "summarize", false)
            .expect_err("flag off")
            .to_string();
        assert!(flag_off.contains("command mode is off"), "{flag_off}");

        // Model unavailable: a closed loopback port.
        let closed_port = {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.local_addr().unwrap().port()
        };
        let unavailable_cfg = FlowConfig {
            command_mode: true,
            endpoint: format!("http://127.0.0.1:{closed_port}"),
            timeout_ms: 300,
            ..FlowConfig::default()
        };
        let t0 = Instant::now();
        let unavailable = transform_selection(&unavailable_cfg, "hello there", "summarize")
            .expect_err("closed port")
            .to_string();
        let unavailable_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // Actual probe of the default endpoint and the primary-selection tools.
        let t0 = Instant::now();
        let default_endpoint = match transform_selection(
            &FlowConfig {
                command_mode: true,
                timeout_ms: 300,
                ..FlowConfig::default()
            },
            "hello there",
            "summarize",
        ) {
            Ok(out) => format!("available ({} chars returned)", out.text.chars().count()),
            Err(err) => format!("unavailable: {err}"),
        };
        let default_endpoint_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t0 = Instant::now();
        let primary = match read_primary_selection() {
            Ok(text) => format!("available ({} chars read)", text.chars().count()),
            Err(err) => format!("unavailable: {err}"),
        };
        let primary_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let latencies: Vec<f64> = rows.iter().map(|r| r.3).collect();
        let sum: f64 = latencies.iter().sum();
        let mean = sum / latencies.len() as f64;
        let min = latencies.iter().copied().fold(f64::INFINITY, f64::min);
        let max = latencies.iter().copied().fold(f64::NEG_INFINITY, f64::max);

        let mut report = String::new();
        report.push_str(
            "# Command Mode Over Selected Text — Bounded Experiment\n\n\
- **Date:** 2026-12-30\n\
- **Status:** default-OFF experiment (`[flow] command_mode = false`); normal dictation path untouched.\n\
- **Code:** `crates/paratype-inject/src/command_mode.rs` (`read_primary_selection`, `transform_selection`, `run_command`), flag in `FlowConfig`.\n\
- **Test / report generator:** `cargo test --workspace -- command_mode`\n\n\
## Local constraints\n\n\
- No GGUF Flow weights and no `llama-server` are expected on the test host; the default-endpoint probe below records what this machine actually had.\n\
- No `wl-clipboard`/`xsel` on the test host; the primary-selection probe below records what this machine actually had.\n\
- The 5 fixture texts x 3 commands run through the real `cloud::chat` reqwest path against a loopback OpenAI-compatible stub with a deterministic toy editor. The latency below is transport + JSON overhead, **not** model inference latency; output text shows the plumbing, not model quality.\n\n\
## Fixture transforms (5 texts x 3 commands)\n\n\
| # | Fixture (first 40 chars) | Command | Output chars | Latency (ms) |\n\
|---:|---|---|---:|---:|\n",
        );
        for (idx, (fixture, command, out, elapsed)) in rows.iter().enumerate() {
            let short: String = fixture.chars().take(40).collect();
            report.push_str(&format!(
                "| {} | {} | `{}` | {} | {:.2} |\n",
                idx + 1,
                short.replace('|', "\\|"),
                command,
                out.chars().count(),
                elapsed
            ));
        }
        report.push_str(&format!(
            "\nTotal: {} transforms, mean {mean:.2} ms, min {min:.2} ms, max {max:.2} ms.\n\n\
## Failure modes\n\n\
| Case | Observed |\n|---|---|\n\
| No selection (blank primary) | rejected before network: `{no_selection}` |\n\
| Long text ({} chars) | rejected before network: `{too_long}` |\n\
| Empty command | rejected before network: `{no_command}` |\n\
| Flag off (`command_mode = false`) | `{flag_off}` |\n\
| Model unavailable (closed loopback port) | failed in {:.2} ms: `{unavailable}` |\n\
| Default endpoint `127.0.0.1:8080` probe | {default_endpoint} ({:.2} ms) |\n\
| Wayland/X11 primary selection probe | {primary} ({:.2} ms) |\n\n\
## Findings\n\n\
- The flag defaults to `false` and `run_command` refuses before reading the selection or the clipboard when off; no dictation path calls it.\n\
- Selection reading and replacement reuse `paratype-inject` tools (`wl-paste --primary`, `xsel -op`, `inject_text`); selection limits ({MAX_SELECTION_CHARS} chars) fail closed before any request.\n\
- Wiring a hotkey/gesture and choosing local in-process Flow (`FlowEngine`) vs HTTP remains an owner decision; this experiment covers the HTTP backend only.\n\n\
## Reproducibility\n\n\
```bash\ncargo test --workspace -- command_mode\n```\n",
            rows.len(),
            long_text.chars().count(),
            ms(unavailable_ms),
            ms(default_endpoint_ms),
            ms(primary_ms)
        ));

        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/reports/2026-12-30-command-mode.md");
        std::fs::write(&path, &report).expect("write report");
        assert!(path.is_file());
        assert!(report.contains("## Fixture transforms (5 texts x 3 commands)"));
        assert!(report.contains("## Failure modes"));
        assert_eq!(rows.len(), 15);
    }
}
