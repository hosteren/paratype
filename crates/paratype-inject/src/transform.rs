//! Deterministic post-dictation transform rules and opt-in external filter hook.
//!
//! Runs after Flow cleanup and voice snippets, before text injection.
//! External commands receive JSON context on stdin, are capped at a short timeout
//! (default 500 ms), invoke zero shell (`Command::new(program).args(...)`), and
//! fail open to unmodified text on any error or timeout.

use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const DEFAULT_TRANSFORM_TIMEOUT: Duration = Duration::from_millis(500);
const MAX_TRANSFORM_STDOUT_BYTES: usize = 64 * 1024;

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransformRule {
    pub name: String,
    pub find: String,
    pub replace: String,
    #[serde(default)]
    pub case_sensitive: bool,
    #[serde(default)]
    pub whole_word: bool,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct TransformContext<'a> {
    pub text: &'a str,
    pub raw_asr: &'a str,
    pub app_id: &'a str,
    pub window_title: &'a str,
    pub profile: &'a str,
    pub flow_mode: &'a str,
    pub kind: &'a str,
}

fn is_word_char_opt(ch: Option<char>) -> bool {
    ch.is_some_and(|c| c.is_alphanumeric() || c == '_')
}

fn apply_single_rule(text: &str, rule: &TransformRule) -> String {
    let find = rule.find.as_str();
    if find.is_empty() {
        return text.to_string();
    }
    let haystack = if rule.case_sensitive {
        text.to_string()
    } else {
        text.to_lowercase()
    };
    let needle = if rule.case_sensitive {
        find.to_string()
    } else {
        find.to_lowercase()
    };
    if haystack.len() != text.len() && !rule.case_sensitive {
        // Rare Unicode case-folding length mismatch: skip safely rather than mis-slicing.
        return text.to_string();
    }

    let mut out = String::with_capacity(text.len());
    let mut from = 0usize;
    while let Some(rel) = haystack[from..].find(&needle) {
        let start = from + rel;
        let end = start + needle.len();
        if !text.is_char_boundary(start) || !text.is_char_boundary(end) {
            out.push_str(&text[from..]);
            return out;
        }
        let boundary_ok = !rule.whole_word
            || (!is_word_char_opt(text[..start].chars().next_back())
                && !is_word_char_opt(text[end..].chars().next()));
        if boundary_ok {
            out.push_str(&text[from..start]);
            out.push_str(&rule.replace);
            from = end;
        } else {
            let step = text[start..].chars().next().map_or(1, char::len_utf8);
            out.push_str(&text[from..start + step]);
            from = start + step;
        }
    }
    out.push_str(&text[from..]);
    out
}

/// Applies all enabled declarative transform rules in order.
pub fn apply_transform_rules(text: &str, rules: &[TransformRule]) -> String {
    let mut current = text.to_string();
    for rule in rules {
        if !rule.enabled || rule.find.is_empty() {
            continue;
        }
        current = apply_single_rule(&current, rule);
    }
    current
}

/// Splits a command string into executable + args without invoking a shell.
fn split_argv(command: &str) -> Vec<String> {
    let mut args = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut chars = command.chars().peekable();
    while let Some(ch) = chars.next() {
        match (quote, ch) {
            (Some(q), c) if c == q => quote = None,
            (Some(_), c) => cur.push(c),
            (None, '"' | '\'') => quote = Some(ch),
            (None, '\\') => {
                if let Some(next) = chars.next() {
                    cur.push(next);
                }
            }
            (None, c) if c.is_whitespace() => {
                if !cur.is_empty() {
                    args.push(std::mem::take(&mut cur));
                }
            }
            (None, c) => cur.push(c),
        }
    }
    if !cur.is_empty() {
        args.push(cur);
    }
    args
}

/// Runs an opt-in external stdin->stdout transform command with a strict timeout.
/// Accepts either JSON `{"text": "..."}` or plain UTF-8 stdout.
pub fn run_transform_command(
    command: &str,
    ctx: &TransformContext<'_>,
    timeout: Duration,
) -> Result<String, String> {
    let argv = split_argv(command.trim());
    let Some((prog, args)) = argv.split_first() else {
        return Err("empty transform command".to_string());
    };
    let payload = serde_json::to_vec(ctx).map_err(|e| e.to_string())?;
    let mut child = Command::new(prog)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("{prog}: {e}"))?;

    let stdin_handle = child.stdin.take().map(|mut stdin| {
        thread::spawn(move || {
            let _ = stdin.write_all(&payload);
        })
    });
    let stdout_handle = child.stdout.take().map(|stdout| {
        thread::spawn(move || -> Result<Vec<u8>, std::io::Error> {
            let mut raw = Vec::new();
            stdout
                .take(MAX_TRANSFORM_STDOUT_BYTES as u64 + 1)
                .read_to_end(&mut raw)?;
            Ok(raw)
        })
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(8)),
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("{prog} timed out after {}ms", timeout.as_millis()));
            }
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("{prog}: {err}"));
            }
        }
    };
    if let Some(h) = stdin_handle {
        let _ = h.join();
    }

    if !status.success() {
        return Err(format!("{prog} exited with {status}"));
    }

    let raw = match stdout_handle {
        Some(h) => h
            .join()
            .map_err(|_| format!("{prog} stdout reader panicked"))?
            .map_err(|e| format!("{prog} stdout: {e}"))?,
        None => Vec::new(),
    };
    if raw.len() > MAX_TRANSFORM_STDOUT_BYTES {
        return Err(format!(
            "{prog} stdout exceeded {MAX_TRANSFORM_STDOUT_BYTES} bytes"
        ));
    }
    let text = String::from_utf8(raw).map_err(|_| format!("{prog} returned non-UTF-8 output"))?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(format!("{prog} returned empty output"));
    }
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(trimmed) {
        if let Some(Value::String(replacement)) = map.get("text") {
            let out = replacement.trim().to_string();
            return if out.is_empty() {
                Err(format!("{prog} returned empty JSON text"))
            } else {
                Ok(out)
            };
        }
    }
    Ok(trimmed.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx(text: &str) -> TransformContext<'_> {
        TransformContext {
            text,
            raw_asr: text,
            app_id: "kitty",
            window_title: "paratype",
            profile: "EU·Parakeet",
            flow_mode: "clean",
            kind: "dictation",
        }
    }

    #[test]
    fn applies_declarative_rules_with_case_and_word_flags() {
        let rules = vec![
            TransformRule {
                name: "word".to_string(),
                find: "api".to_string(),
                replace: "API".to_string(),
                case_sensitive: false,
                whole_word: true,
                enabled: true,
            },
            TransformRule {
                name: "exact".to_string(),
                find: "Foo".to_string(),
                replace: "BAR".to_string(),
                case_sensitive: true,
                whole_word: false,
                enabled: true,
            },
            TransformRule {
                name: "off".to_string(),
                find: "rapid".to_string(),
                replace: "NOPE".to_string(),
                case_sensitive: false,
                whole_word: false,
                enabled: false,
            },
        ];
        let out = apply_transform_rules("rapid api Foo foo", &rules);
        assert_eq!(out, "rapid API BAR foo");
    }

    #[test]
    fn runs_external_transform_command_and_fails_open() {
        let json_out = run_transform_command(
            "python3 -c 'import json,sys; d=json.load(sys.stdin); print(json.dumps({\"text\": d[\"text\"].upper() + \" [\" + d[\"app_id\"] + \"]\"}))'",
            &ctx("hello world"),
            DEFAULT_TRANSFORM_TIMEOUT,
        )
        .unwrap();
        assert_eq!(json_out, "HELLO WORLD [kitty]");

        let plain_out = run_transform_command(
            "python3 -c 'import json,sys; print(json.load(sys.stdin)[\"text\"] + \"!\")'",
            &ctx("hi"),
            DEFAULT_TRANSFORM_TIMEOUT,
        )
        .unwrap();
        assert_eq!(plain_out, "hi!");

        let failed = run_transform_command(
            "python3 -c 'import sys; sys.exit(2)'",
            &ctx("hi"),
            DEFAULT_TRANSFORM_TIMEOUT,
        );
        assert!(failed.is_err());

        let timed_out = run_transform_command(
            "python3 -c 'import time; time.sleep(2)'",
            &ctx("hi"),
            Duration::from_millis(80),
        );
        assert!(timed_out.unwrap_err().contains("timed out"));
    }
}
