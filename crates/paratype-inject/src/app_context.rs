//! Read-only compositor active-window detection and per-app dictation rules.
//!
//! Probes compositor-sanctioned IPC tools with a hard 120 ms timeout and fails
//! open to `None`. Window titles are never logged by default.

use std::env;
use std::io::Read;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::CleanupMode;

const PROBE_TIMEOUT: Duration = Duration::from_millis(120);
pub const MAX_PROMPT_NOTE_CHARS: usize = 240;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveWindow {
    pub app_id: String,
    pub title: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppRule {
    pub name: String,
    /// Case-insensitive glob (supports `*`, `?`, and `|`-separated alternatives).
    #[serde(default)]
    pub app_id: String,
    /// Optional case-insensitive title glob (supports `*`, `?`, and `|`).
    #[serde(default)]
    pub title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flow_mode: Option<CleanupMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    /// Short extra tone hint appended to the Flow system prompt for this rule only.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub prompt_note: String,
}

/// Sanitizes a per-app prompt note: strips control chars and truncates to `MAX_PROMPT_NOTE_CHARS`.
pub fn sanitize_prompt_note(note: &str) -> String {
    note.chars()
        .filter_map(|c| match c {
            '\n' | '\r' | '\t' => Some(' '),
            c if c.is_control() => None,
            c => Some(c),
        })
        .collect::<String>()
        .trim()
        .chars()
        .take(MAX_PROMPT_NOTE_CHARS)
        .collect()
}

/// Case-insensitive glob matcher supporting `*`, `?`, and `|` alternatives.
/// Iterative two-pointer algorithm: O(n*m) worst case, zero recursion or backtracking DoS.
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let trimmed = pattern.trim();
    if trimmed.is_empty() {
        return false;
    }
    let t: Vec<char> = text.to_lowercase().chars().collect();
    trimmed.split('|').any(|alt| {
        let p: Vec<char> = alt.trim().to_lowercase().chars().collect();
        if p.is_empty() {
            return false;
        }
        glob_match_single(&p, &t)
    })
}

fn glob_match_single(pattern: &[char], text: &[char]) -> bool {
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_idx: Option<usize> = None;
    let mut match_idx = 0usize;

    while ti < text.len() {
        if pi < pattern.len() && (pattern[pi] == '?' || pattern[pi] == text[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < pattern.len() && pattern[pi] == '*' {
            star_idx = Some(pi);
            match_idx = ti;
            pi += 1;
        } else if let Some(s) = star_idx {
            pi = s + 1;
            match_idx += 1;
            ti = match_idx;
        } else {
            return false;
        }
    }
    while pi < pattern.len() && pattern[pi] == '*' {
        pi += 1;
    }
    pi == pattern.len()
}

/// Returns the first rule matching `win`. Rules with both `app_id` and `title`
/// empty are skipped so a blank rule never accidentally swallows every window.
pub fn match_app_rule<'a>(win: &ActiveWindow, rules: &'a [AppRule]) -> Option<&'a AppRule> {
    rules.iter().find(|rule| {
        let has_app = !rule.app_id.trim().is_empty();
        let has_title = !rule.title.trim().is_empty();
        if !has_app && !has_title {
            return false;
        }
        let app_ok = !has_app || glob_match(&rule.app_id, &win.app_id);
        let title_ok = !has_title || glob_match(&rule.title, &win.title);
        app_ok && title_ok
    })
}

pub fn parse_hyprland_json(raw: &str) -> Option<ActiveWindow> {
    let v: Value = serde_json::from_str(raw).ok()?;
    let app_id = v
        .get("class")
        .or_else(|| v.get("initialClass"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim()
        .to_string();
    let title = v
        .get("title")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim()
        .to_string();
    if app_id.is_empty() && title.is_empty() {
        return None;
    }
    Some(ActiveWindow { app_id, title })
}

fn find_focused_sway_node(node: &Value) -> Option<ActiveWindow> {
    if node.get("focused").and_then(Value::as_bool) == Some(true) {
        let app_id = node
            .get("app_id")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                node.get("window_properties")
                    .and_then(|wp| wp.get("class"))
                    .and_then(Value::as_str)
            })
            .unwrap_or_default()
            .trim()
            .to_string();
        let title = node
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .trim()
            .to_string();
        if !app_id.is_empty() || !title.is_empty() {
            return Some(ActiveWindow { app_id, title });
        }
    }
    for key in ["nodes", "floating_nodes"] {
        if let Some(arr) = node.get(key).and_then(Value::as_array) {
            for child in arr {
                if let Some(found) = find_focused_sway_node(child) {
                    return Some(found);
                }
            }
        }
    }
    None
}

pub fn parse_sway_tree_json(raw: &str) -> Option<ActiveWindow> {
    let v: Value = serde_json::from_str(raw).ok()?;
    find_focused_sway_node(&v)
}

pub fn parse_niri_json(raw: &str) -> Option<ActiveWindow> {
    let v: Value = serde_json::from_str(raw).ok()?;
    let app_id = v
        .get("app_id")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim()
        .to_string();
    let title = v
        .get("title")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim()
        .to_string();
    if app_id.is_empty() && title.is_empty() {
        return None;
    }
    Some(ActiveWindow { app_id, title })
}

fn parse_two_line_window(raw: &str) -> Option<ActiveWindow> {
    let mut lines = raw.lines().map(str::trim);
    let app_id = lines.next().unwrap_or_default().to_string();
    let title = lines.next().unwrap_or_default().to_string();
    if app_id.is_empty() && title.is_empty() {
        return None;
    }
    Some(ActiveWindow { app_id, title })
}

fn command_exists(bin: &str) -> bool {
    let Some(path_var) = env::var_os("PATH") else {
        return false;
    };
    env::split_paths(&path_var).any(|dir| dir.join(bin).is_file())
}

fn run_with_timeout(bin: &str, args: &[&str], timeout: Duration) -> Option<String> {
    if !command_exists(bin) {
        return None;
    }
    let mut child = Command::new(bin)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if !status.success() {
                    return None;
                }
                let mut out = String::new();
                child.stdout.take()?.read_to_string(&mut out).ok()?;
                return Some(out);
            }
            Ok(None) if Instant::now() < deadline => {
                thread::sleep(Duration::from_millis(8));
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
}

/// Best-effort probe of the currently focused window across Wayland/X11 compositors.
pub fn active_window() -> Option<ActiveWindow> {
    if env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some() {
        if let Some(raw) = run_with_timeout("hyprctl", &["activewindow", "-j"], PROBE_TIMEOUT) {
            if let Some(win) = parse_hyprland_json(&raw) {
                return Some(win);
            }
        }
    }
    if env::var_os("SWAYSOCK").is_some() {
        if let Some(raw) = run_with_timeout("swaymsg", &["-t", "get_tree"], PROBE_TIMEOUT) {
            if let Some(win) = parse_sway_tree_json(&raw) {
                return Some(win);
            }
        }
    }
    if env::var_os("NIRI_SOCKET").is_some() {
        if let Some(raw) = run_with_timeout("niri", &["msg", "-j", "focused-window"], PROBE_TIMEOUT)
        {
            if let Some(win) = parse_niri_json(&raw) {
                return Some(win);
            }
        }
    }
    if let Some(raw) = run_with_timeout(
        "kdotool",
        &["getactivewindow", "getwindowclassname", "getwindowname"],
        PROBE_TIMEOUT,
    ) {
        if let Some(win) = parse_two_line_window(&raw) {
            return Some(win);
        }
    }
    if env::var_os("DISPLAY").is_some() {
        if let Some(raw) = run_with_timeout(
            "xdotool",
            &["getactivewindow", "getwindowclassname", "getwindowname"],
            PROBE_TIMEOUT,
        ) {
            if let Some(win) = parse_two_line_window(&raw) {
                return Some(win);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glob_matches_case_insensitively_with_alternatives() {
        assert!(glob_match("*code*|*kitty*", "org.kde.Code"));
        assert!(glob_match("*code*|*kitty*", "kitty"));
        assert!(!glob_match("*code*|*kitty*", "firefox"));
        assert!(glob_match("konso?e", "Konsole"));
        assert!(!glob_match("", "anything"));
    }

    #[test]
    fn parses_hyprland_sway_and_niri_window_json() {
        let hypr = r#"{"class":"Alacritty","title":"zsh — paratype"}"#;
        assert_eq!(
            parse_hyprland_json(hypr),
            Some(ActiveWindow {
                app_id: "Alacritty".to_string(),
                title: "zsh — paratype".to_string(),
            })
        );

        let sway = r#"{
            "nodes": [{
                "focused": false,
                "nodes": [{
                    "focused": true,
                    "app_id": "foot",
                    "name": "vim main.rs"
                }]
            }]
        }"#;
        assert_eq!(
            parse_sway_tree_json(sway),
            Some(ActiveWindow {
                app_id: "foot".to_string(),
                title: "vim main.rs".to_string(),
            })
        );

        let niri = r#"{"app_id":"org.mozilla.firefox","title":"GitHub"}"#;
        assert_eq!(
            parse_niri_json(niri),
            Some(ActiveWindow {
                app_id: "org.mozilla.firefox".to_string(),
                title: "GitHub".to_string(),
            })
        );
    }

    #[test]
    fn matches_first_applicable_rule_and_skips_blank_rules() {
        let rules = vec![
            AppRule {
                name: "Blank".to_string(),
                app_id: String::new(),
                title: String::new(),
                flow_mode: Some(CleanupMode::Off),
                profile: None,
                prompt_note: String::new(),
            },
            AppRule {
                name: "Terminals".to_string(),
                app_id: "*kitty*|*konsole*|*alacritty*".to_string(),
                title: String::new(),
                flow_mode: Some(CleanupMode::Code),
                profile: None,
                prompt_note: "Prefer snake_case identifiers.".to_string(),
            },
            AppRule {
                name: "Fallback".to_string(),
                app_id: "*".to_string(),
                title: String::new(),
                flow_mode: Some(CleanupMode::Clean),
                profile: None,
                prompt_note: String::new(),
            },
        ];
        let win = ActiveWindow {
            app_id: "org.kde.konsole".to_string(),
            title: "bash".to_string(),
        };
        assert_eq!(match_app_rule(&win, &rules).unwrap().name, "Terminals");
        let sanitized = sanitize_prompt_note("Keep\tshort\x1b[31m!");
        assert_eq!(sanitized, "Keep short[31m!");
    }
}
