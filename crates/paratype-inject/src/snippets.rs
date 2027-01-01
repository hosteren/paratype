//! Structured voice snippets with safe allowlisted dynamic date/time tokens.
//!
//! Snippets run *after* Flow cleanup so LLMs never alter URLs, addresses, or
//! boilerplate. Matched snippets keep single-line injection safety by default
//! unless `multiline = true` is explicitly enabled on the rule.

use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnippetRule {
    pub trigger: String,
    pub expansion: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub multiline: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalStamp {
    pub date: String,
    pub time: String,
    pub datetime: String,
}

impl LocalStamp {
    pub fn from_parts(year: i32, month: u32, day: u32, hour: u32, minute: u32) -> Self {
        let date = format!("{year:04}-{month:02}-{day:02}");
        let time = format!("{hour:02}:{minute:02}");
        let datetime = format!("{date} {time}");
        Self {
            date,
            time,
            datetime,
        }
    }

    pub fn now() -> Self {
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs() as i64);
        local_stamp_from_epoch(secs)
    }
}

#[cfg(unix)]
fn local_stamp_from_epoch(secs: i64) -> LocalStamp {
    #[repr(C)]
    struct Tm {
        tm_sec: i32,
        tm_min: i32,
        tm_hour: i32,
        tm_mday: i32,
        tm_mon: i32,
        tm_year: i32,
        tm_wday: i32,
        tm_yday: i32,
        tm_isdst: i32,
        tm_gmtoff: std::ffi::c_long,
        tm_zone: *const std::ffi::c_char,
    }
    extern "C" {
        fn localtime_r(timep: *const std::ffi::c_long, result: *mut Tm) -> *mut Tm;
    }
    let time_val = secs as std::ffi::c_long;
    let mut tm = Tm {
        tm_sec: 0,
        tm_min: 0,
        tm_hour: 0,
        tm_mday: 1,
        tm_mon: 0,
        tm_year: 70,
        tm_wday: 0,
        tm_yday: 0,
        tm_isdst: 0,
        tm_gmtoff: 0,
        tm_zone: std::ptr::null(),
    };
    let ok = unsafe { !localtime_r(&time_val, &mut tm).is_null() };
    if ok {
        LocalStamp::from_parts(
            tm.tm_year + 1900,
            (tm.tm_mon + 1).max(1) as u32,
            tm.tm_mday.max(1) as u32,
            tm.tm_hour.max(0) as u32,
            tm.tm_min.max(0) as u32,
        )
    } else {
        LocalStamp::from_parts(1970, 1, 1, 0, 0)
    }
}

#[cfg(not(unix))]
fn local_stamp_from_epoch(_secs: i64) -> LocalStamp {
    LocalStamp::from_parts(1970, 1, 1, 0, 0)
}

fn is_word_char_opt(ch: Option<char>) -> bool {
    ch.is_some_and(|c| c.is_alphanumeric() || c == '_')
}

fn expand_tokens(template: &str, stamp: &LocalStamp, multiline: bool) -> String {
    let replaced = template
        .replace("{{datetime}}", &stamp.datetime)
        .replace("{{date}}", &stamp.date)
        .replace("{{time}}", &stamp.time);
    if multiline {
        replaced.replace("\r\n", "\n").replace('\r', "\n")
    } else {
        replaced
            .chars()
            .map(|c| match c {
                '\n' | '\r' => ' ',
                other => other,
            })
            .collect::<String>()
            .split(' ')
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
    }
}

fn replace_trigger(haystack: &str, trigger: &str, replacement: &str) -> (String, bool) {
    let h_lower = haystack.to_lowercase();
    let t_lower = trigger.to_lowercase();
    if t_lower.is_empty() {
        return (haystack.to_string(), false);
    }

    let mut out = String::with_capacity(haystack.len());
    let mut from = 0usize;
    let mut matched = false;
    while let Some(rel) = h_lower[from..].find(&t_lower) {
        let start = from + rel;
        let end = start + t_lower.len();
        if !haystack.is_char_boundary(start) || !haystack.is_char_boundary(end) {
            out.push_str(&haystack[from..]);
            return (out, matched);
        }
        let prev = haystack[..start].chars().next_back();
        let next = haystack[end..].chars().next();
        if !is_word_char_opt(prev) && !is_word_char_opt(next) {
            out.push_str(&haystack[from..start]);
            out.push_str(replacement);
            from = end;
            matched = true;
        } else {
            let step = haystack[start..].chars().next().map_or(1, char::len_utf8);
            out.push_str(&haystack[from..start + step]);
            from = start + step;
        }
    }
    out.push_str(&haystack[from..]);
    (out, matched)
}

/// Applies enabled snippets in a single pass, case-insensitively on word boundaries,
/// choosing the longest matching trigger at each position so an earlier expansion is
/// never rewritten by another snippet.
/// Returns `(output, allow_multiline)` where `allow_multiline` is true only if a matched
/// snippet explicitly opts into multiline expansion.
pub fn apply_snippets(text: &str, snippets: &[SnippetRule], stamp: &LocalStamp) -> (String, bool) {
    if text.is_empty() || snippets.is_empty() {
        return (text.to_string(), false);
    }
    let mut active: Vec<(&SnippetRule, String)> = snippets
        .iter()
        .filter(|s| s.enabled && !s.trigger.trim().is_empty())
        .map(|s| (s, s.trigger.trim().to_lowercase()))
        .collect();
    if active.is_empty() {
        return (text.to_string(), false);
    }
    active.sort_by_key(|(_, trig)| std::cmp::Reverse(trig.len()));

    let mut out = String::with_capacity(text.len());
    let mut allow_multiline = false;
    let mut pos = 0usize;
    let h_lower = text.to_lowercase();
    // Only use byte-index matching against h_lower when case folding preserves byte length.
    if h_lower.len() != text.len() {
        let mut current = text.to_string();
        for (rule, _) in active {
            let expanded = expand_tokens(&rule.expansion, stamp, rule.multiline);
            let (next, matched) = replace_trigger(&current, rule.trigger.trim(), &expanded);
            if matched && rule.multiline {
                allow_multiline = true;
            }
            current = next;
        }
        return (current, allow_multiline);
    }

    while pos < text.len() {
        let prev = text[..pos].chars().next_back();
        let mut matched_rule: Option<(&SnippetRule, usize)> = None;
        if !is_word_char_opt(prev) {
            for (rule, trig_lower) in &active {
                let end = pos + trig_lower.len();
                if end <= h_lower.len()
                    && h_lower.is_char_boundary(end)
                    && &h_lower[pos..end] == trig_lower.as_str()
                {
                    let next = text[end..].chars().next();
                    if !is_word_char_opt(next) {
                        matched_rule = Some((*rule, end));
                        break;
                    }
                }
            }
        }
        if let Some((rule, end)) = matched_rule {
            let expanded = expand_tokens(&rule.expansion, stamp, rule.multiline);
            out.push_str(&expanded);
            if rule.multiline {
                allow_multiline = true;
            }
            pos = end;
        } else {
            let ch = text[pos..].chars().next().unwrap();
            out.push(ch);
            pos += ch.len_utf8();
        }
    }
    (out, allow_multiline)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn longest_trigger_wins_and_respects_word_boundaries() {
        let stamp = LocalStamp::from_parts(2027, 1, 1, 19, 45);
        let rules = vec![
            SnippetRule {
                trigger: "my link".to_string(),
                expansion: "https://short.example".to_string(),
                enabled: true,
                multiline: false,
            },
            SnippetRule {
                trigger: "my link calendar".to_string(),
                expansion: "https://cal.example/me".to_string(),
                enabled: true,
                multiline: false,
            },
            SnippetRule {
                trigger: "cal".to_string(),
                expansion: "calendar".to_string(),
                enabled: true,
                multiline: false,
            },
            SnippetRule {
                trigger: "disabled".to_string(),
                expansion: "NOPE".to_string(),
                enabled: false,
                multiline: false,
            },
        ];
        let (out, multi) = apply_snippets(
            "Share My Link Calendar and recall disabled.",
            &rules,
            &stamp,
        );
        assert_eq!(out, "Share https://cal.example/me and recall disabled.");
        assert!(!multi);
    }

    #[test]
    fn expands_dynamic_tokens_and_controls_multiline() {
        let stamp = LocalStamp::from_parts(2027, 1, 1, 9, 5);
        let single_line = vec![SnippetRule {
            trigger: "sig".to_string(),
            expansion: "Best,\nTrolle ({{date}} {{time}})".to_string(),
            enabled: true,
            multiline: false,
        }];
        let (out, multi) = apply_snippets("Thanks sig", &single_line, &stamp);
        assert_eq!(out, "Thanks Best, Trolle (2027-01-01 09:05)");
        assert!(!multi);

        let multi_rule = vec![SnippetRule {
            trigger: "stamp".to_string(),
            expansion: "Line 1\nLine 2 {{datetime}}".to_string(),
            enabled: true,
            multiline: true,
        }];
        let (out, multi) = apply_snippets("Note: stamp", &multi_rule, &stamp);
        assert_eq!(out, "Note: Line 1\nLine 2 2027-01-01 09:05");
        assert!(multi);
    }

    #[test]
    fn local_stamp_now_formats_valid_date_and_time() {
        let stamp = LocalStamp::now();
        assert_eq!(stamp.date.len(), 10);
        assert_eq!(stamp.time.len(), 5);
        assert_eq!(stamp.datetime.len(), 16);
    }
}
