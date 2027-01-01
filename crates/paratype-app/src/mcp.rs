//! Read-only stdio Model Context Protocol (MCP) server (`paratype mcp`).
//!
//! Launches zero GUI, opens zero network ports, writes nothing to disk, and
//! emits only valid single-line JSON-RPC 2.0 messages on `stdout`. All
//! diagnostics go strictly to `stderr`.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::config::{config_path, load};
use crate::history;
use crate::meeting::{self, MeetingRecord};

pub const PROTOCOL_VERSION: &str = "2024-11-05";
const MAX_MCP_LINE_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct McpPaths {
    pub history_path: PathBuf,
    pub meetings_dir: PathBuf,
    pub annotations_dir: PathBuf,
    pub history_enabled: bool,
}

impl McpPaths {
    pub fn from_config() -> Self {
        let (cfg, _) = load(&config_path());
        Self {
            history_path: history::path(),
            meetings_dir: meeting::dir(),
            annotations_dir: dirs::data_dir()
                .unwrap_or_else(|| PathBuf::from(".local/share"))
                .join("paratype/annotations"),
            history_enabled: cfg.save_history,
        }
    }
}

pub fn run_stdio() -> i32 {
    let paths = McpPaths::from_config();
    let stdin = io::stdin();
    let mut reader = io::BufReader::new(stdin.lock());
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    let mut buf = Vec::new();

    loop {
        buf.clear();
        let read = (&mut reader)
            .take((MAX_MCP_LINE_BYTES + 1) as u64)
            .read_until(b'\n', &mut buf);
        let Ok(n) = read else {
            break;
        };
        if n == 0 {
            break;
        }
        if buf.len() > MAX_MCP_LINE_BYTES {
            // Drain the remainder of the oversized line until newline or EOF.
            let mut drain = [0u8; 4096];
            while !buf.ends_with(b"\n") {
                match reader.read(&mut drain) {
                    Ok(0) | Err(_) => break,
                    Ok(m) => {
                        if drain[..m].contains(&b'\n') {
                            break;
                        }
                    }
                }
            }
            let resp = json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": { "code": -32600, "message": "request exceeds maximum line size" }
            });
            let _ = write_json_line(&mut out, &resp);
            continue;
        }
        let Ok(line) = std::str::from_utf8(&buf) else {
            let resp = json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": { "code": -32700, "message": "parse error: invalid UTF-8" }
            });
            let _ = write_json_line(&mut out, &resp);
            continue;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(err) => {
                let resp = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("parse error: {err}") }
                });
                let _ = write_json_line(&mut out, &resp);
                continue;
            }
        };
        if let Some(resp) = handle_request(&req, &paths) {
            if write_json_line(&mut out, &resp).is_err() {
                break;
            }
        }
    }
    0
}

fn write_json_line(out: &mut impl Write, val: &Value) -> io::Result<()> {
    serde_json::to_writer(&mut *out, val).map_err(io::Error::other)?;
    out.write_all(b"\n")?;
    out.flush()
}

pub fn handle_request(req: &Value, paths: &McpPaths) -> Option<Value> {
    let id = req.get("id").cloned();
    let method = req
        .get("method")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

    // Notifications (no id) must not receive a response.
    if id.is_none() || method.starts_with("notifications/") {
        return None;
    }
    let id = id.unwrap();

    let result = match method {
        "initialize" => Ok(json!({
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": { "tools": {} },
            "serverInfo": {
                "name": "paratype",
                "version": env!("CARGO_PKG_VERSION"),
            }
        })),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": tool_definitions() })),
        "tools/call" => {
            let name = params
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            match call_tool(name, &args, paths) {
                Ok(payload) => Ok(json!({
                    "content": [{
                        "type": "text",
                        "text": serde_json::to_string_pretty(&payload).unwrap_or_default()
                    }],
                    "isError": false
                })),
                Err(msg) => Ok(json!({
                    "content": [{
                        "type": "text",
                        "text": msg
                    }],
                    "isError": true
                })),
            }
        }
        _ => Err((-32601, format!("method not found: {method}"))),
    };

    match result {
        Ok(res) => Some(json!({ "jsonrpc": "2.0", "id": id, "result": res })),
        Err((code, msg)) => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": code, "message": msg }
        })),
    }
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "list_meetings",
            "description": "List locally recorded Paratype meetings, newest first.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": { "type": "integer", "minimum": 1, "maximum": 100 }
                }
            }
        },
        {
            "name": "search_transcripts",
            "description": "BM25-ranked search across local meetings, dictation history (if enabled), and annotation bundles.",
            "inputSchema": {
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": { "type": "string" },
                    "source": { "type": "string", "enum": ["all", "history", "meetings", "annotations"] },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 100 }
                }
            }
        },
        {
            "name": "get_transcript",
            "description": "Fetch speaker turns for a recorded meeting, optionally filtered by speaker or time range.",
            "inputSchema": {
                "type": "object",
                "required": ["meeting_id"],
                "properties": {
                    "meeting_id": { "type": "string" },
                    "speaker": { "type": "string" },
                    "start_secs": { "type": "number" },
                    "end_secs": { "type": "number" }
                }
            }
        },
        {
            "name": "get_meeting_notes",
            "description": "Fetch the summary and full Markdown transcript for a recorded meeting.",
            "inputSchema": {
                "type": "object",
                "required": ["meeting_id"],
                "properties": {
                    "meeting_id": { "type": "string" }
                }
            }
        },
        {
            "name": "list_annotations",
            "description": "List saved Voice+Screen+Ink (.ptnote) annotation bundles, newest first.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": { "type": "integer", "minimum": 1, "maximum": 100 }
                }
            }
        }
    ])
}

fn call_tool(name: &str, args: &Value, paths: &McpPaths) -> Result<Value, String> {
    match name {
        "list_meetings" => {
            let limit = args
                .get("limit")
                .and_then(Value::as_u64)
                .unwrap_or(20)
                .clamp(1, 100) as usize;
            let list: Vec<Value> = load_meetings(&paths.meetings_dir)
                .into_iter()
                .take(limit)
                .map(|(md_path, rec)| {
                    json!({
                        "meeting_id": rec.id.to_string(),
                        "title": rec.title,
                        "duration_secs": rec.duration_secs,
                        "segment_count": rec.segments.len(),
                        "has_summary": !rec.summary.trim().is_empty(),
                        "md_path": md_path,
                    })
                })
                .collect();
            Ok(json!({ "meetings": list }))
        }
        "search_transcripts" => {
            let query = args
                .get("query")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("query is required")?;
            let source = args.get("source").and_then(Value::as_str).unwrap_or("all");
            let limit = args
                .get("limit")
                .and_then(Value::as_u64)
                .unwrap_or(10)
                .clamp(1, 100) as usize;

            let mut docs: Vec<SearchDoc> = Vec::new();
            let mut notes = Vec::new();

            if source == "all" || source == "meetings" {
                for (_, rec) in load_meetings(&paths.meetings_dir) {
                    let ts = history::format_timestamp_short(rec.id);
                    for seg in rec.segments {
                        docs.push(SearchDoc {
                            source: "meeting".to_string(),
                            id: rec.id.to_string(),
                            timestamp: format!("{ts} +{}", meeting::format_mm_ss(seg.start_secs)),
                            label: seg.speaker,
                            text: seg.text,
                        });
                    }
                    if !rec.summary.trim().is_empty() {
                        docs.push(SearchDoc {
                            source: "meeting_summary".to_string(),
                            id: rec.id.to_string(),
                            timestamp: ts,
                            label: rec.title,
                            text: rec.summary,
                        });
                    }
                }
            }

            if source == "all" || source == "history" {
                if paths.history_enabled {
                    for entry in history::load_all(&paths.history_path) {
                        let text = if !entry.said.trim().is_empty() {
                            entry.said
                        } else {
                            entry.final_text
                        };
                        docs.push(SearchDoc {
                            source: "history".to_string(),
                            id: entry.id.to_string(),
                            timestamp: history::format_timestamp_short(entry.id),
                            label: if entry.app_id.is_empty() {
                                entry.profile
                            } else {
                                entry.app_id
                            },
                            text,
                        });
                    }
                } else {
                    notes.push(
                        "Local dictation history is disabled in Settings (save_history = false).",
                    );
                }
            }

            if source == "all" || source == "annotations" {
                for (bundle_dir, manifest) in load_annotation_manifests(&paths.annotations_dir, 200)
                {
                    let transcript = manifest
                        .get("transcript")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    let created = manifest
                        .get("created_ms")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    let id = manifest
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    let label = manifest
                        .get("target_window")
                        .and_then(|w| w.get("app_id"))
                        .and_then(Value::as_str)
                        .unwrap_or("annotation")
                        .to_string();
                    if !transcript.is_empty() {
                        docs.push(SearchDoc {
                            source: "annotation".to_string(),
                            id,
                            timestamp: history::format_timestamp_short(created),
                            label: format!("{label} ({})", bundle_dir.display()),
                            text: transcript,
                        });
                    }
                }
            }

            let results: Vec<Value> = bm25_rank(&docs, query, limit)
                .into_iter()
                .map(|(doc, score)| {
                    json!({
                        "source": doc.source,
                        "id": doc.id,
                        "timestamp": doc.timestamp,
                        "label": doc.label,
                        "score": (score * 100.0).round() / 100.0,
                        "snippet": doc.text,
                    })
                })
                .collect();
            Ok(json!({ "results": results, "notes": notes }))
        }
        "get_transcript" => {
            let id = args
                .get("meeting_id")
                .and_then(Value::as_str)
                .ok_or("meeting_id is required")?;
            let speaker = args
                .get("speaker")
                .and_then(Value::as_str)
                .map(|s| s.to_lowercase());
            let start_min = args
                .get("start_secs")
                .and_then(Value::as_f64)
                .map(|v| v as f32);
            let end_max = args
                .get("end_secs")
                .and_then(Value::as_f64)
                .map(|v| v as f32);

            let (_, rec) = find_meeting(&paths.meetings_dir, id)?;
            let turns: Vec<Value> = rec
                .segments
                .into_iter()
                .filter(|seg| {
                    speaker
                        .as_deref()
                        .is_none_or(|sp| seg.speaker.to_lowercase() == sp)
                        && start_min.is_none_or(|min| seg.start_secs >= min)
                        && end_max.is_none_or(|max| seg.start_secs <= max)
                })
                .map(|seg| {
                    json!({
                        "start_secs": seg.start_secs,
                        "time": meeting::format_mm_ss(seg.start_secs),
                        "speaker": seg.speaker,
                        "text": seg.text,
                    })
                })
                .collect();
            Ok(json!({
                "meeting_id": rec.id.to_string(),
                "title": rec.title,
                "turns": turns,
            }))
        }
        "get_meeting_notes" => {
            let id = args
                .get("meeting_id")
                .and_then(Value::as_str)
                .ok_or("meeting_id is required")?;
            let (md_path, rec) = find_meeting(&paths.meetings_dir, id)?;
            let markdown = fs::read_to_string(&md_path)
                .unwrap_or_else(|_| meeting::format_meeting_markdown(&rec.title, &rec.segments));
            Ok(json!({
                "meeting_id": rec.id.to_string(),
                "title": rec.title,
                "summary": rec.summary,
                "markdown": markdown,
                "md_path": md_path,
            }))
        }
        "list_annotations" => {
            let limit = args
                .get("limit")
                .and_then(Value::as_u64)
                .unwrap_or(20)
                .clamp(1, 100) as usize;
            let items: Vec<Value> = load_annotation_manifests(&paths.annotations_dir, limit)
                .into_iter()
                .map(|(dir, v)| {
                    json!({
                        "id": v.get("id").and_then(Value::as_str).unwrap_or_default(),
                        "created_ms": v.get("created_ms").and_then(Value::as_u64).unwrap_or(0),
                        "target_window": v.get("target_window").cloned().unwrap_or(Value::Null),
                        "transcript": v.get("transcript").and_then(Value::as_str).unwrap_or_default(),
                        "stroke_count": v.get("strokes").and_then(Value::as_array).map_or(0, Vec::len),
                        "bundle_dir": dir,
                        "summary_path": dir.join("summary.md"),
                    })
                })
                .collect();
            Ok(json!({ "annotations": items }))
        }
        other => Err(format!("unknown tool: {other}")),
    }
}

fn load_meetings(dir: &Path) -> Vec<(PathBuf, MeetingRecord)> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let Ok(raw) = fs::read(&path) else {
            continue;
        };
        if let Ok(rec) = serde_json::from_slice::<MeetingRecord>(&raw) {
            out.push((path.with_extension("md"), rec));
        }
    }
    out.sort_by_key(|a| std::cmp::Reverse(a.1.id));
    out
}

fn find_meeting(dir: &Path, id: &str) -> Result<(PathBuf, MeetingRecord), String> {
    load_meetings(dir)
        .into_iter()
        .find(|(_, rec)| rec.id.to_string() == id.trim())
        .ok_or_else(|| format!("meeting not found: {id}"))
}

fn load_annotation_manifests(dir: &Path, limit: usize) -> Vec<(PathBuf, Value)> {
    crate::annotate::list_bundles(dir, limit)
        .into_iter()
        .filter_map(|(bundle, manifest)| serde_json::to_value(manifest).ok().map(|v| (bundle, v)))
        .collect()
}

struct SearchDoc {
    source: String,
    id: String,
    timestamp: String,
    label: String,
    text: String,
}

fn tokenize(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|tok| !tok.is_empty())
        .map(ToString::to_string)
        .collect()
}

/// Pure-Rust BM25 + token-prefix ranker.
fn bm25_rank<'a>(docs: &'a [SearchDoc], query: &str, limit: usize) -> Vec<(&'a SearchDoc, f64)> {
    let q_terms: Vec<String> = tokenize(query);
    if docs.is_empty() || q_terms.is_empty() {
        return Vec::new();
    }
    let tokenized: Vec<Vec<String>> = docs.iter().map(|d| tokenize(&d.text)).collect();
    let n = docs.len() as f64;
    let avgdl = (tokenized.iter().map(Vec::len).sum::<usize>() as f64 / n).max(1.0);

    let mut df: HashMap<&str, usize> = HashMap::new();
    for tokens in &tokenized {
        let unique: HashSet<&str> = tokens.iter().map(String::as_str).collect();
        for q in &q_terms {
            if unique
                .iter()
                .any(|t| *t == q.as_str() || t.starts_with(q.as_str()))
            {
                *df.entry(q.as_str()).or_insert(0) += 1;
            }
        }
    }

    let k1 = 1.5;
    let b = 0.75;
    let mut scored = Vec::new();
    for (doc, tokens) in docs.iter().zip(tokenized.iter()) {
        let dl = tokens.len() as f64;
        let mut score = 0.0;
        for q in &q_terms {
            let tf_exact = tokens.iter().filter(|t| *t == q).count() as f64;
            let tf_prefix = tokens
                .iter()
                .filter(|t| *t != q && t.starts_with(q.as_str()))
                .count() as f64;
            let tf = tf_exact + 0.6 * tf_prefix;
            if tf <= 0.0 {
                continue;
            }
            let doc_freq = df.get(q.as_str()).copied().unwrap_or(0) as f64;
            let idf = ((n - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0).ln();
            score += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / avgdl)));
        }
        if score > 0.0 {
            scored.push((doc, score));
        }
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored.truncate(limit);
    scored
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meeting::{save_meeting, MeetingSegment};

    fn fixture_paths(name: &str, history_enabled: bool) -> (PathBuf, McpPaths) {
        let root = std::env::temp_dir().join(format!("paratype-mcp-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let meetings_dir = root.join("meetings");
        let annotations_dir = root.join("annotations");
        let history_path = root.join("history.jsonl");
        fs::create_dir_all(&annotations_dir).unwrap();

        let rec = MeetingRecord {
            id: 4200,
            title: "Wayland Release Sync".to_string(),
            duration_secs: 90.0,
            has_system_track: true,
            segments: vec![
                MeetingSegment {
                    start_secs: 5.0,
                    speaker: "Me".to_string(),
                    text: "We should ship the Vulkan shader cache fix today.".to_string(),
                },
                MeetingSegment {
                    start_secs: 45.0,
                    speaker: "Others".to_string(),
                    text: "Agreed, CI passes on Danish and English tests.".to_string(),
                },
            ],
            summary: "Decision: ship Vulkan fix today.".to_string(),
        };
        save_meeting(&meetings_dir, &rec).unwrap();

        history::append(
            &history_path,
            &history::HistoryEntry {
                id: 5000,
                kind: history::EntryKind::Dictation,
                profile: "EU·Parakeet".to_string(),
                flow_mode: "clean".to_string(),
                app_id: "kitty".to_string(),
                duration_secs: 4.0,
                word_count: 5,
                raw_asr: "check vulkan release checklist".to_string(),
                final_text: "Check Vulkan release checklist.".to_string(),
                original_selection: None,
                said: String::new(),
                recording_wav: None,
            },
            100,
        )
        .unwrap();

        let bundle = annotations_dir.join("1234-test.ptnote");
        fs::create_dir_all(&bundle).unwrap();
        fs::write(
            bundle.join("annotation.json"),
            serde_json::to_vec(&json!({
                "id": "1234-test",
                "created_ms": 9999,
                "target_window": { "app_id": "firefox", "title": "Docs" },
                "transcript": "Button alignment looks off near the header.",
                "strokes": []
            }))
            .unwrap(),
        )
        .unwrap();

        (
            root,
            McpPaths {
                history_path,
                meetings_dir,
                annotations_dir,
                history_enabled,
            },
        )
    }

    #[test]
    fn handles_initialize_tools_and_notifications() {
        let (root, paths) = fixture_paths("init", true);
        assert!(handle_request(
            &json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
            &paths
        )
        .is_none());

        let init = handle_request(
            &json!({"jsonrpc":"2.0","id":1,"method":"initialize"}),
            &paths,
        )
        .unwrap();
        assert_eq!(init["result"]["protocolVersion"], PROTOCOL_VERSION);

        let list = handle_request(
            &json!({"jsonrpc":"2.0","id":2,"method":"tools/list"}),
            &paths,
        )
        .unwrap();
        let tools = list["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 5);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn searches_filters_meetings_and_respects_history_flag() {
        let (root, paths) = fixture_paths("search", true);
        let res = handle_request(
            &json!({
                "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": { "name": "search_transcripts", "arguments": { "query": "vulkan" } }
            }),
            &paths,
        )
        .unwrap();
        let payload: Value =
            serde_json::from_str(res["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert!(payload["results"].as_array().unwrap().len() >= 2);

        let turns = handle_request(
            &json!({
                "jsonrpc": "2.0", "id": 4, "method": "tools/call",
                "params": { "name": "get_transcript", "arguments": { "meeting_id": "4200", "speaker": "Others", "start_secs": 30.0 } }
            }),
            &paths,
        )
        .unwrap();
        let tp: Value =
            serde_json::from_str(turns["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(tp["turns"].as_array().unwrap().len(), 1);
        assert_eq!(tp["turns"][0]["speaker"], "Others");

        let ann = handle_request(
            &json!({
                "jsonrpc": "2.0", "id": 5, "method": "tools/call",
                "params": { "name": "list_annotations", "arguments": {} }
            }),
            &paths,
        )
        .unwrap();
        let ap: Value =
            serde_json::from_str(ann["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(ap["annotations"].as_array().unwrap().len(), 1);

        let mut no_hist = paths.clone();
        no_hist.history_enabled = false;
        let off = handle_request(
            &json!({
                "jsonrpc": "2.0", "id": 6, "method": "tools/call",
                "params": { "name": "search_transcripts", "arguments": { "query": "checklist", "source": "history" } }
            }),
            &no_hist,
        )
        .unwrap();
        let op: Value =
            serde_json::from_str(off["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert!(op["results"].as_array().unwrap().is_empty());
        assert!(!op["notes"].as_array().unwrap().is_empty());
        let _ = fs::remove_dir_all(root);
    }
}
