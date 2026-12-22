//! Cloud requests against pretend servers that are as strict as the real ones.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::mpsc::{channel, Receiver};
use std::thread;

use paratype_inject::cloud::list_models;
use paratype_inject::{clean_hypotheses_with_http_fail_open, CleanupMode, FlowConfig, FlowOutcome};
use serde_json::{json, Value};

struct Request {
    head: String,
    body: Value,
}

/// Answers every request with `answer` until the test ends.
fn server(answer: fn(&Request) -> (u16, Value)) -> (String, Receiver<Request>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let (tx, rx) = channel();
    thread::spawn(move || {
        for sock in listener.incoming() {
            let mut sock = BufReader::new(sock.unwrap());
            let (mut head, mut length) = (String::new(), 0);
            loop {
                let mut line = String::new();
                sock.read_line(&mut line).unwrap();
                if let Some(n) = line.to_lowercase().strip_prefix("content-length:") {
                    length = n.trim().parse().unwrap();
                }
                if line.trim().is_empty() {
                    break;
                }
                head.push_str(&line);
            }
            let mut raw = vec![0; length];
            sock.read_exact(&mut raw).unwrap();
            let request = Request {
                head,
                body: serde_json::from_slice(&raw).unwrap_or_default(),
            };
            let (status, reply) = answer(&request);
            let reply = reply.to_string();
            write!(
                sock.get_mut(),
                "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                reply.len()
            )
            .unwrap();
            let _ = tx.send(request);
        }
    });
    (url, rx)
}

fn clean(url: &str, model: &str) -> FlowOutcome {
    let cfg = FlowConfig {
        mode: CleanupMode::Clean,
        endpoint: url.to_string(),
        model: model.to_string(),
        api_key: "test-key".to_string(),
        fast_path_bypass: false,
        ..FlowConfig::default()
    };
    clean_hypotheses_with_http_fail_open(&cfg, &["um please send the invoice before five"], &[])
}

fn says(text: &str, finish: &str) -> (u16, Value) {
    let choice = json!({ "message": { "content": text }, "finish_reason": finish });
    (200, json!({ "choices": [choice] }))
}

const GOOD: &str = "Please send the invoice before five.";

fn complain(about: &str) -> (u16, Value) {
    (400, json!({ "error": { "message": about } }))
}

/// Always thinks, and takes neither a temperature nor the old length limit.
fn always_thinks(r: &Request) -> (u16, Value) {
    if r.body.get("chat_template_kwargs").is_some() {
        complain("Unrecognized request argument: chat_template_kwargs")
    } else if r.body.get("max_tokens").is_some() {
        complain("Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens' instead.")
    } else if r.body.get("temperature").is_some() {
        complain("Unsupported value: 'temperature' does not support 0 with this model.")
    } else if r.body["reasoning_effort"] == "none" || r.body["reasoning_effort"] == "minimal" {
        complain("Unsupported value: 'reasoning_effort' does not support this value. Use low.")
    } else if r.body["max_completion_tokens"].as_u64().unwrap() < 1000 {
        says("", "length")
    } else {
        says(GOOD, "stop")
    }
}

#[test]
fn a_model_that_always_thinks_is_worked_out_once() {
    let (url, seen) = server(always_thinks);
    let first = clean(&url, "thinker");
    assert_eq!((first.text.as_str(), first.cleaned), (GOOD, true));
    let search = seen.try_iter().count();
    assert!((2..9).contains(&search), "{search}");
    assert!(clean(&url, "thinker").cleaned);
    let again: Vec<Request> = seen.try_iter().collect();
    assert_eq!(again.len(), 1, "the second dictation must not search again");
    assert_eq!(again[0].body["reasoning_effort"], "low");
}

/// Knows only the original fields.
fn old_fashioned(r: &Request) -> (u16, Value) {
    let known = ["model", "messages", "temperature", "max_tokens"];
    let fields = r.body.as_object().unwrap();
    match fields.keys().find(|k| !known.contains(&k.as_str())) {
        Some(extra) => (
            422,
            json!({ "detail": format!("extra_forbidden: {extra}") }),
        ),
        None => says(GOOD, "stop"),
    }
}

#[test]
fn a_server_with_only_the_old_fields_works() {
    let (url, _seen) = server(old_fashioned);
    assert!(clean(&url, "old").cleaned);
}

/// Accepts everything, but thinks away a short limit.
fn thinks_quietly(r: &Request) -> (u16, Value) {
    let limit = r
        .body
        .get("max_completion_tokens")
        .or(r.body.get("max_tokens"));
    if limit.unwrap().as_u64().unwrap() < 1000 {
        says("", "length")
    } else {
        says(GOOD, "stop")
    }
}

#[test]
fn an_answer_lost_to_thinking_is_asked_again_with_more_room() {
    let (url, _seen) = server(thinks_quietly);
    assert!(clean(&url, "quiet").cleaned);
}

#[test]
fn a_refused_key_keeps_your_words_says_why_and_stops() {
    let (url, seen) = server(|_| (401, json!({ "error": "bad key test-key" })));
    let out = clean(&url, "any");
    assert_eq!(out.text, "um please send the invoice before five");
    assert_eq!(
        out.problem.as_deref(),
        Some("the server refused the API key")
    );
    assert_eq!(seen.try_iter().count(), 1);
}

#[test]
fn models_are_listed_and_sorted_by_job() {
    let models = json!({ "data": [
        { "id": "models/writer-2" }, { "id": "whisper-large" }, { "id": "writer-1" },
        { "id": "text-embedding" }, { "id": "voxtral-mini" },
    ]});
    static LIST: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
    LIST.set(models).unwrap();
    let (url, seen) = server(|_| (200, LIST.get().unwrap().clone()));
    assert_eq!(
        list_models(&url, "k", false).unwrap(),
        ["writer-1", "writer-2"]
    );
    assert_eq!(
        list_models(&url, "k", true).unwrap(),
        ["voxtral-mini", "whisper-large"]
    );
    let head = seen.recv().unwrap().head;
    assert!(
        head.starts_with("GET /v1/models ") && head.contains("Bearer k"),
        "{head}"
    );
}
