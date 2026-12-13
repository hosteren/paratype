//! Voice API and HTTP Flow against a one-shot mock server on loopback.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread::{self, JoinHandle};

use paratype_inject::{
    clean_hypotheses_with_http_fail_open, transcribe_via_api, CleanupMode, FlowConfig, SttConfig,
};

/// Serves `replies` in order and returns the raw requests it received.
fn mock(replies: Vec<(u16, &'static str)>) -> (String, JoinHandle<Vec<String>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let handle = thread::spawn(move || {
        replies
            .into_iter()
            .map(|(status, body)| {
                let (mut sock, _) = listener.accept().unwrap();
                let mut seen = Vec::new();
                let mut buf = [0u8; 4096];
                loop {
                    let n = sock.read(&mut buf).unwrap();
                    seen.extend_from_slice(&buf[..n]);
                    let text = String::from_utf8_lossy(&seen);
                    let Some(head_end) = text.find("\r\n\r\n") else {
                        continue;
                    };
                    let len: usize = text[..head_end]
                        .lines()
                        .find_map(|l| {
                            l.to_ascii_lowercase()
                                .strip_prefix("content-length:")
                                .map(|v| v.trim().parse().unwrap())
                        })
                        .unwrap_or(0);
                    if seen.len() >= head_end + 4 + len || n == 0 {
                        break;
                    }
                }
                write!(
                    sock,
                    "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
                String::from_utf8_lossy(&seen).into_owned()
            })
            .collect()
    });
    (url, handle)
}

#[test]
fn transcribes_with_bearer_key_and_v1_base_url() {
    let (url, server) = mock(vec![(200, r#"{"text":" hello there "}"#)]);
    let cfg = SttConfig {
        url: format!("{url}/v1"),
        api_key: "test-key".to_string(),
        ..SttConfig::default()
    };
    let text = transcribe_via_api(&cfg, &[0.1; 160], 16_000, Some("en")).unwrap();
    assert_eq!(text, "hello there");
    let request = server.join().unwrap().remove(0);
    assert!(request.starts_with("POST /v1/audio/transcriptions "));
    assert!(request.contains("authorization: Bearer test-key"));
}

#[test]
fn reply_without_text_is_an_error_not_silence() {
    let (url, server) = mock(vec![(200, r#"{"error":"nope"}"#)]);
    let cfg = SttConfig {
        url,
        ..SttConfig::default()
    };
    assert!(transcribe_via_api(&cfg, &[0.1; 160], 16_000, None).is_err());
    server.join().unwrap();
}

#[test]
fn flow_retries_without_llama_fields_when_rejected() {
    let (url, server) = mock(vec![
        (400, r#"{"error":"unknown field"}"#),
        (
            200,
            r#"{"choices":[{"message":{"content":"Please send the invoice before five."}}]}"#,
        ),
    ]);
    let cfg = FlowConfig {
        mode: CleanupMode::Clean,
        endpoint: url,
        api_key: "flow-key".to_string(),
        fast_path_bypass: false,
        ..FlowConfig::default()
    };
    let out = clean_hypotheses_with_http_fail_open(
        &cfg,
        &["um please send the invoice before five"],
        &[],
    );
    assert!(out.cleaned, "{:?}", out.fallback_reason);
    let requests = server.join().unwrap();
    assert!(requests[0].contains("chat_template_kwargs"));
    assert!(requests[0].contains("authorization: Bearer flow-key"));
    assert!(!requests[1].contains("chat_template_kwargs"));
}
