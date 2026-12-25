//! Server-side schema-validated useObject streaming through /api/chat.
//! A loopback OpenAI-compatible provider feeds JSON deltas through AiWorker and
//! dev::try_handle_ai_stream (also called by preview.rs) emits SSE to the client.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::Duration;

use serde_json::{json, Value};
use sofuu_core::frontend::ai_worker::AiWorker;
use sofuu_web::dev::try_handle_ai_stream;
use sofuu_web::http::Request;
use sofuu_web::router::RouteTable;

fn temp_dir(tag: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let p = std::env::temp_dir().join(format!(
        "sofuu-web-{}-{}-{}",
        tag,
        std::process::id(),
        NEXT.fetch_add(1, Ordering::SeqCst)
    ));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

/// One-shot OpenAI-compatible SSE endpoint; returns its port and the captured request body.
fn fake_provider(deltas: Vec<String>) -> (u16, Receiver<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let (mut s, _) = listener.accept().unwrap();
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        let mut head_end = None;
        let mut content_len = 0usize;
        loop {
            let n = s.read(&mut chunk).unwrap();
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&chunk[..n]);
            if head_end.is_none() {
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    head_end = Some(pos + 4);
                    let head = String::from_utf8_lossy(&buf[..pos]).to_ascii_lowercase();
                    content_len = head
                        .lines()
                        .find_map(|l| l.strip_prefix("content-length:"))
                        .and_then(|v| v.trim().parse::<usize>().ok())
                        .unwrap_or(0);
                }
            }
            if let Some(end) = head_end {
                if buf.len() >= end + content_len {
                    break;
                }
            }
        }
        let body = String::from_utf8_lossy(&buf)
            .split("\r\n\r\n")
            .nth(1)
            .unwrap_or("")
            .to_string();
        let _ = tx.send(body);
        let mut out = String::from("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
        for d in deltas {
            out.push_str(&format!(
                "data: {}\n\n",
                json!({"choices":[{"index":0,"delta":{"content":d}}]})
            ));
        }
        out.push_str("data: [DONE]\n\n");
        s.write_all(out.as_bytes()).unwrap();
        s.flush().unwrap();
    });
    (port, rx)
}

fn loopback_worker(port: u16) -> AiWorker {
    let root = temp_dir("schema-chat");
    std::fs::write(root.join("models.json"), json!({
        "active": "test",
        "providers": {
            "test": { "provider": "openai", "model": "gpt-test", "base_url": format!("http://127.0.0.1:{port}/v1"), "api_key": "sk-test" }
        }
    }).to_string()).unwrap();
    std::env::set_var("SOFUU_ALLOW_LOOPBACK", "1");
    AiWorker::spawn(None, &root).expect("spawn loopback AI worker")
}

fn chat_request(body: Value) -> Request {
    Request {
        method: "POST".into(),
        target: "/api/chat".into(),
        path: "/api/chat".into(),
        query: HashMap::new(),
        headers: vec![("content-type".into(), "application/json".into())],
        body: serde_json::to_vec(&body).unwrap(),
        version: "HTTP/1.1".into(),
    }
}

/// Invoke the real handler over a loopback socket and return the raw HTTP response.
fn call_handler(req: &Request, ai: &Option<AiWorker>, mock: bool) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let mut client = TcpStream::connect(addr).unwrap();
    let (mut server, _) = listener.accept().unwrap();
    let handled = try_handle_ai_stream(&mut server, req, &RouteTable::default(), ai, mock);
    assert!(handled, "AI route was not handled");
    drop(server);
    client
        .set_read_timeout(Some(Duration::from_secs(30)))
        .unwrap();
    let mut bytes = Vec::new();
    client.read_to_end(&mut bytes).unwrap();
    String::from_utf8_lossy(&bytes).into_owned()
}

fn sse_events(response: &str) -> (String, Vec<Value>, bool) {
    let (head, body) = response
        .split_once("\r\n\r\n")
        .expect("HTTP response needs headers");
    assert!(
        head.starts_with("HTTP/1.1 200"),
        "expected 200 SSE, got: {head}"
    );
    let mut text = String::new();
    let mut events = Vec::new();
    let mut done = false;
    for block in body.split("\n\n") {
        let Some(data) = block.trim().strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            done = true;
            continue;
        }
        let event: Value = serde_json::from_str(data).expect("SSE data must be JSON");
        if let Some(delta) = event.get("delta").and_then(Value::as_str) {
            text.push_str(delta);
        }
        events.push(event);
    }
    (text, events, done)
}

#[test]
fn schema_validated_chat_streams_over_http_with_json_mode() {
    let (port, captured) = fake_provider(vec![r#"{"name":"#.into(), r#""Ada","count":7}"#.into()]);
    let mut ai = Some(loopback_worker(port));
    let schema = json!({"type":"object","required":["name"],"properties":{"name":{"type":"string"},"count":{"type":"integer"}}});
    let req = chat_request(
        json!({"messages":[{"role":"user","content":"make a person"}], "schema": schema}),
    );
    let response = call_handler(&req, &ai, false);
    let (text, events, done) = sse_events(&response);
    assert!(done, "stream must terminate with data: [DONE]: {response}");
    assert_eq!(text, r#"{"name":"Ada","count":7}"#);
    assert!(
        events.iter().all(|e| e.get("error").is_none()),
        "no error event expected: {response}"
    );

    let sent: Value = serde_json::from_str(
        &captured
            .recv_timeout(Duration::from_secs(5))
            .expect("provider request body"),
    )
    .unwrap();
    assert_eq!(
        sent["response_format"]["type"], "json_schema",
        "schema must be sent as a structured-output response_format: {sent}"
    );
    assert_eq!(
        sent["response_format"]["json_schema"]["schema"]["required"][0], "name",
        "the JSON schema must cross the provider boundary: {sent}"
    );
    assert_eq!(sent["stream"], true);
    assert_eq!(sent["messages"][0]["content"], "make a person");
    ai.take().unwrap().shutdown();
}

#[test]
fn schema_violation_is_an_error_event_not_done() {
    let (port, _captured) = fake_provider(vec![r#"{"name":42}"#.into()]);
    let mut ai = Some(loopback_worker(port));
    let schema =
        json!({"type":"object","required":["name"],"properties":{"name":{"type":"string"}}});
    let req = chat_request(
        json!({"messages":[{"role":"user","content":"make a person"}], "schema": schema}),
    );
    let response = call_handler(&req, &ai, false);
    let (_text, events, done) = sse_events(&response);
    assert!(done, "SSE should still close cleanly");
    let err = events
        .iter()
        .find_map(|e| e.get("error"))
        .expect("an E_DEV_AI_SCHEMA error event");
    assert_eq!(err["code"], "E_DEV_AI_SCHEMA", "{response}");
    assert!(
        err["message"].as_str().unwrap().contains("$.name"),
        "{response}"
    );
    assert!(
        events.iter().all(|e| e.get("usage").is_none()),
        "invalid output must not claim Done usage"
    );
    ai.take().unwrap().shutdown();
}

#[test]
fn mock_mode_rejects_schema_requests_without_pretending() {
    let req = chat_request(
        json!({"messages":[{"role":"user","content":"hi"}], "schema": {"type":"object"}}),
    );
    let ai: Option<AiWorker> = None;
    let response = call_handler(&req, &ai, true);
    assert!(response.starts_with("HTTP/1.1 400"), "{response}");
    assert!(response.contains("E_DEV_AI_SCHEMA_MOCK"), "{response}");
}
