//! useObject: schema-validated streaming structured output from ui_ext.js.
//! A real SSE server feeds partial JSON deltas through the engine fetch()
//! bridge; the hook repairs the partial JSON and validates it incrementally.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::Duration;

use sofuu_web::qjs::{self, Qjs};

const UI_EXT: &str = include_str!("../src/assets/ui_ext.js");

fn start_sse_server(deltas: Vec<String>) -> u16 {
    start_sse_server_capture(deltas, None)
}

fn start_sse_server_capture(deltas: Vec<String>, capture: Option<mpsc::Sender<Vec<u8>>>) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    thread::spawn(move || {
        if let Ok((mut s, _)) = listener.accept() {
            s.set_read_timeout(Some(Duration::from_secs(5))).ok();
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            loop {
                match s.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        buf.extend_from_slice(&chunk[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            let head = String::from_utf8_lossy(&buf[..pos]).to_ascii_lowercase();
                            let want = head
                                .lines()
                                .find_map(|l| l.strip_prefix("content-length:"))
                                .and_then(|v| v.trim().parse::<usize>().ok())
                                .unwrap_or(0);
                            if buf.len() >= pos + 4 + want {
                                break;
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
            if let Some(tx) = capture {
                let _ = tx.send(buf.clone());
            }
            let mut out = String::from(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
            );
            for d in &deltas {
                out.push_str(&format!("data: {}\n\n", serde_json::json!({"delta": d})));
            }
            out.push_str("data: [DONE]\n\n");
            let _ = s.write_all(out.as_bytes());
            let _ = s.flush();
        }
    });
    port
}

fn captured_request(rx: &Receiver<Vec<u8>>) -> (String, serde_json::Value) {
    let raw = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("request was not captured");
    let text = String::from_utf8_lossy(&raw).to_string();
    let body = text
        .split("\r\n\r\n")
        .nth(1)
        .expect("request body missing")
        .to_string();
    let json: serde_json::Value = serde_json::from_str(&body).expect("request body is not JSON");
    (text, json)
}

fn run_module(port: u16, schema_json: &str) -> serde_json::Value {
    std::env::set_var("SOFUU_ALLOW_LOOPBACK", "1");
    let entry = format!(
        "import {{ useObject }} from \"/ui_ext.js\";\n\
         const h = useObject({{ api: \"http://127.0.0.1:{port}/object\", schema: {schema_json} }});\n\
         let sawPartial = null, sawLoading = false;\n\
         h.subscribe(function (s) {{ if (s.isLoading) sawLoading = true; if (s.object !== undefined && sawPartial === null) sawPartial = s.object; }});\n\
         await h.submit(\"stream an object\");\n\
         globalThis.__SOFUU_USEOBJECT_RESULT__ = JSON.stringify({{ object: h.object === undefined ? null : h.object, text: h.text, isLoading: h.isLoading, error: h.error, sawPartial: sawPartial, sawLoading: sawLoading }});\n"
    );
    let mut map = HashMap::new();
    map.insert("/ui_ext.js".to_string(), UI_EXT.to_string());
    qjs::install_modules(map);
    let mut e = Qjs::new();
    e.eval_module(&entry, "/test-useobject.js")
        .expect("eval useObject module");
    let v = e
        .drain_until_global("__SOFUU_USEOBJECT_RESULT__", 15_000)
        .expect("drain useObject result")
        .expect("useObject result global missing (stream never settled)");
    qjs::clear_modules();
    serde_json::from_str(&v).expect("parse useObject result JSON")
}

#[test]
fn use_object_streams_partial_json_validates_schema_and_finishes() {
    let deltas: Vec<String> = vec![
        "{\"na".into(),
        "me\":\"Ada\",".into(),
        "\"count\":".into(),
        "7}".into(),
    ];
    let port = start_sse_server(deltas);
    let schema = r#"{"type":"object","properties":{"name":{"type":"string"},"count":{"type":"number"}},"required":["name"]}"#;
    let r = run_module(port, schema);
    assert!(r["error"].is_null(), "unexpected error: {}", r["error"]);
    assert_eq!(r["isLoading"], false);
    assert_eq!(r["object"]["name"], "Ada", "final object: {r}");
    assert_eq!(r["object"]["count"], 7, "final object: {r}");
    assert!(r["text"].as_str().unwrap().contains("\"count\":7"));
    assert_eq!(r["sawLoading"], true, "isLoading must flip during submit");
    assert_eq!(
        r["sawPartial"]["name"], "Ada",
        "progressive object should be exposed mid-stream: {r}"
    );
}

#[test]
fn use_object_reports_schema_validation_error() {
    let deltas: Vec<String> = vec!["{\"name\":".into(), "42}".into()];
    let port = start_sse_server(deltas);
    let schema = r#"{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}"#;
    let r = run_module(port, schema);
    assert!(!r["error"].is_null(), "schema violation must surface: {r}");
    let err = r["error"].as_str().unwrap();
    assert!(
        err.contains("expected string"),
        "error should name the failed rule: {err}"
    );
    assert_eq!(r["isLoading"], false);
}

#[test]
fn use_object_posts_json_schema_to_the_builtin_chat_contract() {
    let (tx, rx) = mpsc::channel();
    let deltas: Vec<String> = vec!["{\"name\":\"Ada\"}".into()];
    let port = start_sse_server_capture(deltas, Some(tx));
    let schema = r#"{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}"#;
    let r = run_module(port, schema);
    assert!(r["error"].is_null(), "unexpected error: {}", r["error"]);

    let (raw, body) = captured_request(&rx);
    assert!(
        raw.starts_with("POST "),
        "captured request was not a POST: {}",
        &raw[..raw.len().min(120)]
    );
    assert_eq!(
        body["schema"]["required"][0], "name",
        "schema must cross the HTTP boundary: {body}"
    );
    assert_eq!(body["schema"]["type"], "object");
    assert_eq!(body["messages"][0]["content"], "stream an object");
}

#[test]
fn use_object_does_not_send_unserializable_function_schemas() {
    let (tx, rx) = mpsc::channel();
    let port = start_sse_server_capture(vec!["{\"ok\":true}".into()], Some(tx));
    std::env::set_var("SOFUU_ALLOW_LOOPBACK", "1");
    let entry = format!(
        "import {{ useObject }} from \"/ui_ext.js\";\n\
         const h = useObject({{ api: \"http://127.0.0.1:{port}/object\", schema: function (v) {{ return v && v.ok === true; }} }});\n\
         await h.submit(\"go\");\n\
         globalThis.__SOFUU_FN_SCHEMA_RESULT__ = JSON.stringify({{ ok: h.object && h.object.ok, error: h.error }});\n"
    );
    let mut map = HashMap::new();
    map.insert("/ui_ext.js".to_string(), UI_EXT.to_string());
    qjs::install_modules(map);
    let mut e = Qjs::new();
    e.eval_module(&entry, "/test-useobject-fn.js")
        .expect("eval function-schema useObject");
    let v = e
        .drain_until_global("__SOFUU_FN_SCHEMA_RESULT__", 15_000)
        .expect("drain")
        .expect("result missing");
    qjs::clear_modules();
    let r: serde_json::Value = serde_json::from_str(&v).unwrap();
    assert_eq!(
        r["ok"], true,
        "function schema should validate client-side: {r}"
    );
    assert!(r["error"].is_null());
    let (_, body) = captured_request(&rx);
    assert!(
        body.get("schema").is_none(),
        "function schema is not JSON and must not be sent: {body}"
    );
}

#[test]
fn use_object_enforces_pattern_and_additional_properties() {
    let schema = r#"{"type":"object","properties":{"code":{"type":"string","pattern":"^[A-Z]+$"}},"required":["code"],"additionalProperties":false}"#;

    let port = start_sse_server(vec!["{\"code\":\"bad\"}".into()]);
    let r = run_module(port, schema);
    let err = r["error"].as_str().unwrap_or("");
    assert!(err.contains("pattern"), "pattern mismatch must surface: {r}");

    let port = start_sse_server(vec!["{\"code\":\"OK\",\"extra\":1}".into()]);
    let r = run_module(port, schema);
    let err = r["error"].as_str().unwrap_or("");
    assert!(
        err.contains("additional property"),
        "additionalProperties:false must refuse unknown keys: {r}"
    );

    let port = start_sse_server(vec!["{\"code\":\"OK\",\"extra\":1}".into()]);
    let r = run_module(port, schema);
    assert!(r["object"]["code"].is_null() || r["object"]["code"] == "OK");
}

#[test]
fn use_object_serializes_to_json_schema_schemas_for_the_server() {
    let (tx, rx) = mpsc::channel();
    let port = start_sse_server_capture(vec!["{\"name\":\"Ada\"}".into()], Some(tx));
    std::env::set_var("SOFUU_ALLOW_LOOPBACK", "1");
    let entry = format!(
        "import {{ useObject }} from \"/ui_ext.js\";\n\
         const schema = {{\n\
           toJSONSchema: function () {{ return {{ type: \"object\", properties: {{ name: {{ type: \"string\" }} }}, required: [\"name\"] }}; }},\n\
           safeParse: function (v) {{ return {{ success: !!(v && typeof v.name === \"string\") }}; }}\n\
         }};\n\
         const h = useObject({{ api: \"http://127.0.0.1:{port}/object\", schema: schema }});\n\
         await h.submit(\"go\");\n\
         globalThis.__SOFUU_ZOD_SCHEMA_RESULT__ = JSON.stringify({{ ok: h.object && h.object.name === \"Ada\", error: h.error }});\n"
    );
    let mut map = HashMap::new();
    map.insert("/ui_ext.js".to_string(), UI_EXT.to_string());
    qjs::install_modules(map);
    let mut e = Qjs::new();
    e.eval_module(&entry, "/test-useobject-zod.js")
        .expect("eval zod-schema useObject");
    let v = e
        .drain_until_global("__SOFUU_ZOD_SCHEMA_RESULT__", 15_000)
        .expect("drain")
        .expect("result missing");
    qjs::clear_modules();
    let r: serde_json::Value = serde_json::from_str(&v).unwrap();
    assert_eq!(r["ok"], true, "{r}");
    let (_, body) = captured_request(&rx);
    assert_eq!(body["schema"]["type"], "object", "{body}");
    assert_eq!(body["schema"]["properties"]["name"]["type"], "string", "{body}");
    assert_eq!(body["schema"]["required"][0], "name", "{body}");
}
