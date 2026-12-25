//! True streaming SSR over HTTP/1.1 chunked encoding.
//!
//! Only GET page routes whose module graph uses `Suspense` (and which are not
//! opted out with `export const ssr = false`) take this path. Everything else
//! returns `false` and falls through to the buffered SSR path unchanged.
//!
//! Wire protocol with the QuickJS worker:
//!   __SOFUU_SSR_HEAD__        -> JSON {ok, metadata, css, status}
//!   __SOFUU_SSR_CHUNK__       -> one HTML chunk (host deletes it after reading)
//!   __sofuuStreamGate__       -> JS callback; host calls it to resume the JS loop
//!   __SOFUU_SSR_STREAM_DONE__ -> final marker
//!   __SOFUU_SSR_RESULT__      -> error/redirect outcome (non-stream fallback)

use std::collections::HashMap;
use std::io::Write;
use std::net::TcpStream;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::config::LoadedConfig;
use crate::http::{Request, Response};
use crate::qjs::{self, Qjs};
use crate::router::{PageRoute, RouteTable};
use crate::ssr::{self, SsrOutcome};
use crate::util;

const STREAM_TIMEOUT_MS: u64 = 15_000;
const STREAM_SLOT: &str = "__SOFUU_STREAM_SLOT__";
const STREAM_BOUNDARY_LIMIT: usize = 256;

/// Inline classic script that installs the client-side boundary swapper.
/// Inline (not a module) so it is available when the first patch script
/// runs during parsing, long before /_sofuu/client.js is evaluated.
const STREAM_RESOLVER_SCRIPT: &str = r#"<script>(function(){window.__sofuuStreamResolve=function(id,html){var root=document.getElementById("root")||document.body;if(!root)return;var walker=document.createTreeWalker(root,4,null);var start=null;var n;var st="sofuu:suspense:start:"+id;var en="sofuu:suspense:end:"+id;while((n=walker.nextNode())){if(n.nodeValue===st){start=n;break}}if(!start)return;var node=start.nextSibling;var end=null;while(node){if(node.nodeType===8&&node.nodeValue===en){end=node;break}node=node.nextSibling}if(!end)return;while(start.nextSibling&&start.nextSibling!==end){start.parentNode.removeChild(start.nextSibling)}var tpl=document.createElement("template");tpl.innerHTML=html;end.parentNode.insertBefore(tpl.content,end);if(end.previousSibling&&end.previousSibling.nodeType===8&&end.previousSibling.nodeValue.indexOf("sofuu:suspense:patch:")===0)end.previousSibling.parentNode.removeChild(end.previousSibling)}})();</script>"#;

fn write_chunk(stream: &mut TcpStream, data: &str) -> std::io::Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    write!(stream, "{:x}\r\n", data.len())?;
    stream.write_all(data.as_bytes())?;
    stream.write_all(b"\r\n")?;
    stream.flush()
}

fn write_stream_headers(stream: &mut TcpStream) -> std::io::Result<()> {
    let h = "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nCache-Control: no-store\r\nTransfer-Encoding: chunked\r\nX-Sofuu-Stream: 1\r\nConnection: close\r\n\r\n";
    stream.write_all(h.as_bytes())
}

fn finish_stream(stream: &mut TcpStream) -> std::io::Result<()> {
    stream.write_all(b"0\r\n\r\n")?;
    stream.flush()
}

fn plain_error(stream: &mut TcpStream, status: u16, message: &str) {
    let doc = ssr::error_document(status, message, true);
    let mut r = Response::html(status, doc);
    r.set_header("cache-control", "no-store");
    let _ = r.write_to(stream, false);
}

fn parse_css(v: &Value) -> Vec<(String, String)> {
    let mut out = Vec::new();
    if let Some(obj) = v.as_object() {
        for (k, val) in obj {
            out.push((k.clone(), val.as_str().unwrap_or("").to_string()));
        }
    }
    out
}

fn html_response_from_result(
    stream: &mut TcpStream,
    cfg: &LoadedConfig,
    req: &Request,
    eu: &str,
    params: &std::collections::BTreeMap<String, Value>,
    resolved: &Value,
) -> bool {
    if let Some(loc) = resolved.get("redirect").and_then(|v| v.as_str()) {
        let status = resolved
            .get("status")
            .and_then(|v| v.as_u64())
            .unwrap_or(307) as u16;
        let mut r = Response::redirect(
            loc,
            if (300..400).contains(&status) {
                status
            } else {
                307
            },
        );
        r.set_header("cache-control", "no-store");
        let _ = r.write_to(stream, false);
        return true;
    }
    let outcome = SsrOutcome {
        status: resolved
            .get("status")
            .and_then(|v| v.as_u64())
            .unwrap_or(200) as u16,
        html: resolved
            .get("html")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
        metadata: resolved
            .get("metadata")
            .cloned()
            .unwrap_or_else(|| json!({})),
        css: parse_css(resolved.get("css").unwrap_or(&Value::Null)),
        ..Default::default()
    };
    let pmap: serde_json::Map<String, Value> =
        params.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    let data = crate::dev::page_data(cfg, req, &outcome, eu, &pmap, true);
    let doc = ssr::render_document(cfg, &outcome, &data, true);
    let mut r = Response::html(
        if outcome.status == 0 {
            200
        } else {
            outcome.status
        },
        doc,
    );
    r.set_header("cache-control", "no-store");
    let _ = r.write_to(stream, false);
    true
}

/// Attempt streaming SSR for a GET page request. Returns true when the
/// response (success or error) was fully written to `stream`.
pub fn try_handle_streaming(
    stream: &mut TcpStream,
    cfg: &LoadedConfig,
    routes: &RouteTable,
    req: &Request,
) -> bool {
    if req.method != "GET" {
        return false;
    }
    if !cfg.ssr_enabled() {
        return false;
    }
    let m = match routes.match_page(&req.path) {
        Some(m) => m,
        None => return false,
    };
    let route: &PageRoute = &routes.pages[m.index];
    if crate::router::route_ssr_disabled(cfg, route) {
        return false;
    }
    let eu = ssr::entry_url(route);
    let map = match ssr::build_module_map(cfg, routes, &eu) {
        Ok(map) => map,
        Err(_) => return false,
    };
    // User/route modules only: the framework bootstrap and UI runtime always
    // mention Suspense (they implement it), so they would match every page.
    let page_uses_suspense = map
        .iter()
        .any(|(url, src)| !url.starts_with("/_sofuu/") && src.contains("Suspense"));
    if !page_uses_suspense {
        return false;
    }
    let bootstrap = match map.get(ssr::SSR_BOOTSTRAP_URL) {
        Some(b) => b.clone(),
        None => return false,
    };
    let search = match req.target.find('?') {
        Some(i) => format!("?{}", &req.target[i + 1..]),
        None => String::new(),
    };
    let search_params: Value = serde_json::to_value(&req.query).unwrap_or_else(|_| json!({}));
    let input = json!({
        "path": req.path,
        "search": search,
        "entry": eu,
        "stream": true,
        "data": {
            "params": Value::Object(m.params.clone().into_iter().collect()),
            "searchParams": search_params,
        }
    });
    qjs::install_modules(map);
    let mut engine = Qjs::new();
    let handled = run_stream(
        stream,
        &mut engine,
        cfg,
        req,
        &eu,
        &m.params,
        stream::Bootstrap::Source(&bootstrap),
        &input.to_string(),
    );
    drop(engine);
    qjs::clear_modules();
    handled
}

/// AOT streaming SSR: evaluate the precompiled bytecode module graph and
/// stream `Suspense` boundaries exactly like the source path. Returns false
/// when the request cannot be served this way (caller falls back to AOT
/// buffered SSR).
pub fn try_handle_streaming_aot(
    stream: &mut TcpStream,
    cfg: &LoadedConfig,
    req: &Request,
    entry: &str,
    params: &std::collections::BTreeMap<String, Value>,
    bytecodes: HashMap<String, Vec<u8>>,
) -> bool {
    if req.method != "GET" || !cfg.ssr_enabled() {
        return false;
    }
    let bootstrap_bc = match bytecodes.get(ssr::SSR_BOOTSTRAP_URL) {
        Some(b) => b.clone(),
        None => return false,
    };
    let search = match req.target.find('?') {
        Some(i) => format!("?{}", &req.target[i + 1..]),
        None => String::new(),
    };
    let search_params: Value = serde_json::to_value(&req.query).unwrap_or_else(|_| json!({}));
    let input = json!({
        "path": req.path,
        "search": search,
        "entry": entry,
        "stream": true,
        "data": {
            "params": Value::Object(params.clone().into_iter().collect()),
            "searchParams": search_params,
        }
    });
    qjs::install_bytecode_modules(bytecodes);
    let mut engine = Qjs::new();
    let handled = run_stream(
        stream,
        &mut engine,
        cfg,
        req,
        entry,
        params,
        stream::Bootstrap::Bytecode(&bootstrap_bc),
        &input.to_string(),
    );
    drop(engine);
    qjs::clear_bytecode_modules();
    handled
}

mod stream {
    pub enum Bootstrap<'a> {
        Source(&'a str),
        Bytecode(&'a [u8]),
    }
}

fn run_stream(
    stream: &mut TcpStream,
    engine: &mut Qjs,
    cfg: &LoadedConfig,
    req: &Request,
    eu: &str,
    params: &std::collections::BTreeMap<String, Value>,
    bootstrap: stream::Bootstrap<'_>,
    input_text: &str,
) -> bool {
    let deadline = Instant::now() + Duration::from_millis(STREAM_TIMEOUT_MS);
    if let Err(e) = engine.set_global_json("__SOFUU_SSR_INPUT__", input_text) {
        plain_error(stream, 500, &format!("stream input: {e}"));
        return true;
    }
    let boot_res = match bootstrap {
        stream::Bootstrap::Source(src) => engine.eval_module(src, ssr::SSR_BOOTSTRAP_URL),
        stream::Bootstrap::Bytecode(bc) => engine.eval_module_bc(bc, ssr::SSR_BOOTSTRAP_URL),
    };
    if let Err(e) = boot_res {
        plain_error(stream, 500, &e);
        return true;
    }
    let mut sent_head = false;
    let mut suffix = String::new();
    let mut boundary_count = 0usize;
    let gate_script = "(function(){var __g=globalThis.__sofuuStreamGate__;if(typeof __g==='function'){globalThis.__sofuuStreamGate__=null;__g();}})();";
    loop {
        if let Err(e) = engine.drain_jobs(deadline) {
            return abort_stream(stream, sent_head, &suffix, &e);
        }
        if !sent_head {
            if let Some(head_text) = engine.get_global_string("__SOFUU_SSR_HEAD__") {
                let head: Value = serde_json::from_str(&head_text).unwrap_or(Value::Null);
                if head.get("ok").and_then(|v| v.as_bool()) != Some(true) {
                    let msg = head
                        .get("message")
                        .and_then(|v| v.as_str())
                        .unwrap_or("SSR stream failed");
                    plain_error(stream, 500, msg);
                    return true;
                }
                let outcome = SsrOutcome {
                    status: 200,
                    html: STREAM_SLOT.to_string(),
                    metadata: head.get("metadata").cloned().unwrap_or_else(|| json!({})),
                    css: parse_css(head.get("css").unwrap_or(&Value::Null)),
                    ..Default::default()
                };
                let pmap: serde_json::Map<String, Value> =
                    params.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
                let data = crate::dev::page_data(cfg, req, &outcome, eu, &pmap, true);
                let doc = ssr::render_document(cfg, &outcome, &data, true);
                let open = "<div id=\"root\">";
                let marker = format!("{open}{STREAM_SLOT}</div>");
                let pos = match doc.find(&marker) {
                    Some(p) => p,
                    None => {
                        plain_error(stream, 500, "streaming document is missing the root slot");
                        return true;
                    }
                };
                let cut = pos + open.len();
                suffix = doc[cut + STREAM_SLOT.len()..].to_string();
                let prefix = &doc[..cut];
                if write_stream_headers(stream).is_err() {
                    return true;
                }
                let first = format!("{prefix}{STREAM_RESOLVER_SCRIPT}\n");
                if write_chunk(stream, &first).is_err() {
                    return true;
                }
                sent_head = true;
            } else if let Some(res_text) = engine.get_global_string("__SOFUU_SSR_RESULT__") {
                let res: Value = serde_json::from_str(&res_text).unwrap_or(Value::Null);
                if res.get("ok").and_then(|v| v.as_bool()) == Some(true) {
                    return html_response_from_result(stream, cfg, req, eu, params, &res);
                }
                let msg = res
                    .get("message")
                    .and_then(|v| v.as_str())
                    .unwrap_or("SSR stream failed");
                plain_error(stream, 500, msg);
                return true;
            }
        }
        if sent_head {
            while let Some(chunk) = engine.take_global_string("__SOFUU_SSR_CHUNK__") {
                if write_chunk(stream, &chunk).is_err() {
                    return true;
                }
                boundary_count += if chunk.contains("sofuu:suspense:patch:") {
                    1
                } else {
                    0
                };
                if boundary_count > STREAM_BOUNDARY_LIMIT {
                    return abort_stream(
                        stream,
                        sent_head,
                        &suffix,
                        "streaming SSR exceeded the boundary patch limit",
                    );
                }
            }
            if engine.has_global("__SOFUU_SSR_STREAM_DONE__") {
                if write_chunk(stream, &suffix).is_err() {
                    return true;
                }
                let _ = finish_stream(stream);
                return true;
            }
            if let Some(res_text) = engine.get_global_string("__SOFUU_SSR_RESULT__") {
                let res: Value = serde_json::from_str(&res_text).unwrap_or(Value::Null);
                let msg = res
                    .get("message")
                    .and_then(|v| v.as_str())
                    .unwrap_or("streaming SSR failed");
                let block = format!("<div data-sofuu-stream-error=\"1\" style=\"padding:16px;background:#fef2f2;color:#991b1b;border:1px solid #f87171;border-radius:8px;white-space:pre-wrap\">Streaming render failed: {}</div>", util::html_escape(msg));
                let _ = write_chunk(stream, &block);
                let _ = write_chunk(stream, &suffix);
                let _ = finish_stream(stream);
                return true;
            }
        }
        if Instant::now() > deadline {
            return abort_stream(stream, sent_head, &suffix, "streaming SSR timed out");
        }
        // Let async components progress (timers / fetch) between chunks.
        let _ = engine.pump_loop();
        let _ = engine.eval_global(gate_script);
    }
}

fn abort_stream(stream: &mut TcpStream, sent_head: bool, suffix: &str, message: &str) -> bool {
    if sent_head {
        let block = format!("<div data-sofuu-stream-error=\"1\" style=\"padding:16px;background:#fef2f2;color:#991b1b;border:1px solid #f87171;border-radius:8px;white-space:pre-wrap\">Streaming render failed: {}</div>", util::html_escape(message));
        let _ = write_chunk(stream, &block);
        let _ = write_chunk(stream, suffix);
        let _ = finish_stream(stream);
    } else {
        plain_error(stream, 500, message);
    }
    true
}
