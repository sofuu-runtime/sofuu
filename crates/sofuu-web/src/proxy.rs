//! Minimal HTTP reverse proxy for sofuu.web.json `proxy` prefixes.
//!
//! A config entry maps a path prefix to an upstream HTTP origin, e.g.
//! {"proxy": {"/api": "http://127.0.0.1:4100"}} or
//! {"/legacy/*": {"target": "http://127.0.0.1:4100/base"}}. Matching requests
//! are forwarded verbatim (method, body, non-hop-by-hop headers) and the
//! upstream response is relayed back.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

use crate::config::{LoadedConfig, ProxyTarget};
use crate::http::{Request, Response};

fn target_url(t: &ProxyTarget) -> &str {
    match t {
        ProxyTarget::Url(s) => s.as_str(),
        ProxyTarget::Object { target } => target.as_str(),
    }
}

fn is_hop_by_hop(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailer"
            | "transfer-encoding"
            | "upgrade"
            | "host"
            | "content-length"
    )
}

/// Longest matching prefix and its upstream target.
fn match_proxy<'a>(cfg: &'a LoadedConfig, path: &str) -> Option<(String, &'a str)> {
    let mut best: Option<(usize, String, &'a str)> = None;
    for (key, target) in &cfg.cfg.proxy {
        let mut prefix = key.trim().to_string();
        if let Some(p) = prefix.strip_suffix('*') {
            prefix = p.trim_end_matches('/').to_string();
        }
        if prefix.is_empty() {
            continue;
        }
        let hit = path == prefix || path.starts_with(&format!("{}/", prefix));
        if !hit {
            continue;
        }
        if best.as_ref().map(|b| prefix.len() > b.0).unwrap_or(true) {
            best = Some((prefix.len(), prefix, target_url(target)));
        }
    }
    best.map(|(_, p, t)| (p, t))
}

/// Split an upstream target into (authority, base_path) for http.
fn split_target(target: &str) -> Option<(String, String)> {
    let t = target.trim();
    let rest = if let Some(r) = t.strip_prefix("http://") {
        r
    } else if let Some(r) = t.strip_prefix("https://") {
        let _ = r;
        return None;
    } else if t.contains("://") {
        return None;
    } else {
        t
    };
    let (authority, base) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, ""),
    };
    if authority.is_empty() {
        return None;
    }
    Some((
        authority.to_string(),
        base.trim_end_matches('/').to_string(),
    ))
}

fn decode_chunked(mut body: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let line_end = body.windows(2).position(|w| w == b"\r\n")?;
        let line = std::str::from_utf8(&body[..line_end]).ok()?;
        let size_text = line.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(size_text, 16).ok()?;
        body = &body[line_end + 2..];
        if size == 0 {
            return Some(out);
        }
        if body.len() < size {
            return None;
        }
        out.extend_from_slice(&body[..size]);
        body = &body[size..];
        if body.starts_with(b"\r\n") {
            body = &body[2..];
        }
    }
}

fn parse_upstream(raw: &[u8]) -> Option<Response> {
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = String::from_utf8_lossy(&raw[..split]).to_string();
    let mut lines = head.split("\r\n");
    let status: u16 = lines.next()?.split_whitespace().nth(1)?.parse().ok()?;
    let mut headers: Vec<(String, String)> = Vec::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    let mut body = raw[split + 4..].to_vec();
    let chunked = headers.iter().any(|(k, v)| {
        k.eq_ignore_ascii_case("transfer-encoding") && v.to_ascii_lowercase().contains("chunked")
    });
    if chunked {
        if let Some(decoded) = decode_chunked(&body) {
            body = decoded;
        }
    }
    headers.retain(|(k, _)| {
        let l = k.to_ascii_lowercase();
        !matches!(
            l.as_str(),
            "content-length" | "connection" | "transfer-encoding" | "keep-alive"
        )
    });
    let mut r = Response::new(status);
    r.headers = headers;
    r.body = body;
    Some(r)
}

const MAX_PROXY_RESPONSE_BYTES: u64 = 32 * 1024 * 1024;

fn has_header_ctl(s: &str) -> bool {
    s.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0)
}

fn forward(prefix: &str, target: &str, req: &Request) -> Response {
    if target.trim().to_ascii_lowercase().starts_with("https://") {
        return Response::json_error(
            502,
            "E_PROXY_TLS",
            "https upstream proxies are not supported by the built-in proxy; use an http target",
        );
    }
    let (authority, base) = match split_target(target) {
        Some(v) => v,
        None => {
            return Response::json_error(
                502,
                "E_PROXY_TARGET",
                &format!("Invalid proxy target: {}", target),
            )
        }
    };
    let remainder = &req.path[prefix.len()..];
    let mut path = format!("{}{}", base, remainder);
    if path.is_empty() {
        path.push('/');
    } else if !path.starts_with('/') {
        path.insert(0, '/');
    }
    if let Some(i) = req.target.find('?') {
        path.push_str(&req.target[i..]);
    }
    if has_header_ctl(&req.method) || has_header_ctl(&path) || has_header_ctl(&authority) {
        return Response::json_error(
            400,
            "E_PROXY_BAD_REQUEST",
            "Proxy request line or target contains invalid control characters",
        );
    }
    let mut head = format!(
        "{} {} HTTP/1.1\r\nHost: {}\r\n",
        req.method, path, authority
    );
    for (k, v) in &req.headers {
        if is_hop_by_hop(k) {
            continue;
        }
        if has_header_ctl(k) || has_header_ctl(v) {
            return Response::json_error(
                400,
                "E_PROXY_BAD_REQUEST",
                "Proxy request header contains invalid control characters",
            );
        }
        head.push_str(&format!("{}: {}\r\n", k, v));
    }
    head.push_str(&format!("Content-Length: {}\r\n", req.body.len()));
    head.push_str("Connection: close\r\n\r\n");
    let stream = match TcpStream::connect(&authority) {
        Ok(s) => s,
        Err(e) => {
            return Response::json_error(
                502,
                "E_PROXY_CONNECT",
                &format!("Cannot reach proxy target {}: {}", authority, e),
            )
        }
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let mut stream = stream;
    if let Err(e) = stream
        .write_all(head.as_bytes())
        .and_then(|_| stream.write_all(&req.body))
        .and_then(|_| stream.flush())
    {
        return Response::json_error(502, "E_PROXY_WRITE", &format!("Proxy write failed: {}", e));
    }
    let mut raw = Vec::new();
    if let Err(e) = stream.take(MAX_PROXY_RESPONSE_BYTES + 1).read_to_end(&mut raw) {
        return Response::json_error(502, "E_PROXY_READ", &format!("Proxy read failed: {}", e));
    }
    if raw.len() as u64 > MAX_PROXY_RESPONSE_BYTES {
        return Response::json_error(
            502,
            "E_PROXY_RESPONSE_TOO_LARGE",
            "Proxy target response exceeded maximum allowed size",
        );
    }
    match parse_upstream(&raw) {
        Some(r) => r,
        None => Response::json_error(
            502,
            "E_PROXY_RESPONSE",
            "Proxy target returned an invalid HTTP response",
        ),
    }
}

/// Forward the request if its path matches a configured proxy prefix.
pub fn try_proxy(cfg: &LoadedConfig, req: &Request) -> Option<Response> {
    let (prefix, target) = match_proxy(cfg, &req.path)?;
    Some(forward(&prefix, target, req))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_crlf_in_target_path_and_headers() {
        assert!(has_header_ctl("/api/\r\nX-Injected: 1"));
        assert!(has_header_ctl("val\0ue"));
        assert!(!has_header_ctl("/api/v1/users?id=1"));
        let req = Request {
            method: "GET".into(),
            target: "/api/%0d%0aX-Injected:%201".into(),
            path: "/api/\r\nX-Injected: 1".into(),
            query: std::collections::HashMap::new(),
            headers: Vec::new(),
            body: Vec::new(),
            version: "HTTP/1.1".into(),
        };
        let resp = forward("/api", "http://127.0.0.1:9", &req);
        assert_eq!(resp.status, 400);
    }

    #[test]
    fn split_and_hop_helpers() {
        assert_eq!(
            split_target("http://127.0.0.1:4000"),
            Some(("127.0.0.1:4000".to_string(), "".to_string()))
        );
        assert_eq!(
            split_target("http://127.0.0.1:4000/base/"),
            Some(("127.0.0.1:4000".to_string(), "/base".to_string()))
        );
        assert_eq!(split_target("https://example.com"), None);
        assert!(is_hop_by_hop("Connection"));
        assert!(!is_hop_by_hop("authorization"));
        // 5-byte chunk "hello" + terminator.
        assert_eq!(
            decode_chunked(b"5\r\nhello\r\n0\r\n\r\n").as_deref(),
            Some(&b"hello"[..])
        );
    }

    #[test]
    fn parses_chunked_upstream_response() {
        let raw = b"HTTP/1.1 201 Created\r\nContent-Type: text/plain\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\n";
        let r = parse_upstream(raw).unwrap();
        assert_eq!(r.status, 201);
        assert_eq!(r.body, b"hello");
        assert!(r.get_header("transfer-encoding").is_none());
        assert_eq!(r.get_header("content-type"), Some("text/plain"));
    }
}
