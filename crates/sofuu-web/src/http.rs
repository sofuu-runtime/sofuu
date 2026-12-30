// sofuu-web — minimal HTTP/1.1 request parser + response writer (std only).

use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::time::Duration;

use crate::util::percent_decode;

#[derive(Debug, Clone)]
pub struct Request {
    pub method: String,
    pub target: String,
    pub path: String,
    pub query: HashMap<String, String>,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    pub version: String,
}

impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
    pub fn query_get(&self, key: &str) -> Option<&str> {
        self.query.get(key).map(|s| s.as_str())
    }
    pub fn cookies(&self) -> Vec<(String, String)> {
        let mut out = Vec::new();
        if let Some(c) = self.header("cookie") {
            for part in c.split(';') {
                if let Some((k, v)) = part.trim().split_once('=') {
                    out.push((k.trim().to_string(), v.trim().to_string()));
                }
            }
        }
        out
    }
    pub fn cookie(&self, name: &str) -> Option<String> {
        self.cookies()
            .into_iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v)
    }
    pub fn host(&self) -> String {
        self.header("host").unwrap_or("127.0.0.1").to_string()
    }
}

#[derive(Debug, Clone)]
pub struct Response {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Response {
    pub fn new(status: u16) -> Self {
        Response {
            status,
            headers: Vec::new(),
            body: Vec::new(),
        }
    }
    pub fn header(mut self, k: &str, v: impl Into<String>) -> Self {
        self.headers.push((k.to_string(), v.into()));
        self
    }
    pub fn set_header(&mut self, k: &str, v: impl Into<String>) {
        let v = v.into();
        if let Some(slot) = self
            .headers
            .iter_mut()
            .find(|(hk, _)| hk.eq_ignore_ascii_case(k))
        {
            slot.1 = v;
        } else {
            self.headers.push((k.to_string(), v));
        }
    }
    pub fn get_header(&self, k: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(hk, _)| hk.eq_ignore_ascii_case(k))
            .map(|(_, v)| v.as_str())
    }
    pub fn text(status: u16, body: impl Into<String>) -> Self {
        Response::new(status)
            .header("Content-Type", "text/plain; charset=utf-8")
            .body(body.into().into_bytes())
    }
    pub fn html(status: u16, body: impl Into<String>) -> Self {
        Response::new(status)
            .header("Content-Type", "text/html; charset=utf-8")
            .body(body.into().into_bytes())
    }
    pub fn json(status: u16, v: &serde_json::Value) -> Self {
        let body = serde_json::to_vec(v).unwrap_or_else(|_| b"null".to_vec());
        Response::new(status)
            .header("Content-Type", "application/json; charset=utf-8")
            .body(body)
    }
    pub fn bytes(status: u16, content_type: &str, body: Vec<u8>) -> Self {
        Response::new(status)
            .header("Content-Type", content_type)
            .body(body)
    }
    pub fn body(mut self, b: Vec<u8>) -> Self {
        self.body = b;
        self
    }
    pub fn redirect(location: &str, status: u16) -> Self {
        Response::new(status).header("Location", location)
    }
    pub fn json_error(status: u16, code: &str, message: &str) -> Self {
        Response::json(
            status,
            &serde_json::json!({ "ok": false, "error": { "code": code, "message": message } }),
        )
    }
}

pub fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        201 => "Created",
        204 => "No Content",
        301 => "Moved Permanently",
        302 => "Found",
        304 => "Not Modified",
        307 => "Temporary Redirect",
        308 => "Permanent Redirect",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        413 => "Payload Too Large",
        422 => "Unprocessable Entity",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        _ => "OK",
    }
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

pub fn parse_target(target: &str) -> (String, HashMap<String, String>) {
    let (path_raw, qs) = match target.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (target, None),
    };
    let path = percent_decode(path_raw);
    let mut query = HashMap::new();
    if let Some(qs) = qs {
        for pair in qs.split('&') {
            if pair.is_empty() {
                continue;
            }
            let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
            query.insert(percent_decode(k), percent_decode(v));
        }
    }
    (path, query)
}

const MAX_HEAD_BYTES: usize = 128 * 1024;
const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;

fn has_header_ctl(s: &str) -> bool {
    s.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0)
}

fn read_chunked(stream: &mut impl Read, first: &[u8]) -> io::Result<Vec<u8>> {
    // Bounded chunked reader. "first" holds bytes already read past the head.
    let mut pending: Vec<u8> = first.to_vec();
    let mut body = Vec::new();
    let mut pos = 0usize;
    let mut tmp = [0u8; 4096];
    loop {
        loop {
            if let Some(rel) = pending[pos..].windows(2).position(|w| w == b"\r\n") {
                let line = String::from_utf8_lossy(&pending[pos..pos + rel]).to_string();
                let size_str = line.split(';').next().unwrap_or("").trim();
                let size = usize::from_str_radix(size_str, 16).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidData, "invalid chunk size")
                })?;
                pos = pos
                    .checked_add(rel + 2)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "chunk offset overflow"))?;
                if size == 0 {
                    return Ok(body);
                }
                let next_total = body.len().checked_add(size).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "request body too large")
                })?;
                if next_total > MAX_BODY_BYTES {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "request body too large",
                    ));
                }
                let need = pos
                    .checked_add(size)
                    .and_then(|v| v.checked_add(2))
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "chunk size overflow"))?;
                while pending.len() < need {
                    let n = stream.read(&mut tmp)?;
                    if n == 0 {
                        break;
                    }
                    pending.extend_from_slice(&tmp[..n]);
                }
                if pending.len() < pos + size {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "chunked body truncated",
                    ));
                }
                body.extend_from_slice(&pending[pos..pos + size]);
                pos += size;
                if pending.get(pos..pos + 2) == Some(b"\r\n") {
                    pos += 2;
                }
                pending.drain(..pos);
                pos = 0;
                break;
            }
            if pending.len().saturating_sub(pos) > MAX_HEAD_BYTES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "chunk header too large",
                ));
            }
            let n = stream.read(&mut tmp)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "chunk header truncated",
                ));
            }
            pending.extend_from_slice(&tmp[..n]);
        }
    }
}

/// Read one HTTP request from the stream. Returns Ok(None) on clean EOF.
pub fn read_request(stream: &mut TcpStream) -> io::Result<Option<Request>> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let mut buf: Vec<u8> = Vec::with_capacity(4096);
    let mut tmp = [0u8; 2048];
    let head_end;
    loop {
        if let Some(pos) = find_header_end(&buf) {
            head_end = pos;
            break;
        }
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            if buf.is_empty() {
                return Ok(None);
            }
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "HTTP head truncated",
            ));
        }
        buf.extend_from_slice(&tmp[..n]);
        if buf.len() > 128 * 1024 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "HTTP head too large",
            ));
        }
    }
    let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
    let mut lines = head.split("\r\n");
    let first = lines.next().unwrap_or("");
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let target = parts.next().unwrap_or("/").to_string();
    let version = parts.next().unwrap_or("HTTP/1.1").to_string();
    if method.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "empty request line",
        ));
    }
    let mut headers = Vec::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    let get_header = |name: &str| -> Option<String> {
        headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.clone())
    };
    let mut body: Vec<u8> = Vec::new();
    let rest = &buf[head_end + 4..];
    if let Some(cl) = get_header("content-length") {
        let len: usize = cl
            .trim()
            .parse()
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad Content-Length"))?;
        if len > MAX_BODY_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "request body too large",
            ));
        }
        body.extend_from_slice(rest);
        while body.len() < len {
            let n = stream.read(&mut tmp)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "request body truncated",
                ));
            }
            body.extend_from_slice(&tmp[..n]);
        }
        body.truncate(len);
    } else if get_header("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false)
    {
        body = read_chunked(stream, rest)?;
    }
    let (path, query) = parse_target(&target);
    Ok(Some(Request {
        method,
        target,
        path,
        query,
        headers,
        body,
        version,
    }))
}

impl Response {
    /// Serialize to the wire. HEAD responses keep headers but omit the body.
    pub fn write_to(&self, stream: &mut TcpStream, head_only: bool) -> io::Result<()> {
        let mut out = Vec::with_capacity(256 + self.body.len());
        out.extend_from_slice(
            format!("HTTP/1.1 {} {}\r\n", self.status, reason(self.status)).as_bytes(),
        );
        let mut has_ct = false;
        let mut has_conn = false;
        for (k, v) in &self.headers {
            if has_header_ctl(k) || has_header_ctl(v) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "response header contains invalid control characters",
                ));
            }
            if k.eq_ignore_ascii_case("content-type") {
                has_ct = true;
            }
            if k.eq_ignore_ascii_case("connection") {
                has_conn = true;
            }
            out.extend_from_slice(format!("{}: {}\r\n", k, v).as_bytes());
        }
        if !has_ct {
            out.extend_from_slice(b"Content-Type: application/octet-stream\r\n");
        }
        if !has_conn {
            out.extend_from_slice(b"Connection: close\r\n");
        }
        if self.status != 204 && self.status != 304 {
            out.extend_from_slice(format!("Content-Length: {}\r\n", self.body.len()).as_bytes());
        }
        out.extend_from_slice(b"\r\n");
        if !head_only && self.status != 204 && self.status != 304 {
            out.extend_from_slice(&self.body);
        }
        stream.write_all(&out)?;
        stream.flush()
    }
}

/// Read a raw head from a stream (used by the websocket upgrade path).
pub fn read_request_head_only(stream: &mut TcpStream) -> io::Result<Option<Vec<u8>>> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let mut buf = Vec::new();
    let mut tmp = [0u8; 1024];
    loop {
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            return Ok(None);
        }
        buf.extend_from_slice(&tmp[..n]);
        if find_header_end(&buf).is_some() {
            return Ok(Some(buf));
        }
        if buf.len() > MAX_HEAD_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "HTTP head too large",
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_parse() {
        let (p, q) = parse_target("/a%20b?x=1&y=hello%20world");
        assert_eq!(p, "/a b");
        assert_eq!(q.get("x").map(String::as_str), Some("1"));
        assert_eq!(q.get("y").map(String::as_str), Some("hello world"));
    }

    #[test]
    fn read_chunked_rejects_bad_size_and_overflow() {
        let mut bad = io::Cursor::new(b"nothex\r\nabc\r\n0\r\n\r\n".to_vec());
        let err = read_chunked(&mut bad, &[]).expect_err("must reject invalid hex");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        let mut ok = io::Cursor::new(b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n".to_vec());
        assert_eq!(read_chunked(&mut ok, &[]).expect("valid chunked"), b"hello world");

        let mut big = io::Cursor::new(b"2000001\r\n".to_vec());
        let err = read_chunked(&mut big, &[]).expect_err("must enforce 32 MiB cap");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn response_write_to_rejects_crlf_headers() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let mut client = TcpStream::connect(addr).expect("connect");
        let (_server, _) = listener.accept().expect("accept");
        let mut resp = Response::new(200);
        resp.set_header("X-Test", "ok\r\nX-Evil: 1");
        let err = resp.write_to(&mut client, false).expect_err("must reject CRLF header");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }
}
