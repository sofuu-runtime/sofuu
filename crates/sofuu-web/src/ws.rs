// sofuu-web — RFC 6455 websocket handshake/frames + HMR broadcast hub.
// Also carries an SSE fallback channel for clients that cannot use websockets.

use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::http::Request;
use crate::util::{base64_encode, sha1};

pub const WS_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

pub fn accept_key(sec_key: &str) -> String {
    let mut data = sec_key.as_bytes().to_vec();
    data.extend_from_slice(WS_GUID.as_bytes());
    base64_encode(&sha1(&data))
}

#[derive(Clone)]
enum ClientKind {
    Ws(Arc<Mutex<TcpStream>>),
    Sse(Arc<Mutex<TcpStream>>),
}

#[derive(Clone)]
struct Client {
    id: u64,
    kind: ClientKind,
}

pub struct HmrHub {
    clients: Mutex<Vec<Client>>,
    next_id: AtomicU64,
    pub version: AtomicU64,
}

impl HmrHub {
    pub fn new() -> Arc<Self> {
        Arc::new(HmrHub {
            clients: Mutex::new(Vec::new()),
            next_id: AtomicU64::new(1),
            version: AtomicU64::new(1),
        })
    }

    pub fn count(&self) -> usize {
        self.clients.lock().map(|c| c.len()).unwrap_or(0)
    }

    pub fn add_ws(&self, stream: Arc<Mutex<TcpStream>>) -> u64 {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        if let Ok(mut c) = self.clients.lock() {
            c.push(Client {
                id,
                kind: ClientKind::Ws(stream),
            });
        }
        id
    }

    pub fn add_sse(&self, stream: TcpStream) -> u64 {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        if let Ok(mut c) = self.clients.lock() {
            c.push(Client {
                id,
                kind: ClientKind::Sse(Arc::new(Mutex::new(stream))),
            });
        }
        id
    }

    pub fn remove(&self, id: u64) {
        if let Ok(mut c) = self.clients.lock() {
            c.retain(|x| x.id != id);
        }
    }

    /// Broadcast one JSON event to every live client without holding the client
    /// list lock during blocking socket I/O. Dead sockets are removed afterward.
    pub fn broadcast(&self, msg: &str) {
        self.version.fetch_add(1, Ordering::SeqCst);
        let snapshot: Vec<Client> = match self.clients.lock() {
            Ok(clients) => clients.clone(),
            Err(_) => return,
        };
        let mut dead: Vec<u64> = Vec::new();
        for c in snapshot {
            let ok = match &c.kind {
                ClientKind::Ws(s) => s
                    .lock()
                    .map(|mut sock| write_ws_text(&mut sock, msg).is_ok())
                    .unwrap_or(false),
                ClientKind::Sse(s) => s
                    .lock()
                    .map(|mut sock| {
                        let payload = format!("data: {msg}\n\n");
                        sock.write_all(payload.as_bytes())
                            .and_then(|_| sock.flush())
                            .is_ok()
                    })
                    .unwrap_or(false),
            };
            if !ok {
                dead.push(c.id);
            }
        }
        if !dead.is_empty() {
            if let Ok(mut clients) = self.clients.lock() {
                clients.retain(|x| !dead.contains(&x.id));
            }
        }
    }
}

pub fn write_ws_text(stream: &mut TcpStream, text: &str) -> io::Result<()> {
    write_ws_frame(stream, 0x1, text.as_bytes())
}

fn write_ws_frame(stream: &mut TcpStream, opcode: u8, payload: &[u8]) -> io::Result<()> {
    let mut out = Vec::with_capacity(payload.len() + 10);
    out.push(0x80 | (opcode & 0x0f));
    let len = payload.len();
    if len < 126 {
        out.push(len as u8);
    } else if len <= 0xffff {
        out.push(126);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(127);
        out.extend_from_slice(&(len as u64).to_be_bytes());
    }
    out.extend_from_slice(payload);
    stream.write_all(&out)?;
    stream.flush()
}

pub enum WsInbound {
    Text(String),
    Ping(Vec<u8>),
    Pong,
    Close,
    Binary(Vec<u8>),
}

/// Read one client frame (client frames are masked per RFC 6455).
pub fn read_ws_frame(stream: &mut TcpStream) -> io::Result<WsInbound> {
    let mut hdr = [0u8; 2];
    stream.read_exact(&mut hdr)?;
    let opcode = hdr[0] & 0x0f;
    let masked = hdr[1] & 0x80 != 0;
    let mut len = (hdr[1] & 0x7f) as u64;
    if len == 126 {
        let mut b = [0u8; 2];
        stream.read_exact(&mut b)?;
        len = u16::from_be_bytes(b) as u64;
    } else if len == 127 {
        let mut b = [0u8; 8];
        stream.read_exact(&mut b)?;
        len = u64::from_be_bytes(b);
    }
    if len > 4 * 1024 * 1024 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "websocket frame too large",
        ));
    }
    let mut mask = [0u8; 4];
    if masked {
        stream.read_exact(&mut mask)?;
    }
    let mut data = vec![0u8; len as usize];
    if len > 0 {
        stream.read_exact(&mut data)?;
    }
    if masked {
        for (i, b) in data.iter_mut().enumerate() {
            *b ^= mask[i % 4];
        }
    }
    Ok(match opcode {
        0x1 => WsInbound::Text(String::from_utf8_lossy(&data).into_owned()),
        0x2 => WsInbound::Binary(data),
        0x8 => WsInbound::Close,
        0x9 => WsInbound::Ping(data),
        0xa => WsInbound::Pong,
        _ => WsInbound::Pong,
    })
}

/// Upgrade a request into a websocket, then loop reading control frames until
/// the client goes away. HMR messages are written by the hub broadcaster.
pub fn handle_ws(mut stream: TcpStream, req: &Request, hub: Arc<HmrHub>) {
    let key = match req.header("sec-websocket-key") {
        Some(k) => k.to_string(),
        None => {
            let _ = write_plain(&mut stream, 400, "missing Sec-WebSocket-Key");
            return;
        }
    };
    let accept = accept_key(&key);
    let head = format!(
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
    );
    if stream
        .write_all(head.as_bytes())
        .and_then(|_| stream.flush())
        .is_err()
    {
        return;
    }
    let _ = stream.set_read_timeout(None);
    let writer = match stream.try_clone() {
        Ok(s) => Arc::new(Mutex::new(s)),
        Err(_) => return,
    };
    let id = hub.add_ws(Arc::clone(&writer));
    // Greet only the newly connected socket so existing tabs do not receive duplicate hellos.
    let hello =
        serde_json::json!({"type":"connected","version":hub.version.load(Ordering::SeqCst)})
            .to_string();
    if let Ok(mut sock) = writer.lock() {
        if write_ws_text(&mut sock, &hello).is_err() {
            drop(sock);
            hub.remove(id);
            return;
        }
    }
    loop {
        match read_ws_frame(&mut stream) {
            Ok(WsInbound::Close) => break,
            Ok(WsInbound::Ping(p)) => {
                // RFC 6455 §5.5: control frame payloads must not exceed 125 bytes.
                if p.len() > 125 {
                    break;
                }
                if let Ok(mut sock) = writer.lock() {
                    if write_ws_frame(&mut sock, 0xA, &p).is_err() {
                        break;
                    }
                } else {
                    break;
                }
            }
            Ok(_) => {}
            Err(_) => break,
        }
    }
    hub.remove(id);
}

fn write_plain(stream: &mut TcpStream, status: u16, msg: &str) -> io::Result<()> {
    let body = format!("{} {}\n", status, msg);
    write!(
        stream,
        "HTTP/1.1 {} {}\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        status,
        crate::http::reason(status),
        body.len(),
        body
    )?;
    stream.flush()
}

/// SSE fallback: send event-stream headers, register with the hub, then block
/// reading (discarding) until the client disconnects.
pub fn handle_sse(mut stream: TcpStream, hub: Arc<HmrHub>) {
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\nX-Accel-Buffering: no\r\n\r\n";
    if stream
        .write_all(head.as_bytes())
        .and_then(|_| stream.flush())
        .is_err()
    {
        return;
    }
    let _ = stream.write_all(b": connected\n\n");
    let _ = stream.flush();
    let writer = match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    };
    let id = hub.add_sse(writer);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(3600)));
    let mut tmp = [0u8; 256];
    loop {
        match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(_) => {}
            Err(_) => break,
        }
    }
    hub.remove(id);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc6455_example() {
        assert_eq!(
            accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );
    }
}
