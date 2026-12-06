//! Minimal D-Bus wire codec for the AT-SPI accessibility bridge.
//!
//! The GPU host must stay dependency-free (and cross-compile without a Linux
//! sysroot), so this module implements the subset of the D-Bus marshaling
//! format AT-SPI uses: strings, object paths, signatures, integers, booleans,
//! doubles, arrays, structs and variants. It is deliberately not a general
//! D-Bus client: no file-descriptor passing, no big-endian peers.

pub const METHOD_CALL: u8 = 1;
pub const METHOD_RETURN: u8 = 2;
pub const ERROR: u8 = 3;
pub const SIGNAL: u8 = 4;

pub const NO_REPLY_EXPECTED: u8 = 1;

/// Header field codes from the D-Bus specification.
pub const FIELD_PATH: u8 = 1;
pub const FIELD_INTERFACE: u8 = 2;
pub const FIELD_MEMBER: u8 = 3;
pub const FIELD_ERROR_NAME: u8 = 4;
pub const FIELD_REPLY_SERIAL: u8 = 5;
pub const FIELD_DESTINATION: u8 = 6;
pub const FIELD_SENDER: u8 = 7;
pub const FIELD_SIGNATURE: u8 = 8;
pub const FIELD_UNIX_FDS: u8 = 9;

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Byte(u8),
    Bool(bool),
    I16(i16),
    U16(u16),
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
    F64(f64),
    Str(String),
    Path(String),
    Sig(String),
    UnixFd(u32),
    Array { elem: String, items: Vec<Value> },
    Struct(Vec<Value>),
    Variant(Box<Value>),
}

impl Value {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) | Value::Path(s) | Value::Sig(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        match self {
            Value::U32(v) => Some(*v),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Message {
    pub kind: u8,
    pub flags: u8,
    pub serial: u32,
    pub fields: Vec<(u8, Value)>,
    pub body_sig: String,
    pub body: Vec<Value>,
}

impl Message {
    pub fn new(kind: u8, serial: u32) -> Self {
        Self {
            kind,
            flags: 0,
            serial,
            fields: Vec::new(),
            body_sig: String::new(),
            body: Vec::new(),
        }
    }

    pub fn field(&self, code: u8) -> Option<&Value> {
        self.fields.iter().find(|(c, _)| *c == code).map(|(_, v)| v)
    }

    pub fn field_str(&self, code: u8) -> Option<&str> {
        self.field(code).and_then(Value::as_str)
    }

    pub fn with_field(mut self, code: u8, value: Value) -> Self {
        self.fields.push((code, value));
        self
    }

    pub fn with_body(mut self, sig: &str, body: Vec<Value>) -> Self {
        self.body_sig = sig.to_string();
        self.body = body;
        self
    }
}

/// Split a D-Bus signature into complete single-type tokens.
pub fn tokens(sig: &str) -> Vec<String> {
    let bytes = sig.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let start = i;
        i = scan_token(bytes, i);
        out.push(sig[start..i].to_string());
    }
    out
}

fn scan_token(bytes: &[u8], mut i: usize) -> usize {
    match bytes.get(i).copied() {
        Some(b'a') => scan_token(bytes, i + 1),
        Some(b'(') => {
            let mut depth = 0;
            while i < bytes.len() {
                match bytes[i] {
                    b'(' => depth += 1,
                    b')' => {
                        depth -= 1;
                        if depth == 0 {
                            return i + 1;
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
            i
        }
        Some(b'{') => {
            let mut depth = 0;
            while i < bytes.len() {
                match bytes[i] {
                    b'{' => depth += 1,
                    b'}' => {
                        depth -= 1;
                        if depth == 0 {
                            return i + 1;
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
            i
        }
        _ => i + 1,
    }
}

fn alignment(tok: &str) -> usize {
    match tok.as_bytes().first().copied() {
        Some(b'y') | Some(b'g') | Some(b'v') => 1,
        Some(b'n') | Some(b'q') => 2,
        Some(b'x') | Some(b't') | Some(b'd') | Some(b'(') | Some(b'{') => 8,
        _ => 4,
    }
}

fn align(out: &mut Vec<u8>, boundary: usize) {
    let rem = out.len() % boundary;
    if rem != 0 {
        out.resize(out.len() + boundary - rem, 0);
    }
}

fn write_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn write_i32(out: &mut Vec<u8>, value: i32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn write_string(out: &mut Vec<u8>, text: &str) {
    align(out, 4);
    write_u32(out, text.len() as u32);
    out.extend_from_slice(text.as_bytes());
    out.push(0);
}

fn write_signature(out: &mut Vec<u8>, sig: &str) {
    out.push(sig.len() as u8);
    out.extend_from_slice(sig.as_bytes());
    out.push(0);
}

/// Signature for a variant payload.
pub fn signature_of(value: &Value) -> String {
    match value {
        Value::Byte(_) => "y".into(),
        Value::Bool(_) => "b".into(),
        Value::I16(_) => "n".into(),
        Value::U16(_) => "q".into(),
        Value::I32(_) => "i".into(),
        Value::U32(_) => "u".into(),
        Value::I64(_) => "x".into(),
        Value::U64(_) => "t".into(),
        Value::F64(_) => "d".into(),
        Value::Str(_) => "s".into(),
        Value::Path(_) => "o".into(),
        Value::Sig(_) => "g".into(),
        Value::UnixFd(_) => "h".into(),
        Value::Variant(inner) => signature_of(inner),
        Value::Array { elem, .. } => format!("a{elem}"),
        Value::Struct(items) => {
            let mut sig = String::from("(");
            for item in items {
                sig.push_str(&signature_of(item));
            }
            sig.push(')');
            sig
        }
    }
}

fn write_value(out: &mut Vec<u8>, tok: &str, value: &Value) {
    match tok.as_bytes().first().copied() {
        Some(b'y') => out.push(match value {
            Value::Byte(v) => *v,
            _ => 0,
        }),
        Some(b'b') => {
            align(out, 4);
            write_u32(
                out,
                match value {
                    Value::Bool(v) => u32::from(*v),
                    _ => 0,
                },
            );
        }
        Some(b'n') => {
            align(out, 2);
            let v = match value {
                Value::I16(v) => *v,
                _ => 0,
            };
            out.extend_from_slice(&v.to_le_bytes());
        }
        Some(b'q') => {
            align(out, 2);
            let v = match value {
                Value::U16(v) => *v,
                _ => 0,
            };
            out.extend_from_slice(&v.to_le_bytes());
        }
        Some(b'i') => {
            align(out, 4);
            let v = match value {
                Value::I32(v) => *v,
                _ => 0,
            };
            write_i32(out, v);
        }
        Some(b'u') => {
            align(out, 4);
            let v = match value {
                Value::U32(v) => *v,
                _ => 0,
            };
            write_u32(out, v);
        }
        Some(b'x') => {
            align(out, 8);
            let v = match value {
                Value::I64(v) => *v,
                _ => 0,
            };
            out.extend_from_slice(&v.to_le_bytes());
        }
        Some(b't') => {
            align(out, 8);
            let v = match value {
                Value::U64(v) => *v,
                _ => 0,
            };
            out.extend_from_slice(&v.to_le_bytes());
        }
        Some(b'd') => {
            align(out, 8);
            let v = match value {
                Value::F64(v) => *v,
                _ => 0.0,
            };
            out.extend_from_slice(&v.to_le_bytes());
        }
        Some(b's') | Some(b'o') => {
            let text = value.as_str().unwrap_or("");
            write_string(out, text);
        }
        Some(b'g') => {
            let text = value.as_str().unwrap_or("");
            write_signature(out, text);
        }
        Some(b'h') => {
            align(out, 4);
            let v = match value {
                Value::UnixFd(v) => *v,
                _ => 0,
            };
            write_u32(out, v);
        }
        Some(b'v') => {
            let inner = match value {
                Value::Variant(inner) => inner.as_ref(),
                other => other,
            };
            let sig = signature_of(inner);
            write_signature(out, &sig);
            write_value(out, &sig, inner);
        }
        Some(b'a') => {
            let elem = &tok[1..];
            let items: &[Value] = match value {
                Value::Array { items, .. } => items,
                _ => &[],
            };
            align(out, 4);
            let len_at = out.len();
            write_u32(out, 0);
            align(out, alignment(elem));
            let start = out.len();
            for item in items {
                write_value(out, elem, item);
            }
            let len = (out.len() - start) as u32;
            out[len_at..len_at + 4].copy_from_slice(&len.to_le_bytes());
        }
        Some(b'(') | Some(b'{') => {
            align(out, 8);
            let inner = &tok[1..tok.len() - 1];
            let parts = tokens(inner);
            let items: &[Value] = match value {
                Value::Struct(items) => items,
                _ => &[],
            };
            for (part, item) in parts.iter().zip(items.iter()) {
                write_value(out, part, item);
            }
        }
        _ => {}
    }
}

pub fn encode_body(sig: &str, body: &[Value]) -> Vec<u8> {
    let mut out = Vec::new();
    for (tok, value) in tokens(sig).iter().zip(body.iter()) {
        write_value(&mut out, tok, value);
    }
    out
}

/// Encode a complete little-endian message.
pub fn encode(message: &Message) -> Vec<u8> {
    let body = encode_body(&message.body_sig, &message.body);

    // Header fields are `a(yv)` starting at byte 16. Element alignment is 8,
    // so four padding bytes follow the array length.
    let mut fields = message.fields.clone();
    if !message.body_sig.is_empty() && !fields.iter().any(|(c, _)| *c == FIELD_SIGNATURE) {
        fields.push((FIELD_SIGNATURE, Value::Sig(message.body_sig.clone())));
    }
    let mut fields_data = Vec::new();
    for (code, value) in &fields {
        // Struct (yv) is 8-aligned relative to the message; `fields_data`
        // starts at message offset 24, so local alignment is equivalent.
        align(&mut fields_data, 8);
        fields_data.push(*code);
        let sig = signature_of(value);
        write_signature(&mut fields_data, &sig);
        write_value(&mut fields_data, &sig, value);
    }

    let mut out = Vec::with_capacity(16 + 4 + 4 + fields_data.len() + 8 + body.len());
    out.push(b'l');
    out.push(message.kind);
    out.push(message.flags);
    out.push(1);
    write_u32(&mut out, body.len() as u32);
    write_u32(&mut out, message.serial);
    write_u32(&mut out, fields_data.len() as u32); // header fields length (fixed header)
    write_u32(&mut out, fields_data.len() as u32); // `a(yv)` array length at byte 16
    align(&mut out, 8);
    out.extend_from_slice(&fields_data);
    align(&mut out, 8);
    out.extend_from_slice(&body);
    out
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self { data, pos }
    }

    fn align(&mut self, boundary: usize) {
        let rem = self.pos % boundary;
        if rem != 0 {
            self.pos += boundary - rem;
        }
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        if end > self.data.len() {
            return None;
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Some(slice)
    }

    fn u8(&mut self) -> Option<u8> {
        self.take(1).map(|b| b[0])
    }

    fn u16(&mut self) -> Option<u16> {
        self.align(2);
        self.take(2).map(|b| u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Option<u32> {
        self.align(4);
        self.take(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Option<u64> {
        self.align(8);
        self.take(8)
            .map(|b| u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }

    fn string(&mut self) -> Option<String> {
        let len = self.u32()? as usize;
        let bytes = self.take(len)?;
        self.take(1)?; // NUL
        String::from_utf8(bytes.to_vec()).ok()
    }

    fn signature(&mut self) -> Option<String> {
        let len = self.u8()? as usize;
        let bytes = self.take(len)?;
        self.take(1)?;
        String::from_utf8(bytes.to_vec()).ok()
    }

    fn value(&mut self, tok: &str) -> Option<Value> {
        match tok.as_bytes().first().copied()? {
            b'y' => Some(Value::Byte(self.u8()?)),
            b'b' => Some(Value::Bool(self.u32()? != 0)),
            b'n' => Some(Value::I16(self.u16()? as i16)),
            b'q' => Some(Value::U16(self.u16()?)),
            b'i' => Some(Value::I32(self.u32()? as i32)),
            b'u' => Some(Value::U32(self.u32()?)),
            b'x' => Some(Value::I64(self.u64()? as i64)),
            b't' => Some(Value::U64(self.u64()?)),
            b'd' => Some(Value::F64(f64::from_bits(self.u64()?))),
            b's' => Some(Value::Str(self.string()?)),
            b'o' => Some(Value::Path(self.string()?)),
            b'g' => Some(Value::Sig(self.signature()?)),
            b'h' => Some(Value::UnixFd(self.u32()?)),
            b'v' => {
                let sig = self.signature()?;
                let inner = self.value(&sig)?;
                Some(Value::Variant(Box::new(inner)))
            }
            b'a' => {
                let elem = &tok[1..];
                let len = self.u32()? as usize;
                self.align(alignment(elem));
                let start = self.pos;
                let mut items = Vec::new();
                while self.pos < start + len {
                    items.push(self.value(elem)?);
                }
                Some(Value::Array {
                    elem: elem.to_string(),
                    items,
                })
            }
            b'(' | b'{' => {
                self.align(8);
                let inner = &tok[1..tok.len() - 1];
                let mut items = Vec::new();
                for part in tokens(inner) {
                    items.push(self.value(&part)?);
                }
                Some(Value::Struct(items))
            }
            _ => None,
        }
    }
}

pub fn decode(data: &[u8]) -> Option<Message> {
    if data.len() < 16 || data[0] != b'l' {
        return None;
    }
    let kind = data[1];
    let flags = data[2];
    let body_len = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    let serial = u32::from_le_bytes([data[8], data[9], data[10], data[11]]);
    let fields_len = u32::from_le_bytes([data[12], data[13], data[14], data[15]]) as usize;
    let fields_start: usize = 24; // 16 fixed + 4 length + 4 padding to the 8-aligned element
    let fields_end = fields_start.checked_add(fields_len)?;
    if fields_end > data.len() {
        return None;
    }
    let mut reader = Reader::new(data, fields_start);
    let mut fields = Vec::new();
    while reader.pos < fields_end {
        reader.align(8);
        if reader.pos >= fields_end {
            break;
        }
        let code = reader.u8()?;
        let sig = reader.signature()?;
        fields.push((code, reader.value(&sig)?));
    }
    let body_start = {
        let mut r = Reader::new(data, fields_end);
        r.align(8);
        r.pos
    };
    if body_start + body_len > data.len() {
        return None;
    }
    let body_sig = fields
        .iter()
        .find(|(c, _)| *c == FIELD_SIGNATURE)
        .and_then(|(_, v)| v.as_str())
        .unwrap_or("")
        .to_string();
    let mut r = Reader::new(data, body_start);
    let mut body = Vec::new();
    for tok in tokens(&body_sig) {
        body.push(r.value(&tok)?);
    }
    Some(Message {
        kind,
        flags,
        serial,
        fields,
        body_sig,
        body,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Message {
        Message::new(METHOD_CALL, 7)
            .with_field(FIELD_PATH, Value::Path("/org/sofuu/a11y/root".into()))
            .with_field(
                FIELD_INTERFACE,
                Value::Str("org.a11y.atspi.Accessible".into()),
            )
            .with_field(FIELD_MEMBER, Value::Str("GetChildren".into()))
            .with_field(FIELD_DESTINATION, Value::Str(":1.42".into()))
            .with_body(
                "s(so)a(so)i",
                vec![
                    Value::Str("hello".into()),
                    Value::Struct(vec![
                        Value::Str(":1.42".into()),
                        Value::Path("/org/sofuu/a11y/root".into()),
                    ]),
                    Value::Array {
                        elem: "(so)".into(),
                        items: vec![
                            Value::Struct(vec![
                                Value::Str(":1.42".into()),
                                Value::Path("/org/sofuu/a11y/root/c1".into()),
                            ]),
                            Value::Struct(vec![
                                Value::Str(":1.42".into()),
                                Value::Path("/org/sofuu/a11y/root/c2".into()),
                            ]),
                        ],
                    },
                    Value::I32(-9),
                ],
            )
    }

    #[test]
    fn message_round_trips_through_the_wire_format() {
        let msg = sample();
        let bytes = encode(&msg);
        let back = decode(&bytes).expect("decode");
        assert_eq!(back.kind, METHOD_CALL);
        assert_eq!(back.serial, 7);
        assert_eq!(back.field_str(FIELD_PATH), Some("/org/sofuu/a11y/root"));
        assert_eq!(back.body_sig, "s(so)a(so)i");
        assert_eq!(back.body, msg.body);
    }

    #[test]
    fn empty_body_and_signal_round_trip() {
        let msg = Message::new(SIGNAL, 99)
            .with_field(FIELD_PATH, Value::Path("/org/sofuu/a11y/root".into()))
            .with_field(FIELD_MEMBER, Value::Str("StateChanged".into()))
            .with_body("", vec![]);
        let back = decode(&encode(&msg)).expect("decode");
        assert_eq!(back.kind, SIGNAL);
        assert_eq!(back.body_sig, "");
        assert!(back.body.is_empty());
    }

    #[test]
    fn variant_dict_round_trips() {
        let msg = Message::new(METHOD_RETURN, 5).with_body(
            "a{sv}",
            vec![Value::Array {
                elem: "{sv}".into(),
                items: vec![Value::Struct(vec![
                    Value::Str("focused".into()),
                    Value::Variant(Box::new(Value::Bool(true))),
                ])],
            }],
        );
        let back = decode(&encode(&msg)).expect("decode");
        assert_eq!(back.body, msg.body);
    }

    #[test]
    fn signature_tokens_group_nested_types() {
        assert_eq!(tokens("a(so)v"), vec!["a(so)", "v"]);
        assert_eq!(tokens("a{sv}(ii)"), vec!["a{sv}", "(ii)"]);
    }

    #[test]
    fn truncated_message_is_rejected() {
        let bytes = encode(&sample());
        assert!(decode(&bytes[..bytes.len() - 3]).is_none());
        assert!(decode(&[]).is_none());
    }
}
