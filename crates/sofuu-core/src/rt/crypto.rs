// rt/crypto.rs — the cryptographic primitives hosted-auth needs.
//
// JS surface (JSON in, JSON out for structured results):
//   sofuu.crypto.sha256(text)                    lowercase hex digest
//   sofuu.crypto.base64urlEncode(text)           unpadded base64url
//   sofuu.crypto.base64urlDecode(text)           UTF-8 string or null
//   sofuu.crypto.verifyJWT(token, jwks, opts?)   RS256/EdDSA/ES256/ES384/ML-DSA verification + claims
//
use serde_json::{json, Value};
use sofuu_ffi::qjs::{self, JSContext, JSValue, JSValueConst};
use std::ffi::CString;
use std::os::raw::c_int;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::rt::crypto_backend::CryptoBackend;

const MAX_TOKEN_LEN: usize = 64 * 1024;
const CLOCK_SKEW_SECONDS: i64 = 5;

#[derive(Debug, Clone, Copy)]
pub struct AuthError {
    pub code: &'static str,
    pub message: &'static str,
}

impl AuthError {
    fn new(code: &'static str, message: &'static str) -> Self {
        Self { code, message }
    }
}

type Result<T> = std::result::Result<T, AuthError>;

/// SHA-256 of a UTF-8 string, lowercase hex.
pub fn sha256_hex(input: &str) -> String {
    crate::rt::wal::sha256_hex(input.as_bytes())
}

/// Base64url (RFC 4648 §5) without `=` padding.
pub fn base64url_encode(input: &[u8]) -> String {
    const ALPHABET: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0];
        out.push(ALPHABET[(b0 >> 2) as usize] as char);
        if chunk.len() == 1 {
            out.push(ALPHABET[((b0 & 0x03) << 4) as usize] as char);
            break;
        }
        let b1 = chunk[1];
        out.push(ALPHABET[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        if chunk.len() == 2 {
            out.push(ALPHABET[((b1 & 0x0f) << 2) as usize] as char);
            break;
        }
        let b2 = chunk[2];
        out.push(ALPHABET[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char);
        out.push(ALPHABET[(b2 & 0x3f) as usize] as char);
    }
    out
}

/// Strict base64url decoder. Accepts optional `=` padding only at the end.
pub fn base64url_decode(input: &str) -> Result<Vec<u8>> {
    if input.len() > MAX_TOKEN_LEN {
        return Err(AuthError::new("invalid_encoding", "base64url input is too large"));
    }
    let bytes = input.as_bytes();
    let mut end = bytes.len();
    let mut pad = 0usize;
    while end > 0 && bytes[end - 1] == b'=' {
        end -= 1;
        pad += 1;
    }
    if pad > 2 {
        return Err(AuthError::new("invalid_encoding", "too much base64 padding"));
    }
    let body = &bytes[..end];
    if body.contains(&b'=') {
        return Err(AuthError::new(
            "invalid_encoding",
            "base64 padding may only appear at the end",
        ));
    }
    let rem = body.len() % 4;
    if rem == 1 {
        return Err(AuthError::new("invalid_encoding", "base64url length is invalid"));
    }
    if pad > 0 {
        let expected = 4 - rem;
        if (expected == 4 && pad != 0) || (expected != 4 && expected != pad) || !input.len().is_multiple_of(4) {
            return Err(AuthError::new("invalid_encoding", "base64 padding is invalid"));
        }
    }
    // Non-padded input is valid at lengths 2 and 3 mod 4; the unused low bits
    // must be zero (canonical encoding), otherwise two strings decode alike.
    let mut out = Vec::with_capacity(body.len() * 3 / 4);
    let mut acc: u32 = 0;
    let mut bits: u32 = 0;
    for &c in body {
        let value = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'-' => 62,
            b'_' => 63,
            _ => {
                return Err(AuthError::new(
                    "invalid_encoding",
                    "base64url contains a non-alphabet character",
                ));
            }
        };
        acc = (acc << 6) | value as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= if bits == 0 { 0 } else { (1u32 << bits) - 1 };
        }
    }
    if bits > 0 && acc != 0 {
        return Err(AuthError::new(
            "invalid_encoding",
            "base64url has non-zero trailing bits",
        ));
    }
    Ok(out)
}

/// RSASSA-PKCS1-v1_5 with SHA-256 (the JOSE `RS256` algorithm).
pub fn verify_rs256(
    signing_input: &[u8],
    signature: &[u8],
    modulus: &[u8],
    exponent: &[u8],
) -> Result<()> {
    let trim = |bytes: &[u8]| bytes.iter().position(|&byte| byte != 0).unwrap_or(bytes.len());
    let modulus = &modulus[trim(modulus)..];
    let exponent = &exponent[trim(exponent)..];
    if !(256..=1024).contains(&modulus.len()) || exponent.is_empty() {
        return Err(AuthError::new("invalid_key", "RSA key size is outside the supported range"));
    }
    if signature.len() != modulus.len() {
        return Err(AuthError::new("invalid_signature", "signature length does not match RSA modulus"));
    }
    if CryptoBackend::verify_rsa(modulus, exponent, signing_input, signature) {
        Ok(())
    } else {
        Err(AuthError::new("invalid_signature", "RS256 signature mismatch"))
    }
}

fn jwk_bytes(jwk: &Value, name: &str) -> Result<Vec<u8>> {
    let s = jwk
        .get(name)
        .and_then(Value::as_str)
        .ok_or_else(|| AuthError::new("invalid_key", "JWK is missing a required field"))?;
    base64url_decode(s)
}

fn check_jwk_common(jwk: &Value, alg: &str) -> Result<()> {
    if let Some(use_) = jwk.get("use").and_then(Value::as_str) {
        if use_ != "sig" {
            return Err(AuthError::new("invalid_key", "JWK is not a signing key"));
        }
    }
    if let Some(kalg) = jwk.get("alg").and_then(Value::as_str) {
        if kalg != alg {
            return Err(AuthError::new(
                "unsupported_alg",
                "JWK algorithm does not match token algorithm",
            ));
        }
    }
    Ok(())
}

fn verify_with_jwk(alg: &str, jwk: &Value, signing_input: &[u8], signature: &[u8]) -> Result<()> {
    check_jwk_common(jwk, alg)?;
    match alg {
        "RS256" => {
            if jwk.get("kty").and_then(Value::as_str) != Some("RSA") {
                return Err(AuthError::new("invalid_key", "JWK is not an RSA key"));
            }
            let n = jwk_bytes(jwk, "n")?;
            let e = jwk_bytes(jwk, "e")?;
            verify_rs256(signing_input, signature, &n, &e)
        }
        "EdDSA" => {
            if jwk.get("kty").and_then(Value::as_str) != Some("OKP")
                || jwk.get("crv").and_then(Value::as_str) != Some("Ed25519")
            {
                return Err(AuthError::new("invalid_key", "EdDSA JWK must be OKP/Ed25519"));
            }
            let x = jwk_bytes(jwk, "x")?;
            if x.len() != 32 {
                return Err(AuthError::new("invalid_key", "Ed25519 public key must be 32 bytes"));
            }
            if CryptoBackend::verify_ed25519(&x, signing_input, signature) {
                Ok(())
            } else {
                Err(AuthError::new("invalid_signature", "Ed25519 signature mismatch"))
            }
        }
        "ES256" | "ES384" => {
            let (crv, ca) = if alg == "ES256" { ("P-256", 32) } else { ("P-384", 48) };
            if jwk.get("kty").and_then(Value::as_str) != Some("EC") {
                return Err(AuthError::new("invalid_key", "EC JWK must have kty=EC"));
            }
            if jwk.get("crv").and_then(Value::as_str) != Some(crv) {
                return Err(AuthError::new("invalid_key", "JWK curve does not match token algorithm"));
            }
            let x = jwk_bytes(jwk, "x")?;
            let y = jwk_bytes(jwk, "y")?;
            if x.len() != ca || y.len() != ca {
                return Err(AuthError::new("invalid_key", "EC coordinates have the wrong length"));
            }
            if CryptoBackend::verify_ec(alg == "ES384", &x, &y, signing_input, signature) {
                Ok(())
            } else {
                Err(AuthError::new("invalid_signature", "ECDSA signature mismatch"))
            }
        }
        "ML-DSA-65" | "ML-DSA-87" => {
            if jwk.get("kty").and_then(Value::as_str) != Some("AKP") {
                return Err(AuthError::new("invalid_key", "ML-DSA JWK must have kty=AKP"));
            }
            let pk = match jwk.get("pub").or_else(|| jwk.get("x")) {
                Some(Value::String(s)) => base64url_decode(s)?,
                _ => return Err(AuthError::new("invalid_key", "JWK is missing pub")),
            };
            let params = if alg == "ML-DSA-65" { 65 } else { 87 };
            let Some((key_len, sig_len)) = CryptoBackend::mldsa_lengths(params) else {
                return Err(AuthError::new("unsupported_alg", "unsupported ML-DSA parameters"));
            };
            if pk.len() != key_len {
                return Err(AuthError::new("invalid_key", "invalid ML-DSA public key length"));
            }
            if signature.len() != sig_len {
                return Err(AuthError::new("invalid_signature", "invalid ML-DSA signature length"));
            }
            match CryptoBackend::verify_mldsa(params, &pk, signing_input, b"", signature) {
                Some(true) => Ok(()),
                Some(false) => Err(AuthError::new("invalid_signature", "ML-DSA signature mismatch")),
                None => Err(AuthError::new("unsupported_alg", "this build has no ML-DSA provider")),
            }
        }
        _ => Err(AuthError::new("unsupported_alg", "unsupported JWT algorithm")),
    }
}

fn select_jwk<'a>(jwks: &'a Value, kid: Option<&str>) -> Result<&'a Value> {
    let keys = jwks.get("keys").and_then(Value::as_array);
    if let Some(keys) = keys {
        if let Some(kid) = kid {
            return keys
                .iter()
                .find(|key| key.get("kid").and_then(Value::as_str) == Some(kid))
                .ok_or_else(|| AuthError::new("unknown_kid", "no JWKS key matches token kid"));
        }
        if keys.len() == 1 {
            return Ok(&keys[0]);
        }
        return Err(AuthError::new(
            "unknown_kid",
            "token has no kid and the JWKS has multiple keys",
        ));
    }
    // A bare JWK (not wrapped in {keys:[...]}) is accepted for local setups.
    if jwks.get("kty").is_some() {
        return Ok(jwks);
    }
    Err(AuthError::new("invalid_jwks", "expected {keys:[...]} or a single JWK"))
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn option_i64(options: &Value, snake: &str, camel: &str) -> Option<i64> {
    options
        .get(snake)
        .or_else(|| options.get(camel))
        .and_then(Value::as_i64)
}

fn validate_claims(payload: &Value, options: &Value) -> Result<()> {
    let now = option_i64(options, "now_ms", "nowMs").unwrap_or_else(now_ms);
    let skew = option_i64(options, "clock_skew_seconds", "clockSkewSeconds")
        .unwrap_or(CLOCK_SKEW_SECONDS)
        .max(0);

    let exp = payload
        .get("exp")
        .and_then(Value::as_i64)
        .ok_or_else(|| AuthError::new("missing_exp", "token is missing exp"))?;
    if now / 1000 >= exp.saturating_add(skew) {
        return Err(AuthError::new("token_expired", "token has expired"));
    }
    if let Some(nbf) = payload.get("nbf").and_then(Value::as_i64) {
        if now / 1000 < nbf.saturating_sub(skew) {
            return Err(AuthError::new("token_not_yet_valid", "token is not valid yet"));
        }
    }

    if let Some(issuer) = options.get("issuer").and_then(Value::as_str) {
        if payload.get("iss").and_then(Value::as_str) != Some(issuer) {
            return Err(AuthError::new("issuer_mismatch", "token issuer does not match"));
        }
    }

    let parties = options
        .get("authorized_parties")
        .or_else(|| options.get("authorizedParties"))
        .and_then(Value::as_array);
    if let Some(parties) = parties {
        if !parties.is_empty() {
            // OIDC providers commonly define `azp` as the authorized party
            // (the browser Origin). Native SDK tokens may omit it because they
            // have no browser origin; a missing claim is therefore allowed.
            // When present, it must be in the allow-list.
            if let Some(azp) = payload.get("azp").and_then(Value::as_str) {
                let ok = parties.iter().any(|party| party.as_str() == Some(azp));
                if !ok {
                    return Err(AuthError::new(
                        "azp_mismatch",
                        "token authorized party is not in the allow-list",
                    ));
                }
            }
        }
    }

    if let Some(audience) = options.get("audience") {
        let expected: Vec<&str> = if let Some(s) = audience.as_str() {
            vec![s]
        } else if let Some(items) = audience.as_array() {
            items.iter().filter_map(Value::as_str).collect()
        } else {
            Vec::new()
        };
        if !expected.is_empty() {
            let actual = payload.get("aud");
            let ok = match actual {
                Some(Value::String(s)) => expected.contains(&s.as_str()),
                Some(Value::Array(items)) => items
                    .iter()
                    .filter_map(Value::as_str)
                    .any(|item| expected.contains(&item)),
                _ => false,
            };
            if !ok {
                return Err(AuthError::new("audience_mismatch", "token audience does not match"));
            }
        }
    }

    if payload.get("sub").and_then(Value::as_str).unwrap_or("").is_empty() {
        return Err(AuthError::new("missing_sub", "token is missing sub"));
    }
    Ok(())
}

fn verify_jwt_inner(token: &str, jwks: &Value, options: &Value) -> Result<Value> {
    if token.len() > MAX_TOKEN_LEN {
        return Err(AuthError::new("invalid_token", "token is too large"));
    }
    let mut parts = token.split('.');
    let (Some(encoded_header), Some(encoded_payload), Some(encoded_signature), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(AuthError::new(
            "invalid_token",
            "token must have exactly three dot-separated segments",
        ));
    };
    if encoded_header.is_empty() || encoded_payload.is_empty() || encoded_signature.is_empty() {
        return Err(AuthError::new("invalid_token", "token has an empty segment"));
    }

    let header_bytes = base64url_decode(encoded_header)?;
    let payload_bytes = base64url_decode(encoded_payload)?;
    let signature = base64url_decode(encoded_signature)?;
    let header: Value = serde_json::from_slice(&header_bytes)
        .map_err(|_| AuthError::new("invalid_token", "header is not JSON"))?;
    let payload: Value = serde_json::from_slice(&payload_bytes)
        .map_err(|_| AuthError::new("invalid_token", "payload is not JSON"))?;

    let allowed: Vec<&str> = options
        .get("algorithms")
        .or_else(|| options.get("alg_allowlist"))
        .and_then(Value::as_array)
        .map(|items| items.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    if allowed.is_empty() {
        return Err(AuthError::new(
            "missing_alg_allowlist",
            "verifyJWT requires an explicit options.algorithms allowlist (e.g. [\"RS256\"] or [\"EdDSA\"])",
        ));
    }
    let alg = header.get("alg").and_then(Value::as_str).unwrap_or("");
    if alg.is_empty() || alg.eq_ignore_ascii_case("none") {
        return Err(AuthError::new(
            "unsupported_alg",
            "unsigned / alg=none JWTs are never accepted",
        ));
    }
    if !allowed.contains(&alg) {
        return Err(AuthError::new(
            "alg_not_allowed",
            "token algorithm is not in the caller allowlist",
        ));
    }
    if !matches!(alg, "RS256" | "EdDSA" | "ES256" | "ES384" | "ML-DSA-65" | "ML-DSA-87") {
        return Err(AuthError::new(
            "unsupported_alg",
            "token algorithm is not supported",
        ));
    }
    let kid = header.get("kid").and_then(Value::as_str);
    let jwk = select_jwk(jwks, kid)?;
    let signing_input = format!("{encoded_header}.{encoded_payload}");
    verify_with_jwk(alg, jwk, signing_input.as_bytes(), &signature)?;
    validate_claims(&payload, options)?;

    let kid_out = kid.map(str::to_string);
    let mut out = serde_json::Map::new();
    out.insert("ok".into(), Value::Bool(true));
    out.insert("header".into(), header);
    out.insert("payload".into(), payload);
    if let Some(kid) = kid_out {
        out.insert("kid".into(), Value::String(kid));
    }
    Ok(Value::Object(out))
}

fn error_json(code: &'static str, message: &'static str) -> Value {
    json!({
        "ok": false,
        "error": {"code": code, "message": message},
    })
}

/// Verify a JWT against a JWKS (or a single JWK) under the caller's explicit
/// `options.algorithms` allowlist. Never panics and never throws: failures are
/// `{ok:false, error:{code,message}}`.
pub fn verify_jwt(token: &str, jwks: &Value, options: &Value) -> Value {
    match verify_jwt_inner(token, jwks, options) {
        Ok(value) => value,
        Err(error) => error_json(error.code, error.message),
    }
}

// ── JS surface ───────────────────────────────────────────────────────────────

fn json_str(v: &str) -> CString {
    CString::new(v).unwrap_or_default()
}

unsafe fn arg_string(ctx: *mut JSContext, arg: JSValueConst) -> Option<String> {
    if qjs::sofuu_js_is_string(arg) == 0 {
        return None;
    }
    let pointer = qjs::sofuu_js_to_cstring(ctx, arg);
    if pointer.is_null() {
        return None;
    }
    let out = std::ffi::CStr::from_ptr(pointer).to_string_lossy().into_owned();
    qjs::sofuu_js_free_cstring(ctx, pointer);
    Some(out)
}

unsafe fn arg_json(ctx: *mut JSContext, arg: JSValueConst) -> Option<Value> {
    if qjs::is_object(arg) {
        let stringified =
            qjs::JS_JSONStringify(ctx, arg, qjs::sofuu_js_undefined(), qjs::sofuu_js_undefined());
        if qjs::is_exception(stringified) || qjs::is_undefined(stringified) {
            qjs::sofuu_js_free_value(ctx, stringified);
            return None;
        }
        let pointer = qjs::sofuu_js_to_cstring(ctx, stringified);
        let text = if pointer.is_null() {
            None
        } else {
            let out = std::ffi::CStr::from_ptr(pointer).to_string_lossy().into_owned();
            qjs::sofuu_js_free_cstring(ctx, pointer);
            Some(out)
        };
        qjs::sofuu_js_free_value(ctx, stringified);
        text.and_then(|text| serde_json::from_str(&text).ok())
    } else {
        let text = arg_string(ctx, arg)?;
        serde_json::from_str(&text).ok()
    }
}

unsafe fn json_result(ctx: *mut JSContext, value: &Value) -> JSValue {
    let text = serde_json::to_string(value).unwrap_or_else(|_| "{}".into());
    let c_text = json_str(&text);
    qjs::JS_ParseJSON(ctx, c_text.as_ptr(), c_text.as_bytes().len(), c"<crypto>".as_ptr())
}

unsafe fn text_result(ctx: *mut JSContext, value: &str) -> JSValue {
    let c_text = json_str(value);
    qjs::sofuu_js_new_string(ctx, c_text.as_ptr())
}

unsafe extern "C" fn js_crypto_sha256(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 {
        return qjs::sofuu_js_null();
    }
    match arg_string(ctx, *argv) {
        Some(text) => text_result(ctx, &sha256_hex(&text)),
        None => qjs::sofuu_js_null(),
    }
}

/// sofuu.crypto.digest(alg, dataHex) -> hex digest.
///
/// JR-053 (AUDIT-2026-11-08): the node:crypto shim called this with the
/// algorithm name it was given, so createHash("md5") returned SHA-256. The
/// name is resolved here, against the real primitive.
unsafe extern "C" fn js_crypto_digest(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 2 {
        return qjs::sofuu_js_null();
    }
    let Some(name) = arg_string(ctx, *argv) else {
        return qjs::sofuu_js_null();
    };
    let Some(data_hex) = arg_string(ctx, *argv.add(1)) else {
        return qjs::sofuu_js_null();
    };
    let Some(alg) = crate::rt::digest::Alg::parse(&name) else {
        return qjs::sofuu_js_null();
    };
    let Some(data) = crate::rt::digest::unhex(&data_hex) else {
        return qjs::sofuu_js_null();
    };
    text_result(ctx, &crate::rt::digest::hex(&crate::rt::digest::digest(alg, &data)))
}

/// sofuu.crypto.timingSafeEqual(a, b) -> boolean.
///
/// Constant-time for equal-length inputs and for length mismatches (the
/// length is folded into the accumulator and the loop always runs max(len)).
/// Channel HMAC checks and webhook verify tokens use this instead of `===`,
/// which short-circuits on the first differing byte.
pub fn timing_safe_equal(a: &[u8], b: &[u8]) -> bool {
    let mut diff = (a.len() ^ b.len()) as u8;
    let n = a.len().max(b.len());
    for i in 0..n {
        diff |= a.get(i).copied().unwrap_or(0) ^ b.get(i).copied().unwrap_or(0);
    }
    diff == 0
}

unsafe extern "C" fn js_crypto_timing_safe_equal(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 2 {
        return qjs::sofuu_js_new_bool(ctx, 0);
    }
    let (Some(a), Some(b)) = (arg_string(ctx, *argv), arg_string(ctx, *argv.add(1))) else {
        return qjs::sofuu_js_new_bool(ctx, 0);
    };
    qjs::sofuu_js_new_bool(ctx, if timing_safe_equal(a.as_bytes(), b.as_bytes()) { 1 } else { 0 })
}

/// sofuu.crypto.hmac(alg, keyHex, dataHex) -> hex MAC (RFC 2104).
///
/// The key is part of the computation; before JR-053 the shim dropped it and
/// createHmac("sha256", key) was plain SHA-256 of the message.
unsafe extern "C" fn js_crypto_hmac(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 3 {
        return qjs::sofuu_js_null();
    }
    let Some(name) = arg_string(ctx, *argv) else {
        return qjs::sofuu_js_null();
    };
    let Some(key_hex) = arg_string(ctx, *argv.add(1)) else {
        return qjs::sofuu_js_null();
    };
    let Some(data_hex) = arg_string(ctx, *argv.add(2)) else {
        return qjs::sofuu_js_null();
    };
    let Some(alg) = crate::rt::digest::Alg::parse(&name) else {
        return qjs::sofuu_js_null();
    };
    let (Some(key), Some(data)) = (
        crate::rt::digest::unhex(&key_hex),
        crate::rt::digest::unhex(&data_hex),
    ) else {
        return qjs::sofuu_js_null();
    };
    text_result(
        ctx,
        &crate::rt::digest::hex(&crate::rt::digest::hmac(alg, &key, &data)),
    )
}

unsafe extern "C" fn js_crypto_base64url_encode(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 {
        return qjs::sofuu_js_null();
    }
    match arg_string(ctx, *argv) {
        Some(text) => text_result(ctx, &base64url_encode(text.as_bytes())),
        None => qjs::sofuu_js_null(),
    }
}

unsafe extern "C" fn js_crypto_base64url_decode(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 {
        return qjs::sofuu_js_null();
    }
    let Some(text) = arg_string(ctx, *argv) else {
        return qjs::sofuu_js_null();
    };
    match base64url_decode(&text).ok().and_then(|bytes| String::from_utf8(bytes).ok()) {
        Some(text) => text_result(ctx, &text),
        None => qjs::sofuu_js_null(),
    }
}

unsafe extern "C" fn js_crypto_verify_jwt(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 2 {
        return json_result(
            ctx,
            &error_json("invalid_arguments", "verifyJWT requires (token, jwks, options?)"),
        );
    }
    let Some(token) = arg_string(ctx, *argv) else {
        return json_result(ctx, &error_json("invalid_arguments", "token must be a string"));
    };
    let Some(jwks) = arg_json(ctx, *argv.add(1)) else {
        return json_result(
            ctx,
            &error_json("invalid_jwks", "jwks must be a JSON object or string"),
        );
    };
    let options = if argc >= 3 {
        arg_json(ctx, *argv.add(2)).unwrap_or_else(|| json!({}))
    } else {
        json!({})
    };
    json_result(ctx, &verify_jwt(&token, &jwks, &options))
}

pub fn fill_os_random(buf: &mut [u8]) -> std::io::Result<()> {
    CryptoBackend::random(buf)
}

pub fn generate_uuid_v4() -> std::io::Result<String> {
    let mut b = [0u8; 16];
    fill_os_random(&mut b)?;
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    Ok(format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]
    ))
}

unsafe extern "C" fn js_crypto_random_uuid(
    ctx: *mut JSContext,
    _this: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
) -> JSValue {
    match generate_uuid_v4() {
        Ok(uuid) => text_result(ctx, &uuid),
        Err(_) => qjs::JS_ThrowTypeError(ctx, c"E_CRYPTO_RNG: OS entropy unavailable".as_ptr()),
    }
}

unsafe extern "C" fn js_crypto_random_fill(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 {
        return qjs::sofuu_js_undefined();
    }
    let val = *argv;
    let mut byte_offset: usize = 0;
    let mut byte_length: usize = 0;
    let ab = qjs::JS_GetTypedArrayBuffer(ctx, val, &mut byte_offset, &mut byte_length, std::ptr::null_mut());
    if !qjs::is_exception(ab) {
        let mut ab_len: usize = 0;
        let ptr = qjs::JS_GetArrayBuffer(ctx, &mut ab_len, ab);
        qjs::sofuu_js_free_value(ctx, ab);
        if !ptr.is_null() && byte_length <= ab_len.saturating_sub(byte_offset) && byte_offset <= ab_len {
            let slice = std::slice::from_raw_parts_mut(ptr.add(byte_offset), byte_length);
            if fill_os_random(slice).is_err() {
                slice.fill(0);
                return qjs::JS_ThrowTypeError(ctx, c"E_CRYPTO_RNG: OS entropy unavailable".as_ptr());
            }
            return qjs::sofuu_js_dup_value(ctx, val);
        }
    }
    qjs::sofuu_js_dup_value(ctx, val)
}

/// Register `sofuu.crypto`. Called from `engine_register_builtins`.
///
/// # Safety
/// `ctx` must be a live `JSContext` on this thread.
pub unsafe fn mod_crypto_register(ctx: *mut JSContext) {
    let global = qjs::sofuu_js_get_global_object(ctx);
    let mut sofuu_obj = qjs::sofuu_js_get_property_str(ctx, global, c"sofuu".as_ptr());
    if qjs::is_undefined(sofuu_obj) {
        sofuu_obj = qjs::sofuu_js_new_object(ctx);
        qjs::sofuu_js_set_property_str(
            ctx,
            global,
            c"sofuu".as_ptr(),
            qjs::sofuu_js_dup_value(ctx, sofuu_obj),
        );
    }
    let obj = qjs::sofuu_js_new_object(ctx);
    let functions: [(
        &std::ffi::CStr,
        unsafe extern "C" fn(*mut JSContext, JSValueConst, c_int, *const JSValueConst) -> JSValue,
    ); 9] = [
        (c"sha256", js_crypto_sha256),
        (c"digest", js_crypto_digest),
        (c"hmac", js_crypto_hmac),
        (c"timingSafeEqual", js_crypto_timing_safe_equal),
        (c"base64urlEncode", js_crypto_base64url_encode),
        (c"base64urlDecode", js_crypto_base64url_decode),
        (c"verifyJWT", js_crypto_verify_jwt),
        (c"randomUUID", js_crypto_random_uuid),
        (c"randomFill", js_crypto_random_fill),
    ];
    for (name, func) in functions {
        qjs::sofuu_js_set_property_str(
            ctx,
            obj,
            name.as_ptr(),
            qjs::sofuu_js_new_cfunction(ctx, func, name.as_ptr(), 2),
        );
    }
    qjs::sofuu_js_set_property_str(ctx, sofuu_obj, c"crypto".as_ptr(), obj);
    qjs::sofuu_js_free_value(ctx, sofuu_obj);
    qjs::sofuu_js_free_value(ctx, global);
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_JWK: &str = r#"{
        "kty": "RSA",
        "n": "ntahXsbkEUCoSvUhRJtDJSf_XE4uHz4KDeGeSRblbbrhIJdHfxl8vVWMGRI9VHXDZbjBkBAKsOjRM_cRNO2n7K9TksqSAnmc4rDfzMIc4wAIYiWYW5txI23Zk26FigaFS-Px-KkBKSmH_2tEB9D-Ens8avhnciaT1b3Z1Q425vgG8MNCOHaYhmIuMtNZRYGSQe9AYfirdhGn8FqyhcGgeDea8iZXwQ1mDAypJgN5X4k5yDs2engA_dzPbjWvnZOPJiftIgT4ZpgvahY7zCZscofz4BKgPRPmIpXOdIKTHqQSpyDvDmg9j8HBcgo_x7iPWQB0iHmB60sb7Lg_QdYnaw",
        "e": "AQAB",
        "alg": "RS256",
        "use": "sig",
        "kid": "test-key-1"
    }"#;

    const TEST_JWT: &str = "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCIsImtpZCI6InRlc3Qta2V5LTEifQ.eyJpc3MiOiJodHRwczovL2FwcC5leGFtcGxlLmNvbSIsInN1YiI6InVzZXJfdGVzdF8xMjMiLCJzaWQiOiJzZXNzX3Rlc3RfNDU2IiwiYXpwIjoiaHR0cHM6Ly9hcHAuZXhhbXBsZS5jb20iLCJleHAiOjQxMDI0NDQ4MDAsIm5iZiI6MTcwMDAwMDAwMCwiaWF0IjoxNzAwMDAwMDAwfQ.GhyZRPrfTY4lDCrM4iaJ_WXdu1tonF8UF32GwQNNswKM2fpSf4HK7vqkCm2TzzlmUlRVsCjNpKftBKJ8R5Byf0IS1Yp65_kXKZY47sYqiv5W2tcYUB1IH1b4m2sx6PSUmNhpqzDUoN8wx9CCsJ_r-QZpvphenUr9OYC4Cx2NfuyuitZLSuDzFZV54knUf9Obm_tmaP8QqfJfmJLFsmeUUQGctf7VXTDJv7CPvLVAYWxyMBzRyt48ZuxH0HLJOqHEa2fFBHrXbbPrBGdRZHrcMLpDbcUa2jZ1y3g98tbOFF8ZnjBZecs3yMiybxfga0FYRg5Cs4PMsdEGS3UHYGDpug";

    fn jwks() -> Value {
        serde_json::from_str::<Value>(TEST_JWK).unwrap()
    }

    fn options() -> Value {
        json!({
            "algorithms": ["RS256"],
            "issuer": "https://app.example.com",
            "authorizedParties": ["https://app.example.com"],
            "nowMs": 1_800_000_000_000i64,
        })
    }

    #[test]
    fn sha256_matches_the_fips_vector() {
        assert_eq!(
            sha256_hex("abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn base64url_round_trips_with_and_without_padding() {
        assert_eq!(base64url_encode(b"hello"), "aGVsbG8");
        assert_eq!(base64url_decode("aGVsbG8").unwrap(), b"hello");
        assert_eq!(base64url_decode("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64url_encode(b"hi"), "aGk");
        assert_eq!(base64url_decode("aGk=").unwrap(), b"hi");
        assert!(base64url_decode("a").is_err());
        assert!(base64url_decode("aGk=").is_ok());
        assert!(base64url_decode("aGk==").is_err());
        assert!(base64url_decode("aGk===").is_err());
        assert!(base64url_decode("a+b/").is_err());
        assert!(base64url_decode("aGk=a").is_err());
    }

    #[test]
    fn valid_rs256_token_verifies() {
        let out = verify_jwt(TEST_JWT, &json!({"keys": [jwks()]}), &options());
        assert_eq!(out["ok"], true, "{out}");
        assert_eq!(out["payload"]["sub"], "user_test_123");
        assert_eq!(out["header"]["kid"], "test-key-1");
    }

    #[test]
    fn tampered_signature_is_rejected() {
        let tampered = format!(
            "{}.{}",
            TEST_JWT.rsplit_once('.').unwrap().0,
            base64url_encode(&[b'x'; 256])
        );
        let out = verify_jwt(&tampered, &json!({"keys": [jwks()]}), &options());
        assert_eq!(out["ok"], false, "{out}");
        assert_eq!(out["error"]["code"], "invalid_signature");
    }

    #[test]
    fn expired_and_wrong_issuer_tokens_are_rejected() {
        let opts = json!({
            "algorithms": ["RS256"],
            "issuer": "https://app.example.com",
            "authorizedParties": ["https://app.example.com"],
            "nowMs": 4_102_444_800_000i64 + 10_000,
        });
        let expired = verify_jwt(TEST_JWT, &json!({"keys": [jwks()]}), &opts);
        assert_eq!(expired["ok"], false, "{expired}");
        assert_eq!(expired["error"]["code"], "token_expired");

        let wrong = json!({
            "algorithms": ["RS256"],
            "issuer": "https://evil.example",
            "nowMs": 1_800_000_000_000i64,
        });
        let mismatch = verify_jwt(TEST_JWT, &json!({"keys": [jwks()]}), &wrong);
        assert_eq!(mismatch["ok"], false, "{mismatch}");
        assert_eq!(mismatch["error"]["code"], "issuer_mismatch");
    }

    #[test]
    fn missing_azp_is_allowed_but_a_wrong_one_is_rejected() {
        let payload = json!({
            "iss": "https://app.example.com",
            "sub": "user_native",
            "exp": 4_102_444_800i64,
        });
        assert!(
            validate_claims(&payload, &options()).is_ok(),
            "native tokens may omit azp"
        );

        let wrong = json!({
            "iss": "https://app.example.com",
            "sub": "user_native",
            "exp": 4_102_444_800i64,
            "azp": "https://evil.example",
        });
        let error = validate_claims(&wrong, &options()).unwrap_err();
        assert_eq!(error.code, "azp_mismatch");
    }

    #[test]
    fn timing_safe_equal_matches_bytes_and_rejects_length_mismatch() {
        assert!(timing_safe_equal(b"sha256=abc", b"sha256=abc"));
        assert!(!timing_safe_equal(b"sha256=abc", b"sha256=abd"));
        assert!(!timing_safe_equal(b"abc", b"abcd"));
        assert!(timing_safe_equal(b"", b""));
    }

    #[test]
    fn unknown_kid_is_rejected() {
        let header = base64url_encode(br#"{"alg":"RS256","kid":"missing"}"#);
        let payload = TEST_JWT.split('.').nth(1).unwrap();
        let signature = TEST_JWT.split('.').nth(2).unwrap();
        let token = format!("{header}.{payload}.{signature}");
        let out = verify_jwt(&token, &json!({"keys": [jwks()]}), &options());
        assert_eq!(out["ok"], false, "{out}");
        assert_eq!(out["error"]["code"], "unknown_kid");
    }

    #[test]
    fn alg_allowlist_is_mandatory_and_none_is_refused() {
        let no_allow = json!({
            "issuer": "https://app.example.com",
            "nowMs": 1_800_000_000_000i64,
        });
        let out = verify_jwt(TEST_JWT, &json!({"keys": [jwks()]}), &no_allow);
        assert_eq!(out["ok"], false, "{out}");
        assert_eq!(out["error"]["code"], "missing_alg_allowlist");

        let wrong_allow = json!({"algorithms": ["EdDSA"], "nowMs": 1_800_000_000_000i64});
        let out = verify_jwt(TEST_JWT, &json!({"keys": [jwks()]}), &wrong_allow);
        assert_eq!(out["ok"], false, "{out}");
        assert_eq!(out["error"]["code"], "alg_not_allowed");

        let h = base64url_encode(br#"{"alg":"none"}"#);
        let p = base64url_encode(br#"{"sub":"x","exp":4102444800}"#);
        let none_tok = format!("{h}.{p}.AA");
        let allow_none = json!({"algorithms": ["none"], "nowMs": 1_800_000_000_000i64});
        let out = verify_jwt(&none_tok, &json!({"keys": [jwks()]}), &allow_none);
        assert_eq!(out["ok"], false, "{out}");
        assert_eq!(out["error"]["code"], "unsupported_alg");
    }

    fn b64(s: &str) -> String {
        base64url_encode(s.as_bytes())
    }

    fn claims_b64() -> String {
        b64(r#"{"iss":"https://app.example.com","sub":"test_user","exp":4102444800}"#)
    }

    #[test]
    fn eddsa_ed25519_tokens_verify_with_strict_allowlist() {
        use ring::signature::{Ed25519KeyPair, KeyPair};
        let key = Ed25519KeyPair::from_seed_unchecked(&[7u8; 32]).unwrap();
        let pk = key.public_key().as_ref();
        let jwk = json!({"kty": "OKP", "crv": "Ed25519", "alg": "EdDSA", "use": "sig", "x": base64url_encode(pk)});
        let h = b64(r#"{"alg":"EdDSA","typ":"JWT"}"#);
        let p = claims_b64();
        let signing = format!("{h}.{p}");
        let sig = key.sign(signing.as_bytes());
        let token = format!("{signing}.{}", base64url_encode(sig.as_ref()));
        let opts = json!({"algorithms": ["EdDSA"], "nowMs": 1_800_000_000_000i64});
        let empty = json!({"keys": []});
        let out = verify_jwt(&token, &empty, &opts);
        assert_eq!(out["ok"], false, "empty jwks must not verify");
        let out = verify_jwt(&token, &jwk, &opts);
        assert_eq!(out["ok"], true, "{out}");
        assert_eq!(out["payload"]["sub"], "test_user");
        // RS256 allowlist refuses the EdDSA token.
        let out = verify_jwt(&token, &jwk, &options());
        assert_eq!(out["error"]["code"], "alg_not_allowed", "{out}");
        // Tampered signature fails.
        let bad = format!("{signing}.{}", base64url_encode(&[0u8; 64]));
        assert_eq!(verify_jwt(&bad, &jwk, &opts)["ok"], false);
    }

    #[test]
    fn es256_and_es384_tokens_verify() {
        let es256_jwk = json!({
            "kty": "EC", "crv": "P-256", "alg": "ES256", "use": "sig",
            "x": "JrpyqGuV2VfmFJuQgYbZZ0DYXO456CkcoJEio2zBop8",
            "y": "tRNF4O6EKZlPVa5BcP_fFWzPlwdnLTs02_qrCWv8lv8"
        });
        let es384_jwk = json!({
            "kty": "EC", "crv": "P-384", "alg": "ES384", "use": "sig",
            "x": "3HkrYcEOogzxUtuhu_7uSKgstmF914ZWj9C67ZUFYf_OFuLsfba5ZRJX7GevGQK-",
            "y": "-WA1s_e7FloNNhSkIFpAhI7EcMEvH3DX5wLhOa9NUIWfL07nI49gIvcHuHE22hyo"
        });
        let t256 = "eyJhbGciOiJFUzI1NiIsInR5cCI6IkpXVCIsImtpZCI6IkVTMjU2LWtleSJ9.eyJpc3MiOiJodHRwczovL2FwcC5leGFtcGxlLmNvbSIsInN1YiI6ImVjX3VzZXIiLCJleHAiOjQxMDI0NDQ4MDB9.I9YrXWk1gB5TD4oVe0B7QwJaIFdtWk291g40XMhvxJpDgF9N-Zlcjs-meejELBFjX9Qo2W3YfJTkDddMS2KSIA";
        let t384 = "eyJhbGciOiJFUzM4NCIsInR5cCI6IkpXVCIsImtpZCI6IkVTMzg0LWtleSJ9.eyJpc3MiOiJodHRwczovL2FwcC5leGFtcGxlLmNvbSIsInN1YiI6ImVjX3VzZXIiLCJleHAiOjQxMDI0NDQ4MDB9.cXA8ZbC4rFgePuFrNtiMdv960_tKDn1w--IH21BP1DUzJDwkNy2WvcxEkKdMgOgX4eqh6GPF2KJAGftAoek1CtBK23e-2eSZAijY7XBzVBGndLSOK96gk6R4tZGXRJYi";
        let o256 = json!({"algorithms": ["ES256"], "issuer": "https://app.example.com", "nowMs": 1_800_000_000_000i64});
        let out = verify_jwt(t256, &es256_jwk, &o256);
        assert_eq!(out["ok"], true, "{out}");
        let o384 = json!({"algorithms": ["ES384"], "issuer": "https://app.example.com", "nowMs": 1_800_000_000_000i64});
        let out = verify_jwt(t384, &es384_jwk, &o384);
        assert_eq!(out["ok"], true, "{out}");
        // Cross-curve / tamper refusal.
        assert_eq!(verify_jwt(t256, &es384_jwk, &o256)["ok"], false);
        let tampered = format!("{}x", &t256[..t256.len() - 1]);
        assert_eq!(verify_jwt(&tampered, &es256_jwk, &o256)["ok"], false);
    }

    #[cfg(feature = "experimental-pqc-rust")]
    #[test]
    fn mldsa65_and_mldsa87_tokens_verify() {
        let payload = claims_b64();
        for (alg, jwk_kty_alg) in [("ML-DSA-65", "ML-DSA-65"), ("ML-DSA-87", "ML-DSA-87")] {
            let h = b64(&format!(r#"{{"alg":"{alg}","typ":"JWT"}}"#));
            let signing = format!("{h}.{payload}");
            let seed = [9u8; 32];
            let (pk_bytes, sig_bytes) = if alg == "ML-DSA-65" {
                let (pk, sk) = sofuu_pqc::ml_dsa::keygen_from_seed(&seed);
                let sig = sofuu_pqc::ml_dsa::sign_with_rnd(&sk, signing.as_bytes(), b"", &[3u8; 32])
                    .expect("ml-dsa-65 sign");
                (sofuu_pqc::ml_dsa::PublicKey::as_bytes(&pk).to_vec(), sig.as_bytes().to_vec())
            } else {
                let (pk, sk) = sofuu_pqc::ml_dsa87::keygen_from_seed(&seed);
                let sig = sofuu_pqc::ml_dsa87::sign_with_rnd(&sk, signing.as_bytes(), b"", &[4u8; 32])
                    .expect("ml-dsa-87 sign");
                (sofuu_pqc::ml_dsa87::PublicKey::as_bytes(&pk).to_vec(), sig.as_bytes().to_vec())
            };
            let jwk = json!({
                "kty": "AKP", "alg": jwk_kty_alg, "use": "sig",
                "pub": base64url_encode(&pk_bytes)
            });
            let token = format!("{signing}.{}", base64url_encode(&sig_bytes));
            let opts = json!({"algorithms": [alg], "nowMs": 1_800_000_000_000i64});
            let out = verify_jwt(&token, &jwk, &opts);
            assert_eq!(out["ok"], true, "{alg}: {out}");
            // Wrong allowlist and tampered signature are refused.
            assert_eq!(verify_jwt(&token, &jwk, &options())["error"]["code"], "alg_not_allowed");
            let bad_sig = format!("{signing}.{}", base64url_encode(&vec![0u8; sig_bytes.len()]));
            assert_eq!(verify_jwt(&bad_sig, &jwk, &opts)["ok"], false);
        }
    }
}
