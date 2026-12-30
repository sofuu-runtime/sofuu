//! PQC LAN tunnel — native side (PQC3 of
//! `PLAN-UI-CATALOG-EXPANSION-AND-PQC-SECURITY` Part B).
//!
//! Compiled only under `--features pqc-lan`: the default binary pays
//! nothing for the crypto (the 5.9 MiB size cap has ~8 KB of headroom,
//! and the stripped PQC helper alone is ~345 KB). The JS layer
//! (`src/js/serve.js`) owns the HTTP routes (`/v1/pqc/hello`,
//! `/v1/pqc/handshake`, `/v1/pqc/echo`); this module owns the keys:
//!
//! * a persistent host identity: dual `Ed25519 + ML-DSA-65` signing key
//!   plus a static `X25519MLKEM768` hybrid key, both derived from one
//!   160-byte seed (`~/.sofuu/pqc-host-seed.hex`, 0600; override with
//!   `SOFUU_PQC_HOST_SEED_FILE`, or `SOFUU_PQC_HOST_SEED` for an explicit
//!   320-char hex seed as used in tests)
//! * handshake: client encapsulates to the hybrid key; server
//!   decapsulates, derives the session key with HKDF over the client
//!   nonce, and dual-signs the transcript — a MITM swapping the server
//!   key breaks the signature against the pinned identity key
//! * frames: ChaCha20-Poly1305 via ring with direction-tagged
//!   counter nonces and replay rejection; sessions expire after 15 min
//!
//! Plaintexts cross the JS boundary as UTF-8 strings (the tunnel frames
//! JSON-RPC text); binary payloads are out of scope for this slice.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use sofuu_ffi::bridge::{js_new_string, js_to_string, register_global_fn, JSContext, JSValue};
use sofuu_pqc::envelope::{DualPublicKey, DualSecretKey, DUAL_PK_LEN, DUAL_SIG_LEN};
use sofuu_pqc::hybrid::{
    HybridCiphertext, HybridPublicKey, HybridSecretKey, CT_LEN, PK_LEN as HYBRID_PK_LEN,
};
use sofuu_pqc::sha256::{hkdf, sha256};

use crate::rt::crypto::{base64url_decode, base64url_encode};
use crate::rt::crypto_backend::CryptoBackend;

const CTX: &[u8] = b"sofuu-lan-pqc-v1";
const SESSION_INFO: &[u8] = b"sofuu-lan-pqc-v1-session";
const SESSION_TTL_SECS: u64 = 900;
const DIR_CLIENT: u8 = 0x43; // 'C' — client -> server frames
const DIR_SERVER: u8 = 0x53; // 'S' — server -> client frames
const HOST_SEED_LEN: usize = 160; // dual seed (64) ‖ hybrid seed (96)

struct HostIdentity {
    dual: DualSecretKey,
    hybrid: HybridSecretKey,
}

struct Session {
    key: [u8; 32],
    expires: u64,
    client: bool,
    send_ctr: u64,
    recv_ctr: u64,
}

static HOST: OnceLock<Result<HostIdentity, String>> = OnceLock::new();
fn sessions() -> &'static Mutex<HashMap<String, Session>> {
    static SESSIONS: OnceLock<Mutex<HashMap<String, Session>>> = OnceLock::new();
    SESSIONS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

fn hex_decode(s: &str) -> Result<Vec<u8>, String> {
    let s = s.trim();
    if s.len() % 2 != 0 {
        return Err("odd hex length".into());
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let bytes = s.as_bytes();
    let val = |c: u8| -> Result<u8, String> {
        match c {
            b'0'..=b'9' => Ok(c - b'0'),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            b'A'..=b'F' => Ok(c - b'A' + 10),
            _ => Err("non-hex character".into()),
        }
    };
    for i in (0..bytes.len()).step_by(2) {
        out.push((val(bytes[i])? << 4) | val(bytes[i + 1])?);
    }
    Ok(out)
}

fn host_seed() -> Result<[u8; HOST_SEED_LEN], String> {
    if let Ok(hex) = std::env::var("SOFUU_PQC_HOST_SEED") {
        if let Ok(bytes) = hex_decode(hex.trim()) {
            if bytes.len() == HOST_SEED_LEN {
                let mut seed = [0u8; HOST_SEED_LEN];
                seed.copy_from_slice(&bytes);
                return Ok(seed);
            }
        }
        eprintln!(
            "[sofuu/pqc] SOFUU_PQC_HOST_SEED is not {HOST_SEED_LEN} bytes of hex; \
             falling back to the host seed file"
        );
    }
    let path = host_seed_path();
    if let Some(p) = &path {
        if let Ok(text) = std::fs::read_to_string(p) {
            if let Ok(bytes) = hex_decode(text.trim()) {
                if bytes.len() == HOST_SEED_LEN {
                    let mut seed = [0u8; HOST_SEED_LEN];
                    seed.copy_from_slice(&bytes);
                    return Ok(seed);
                }
            }
            eprintln!("[sofuu/pqc] ignoring malformed host seed file {}", p.display());
        }
    }
    let seed = fresh_host_seed(|buf| CryptoBackend::random(buf).is_ok())?;
    if let Some(p) = &path {
        let _ = write_seed_file(p, &seed);
    }
    Ok(seed)
}

/// Generate a fresh host seed from OS entropy; on failure return the hard
/// E_CRYPTO_RNG error rather than inventing a clock-derived seed.
fn fresh_host_seed(
    random: impl FnOnce(&mut [u8]) -> bool,
) -> Result<[u8; HOST_SEED_LEN], String> {
    let mut seed = [0u8; HOST_SEED_LEN];
    if !random(&mut seed) {
        return Err(
            "E_CRYPTO_RNG: OS entropy unavailable for PQC host seed"
                .to_string(),
        );
    }
    Ok(seed)
}

fn host_seed_path() -> Option<std::path::PathBuf> {
    if let Ok(f) = std::env::var("SOFUU_PQC_HOST_SEED_FILE") {
        let f = f.trim();
        if !f.is_empty() {
            return Some(std::path::PathBuf::from(f));
        }
    }
    let home = std::env::var("HOME").ok()?;
    Some(
        std::path::PathBuf::from(home)
            .join(".sofuu")
            .join("pqc-host-seed.hex"),
    )
}

fn write_seed_file(path: &std::path::Path, seed: &[u8; HOST_SEED_LEN]) -> std::io::Result<()> {
    use std::io::Write;
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
    if let Some(dir) = parent {
        std::fs::create_dir_all(dir)?;
    }
    let tmp_name = format!(
        ".{}.tmp-{}",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("pqc-seed"),
        std::process::id()
    );
    let tmp_path = match parent {
        Some(dir) => dir.join(tmp_name),
        None => std::path::PathBuf::from(tmp_name),
    };
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let _ = std::fs::remove_file(&tmp_path);
    let res = (|| -> std::io::Result<()> {
        let mut f = opts.open(&tmp_path)?;
        f.write_all(format!("{}\n", hex_encode(seed)).as_bytes())?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp_path, path)?;
        Ok(())
    })();
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    res
}

fn host_identity() -> Result<&'static HostIdentity, String> {
    HOST.get_or_init(|| {
        let seed = host_seed()?;
        let Ok(dual_seed) = seed[..64].try_into() else { return Err("dual seed slice".into()) };
        let Ok(hybrid_seed) = seed[64..].try_into() else { return Err("hybrid seed slice".into()) };
        Ok(HostIdentity {
            dual: DualSecretKey::from_seed(&dual_seed),
            hybrid: HybridSecretKey::from_seed(&hybrid_seed),
        })
    })
    .as_ref()
    .map_err(Clone::clone)
}

fn derive_session(ss: &[u8; 32], client_nonce: &[u8; 32]) -> ([u8; 32], String) {
    let mut out = [0u8; 64];
    hkdf(client_nonce, ss, SESSION_INFO, &mut out);
    let mut key = [0u8; 32];
    key.copy_from_slice(&out[..32]);
    let session_id = hex_encode(&sha256(&out[32..]));
    (key, session_id)
}

fn transcript(hybrid_pub: &[u8], ct: &[u8], client_nonce: &[u8; 32]) -> [u8; 32] {
    let mut buf = Vec::with_capacity(hybrid_pub.len() + ct.len() + 32);
    buf.extend_from_slice(hybrid_pub);
    buf.extend_from_slice(ct);
    buf.extend_from_slice(client_nonce);
    sha256(&buf)
}

fn err_json(message: &str) -> String {
    format!(
        "{{\"error\":{:?}}}",
        format!("E_PQC_HANDSHAKE: {message}")
    )
}

/// Lock the process-wide session table without ever panicking on a
/// poisoned mutex: a poisoned table becomes a structured error, not an abort.
fn lock_or_err<T>(m: &Mutex<T>) -> Result<std::sync::MutexGuard<'_, T>, String> {
    m.lock()
        .map_err(|_| "E_PQC_SESSION: session lock poisoned".to_string())
}

fn session_lock() -> Result<std::sync::MutexGuard<'static, HashMap<String, Session>>, String> {
    lock_or_err(sessions())
}

fn store_session(session_id: String, key: [u8; 32], client: bool) -> Result<(), String> {
    let expires = unix_now() + SESSION_TTL_SECS;
    let mut map = session_lock()?;
    map.retain(|_, s| s.expires > unix_now());
    map.insert(
        session_id,
        Session {
            key,
            expires,
            client,
            // Counters start at 1 so recv_ctr = 0 unambiguously means
            // "nothing received yet" (a replayed first frame has ctr 1,
            // which the strictly-increasing check then rejects).
            send_ctr: 1,
            recv_ctr: 0,
        },
    );
    Ok(())
}

fn with_session<T>(
    session_id: &str,
    f: impl FnOnce(&mut Session) -> Result<T, String>,
) -> Result<T, String> {
    let mut map = session_lock()?;
    let now = unix_now();
    match map.get_mut(session_id) {
        None => Err("unknown session".into()),
        Some(s) if s.expires <= now => {
            map.remove(session_id);
            Err("session expired".into())
        }
        Some(s) => f(s),
    }
}

fn frame_nonce(dir: u8, ctr: u64) -> [u8; 12] {
    let mut nonce = [0u8; 12];
    nonce[0] = dir;
    nonce[1..9].copy_from_slice(&ctr.to_be_bytes());
    nonce
}

fn seal_frame(session_id: &str, plaintext: &[u8], aad: &[u8]) -> Result<String, String> {
    let frame = with_session(session_id, |s| {
        let dir = if s.client { DIR_CLIENT } else { DIR_SERVER };
        let ctr = s.send_ctr;
        s.send_ctr = s.send_ctr.checked_add(1).ok_or("frame counter exhausted")?;
        let nonce = frame_nonce(dir, ctr);
        let ct = CryptoBackend::seal_chacha20(&s.key, nonce, aad, plaintext)
            .ok_or("frame encryption failed")?;
        let mut frame = Vec::with_capacity(8 + ct.len());
        frame.extend_from_slice(&ctr.to_be_bytes());
        frame.extend_from_slice(&ct);
        Ok(frame)
    })?;
    Ok(base64url_encode(&frame))
}

fn open_frame(session_id: &str, frame_b64: &str, aad: &[u8]) -> Result<Vec<u8>, String> {
    let frame = base64url_decode(frame_b64.trim()).map_err(|e| format!("frame decode: {e:?}"))?;
    if frame.len() < 8 + 16 {
        return Err("frame too short".into());
    }
    let Ok(ctr) = frame[..8].try_into().map(u64::from_be_bytes) else { return Err("counter slice".into()) };
    with_session(session_id, |s| {
        if ctr <= s.recv_ctr {
            return Err("replayed frame".into());
        }
        let dir = if s.client { DIR_SERVER } else { DIR_CLIENT };
        let nonce = frame_nonce(dir, ctr);
        let pt = CryptoBackend::open_chacha20(&s.key, nonce, aad, &frame[8..])
            .ok_or_else(|| "authentication failed".to_string())?;
        s.recv_ctr = ctr;
        Ok(pt)
    })
}

fn arg_string(
    ctx: *mut JSContext,
    argc: std::os::raw::c_int,
    argv: *const sofuu_ffi::qjs::JSValueConst,
    i: i32,
) -> Result<String, &'static str> {
    if i < 0 || i >= argc || argv.is_null() {
        return Err("E_INVALID_ARG: missing required argument");
    }
    // SAFETY: `0 <= i < argc` and `argv` is non-null.
    unsafe { js_to_string(ctx, *argv.add(i as usize)) }
        .ok_or("E_INVALID_ARG: argument must be a string")
}

unsafe extern "C" fn js_server_hello(
    ctx: *mut JSContext,
    _this: sofuu_ffi::qjs::JSValueConst,
    _argc: std::os::raw::c_int,
    _argv: *const sofuu_ffi::qjs::JSValueConst,
) -> JSValue {
    let reply = match host_identity() {
        Ok(host) => format!(
            "{{\"hybrid_pub\":{:?},\"identity_pub\":{:?},\"params\":\"x25519mlkem768+ml-dsa-65\"}}",
            hex_encode(&host.hybrid.public_key().to_bytes()),
            hex_encode(&host.dual.public_key().to_bytes()),
        ),
        Err(e) => err_json(&e),
    };
    js_new_string(ctx, &reply)
}

unsafe extern "C" fn js_handshake(
    ctx: *mut JSContext,
    _this: sofuu_ffi::qjs::JSValueConst,
    argc: std::os::raw::c_int,
    argv: *const sofuu_ffi::qjs::JSValueConst,
) -> JSValue {
    let reply = match (arg_string(ctx, argc, argv, 0), arg_string(ctx, argc, argv, 1)) {
        (Ok(ct), Ok(nonce)) => match handshake_inner(&ct, &nonce) {
            Ok(v) => v,
            Err(e) => err_json(&e),
        },
        (Err(e), _) | (_, Err(e)) => err_json(e),
    };
    js_new_string(ctx, &reply)
}

fn handshake_inner(ct_hex: &str, nonce_hex: &str) -> Result<String, String> {
    let ct_bytes = hex_decode(ct_hex)?;
    if ct_bytes.len() != CT_LEN {
        return Err(format!(
            "hybrid ciphertext must be {CT_LEN} bytes, got {}",
            ct_bytes.len()
        ));
    }
    let nonce_bytes = hex_decode(nonce_hex)?;
    if nonce_bytes.len() != 32 {
        return Err("client nonce must be 32 bytes".into());
    }
    let mut nonce = [0u8; 32];
    nonce.copy_from_slice(&nonce_bytes);
    let host = host_identity()?;
    let ct = HybridCiphertext::from_bytes(
        ct_bytes.as_slice().try_into().map_err(|_| "ct length checked".to_string())?,
    );
    let ss = host
        .hybrid
        .decapsulate(&ct)
        .map_err(|_| "decapsulation failed".to_string())?;
    let (key, session_id) = derive_session(ss.as_bytes(), &nonce);
    let hybrid_pub = host.hybrid.public_key().to_bytes();
    let tr = transcript(&hybrid_pub, &ct_bytes, &nonce);
    let sig = host
        .dual
        .sign(&tr, CTX)
        .map_err(|_| "identity signing failed".to_string())?;
    let sig_bytes = sig.to_bytes();
    store_session(session_id.clone(), key, false)?;
    Ok(format!(
        "{{\"session_id\":{:?},\"sig_ed\":{:?},\"sig_ml\":{:?},\"expires_at\":{}}}",
        session_id,
        hex_encode(&sig_bytes[..64]),
        hex_encode(&sig_bytes[64..]),
        unix_now() + SESSION_TTL_SECS,
    ))
}

unsafe extern "C" fn js_client_hello(
    ctx: *mut JSContext,
    _this: sofuu_ffi::qjs::JSValueConst,
    argc: std::os::raw::c_int,
    argv: *const sofuu_ffi::qjs::JSValueConst,
) -> JSValue {
    let reply = match arg_string(ctx, argc, argv, 0) {
        Ok(pk) => match client_hello_inner(&pk) {
            Ok(v) => v,
            Err(e) => err_json(&e),
        },
        Err(e) => err_json(e),
    };
    js_new_string(ctx, &reply)
}

fn client_hello_inner(server_hybrid_pub_hex: &str) -> Result<String, String> {
    let pk_bytes = hex_decode(server_hybrid_pub_hex)?;
    if pk_bytes.len() != HYBRID_PK_LEN {
        return Err(format!(
            "server hybrid public key must be {HYBRID_PK_LEN} bytes, got {}",
            pk_bytes.len()
        ));
    }
    let Ok(pk_arr) = pk_bytes.as_slice().try_into() else { return Err("bad public key length".into()) };
    let pk = HybridPublicKey::from_bytes(pk_arr)
        .map_err(|_| "malformed server hybrid public key".to_string())?;
    let (ct, ss) = pk
        .encapsulate_random()
        .map_err(|_| "encapsulation failed".to_string())?;
    let mut nonce = [0u8; 32];
    CryptoBackend::random(&mut nonce).map_err(|_| {
        "E_CRYPTO_RNG: OS entropy unavailable for client nonce".to_string()
    })?;
    let (key, session_id) = derive_session(ss.as_bytes(), &nonce);
    store_session(session_id.clone(), key, true)?;
    Ok(format!(
        "{{\"ct\":{:?},\"nonce\":{:?},\"session_id\":{:?}}}",
        hex_encode(&ct.to_bytes()),
        hex_encode(&nonce),
        session_id,
    ))
}

unsafe extern "C" fn js_verify_identity(
    ctx: *mut JSContext,
    _this: sofuu_ffi::qjs::JSValueConst,
    argc: std::os::raw::c_int,
    argv: *const sofuu_ffi::qjs::JSValueConst,
) -> JSValue {
    let (Ok(a0), Ok(a1), Ok(a2), Ok(a3), Ok(a4), Ok(a5)) = (
        arg_string(ctx, argc, argv, 0),
        arg_string(ctx, argc, argv, 1),
        arg_string(ctx, argc, argv, 2),
        arg_string(ctx, argc, argv, 3),
        arg_string(ctx, argc, argv, 4),
        arg_string(ctx, argc, argv, 5),
    ) else {
        return js_new_string(ctx, "false");
    };
    let ok = verify_identity_inner(&a0, &a1, &a2, &a3, &a4, &a5);
    js_new_string(ctx, if ok { "true" } else { "false" })
}

fn verify_identity_inner(
    identity_pub_hex: &str,
    server_hybrid_pub_hex: &str,
    ct_hex: &str,
    nonce_hex: &str,
    sig_ed_hex: &str,
    sig_ml_hex: &str,
) -> bool {
    let (Ok(pk_bytes), Ok(hybrid_bytes), Ok(ct_bytes), Ok(nonce_bytes), Ok(ed), Ok(ml)) = (
        hex_decode(identity_pub_hex),
        hex_decode(server_hybrid_pub_hex),
        hex_decode(ct_hex),
        hex_decode(nonce_hex),
        hex_decode(sig_ed_hex),
        hex_decode(sig_ml_hex),
    ) else {
        return false;
    };
    if pk_bytes.len() != DUAL_PK_LEN || nonce_bytes.len() != 32 || ed.len() != 64 {
        return false;
    }
    let Ok(pk_arr) = pk_bytes.as_slice().try_into() else { return false };
    let Ok(pk) = DualPublicKey::from_bytes(pk_arr) else {
        return false;
    };
    let mut sig_bytes = Vec::with_capacity(ed.len() + ml.len());
    sig_bytes.extend_from_slice(&ed);
    sig_bytes.extend_from_slice(&ml);
    if sig_bytes.len() != DUAL_SIG_LEN {
        return false;
    }
    let Ok(sig_arr) = sig_bytes.as_slice().try_into() else { return false };
    let Ok(sig) = sofuu_pqc::envelope::DualSignature::from_bytes(sig_arr,
    ) else {
        return false;
    };
    let mut nonce = [0u8; 32];
    nonce.copy_from_slice(&nonce_bytes);
    let tr = transcript(&hybrid_bytes, &ct_bytes, &nonce);
    pk.verify(&tr, CTX, &sig)
}

unsafe extern "C" fn js_seal(
    ctx: *mut JSContext,
    _this: sofuu_ffi::qjs::JSValueConst,
    argc: std::os::raw::c_int,
    argv: *const sofuu_ffi::qjs::JSValueConst,
) -> JSValue {
    let reply = match (
        arg_string(ctx, argc, argv, 0),
        arg_string(ctx, argc, argv, 1),
        arg_string(ctx, argc, argv, 2),
    ) {
        (Ok(sid), Ok(pt), Ok(aad)) => match seal_frame(&sid, pt.as_bytes(), aad.as_bytes()) {
            Ok(v) => v,
            Err(e) => err_json(&e),
        },
        (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => err_json(e),
    };
    js_new_string(ctx, &reply)
}

unsafe extern "C" fn js_open(
    ctx: *mut JSContext,
    _this: sofuu_ffi::qjs::JSValueConst,
    argc: std::os::raw::c_int,
    argv: *const sofuu_ffi::qjs::JSValueConst,
) -> JSValue {
    let reply = match (
        arg_string(ctx, argc, argv, 0),
        arg_string(ctx, argc, argv, 1),
        arg_string(ctx, argc, argv, 2),
    ) {
        (Ok(sid), Ok(frame), Ok(aad)) => match open_frame(&sid, &frame, aad.as_bytes()) {
            Ok(pt) => match String::from_utf8(pt) {
                Ok(text) => format!("{{\"text\":{:?}}}", text),
                Err(_) => err_json("plaintext is not valid UTF-8"),
            },
            Err(e) => err_json(&e),
        },
        (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => err_json(e),
    };
    js_new_string(ctx, &reply)
}

/// Register the `__sofuu_pqc_*` globals (called from `mod_ui_register`
/// under `#[cfg(feature = "pqc-lan")]`).
pub unsafe fn register(ctx: *mut JSContext) {
    register_global_fn(ctx, "__sofuu_pqc_server_hello", js_server_hello);
    register_global_fn(ctx, "__sofuu_pqc_handshake", js_handshake);
    register_global_fn(ctx, "__sofuu_pqc_client_hello", js_client_hello);
    register_global_fn(ctx, "__sofuu_pqc_verify_identity", js_verify_identity);
    register_global_fn(ctx, "__sofuu_pqc_seal", js_seal);
    register_global_fn(ctx, "__sofuu_pqc_open", js_open);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn pqc_lan_poisoned_session_lock_returns_structured_json_error() {
        let m = Arc::new(Mutex::new(0u8));
        let m2 = Arc::clone(&m);
        let _ = std::thread::spawn(move || {
            let _held = m2.lock().expect("fresh lock");
            panic!("poison the lock on purpose");
        })
        .join();
        assert!(m.is_poisoned());
        let err = lock_or_err(&m)
            .err()
            .expect("a poisoned lock must be a structured error, not a panic");
        assert!(err.contains("E_PQC_SESSION"), "{err}");
        let json = err_json(&err);
        let v: serde_json::Value = serde_json::from_str(&json).expect("structured JSON error");
        assert!(v["error"]
            .as_str()
            .is_some_and(|s| s.contains("E_PQC_SESSION")));
    }

    #[test]
    fn pqc_lan_fresh_seed_fails_closed_with_e_crypto_rng() {
        let err = fresh_host_seed(|_| false).expect_err("entropy failure must be fatal");
        assert!(err.contains("E_CRYPTO_RNG"), "{err}");
        let got = fresh_host_seed(|buf| {
            buf.fill(0x5a);
            true
        })
        .expect("seed");
        assert_eq!(got, [0x5a; HOST_SEED_LEN]);
    }

    #[test]
    fn pqc_lan_host_seed_reads_hex_override() {
        let hex = "ab".repeat(HOST_SEED_LEN);
        std::env::set_var("SOFUU_PQC_HOST_SEED", &hex);
        let got = host_seed().expect("explicit hex seed must be accepted");
        std::env::remove_var("SOFUU_PQC_HOST_SEED");
        assert_eq!(got, [0xab; HOST_SEED_LEN]);
    }

    #[cfg(unix)]
    #[test]
    fn write_seed_file_creates_mode_0600_atomically() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("sofuu-pqc-seed-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("pqc-host-seed.hex");
        let seed = [0x42u8; HOST_SEED_LEN];
        write_seed_file(&path, &seed).expect("write_seed_file");
        let mode = std::fs::metadata(&path).expect("meta").permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "seed file must be mode 0600, got {mode:o}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
