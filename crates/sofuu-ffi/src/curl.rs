// sofuu-ffi — libcurl bindings (PLAN-RUST-MIGRATION M4: HTTP client).
//
// The fetch() port (rt/http_client.rs) drives the system libcurl the same
// way the retired src/http/client.c did: one CURLM multi handle bridged to
// the libuv loop via CURLMOPT_SOCKETFUNCTION/CURLMOPT_TIMERFUNCTION.
// Option/constant values are the stable public curl ABI (curl.h, 8.x).
// curl_easy_setopt/getinfo/multi_setopt are variadic — the extern decls
// below are callable with the exact C vararg types (c_long for the LONG
// options, pointers for STRING/OBJECT/CB ones).

use std::ffi::{c_char, CString};
use std::os::raw::{c_int, c_long, c_void};

pub const CURLE_OK: c_int = 0;
pub const CURLMSG_DONE: c_int = 1;
pub const CURLM_OK: c_int = 0;

pub const CURL_GLOBAL_ALL: c_long = 3;

pub const CURL_CSELECT_IN: c_int = 0x01;
pub const CURL_CSELECT_OUT: c_int = 0x02;

pub const CURL_POLL_NONE: c_int = 0;
pub const CURL_POLL_IN: c_int = 1;
pub const CURL_POLL_OUT: c_int = 2;
pub const CURL_POLL_INOUT: c_int = 3;
pub const CURL_POLL_REMOVE: c_int = 4; // verified multi.h:287-291

/// curl_socket_t {-1} — pass to socket_action to run the internal timeout.
pub const CURL_SOCKET_TIMEOUT: c_int = -1;

// ── option ids (curl.h CURLoption / CURLINFO) ────────────────────────
pub const CURLOPT_WRITEDATA: c_int = 10001;
pub const CURLOPT_URL: c_int = 10002;
pub const CURLOPT_TIMEOUT: c_int = 13;
pub const CURLOPT_HTTPHEADER: c_int = 10023;
// Pinned DNS result (curl.h SLISTPOINT(10000)+203): one "host:port:ip" entry
// per host, used by http_client for post-DNS policy validation.
pub const CURLOPT_RESOLVE: c_int = 10203;
pub const CURLOPT_SSL_EC_CURVES: c_int = 10298;
pub const CURLOPT_SSLVERSION: c_int = 32;
pub const CURLOPT_SSL_SESSIONID_CACHE: c_int = 150;
pub const CURL_SSLVERSION_TLSV1_3: c_long = 7;
pub const CURLOPT_FRESH_CONNECT: c_int = 74;
pub const CURLOPT_FORBID_REUSE: c_int = 75;
pub const CURLOPT_HEADERDATA: c_int = 10029;
pub const CURLOPT_CUSTOMREQUEST: c_int = 10036;
pub const CURLOPT_FOLLOWLOCATION: c_long = 52;
pub const CURLOPT_WRITEFUNCTION: c_int = 20011;
pub const CURLOPT_HEADERFUNCTION: c_int = 20079;
pub const CURLOPT_PRIVATE: c_int = 10103;
pub const CURLOPT_COPYPOSTFIELDS: c_int = 10165;
pub const CURLOPT_USERAGENT: c_int = 10018;
pub const CURLOPT_FAILONERROR: c_long = 45;
// M8 (AI module): verified curl.h — POSTFIELDS=OBJECTPOINT(10000)+15,
// POSTFIELDSIZE=LONG(0)+60, SSL_VERIFYPEER=64, MAXFILESIZE=114,
// TIMEOUT_MS=155.
pub const CURLOPT_POSTFIELDS: c_int = 10015;
pub const CURLOPT_POSTFIELDSIZE: c_int = 60;
pub const CURLOPT_SSL_VERIFYPEER: c_int = 64;
// Trust-anchor locations (curl.h STRINGPOINT 65/97). The Android static
// build pins CURL_CA_BUNDLE/CURL_CA_PATH to "none" and its OpenSSL
// OPENSSLDIR points into the host build tree, so the runtime must supply
// a store at handle-init time or every https:// request fails
// CURLE_PEER_FAILED_VERIFICATION.
pub const CURLOPT_CAINFO: c_int = 10065;
pub const CURLOPT_CAPATH: c_int = 10097;
pub const CURLOPT_MAXFILESIZE: c_int = 114;
pub const CURLOPT_TIMEOUT_MS: c_int = 155;
// Patience guard (curl.h: CONNECTTIMEOUT=LONG+78) + the timeout result
// code (curlcode.h). Silence AFTER connect is policed by the app-level
// stall watchdog in rt/ai.rs, not by curl options.
pub const CURLOPT_CONNECTTIMEOUT: c_int = 78;
// P3 (AUDIT-2026-09-07): fetch stall detection + thread-safe DNS — values
// verified against the macOS SDK curl.h (LOW_SPEED_LIMIT=LONG+19,
// LOW_SPEED_TIME=LONG+20, NOSIGNAL=LONG+99, CONNECTTIMEOUT_MS=LONG+156).
pub const CURLOPT_CONNECTTIMEOUT_MS: c_int = 156;
pub const CURLOPT_LOW_SPEED_LIMIT: c_int = 19;
pub const CURLOPT_LOW_SPEED_TIME: c_int = 20;
pub const CURLOPT_NOSIGNAL: c_int = 99;
pub const CURLE_OPERATION_TIMEDOUT: c_int = 28;
// Redirect hardening (curl.h): only http/https on redirect, cap hops,
// never forward Authorization cross-host.
pub const CURLOPT_REDIR_PROTOCOLS: c_int = 182;
/* proc-7 (AUDIT-2026-09-07): the same lock for the FIRST request — without
 * it a non-https URL accepted before any redirect could serve attacker
 * bytes (the redirect lock never gets a chance to apply). */
pub const CURLOPT_PROTOCOLS: c_int = 181;
pub const CURLOPT_MAXREDIRS: c_int = 68;
pub const CURLOPT_UNRESTRICTED_AUTH: c_int = 105;
pub const CURLPROTO_HTTP: c_long = 1;
pub const CURLPROTO_HTTPS: c_long = 2;
// net-4 (AUDIT-2026-09-07) wire-level address guard — verified with a
// compiled probe against this SDK (curl.h): OPENSOCKETFUNCTION is
// CURLOPTTYPE_FUNCTIONPOINT(20000)+163 = 20163 (NOT 20140); OPENSOCKETDATA
// is OBJECTPOINT(10000)+164. Returning CURL_SOCKET_BAD aborts the
// connection with CURLE_COULDNT_CONNECT — libcurl's documented mechanism
// for IP address block-listing.
pub const CURLOPT_OPENSOCKETFUNCTION: c_int = 20163;
pub const CURLOPT_OPENSOCKETDATA: c_int = 10164;
pub const CURL_SOCKET_BAD: c_int = -1;
pub const CURLSOCKTYPE_IPCXN: c_int = 0;
pub const CURLE_COULDNT_CONNECT: c_int = 7;

pub const CURLINFO_EFFECTIVE_URL: c_int = 0x100001; /* STRING + 1 */
pub const CURLINFO_RESPONSE_CODE: c_int = 0x200002; /* LONG + 2 */
pub const CURLINFO_PRIVATE: c_int = 0x100015;       /* STRING + 21 (verified curl.h) */

pub type Curl = c_void;
pub type CurlM = c_void;
// M2: opaque libcurl mime types (multipart bodies for audio upload).
pub type CurlMime = c_void;
pub type CurlMimePart = c_void;
// CURLOPT_MIMEPOST = OBJECTPOINT(10000) + 269 (verified curl.h).
pub const CURLOPT_MIMEPOST: c_int = 10269;

/// `struct curl_slist` — opaque linked list of "K: V" header strings.
#[repr(C)]
pub struct CurlSlist {
    _opaque: [u8; 0],
}

/// `CURLMsg` — { CURLMSG msg; CURL *easy_handle; union { CURLcode result;
/// void *ptr; } data; } (24 bytes on 64-bit — msg + 4 pad + handle +
/// 8-byte union; the mirror reads `result` in place of the union and keeps
/// the C ABI layout via repr(C) padding).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CurlMsg {
    pub msg: c_int,
    pub easy_handle: *mut Curl,
    pub result: c_int,
}

/// CURLOPT_WRITEFUNCTION / CURLOPT_HEADERFUNCTION signature.
pub type CurlWriteCallback = unsafe extern "C" fn(*mut c_void, usize, usize, *mut c_void) -> usize;

/// `struct curl_sockaddr` (curl.h:416) — the address libcurl proposes to
/// connect to, handed to CURLOPT_OPENSOCKETFUNCTION. The trailing `addr`
/// member is `struct sockaddr` (16 bytes) in the public struct, but libcurl
/// passes a larger internal `Curl_sockaddr_ex` and the man contract lets the
/// callback read `addrlen` bytes at `addr` — sockaddr_in6 needs 28. The
/// mirror therefore over-allocates the tail and all reads go through
/// `addrlen`-checked slices, never a deref of a C `sockaddr_in*` type.
#[repr(C)]
pub struct CurlSockaddr {
    pub family: c_int,
    pub socktype: c_int,
    pub protocol: c_int,
    pub addrlen: c_int, /* unsigned int in C — read as i32, values are tiny */
    pub addr: [u8; 128], /* over-sized tail: matches Curl_sockaddr_ex usage */
}

/// CURLOPT_OPENSOCKETFUNCTION signature:
/// curl_socket_t (*)(void *clientp, curlsocktype purpose, struct curl_sockaddr *address)
pub type CurlOpenSocketCallback =
    unsafe extern "C" fn(*mut c_void, c_int, *mut CurlSockaddr) -> c_int;

/// CURLMOPT_SOCKETFUNCTION signature:
/// int (*)(CURL *easy, curl_socket_t s, int action, void *userp, void *socketp)
pub type CurlSocketCallback = unsafe extern "C" fn(
    *mut Curl,
    c_int,
    c_int,
    *mut c_void,
    *mut c_void,
) -> c_int;

/// CURLMOPT_TIMERFUNCTION signature: int (*)(CURLM*, long timeout_ms, void*)
pub type CurlTimerCallback = unsafe extern "C" fn(*mut CurlM, c_long, *mut c_void) -> c_int;

#[repr(C)]
pub struct CurlVersionInfoPrefix {
    pub age: c_int,
    pub version: *const c_char,
    pub version_num: std::os::raw::c_uint,
    pub host: *const c_char,
    pub features: c_int,
    pub ssl_version: *const c_char,
}

extern "C" {
    pub fn curl_version_info(age: c_int) -> *mut CurlVersionInfoPrefix;
    pub fn curl_global_init(flags: c_long) -> c_int;
    // Bound through the wrapper below, so every handle inherits the
    // runtime-supplied trust store (see apply_ca_defaults).
    #[link_name = "curl_easy_init"]
    pub fn curl_easy_init_raw() -> *mut Curl;
    pub fn curl_easy_cleanup(curl: *mut Curl);
    pub fn curl_easy_strerror(code: c_int) -> *const c_char;
    pub fn curl_slist_append(list: *mut CurlSlist, s: *const c_char) -> *mut CurlSlist;
    pub fn curl_slist_free_all(list: *mut CurlSlist);
    pub fn curl_multi_init() -> *mut CurlM;
    pub fn curl_multi_cleanup(multi: *mut CurlM) -> c_int;
    pub fn curl_multi_add_handle(multi: *mut CurlM, easy: *mut Curl) -> c_int;
    pub fn curl_multi_remove_handle(multi: *mut CurlM, easy: *mut Curl) -> c_int;
    pub fn curl_multi_info_read(multi: *mut CurlM, msgs_in_queue: *mut c_int) -> *mut CurlMsg;
    pub fn curl_multi_socket_action(
        multi: *mut CurlM,
        s: c_int,
        ev_bitmask: c_int,
        running_handles: *mut c_int,
    ) -> c_int;
    pub fn curl_multi_assign(multi: *mut CurlM, sockfd: c_int, sockp: *mut c_void) -> c_int;
    pub fn curl_multi_strerror(code: c_int) -> *const c_char;
    // variadic option setters — call with the option's exact C vararg type.
    pub fn curl_easy_setopt(curl: *mut Curl, option: c_int, ...) -> c_int;
    pub fn curl_easy_getinfo(curl: *mut Curl, info: c_int, ...) -> c_int;
    pub fn curl_easy_perform(curl: *mut Curl) -> c_int;
    pub fn curl_multi_setopt(multi: *mut CurlM, option: c_int, ...) -> c_int;
    // M2: mime API for multipart/form-data (audio transcription upload).
    // curl_mime_data copies the payload; the req Box still owns the bytes.
    pub fn curl_mime_init(easy: *mut Curl) -> *mut CurlMime;
    pub fn curl_mime_free(mime: *mut CurlMime);
    pub fn curl_mime_addpart(mime: *mut CurlMime) -> *mut CurlMimePart;
    pub fn curl_mime_name(part: *mut CurlMimePart, name: *const c_char) -> c_int;
    pub fn curl_mime_filename(part: *mut CurlMimePart, filename: *const c_char) -> c_int;
    pub fn curl_mime_type(part: *mut CurlMimePart, mimetype: *const c_char) -> c_int;
    pub fn curl_mime_data(part: *mut CurlMimePart, data: *const c_char, datasize: usize) -> c_int;
}

/// Process-wide libcurl initialization, exactly once.
///
/// `curl_global_init` is not cheap: it loads the TLS backend and the trust
/// store (2.7-4.6 ms measured on macOS). It used to run at engine boot, so
/// every `sofuu eval`/`run` paid for HTTP it might never use. Every easy
/// handle is built here, which covers all three callers (fetch, providers,
/// npm) and makes the cost land on the first request instead.
static GLOBAL_INIT: std::sync::Once = std::sync::Once::new();

pub fn ensure_global_init() {
    GLOBAL_INIT.call_once(|| {
        // SAFETY: plain C call, once per process, before any easy handle.
        unsafe { curl_global_init(CURL_GLOBAL_ALL) };
    });
}

/// Initialize an easy handle, applying the process trust store.
///
/// curl 8.6 consults `CURL_CA_BUNDLE`/`CURL_CA_PATH` only as *compile-time*
/// macros, and the Android static build sets both to "none" (OpenSSL's
/// baked-in OPENSSLDIR is a host path that does not exist on device). No
/// handle-level CA option is set anywhere else, so without this every
/// https:// request fails CURLE_PEER_FAILED_VERIFICATION.
///
/// The host supplies the store before the runtime boots:
///   SOFUU_CA_BUNDLE=/path/to/cacert.pem   (preferred — a PEM bundle)
///   SOFUU_CA_PATH=/path/to/hashed/certs   (fallback — OpenSSL hash dir)
/// Unset on hosts whose curl already has a working default (macOS).
pub fn curl_easy_init() -> *mut Curl {
    ensure_global_init();
    // SAFETY: plain C call; callers already null-check the result.
    let easy = unsafe { curl_easy_init_raw() };
    if !easy.is_null() {
        apply_ca_defaults(easy);
    }
    easy
}

fn apply_ca_defaults(easy: *mut Curl) {
    // The option copies the string, so the CString only needs to outlive
    // the setopt call.
    if let Some(path) = env_nonempty("SOFUU_CA_BUNDLE").or_else(|| env_nonempty("SSL_CERT_FILE")) {
        if let Ok(c) = CString::new(path) {
            // SAFETY: valid handle; CAINFO is an OBJECTPOINT (char *).
            unsafe {
                curl_easy_setopt(easy, CURLOPT_CAINFO, c.as_ptr());
            }
            return;
        }
    }
    if let Some(path) = env_nonempty("SOFUU_CA_PATH").or_else(|| env_nonempty("SSL_CERT_DIR")) {
        if let Ok(c) = CString::new(path) {
            // SAFETY: valid handle; CAPATH is an OBJECTPOINT (char *).
            unsafe {
                curl_easy_setopt(easy, CURLOPT_CAPATH, c.as_ptr());
            }
            return;
        }
    }

    // On Linux, static builds (e.g. musl) have no baked-in dynamic CA store.
    // Auto-probe standard distribution certificate locations so HTTPS works out of the box.
    #[cfg(target_os = "linux")]
    {
        const PROBE_PATHS: &[&str] = &[
            "/etc/ssl/certs/ca-certificates.crt",                // Debian, Ubuntu, Alpine, Arch, Gentoo
            "/etc/pki/tls/certs/ca-bundle.crt",                  // Fedora, RHEL, CentOS, Amazon Linux
            "/etc/ssl/ca-bundle.pem",                            // openSUSE, SUSE
            "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem", // RHEL/CentOS modern ca-trust
            "/etc/ssl/cert.pem",                                 // Alpine / BSD fallback
        ];
        for probe in PROBE_PATHS {
            if std::path::Path::new(probe).exists() {
                if let Ok(c) = CString::new(*probe) {
                    unsafe {
                        curl_easy_setopt(easy, CURLOPT_CAINFO, c.as_ptr());
                    }
                    return;
                }
            }
        }
        const PROBE_DIRS: &[&str] = &[
            "/etc/ssl/certs",
            "/etc/pki/tls/certs",
        ];
        for dir in PROBE_DIRS {
            if std::path::Path::new(dir).is_dir() {
                if let Ok(c) = CString::new(*dir) {
                    unsafe {
                        curl_easy_setopt(easy, CURLOPT_CAPATH, c.as_ptr());
                    }
                    return;
                }
            }
        }
    }
}

fn env_nonempty(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|v| !v.is_empty())
}

/// Active libcurl/TLS backend summary for sofuu doctor and PQC policy.
#[derive(Clone, Debug)]
pub struct CurlTlsPosture {
    pub version: String,
    pub ssl_version: String,
    pub x25519mlkem768: bool,
}

fn cstr_or_empty(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    // SAFETY: libcurl version strings are static NUL-terminated C strings.
    unsafe { std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned() }
}

/// Parse the SSL backend string and report whether it is a TLS library version
/// known to offer the X25519MLKEM768 hybrid group (OpenSSL >= 3.5). This is a
/// posture signal, not a wire probe: OpenSSL 3.5/3.6/4.x advertise the group
/// by default, while SecureTransport/LibreSSL and older OpenSSL do not.
pub fn tls_posture() -> CurlTlsPosture {
    // CURLVERSION_FIRST (0) returns the stable prefix through ssl_version.
    let info = unsafe { curl_version_info(0) };
    if info.is_null() {
        return CurlTlsPosture {
            version: String::new(),
            ssl_version: String::new(),
            x25519mlkem768: false,
        };
    }
    let vi = unsafe { &*info };
    let version = cstr_or_empty(vi.version);
    let ssl_version = cstr_or_empty(vi.ssl_version);
    CurlTlsPosture {
        version,
        x25519mlkem768: ssl_supports_x25519mlkem768(&ssl_version),
        ssl_version,
    }
}

pub fn ssl_supports_x25519mlkem768(ssl_version: &str) -> bool {
    let Some(pos) = ssl_version.find("OpenSSL/") else {
        return false;
    };
    let rest = &ssl_version[pos + "OpenSSL/".len()..];
    let mut nums = rest.split(|c: char| !c.is_ascii_digit());
    let major = nums.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
    let minor = nums.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
    major > 3 || (major == 3 && minor >= 5)
}

#[cfg(test)]
mod tests {
    use super::CurlMsg;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn curl_msg_matches_platform_c_abi_layout() {
        let ptr_size = size_of::<*mut super::Curl>();
        assert_eq!(offset_of!(CurlMsg, msg), 0);
        assert_eq!(offset_of!(CurlMsg, easy_handle), ptr_size);
        assert_eq!(offset_of!(CurlMsg, result), ptr_size * 2);
        assert_eq!(align_of::<CurlMsg>(), align_of::<*mut super::Curl>());
    }
}
