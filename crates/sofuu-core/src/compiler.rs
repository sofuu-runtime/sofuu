//! `sofuu compile` — turn an entry script into a standalone executable.
//!
//! The output is the running `sofuu` binary with an append-only payload and a
//! fixed 32-byte trailer. No external compiler, linker or archive tool is
//! involved: the payload is the entry's ESM graph bundled to one source, that
//! source compiled to QuickJS bytecode, and optionally a `.qtsq` brain.
//!
//! ```text
//! +------------------------------------------------+
//! | base `sofuu` executable (unchanged bytes)      |
//! +------------------------------------------------+
//! | payload container (header + name + bc + brain) |
//! +------------------------------------------------+
//! | 32-byte trailer (magic, version, flags, len,   |
//! |                  CRC32 of the payload)         |
//! +------------------------------------------------+
//! ```
//!
//! Two properties drive the design:
//!
//! * **Recompiling cannot nest payloads.** The base is whatever the running
//!   executable is *minus* an existing trailer, so `sofuu compile` run by a
//!   compiled agent produces the same artifact as running it by a plain CLI.
//! * **A broken payload is loud, never silent.** A trailer that proves a
//!   payload exists but whose CRC or container does not check out is an
//!   error: falling back to the CLI would run the wrong program.
//!
//! Bytecode is tied to the QuickJS build that produced it (atoms are interned
//! per build). That is safe here because the payload always sits on a copy of
//! the very binary that compiled it — the artifact is as portable as the
//! binary it carries, and no further.

use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use sofuu_ffi::qjs;

use crate::compiler_strict::{self, Audit, Budget, Capability, ManifestSpec};

/// `SOFUU_BIN_V1` — exactly 12 bytes, so the trailer starts on a word
/// boundary. (The spec writes the magic with a trailing `\0` and calls it 12
/// bytes; `SOFUU_BIN_V1` is already 12, so the NUL is dropped rather than
/// making the trailer 33 bytes and breaking the fixed-width offsets.)
pub const TRAILER_MAGIC: &[u8; 12] = b"SOFUU_BIN_V1";
/// The trailer is a fixed 32 bytes, appended last, so boot is one seek.
pub const TRAILER_LEN: usize = 32;
/// Version of the trailer LAYOUT. A future layout change must bump it: an old
/// runtime reading a new artifact must refuse rather than guess.
pub const TRAILER_VERSION: u16 = 1;

/// Marker at the start of the payload body (behind the trailer).
const PAYLOAD_MAGIC: &[u8; 8] = b"SOFUUPK1";
/// v2 adds the build manifest after the brain; v1 stays readable so artifacts
/// produced by older binaries still boot on this runtime.
const PAYLOAD_VERSION: u16 = 2;
const PAYLOAD_VERSION_V1: u16 = 1;
/// v1: magic(8) ver(2) flags(2) bc_len(4) brain_len(4) brain_dim(4) name_len(2) rsv(2)
const PAYLOAD_HEADER_LEN_V1: usize = 28;
/// v2 adds manifest_len(4) before the name.
const PAYLOAD_HEADER_LEN: usize = 32;

const FLAG_BC_GZIPPED: u16 = 1 << 0;
/// Trailer flag: an optional SOFUUSIG signature block sits between the
/// payload and the trailer (M3.5, Ed25519 + ML-DSA dual envelope).
const TRAILER_FLAG_PQC_SIGNED: u16 = 1 << 0;
/// Magic of the optional payload-signature block.
const SIG_BLOCK_MAGIC: &[u8; 8] = b"SOFUUSIG";
const SIG_CTX: &[u8] = b"sofuu-bin-v1";

/* ------------------------------------------------------------------ */
/* Trailer                                                             */
/* ------------------------------------------------------------------ */

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Trailer {
    pub version: u16,
    pub flags: u16,
    pub payload_len: u64,
    pub crc32: u32,
    /// Optional signature-block length stored between payload and trailer.
    /// Zero on old artifacts (the reserved bytes were zero), so v1 layout
    /// stays fully backward compatible.
    pub sig_len: u32,
}

impl Trailer {
    fn to_bytes(self) -> [u8; TRAILER_LEN] {
        let mut out = [0u8; TRAILER_LEN];
        out[..12].copy_from_slice(TRAILER_MAGIC);
        out[12..14].copy_from_slice(&self.version.to_le_bytes());
        out[14..16].copy_from_slice(&self.flags.to_le_bytes());
        out[16..24].copy_from_slice(&self.payload_len.to_le_bytes());
        out[24..28].copy_from_slice(&self.crc32.to_le_bytes());
        out[28..32].copy_from_slice(&self.sig_len.to_le_bytes());
        out
    }

    /// `None` means "this is an ordinary binary", which is not an error. A
    /// matching magic with a malformed body is left to `detect_*`, which can
    /// tell the operator that their artifact is damaged.
    fn parse(bytes: &[u8]) -> Option<Trailer> {
        if bytes.len() < TRAILER_LEN || &bytes[..12] != TRAILER_MAGIC {
            return None;
        }
        Some(Trailer {
            version: u16::from_le_bytes([bytes[12], bytes[13]]),
            flags: u16::from_le_bytes([bytes[14], bytes[15]]),
            payload_len: u64::from_le_bytes(bytes[16..24].try_into().ok()?),
            crc32: u32::from_le_bytes(bytes[24..28].try_into().ok()?),
            sig_len: u32::from_le_bytes(bytes[28..32].try_into().ok()?),
        })
    }
}

fn crc32(bytes: &[u8]) -> u32 {
    // flate2 already ships crc32fast for the gzip path; using its table keeps
    // the dependency count (and the binary) where the size cap wants them.
    let mut c = flate2::Crc::new();
    c.update(bytes);
    c.sum()
}

/* ------------------------------------------------------------------ */
/* Payload                                                             */
/* ------------------------------------------------------------------ */

/// A payload decoded from an executable.
#[derive(Clone, Debug)]
pub struct EmbeddedPayload {
    /// The entry's file name, for diagnostics ("agent.ts"). Not a path the
    /// payload can resolve later — the artifact is self-contained.
    pub entry: String,
    /// QuickJS bytecode exactly as stored (gzip-wrapped when
    /// [`EmbeddedPayload::gzipped`]).
    pub bytecode: Vec<u8>,
    pub gzipped: bool,
    pub brain: Option<Vec<u8>>,
    /// The dimension of `brain`, recorded at compile time — `sofuu.memory.open`
    /// needs it and the payload cannot ask a human.
    pub brain_dim: u32,
    /// CRC32 the trailer recorded, reused to name an extracted brain.
    pub crc32: u32,
    /// C5 build manifest JSON (v2 payloads). `None` for v1 artifacts.
    pub manifest: Option<Vec<u8>>,
    /// Payload format version the artifact speaks (1 or 2).
    pub version: u16,
}

/// The whole payload body: header, entry name, bytecode, brain, manifest.
#[cfg(test)]
fn encode_payload(
    entry: &str,
    bytecode: &[u8],
    gzipped: bool,
    brain: Option<&[u8]>,
    brain_dim: u32,
) -> Vec<u8> {
    encode_payload_with_manifest(entry, bytecode, gzipped, brain, brain_dim, None)
}

fn encode_payload_with_manifest(
    entry: &str,
    bytecode: &[u8],
    gzipped: bool,
    brain: Option<&[u8]>,
    brain_dim: u32,
    manifest: Option<&[u8]>,
) -> Vec<u8> {
    let name = entry.as_bytes();
    let brain = brain.unwrap_or(&[]);
    let manifest = manifest.unwrap_or(&[]);
    let mut out = Vec::with_capacity(
        PAYLOAD_HEADER_LEN + name.len() + bytecode.len() + brain.len() + manifest.len(),
    );
    out.extend_from_slice(PAYLOAD_MAGIC);
    out.extend_from_slice(&PAYLOAD_VERSION.to_le_bytes());
    out.extend_from_slice(&(if gzipped { FLAG_BC_GZIPPED } else { 0u16 }).to_le_bytes());
    out.extend_from_slice(&(bytecode.len() as u32).to_le_bytes());
    out.extend_from_slice(&(brain.len() as u32).to_le_bytes());
    out.extend_from_slice(&brain_dim.to_le_bytes());
    out.extend_from_slice(&(name.len() as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // reserved
    out.extend_from_slice(&(manifest.len() as u32).to_le_bytes());
    out.extend_from_slice(name);
    out.extend_from_slice(bytecode);
    out.extend_from_slice(brain);
    out.extend_from_slice(manifest);
    out
}

/// Decode a payload body. Every length is bounds-checked against the body:
/// this runs on bytes that came off disk, on every boot.
fn decode_payload(p: &[u8], crc32: u32) -> Result<EmbeddedPayload, String> {
    if p.len() < PAYLOAD_HEADER_LEN_V1 || &p[..8] != PAYLOAD_MAGIC {
        return Err("ERR_BINARY_CORRUPTED: the embedded payload is not a Sofuu payload (bad magic)".to_string());
    }
    let ver = u16::from_le_bytes([p[8], p[9]]);
    let (header_len, manifest_len) = match ver {
        PAYLOAD_VERSION_V1 => (PAYLOAD_HEADER_LEN_V1, 0usize),
        PAYLOAD_VERSION => {
            if p.len() < PAYLOAD_HEADER_LEN {
                return Err("ERR_BINARY_CORRUPTED: the embedded payload header is truncated".to_string());
            }
            (
                PAYLOAD_HEADER_LEN,
                u32::from_le_bytes(p[28..32].try_into().map_err(|_| {
                    "ERR_BINARY_CORRUPTED: invalid manifest length".to_string()
                })?) as usize,
            )
        }
        other => {
            return Err(format!(
                "ERR_BINARY_CORRUPTED: the embedded payload speaks format v{other}; this runtime speaks v{PAYLOAD_VERSION} \
                 — recompile the agent with this binary"
            ));
        }
    };
    let flags = u16::from_le_bytes([p[10], p[11]]);
    let bc_len = u32::from_le_bytes(
        p[12..16]
            .try_into()
            .map_err(|_| "ERR_BINARY_CORRUPTED: invalid bytecode length".to_string())?,
    ) as usize;
    let brain_len = u32::from_le_bytes(
        p[16..20]
            .try_into()
            .map_err(|_| "ERR_BINARY_CORRUPTED: invalid brain length".to_string())?,
    ) as usize;
    let brain_dim = u32::from_le_bytes(
        p[20..24]
            .try_into()
            .map_err(|_| "ERR_BINARY_CORRUPTED: invalid brain dimension".to_string())?,
    );
    let name_len = u16::from_le_bytes([p[24], p[25]]) as usize;

    let name_start = header_len;
    let bc_start = name_start
        .checked_add(name_len)
        .ok_or_else(|| "ERR_BINARY_CORRUPTED: the embedded payload has a corrupt header".to_string())?;
    let brain_start = bc_start
        .checked_add(bc_len)
        .ok_or_else(|| "ERR_BINARY_CORRUPTED: the embedded payload has a corrupt header".to_string())?;
    let manifest_start = brain_start
        .checked_add(brain_len)
        .ok_or_else(|| "ERR_BINARY_CORRUPTED: the embedded payload has a corrupt header".to_string())?;
    let end = manifest_start
        .checked_add(manifest_len)
        .ok_or_else(|| "ERR_BINARY_CORRUPTED: the embedded payload has a corrupt header".to_string())?;
    if end > p.len() {
        return Err(format!(
            "ERR_BINARY_CORRUPTED: the embedded payload is truncated (header claims {end} bytes, {} present)",
            p.len()
        ));
    }
    let entry = String::from_utf8_lossy(&p[name_start..bc_start]).into_owned();
    let bytecode = p[bc_start..brain_start].to_vec();
    if bytecode.is_empty() {
        return Err("ERR_BINARY_CORRUPTED: the embedded payload carries no bytecode".to_string());
    }
    let brain = if brain_len > 0 {
        Some(p[brain_start..manifest_start].to_vec())
    } else {
        None
    };
    let manifest = if manifest_len > 0 {
        Some(p[manifest_start..end].to_vec())
    } else {
        None
    };
    Ok(EmbeddedPayload {
        entry,
        bytecode,
        gzipped: flags & FLAG_BC_GZIPPED != 0,
        brain,
        brain_dim,
        crc32,
        manifest,
        version: ver,
    })
}

/* ------------------------------------------------------------------ */
/* Assembly                                                            */
/* ------------------------------------------------------------------ */

/// Byte offset of the Mach-O code-signature blob (`LC_CODE_SIGNATURE.dataoff`).
///
/// codesign appends its blob after everything else, so on macOS the trailer is
/// NOT at EOF — it ends exactly where the blob begins. Parsing this is what
/// lets one artifact satisfy both the kernel's signature rules and the
/// payload's fixed tail. `None` for anything that is not 64-bit little-endian
/// Mach-O (ELF, PE, a test fixture).
fn macho_signature_offset(bytes: &[u8]) -> Option<u64> {
    const LC_CODE_SIGNATURE: u32 = 0x1d;
    const MH_MAGIC_64: u32 = 0xFEED_FACF;
    if bytes.len() < 32 {
        return None;
    }
    if u32::from_le_bytes(bytes[0..4].try_into().ok()?) != MH_MAGIC_64 {
        return None;
    }
    let ncmds = u32::from_le_bytes(bytes[16..20].try_into().ok()?) as usize;
    let mut off = 32usize;
    for _ in 0..ncmds {
        if off + 8 > bytes.len() {
            return None;
        }
        let cmd = u32::from_le_bytes(bytes[off..off + 4].try_into().ok()?);
        let cmdsize = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().ok()?) as usize;
        if cmdsize < 8 || off + cmdsize > bytes.len() {
            return None;
        }
        if cmd == LC_CODE_SIGNATURE && cmdsize >= 16 {
            return Some(u32::from_le_bytes(bytes[off + 8..off + 12].try_into().ok()?) as u64);
        }
        off += cmdsize;
    }
    None
}

/// A trailer found in an image, at the offset where it starts.
#[derive(Clone, Copy, Debug)]
struct Found {
    trailer_at: usize,
    trailer: Trailer,
}

/// Find a trailer that ends at or just before `end`.
///
/// codesign aligns its blob to 16 bytes, so up to 15 bytes of padding sit
/// between our trailer and `LC_CODE_SIGNATURE.dataoff`. Scan the small window
/// backwards instead of assuming the trailer touches the blob.
fn trailer_ending_before(bytes: &[u8], end: usize) -> Option<Found> {
    let hi = end.checked_sub(TRAILER_LEN)?;
    let lo = end.saturating_sub(64);
    if hi > bytes.len() {
        return None;
    }
    for p in (lo..=hi).rev() {
        if p + TRAILER_LEN > bytes.len() {
            continue;
        }
        if &bytes[p..p + 12] == TRAILER_MAGIC {
            if let Some(trailer) = Trailer::parse(&bytes[p..p + TRAILER_LEN]) {
                return Some(Found {
                    trailer_at: p,
                    trailer,
                });
            }
        }
    }
    None
}

/// The error a file cut short INSIDE its own trailer deserves.
///
/// A trailer is 32 bytes and starts with [`TRAILER_MAGIC`], so a copy that was
/// truncated keeps a PREFIX of that magic at EOF. That prefix is proof a
/// payload was there, which makes the file `ERR_BINARY_CORRUPTED` — reporting
/// "no payload" would boot a half-downloaded agent as the plain CLI, and
/// running the wrong program is worse than a loud failure. (A cut that removes
/// the magic as well is indistinguishable from a plain binary and stays
/// `Ok(None)`: nothing left in the file can prove otherwise.)
fn truncated_trailer(tail: &[u8]) -> Option<String> {
    let lo = tail.len().saturating_sub(TRAILER_LEN - 1);
    (lo..tail.len()).find_map(|at| {
        let rest = &tail[at..];
        /* The whole magic present, but the fixed-width trailer it starts
         * does not fit: 12..31 bytes at EOF is exactly this. */
        (rest.len() >= TRAILER_MAGIC.len()
            && rest.len() < TRAILER_LEN
            && rest.starts_with(TRAILER_MAGIC))
            .then(|| {
                format!(
                    "ERR_BINARY_CORRUPTED: the trailer is truncated ({} of {TRAILER_LEN} bytes at EOF) — \
                     the artifact is incomplete, rebuild the agent",
                    rest.len()
                )
            })
    })
}

/// Find a trailer in an in-memory image: at (or within a few bytes of) EOF,
/// or — on a signed Mach-O — before the code-signature blob.
///
/// The tolerance at EOF matters for recompilation: `codesign
/// --remove-signature` leaves its own alignment padding after the trailer, so
/// "exactly the last 32 bytes" misses it and every recompile would bake the
/// previous payload into the new base (a ~1 KB leak per compile).
fn find_trailer(bytes: &[u8]) -> Option<Found> {
    if let Some(found) = trailer_ending_before(bytes, bytes.len()) {
        return Some(found);
    }
    let sig = macho_signature_offset(bytes)? as usize;
    if sig > bytes.len() {
        return None;
    }
    trailer_ending_before(bytes, sig)
}

/// Number of bytes a base binary occupies before any payload it may carry.
///
/// A valid trailer proves the bytes before it are an earlier payload; dropping
/// them is what makes recompilation idempotent instead of nesting agents
/// (base + payload1 + payload2 + …).
pub fn base_len(bytes: &[u8]) -> usize {
    match find_trailer(bytes) {
        Some(f)
            if f.trailer
                .payload_len
                .saturating_add(f.trailer.sig_len as u64)
                <= f.trailer_at as u64 =>
        {
            f.trailer_at - f.trailer.payload_len as usize - f.trailer.sig_len as usize
        }
        _ => bytes.len(),
    }
}

/// base ‖ payload ‖ trailer — the entire artifact, before any code signature.
pub fn assemble(base: &[u8], payload: &[u8]) -> Vec<u8> {
    assemble_with_signature(base, payload, None)
}

/// base ‖ payload ‖ optional signature block ‖ trailer.
pub fn assemble_with_signature(base: &[u8], payload: &[u8], sig_block: Option<&[u8]>) -> Vec<u8> {
    let sig_len = sig_block.map_or(0, |b| b.len() as u32);
    let trailer = Trailer {
        version: TRAILER_VERSION,
        flags: if sig_block.is_some() { TRAILER_FLAG_PQC_SIGNED } else { 0 },
        payload_len: payload.len() as u64,
        crc32: crc32(payload),
        sig_len,
    };
    let mut out =
        Vec::with_capacity(base.len() + payload.len() + sig_len as usize + TRAILER_LEN);
    out.extend_from_slice(base);
    out.extend_from_slice(payload);
    if let Some(sig) = sig_block {
        out.extend_from_slice(sig);
    }
    out.extend_from_slice(&trailer.to_bytes());
    out
}

fn sig_block_len(params: u8) -> Option<(usize, usize)> {
    match params {
        65 => Some((sofuu_pqc::envelope::DUAL_PK_LEN, sofuu_pqc::envelope::DUAL_SIG_LEN)),
        87 => Some((sofuu_pqc::envelope87::DUAL87_PK_LEN, sofuu_pqc::envelope87::DUAL87_SIG_LEN)),
        _ => None,
    }
}

/// Load an optional pre-built SOFUUSIG block from SOFUU_COMPILE_SIG_FILE and
/// verify it against this payload. Signing lives in the pqc-artifact helper
/// (not in the size-capped sofuu binary, which only carries verification).
fn build_payload_signature(payload: &[u8]) -> Result<Option<Vec<u8>>, String> {
    let path = match std::env::var("SOFUU_COMPILE_SIG_FILE") {
        Ok(v) if !v.trim().is_empty() => v,
        _ => return Ok(None),
    };
    let block = std::fs::read(path.trim())
        .map_err(|e| format!("cannot read SOFUU_COMPILE_SIG_FILE: {e}"))?;
    verify_payload_signature(payload, Some(&block))?;
    Ok(Some(block))
}

/// Verify an embedded SOFUUSIG block. The block is always checked for internal
/// consistency against its embedded public key; when SOFUU_PQC_PUBKEY (dual
/// public key hex) is present, the embedded key must match that pinned root.
/// SOFUU_REQUIRE_SIGNED_BIN=1 refuses unsigned payloads and missing roots.
fn verify_payload_signature(payload: &[u8], sig_block: Option<&[u8]>) -> Result<(), String> {
    let require = std::env::var_os("SOFUU_REQUIRE_SIGNED_BIN").is_some_and(|v| !v.is_empty() && v != "0");
    let Some(block) = sig_block else {
        if require {
            return Err("ERR_BINARY_SIGNATURE: SOFUU_REQUIRE_SIGNED_BIN=1 but this payload has no embedded Ed25519+ML-DSA signature".to_string());
        }
        return Ok(());
    };
    if block.len() < 12 || &block[..8] != SIG_BLOCK_MAGIC {
        return Err("ERR_BINARY_SIGNATURE: malformed signature block (bad magic)".to_string());
    }
    let ver = u16::from_le_bytes([block[8], block[9]]);
    if ver != 1 {
        return Err(format!("ERR_BINARY_SIGNATURE: unsupported signature block v{ver}"));
    }
    let params = block[10];
    let (pk_len, sig_len) = sig_block_len(params)
        .ok_or_else(|| format!("ERR_BINARY_SIGNATURE: unsupported ML-DSA params {params}"))?;
    if block.len() != 12 + pk_len + sig_len {
        return Err("ERR_BINARY_SIGNATURE: signature block length mismatch".to_string());
    }
    let pk_bytes = &block[12..12 + pk_len];
    let sig_bytes = &block[12 + pk_len..];
    if let Ok(pinned_hex) = std::env::var("SOFUU_PQC_PUBKEY") {
        let pinned = crate::rt::digest::unhex(pinned_hex.trim())
            .ok_or_else(|| "ERR_BINARY_SIGNATURE: SOFUU_PQC_PUBKEY is not hex".to_string())?;
        if !crate::rt::crypto::timing_safe_equal(&pinned, pk_bytes) {
            return Err("ERR_BINARY_SIGNATURE: embedded signing key does not match pinned SOFUU_PQC_PUBKEY".to_string());
        }
    }
    let embedded_pk = pk_bytes.to_vec();
    if params == 87 {
        let pk_arr: [u8; sofuu_pqc::envelope87::DUAL87_PK_LEN] = embedded_pk
            .as_slice()
            .try_into()
            .map_err(|_| "ERR_BINARY_SIGNATURE: bad dual public key length".to_string())?;
        let sig_arr: [u8; sofuu_pqc::envelope87::DUAL87_SIG_LEN] = sig_bytes
            .try_into()
            .map_err(|_| "ERR_BINARY_SIGNATURE: bad dual signature length".to_string())?;
        let pk = sofuu_pqc::envelope87::Dual87PublicKey::from_bytes(&pk_arr)
            .map_err(|e| format!("ERR_BINARY_SIGNATURE: invalid public key: {e}"))?;
        let sig = sofuu_pqc::envelope87::Dual87Signature::from_bytes(&sig_arr)
            .map_err(|e| format!("ERR_BINARY_SIGNATURE: invalid signature: {e}"))?;
        if !pk.verify(payload, SIG_CTX, &sig) {
            return Err("ERR_BINARY_SIGNATURE: Ed25519+ML-DSA-87 payload signature does not verify".to_string());
        }
    } else {
        let pk_arr: [u8; sofuu_pqc::envelope::DUAL_PK_LEN] = embedded_pk
            .as_slice()
            .try_into()
            .map_err(|_| "ERR_BINARY_SIGNATURE: bad dual public key length".to_string())?;
        let sig_arr: [u8; sofuu_pqc::envelope::DUAL_SIG_LEN] = sig_bytes
            .try_into()
            .map_err(|_| "ERR_BINARY_SIGNATURE: bad dual signature length".to_string())?;
        let pk = sofuu_pqc::envelope::DualPublicKey::from_bytes(&pk_arr)
            .map_err(|e| format!("ERR_BINARY_SIGNATURE: invalid public key: {e}"))?;
        let sig = sofuu_pqc::envelope::DualSignature::from_bytes(&sig_arr)
            .map_err(|e| format!("ERR_BINARY_SIGNATURE: invalid signature: {e}"))?;
        if !pk.verify(payload, SIG_CTX, &sig) {
            return Err("ERR_BINARY_SIGNATURE: Ed25519+ML-DSA-65 payload signature does not verify".to_string());
        }
    }
    Ok(())
}

/// Decode the payload of an in-memory executable image.
pub fn embedded_payload(bytes: &[u8]) -> Result<Option<EmbeddedPayload>, String> {
    let Some(f) = find_trailer(bytes) else {
        /* No complete trailer: either a plain binary or one that was cut
         * inside its trailer. Only the second one is a failure (CP-024). */
        return match truncated_trailer(&bytes[bytes.len().saturating_sub(TRAILER_LEN)..]) {
            Some(e) => Err(e),
            None => Ok(None),
        };
    };
    let t = f.trailer;
    if t.version != TRAILER_VERSION {
        return Err(format!(
            "ERR_BINARY_CORRUPTED: this executable carries trailer v{}; this runtime speaks v{TRAILER_VERSION} — \
             rebuild it with this binary",
            t.version
        ));
    }
    let total_claim = t.payload_len.saturating_add(t.sig_len as u64);
    if total_claim > f.trailer_at as u64 {
        return Err(format!(
            "ERR_BINARY_CORRUPTED: the embedded payload is truncated (trailer claims {total_claim} bytes, file holds {})",
            f.trailer_at
        ));
    }
    let body_start = f.trailer_at - t.payload_len as usize - t.sig_len as usize;
    let body = &bytes[body_start..body_start + t.payload_len as usize];
    if crc32(body) != t.crc32 {
        return Err(
            "ERR_BINARY_CORRUPTED: the embedded payload is corrupt (CRC32 mismatch) — rebuild the agent".to_string(),
        );
    }
    let sig_block = if t.sig_len > 0 {
        Some(&bytes[body_start + t.payload_len as usize..f.trailer_at])
    } else {
        None
    };
    verify_payload_signature(body, sig_block)?;
    decode_payload(body, t.crc32).map(Some)
}

/// Read this executable's payload, if it has one.
///
/// Reads the tail (or, on a signed Mach-O, the 32 bytes before the signature
/// blob) and then the payload — the fast path the plan budgets for, with no
/// full-file scan. `SOFUU_PLAIN` in the environment disables payload mode
/// (useful when a compiled agent has to be inspected or recompiled and its
/// program would otherwise take over).
pub fn detect_embedded_payload() -> Result<Option<EmbeddedPayload>, String> {
    if std::env::var_os("SOFUU_PLAIN").is_some_and(|v| !v.is_empty() && v != "0") {
        return Ok(None);
    }
    /* Not being able to read our own file means "cannot prove there is a
     * payload", which must not make every CLI command fail — only a payload
     * that IS there and does not check out is fatal. */
    let Ok(exe) = std::env::current_exe() else {
        return Ok(None);
    };
    let Ok(mut f) = std::fs::File::open(&exe) else {
        return Ok(None);
    };
    let Ok(md) = f.metadata() else {
        return Ok(None);
    };
    let len = md.len();
    if len < TRAILER_LEN as u64 {
        return Ok(None);
    }

    let tail_len = (len.min(64) as usize).max(1);
    let mut tail = vec![0u8; tail_len];
    if f.seek(SeekFrom::Start(len - tail_len as u64)).is_err()
        || f.read_exact(&mut tail).is_err()
    {
        return Ok(None);
    }
    let tail_base = len as usize - tail_len;
    let mut found = trailer_ending_before(&tail, tail.len()).map(|local| Found {
        trailer_at: tail_base + local.trailer_at,
        trailer: local.trailer,
    });

    if found.is_none() {
        /* A signed Mach-O: the trailer sits before the signature blob. Only
         * the load commands have to be read to learn where that is. */
        let head_len = len.min(64 * 1024) as usize;
        let mut head = vec![0u8; head_len];
        if f.seek(SeekFrom::Start(0)).is_err() || f.read_exact(&mut head).is_err() {
            return Ok(None);
        }
        if let Some(sig) = macho_signature_offset(&head) {
            if sig <= len && sig >= TRAILER_LEN as u64 {
                /* codesign pads its blob to a 16-byte boundary, so read the
                 * window before it and scan, exactly like the in-memory path. */
                let win_start = sig.saturating_sub(64);
                let win_len = (sig - win_start) as usize;
                let mut win = vec![0u8; win_len];
                f.seek(SeekFrom::Start(win_start))
                    .map_err(|e| format!("cannot seek {}: {e}", exe.display()))?;
                f.read_exact(&mut win)
                    .map_err(|e| format!("cannot read {}: {e}", exe.display()))?;
                if let Some(local) = trailer_ending_before(&win, win.len()) {
                    found = Some(Found {
                        trailer_at: win_start as usize + local.trailer_at,
                        trailer: local.trailer,
                    });
                }
            }
        }
    }

    let Some(found) = found else {
        /* The tail is already in hand: a dangling trailer prefix here is a
         * truncated artifact, not a plain binary (CP-024). */
        return match truncated_trailer(&tail) {
            Some(e) => Err(e),
            None => Ok(None),
        };
    };
    let t = found.trailer;
    if t.version != TRAILER_VERSION {
        return Err(format!(
            "ERR_BINARY_CORRUPTED: this executable carries trailer v{}; this runtime speaks v{TRAILER_VERSION} — \
             rebuild it with this binary",
            t.version
        ));
    }
    let total_claim = t.payload_len.saturating_add(t.sig_len as u64);
    if total_claim > found.trailer_at as u64 {
        return Err(format!(
            "ERR_BINARY_CORRUPTED: the embedded payload is truncated (trailer claims {total_claim} bytes, file holds {})",
            found.trailer_at
        ));
    }
    let start = found.trailer_at as u64 - total_claim;
    f.seek(SeekFrom::Start(start))
        .map_err(|e| format!("cannot seek {}: {e}", exe.display()))?;
    let mut body = vec![0u8; t.payload_len as usize];
    f.read_exact(&mut body)
        .map_err(|e| format!("cannot read the payload of {}: {e}", exe.display()))?;
    let mut sig_buf = vec![0u8; t.sig_len as usize];
    if t.sig_len > 0 {
        f.read_exact(&mut sig_buf)
            .map_err(|e| format!("cannot read the payload signature of {}: {e}", exe.display()))?;
    }
    if crc32(&body) != t.crc32 {
        return Err(
            "ERR_BINARY_CORRUPTED: the embedded payload is corrupt (CRC32 mismatch) — rebuild the agent".to_string(),
        );
    }
    verify_payload_signature(&body, if t.sig_len > 0 { Some(&sig_buf) } else { None })?;
    decode_payload(&body, t.crc32).map(Some)
}

/* ------------------------------------------------------------------ */
/* Brain extraction                                                    */
/* ------------------------------------------------------------------ */

#[derive(Clone, Debug)]
pub struct MountedBrain {
    pub path: String,
    pub dim: u32,
}

/// C6: boot-probe an emitted artifact without executing its program.
///
/// Every entry point (`sofuu`, `sofuu-agent`, `sofuu-micro`) answers
/// `SOFUU_AOT_VERIFY=1` with this, so a probe means the same thing on every
/// base profile. It loads what a real run loads and stops before the first
/// instruction: gzip + `JS_ReadObject` for the bytecode, an archive unpack for
/// the brain, and a readable manifest when the payload carries one.
///
/// A probe that ran the program would be measuring the agent, not the
/// artifact; a probe that only checked the trailer would not notice bytecode
/// the runtime cannot read.
pub fn aot_probe(payload: &EmbeddedPayload) -> Result<String, String> {
    let rt = sofuu_ffi::SofuuRuntime::init().ok_or_else(|| "runtime init failed".to_string())?;
    aot_probe_with_runtime(payload, &rt)
}

/// C6 RSS check: current process high-water RSS in bytes.
/// macOS reports ru_maxrss in bytes; Linux reports KiB.
fn aot_probe_rss_bytes() -> u64 {
    #[cfg(unix)]
    {
        let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
        if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) } == 0 {
            let raw = ru.ru_maxrss as u64;
            #[cfg(target_os = "macos")]
            {
                return raw;
            }
            #[cfg(not(target_os = "macos"))]
            {
                return raw.saturating_mul(1024);
            }
        }
    }
    0
}

/// C6 native-module check: list loaded `.node` native addons (must stay empty;
/// Sofuu is a zero-JIT runtime and refuses compiled V8 addons).
fn aot_probe_native_addons() -> Vec<String> {
    let mut out = Vec::new();
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn _dyld_image_count() -> u32;
            fn _dyld_get_image_name(index: u32) -> *const std::os::raw::c_char;
        }
        let count = unsafe { _dyld_image_count() };
        for i in 0..count {
            let name = unsafe { _dyld_get_image_name(i) };
            if name.is_null() {
                continue;
            }
            let s = unsafe { std::ffi::CStr::from_ptr(name) }
                .to_string_lossy()
                .into_owned();
            if s.ends_with(".node") {
                out.push(s);
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(maps) = std::fs::read_to_string("/proc/self/maps") {
            for line in maps.lines() {
                if let Some(path) = line.split_whitespace().last() {
                    if path.ends_with(".node") && !out.iter().any(|p| p == path) {
                        out.push(path.to_string());
                    }
                }
            }
        }
    }
    out
}

/// C6 over the runtime the artifact will actually boot with.
///
/// sofuu-micro initialises SofuuRuntime::init_micro(); probing it with the
/// FULL runtime would verify surfaces a micro artifact never receives, and
/// could pass a build that fails at first launch. Callers hand over the same
/// runtime they will run in — aot_probe is the full-runtime shorthand used by
/// sofuu and sofuu-agent.
pub fn aot_probe_with_runtime(
    payload: &EmbeddedPayload,
    rt: &sofuu_ffi::SofuuRuntime,
) -> Result<String, String> {
    // SAFETY: engine_ctx() is this runtime's live context; loading a bytecode
    // object does not execute it.
    let loaded = unsafe {
        crate::rt::engine::compiled_bytecode_loads(
            rt.engine_ctx() as *mut qjs::JSContext,
            &payload.bytecode,
            &payload.entry,
        )
    }?;
    let brain = materialize_brain(payload)?;
    let schema = match payload.manifest.as_deref() {
        Some(bytes) => Some(
            compiler_strict::parse_manifest(bytes)
                .ok_or_else(|| {
                    "the payload carries a build manifest this runtime cannot read".to_string()
                })?
                .get("schema")
                .and_then(|v| v.as_str())
                .unwrap_or("-")
                .to_string(),
        ),
        None => None,
    };
    // C6 resource + native-module checks: a boot probe that cannot stay under
    // its RSS budget, or that somehow loaded a native addon, is a failed probe.
    let rss_bytes = aot_probe_rss_bytes();
    let max_rss_mb = std::env::var("SOFUU_AOT_PROBE_MAX_RSS_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(512);
    if max_rss_mb > 0 && rss_bytes > max_rss_mb.saturating_mul(1024 * 1024) {
        return Err(format!(
            "C6 probe RSS is {} KiB, above SOFUU_AOT_PROBE_MAX_RSS_MB={} MiB",
            rss_bytes / 1024,
            max_rss_mb
        ));
    }
    let addons = aot_probe_native_addons();
    if !addons.is_empty() {
        return Err(format!(
            "C6 probe found native addon(s) loaded in the runtime: {}",
            addons.join(", ")
        ));
    }
    Ok(format!(
        "entry={} bytecode={loaded}B gzip={} brain={} manifest={} schema={} rss_kb={} native_addons=0",
        payload.entry,
        payload.gzipped,
        brain
            .as_ref()
            .map(|b| format!("dim {}", b.dim))
            .unwrap_or_else(|| "none".to_string()),
        payload
            .manifest
            .as_ref()
            .map(|m| format!("{}B", m.len()))
            .unwrap_or_else(|| "none".to_string()),
        schema.as_deref().unwrap_or("-"),
        rss_bytes / 1024,
    ))
}

/// Where an embedded brain lives once it has been written out.
///
/// An existing file is never overwritten: the payload is a *seed*, and a
/// program that has been remembering things owns the file now. Replacing it
/// on every launch would silently throw those memories away.
fn seed_paths(payload: &EmbeddedPayload) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(p) = std::env::var_os("SOFUU_EMBEDDED_BRAIN") {
        if !p.is_empty() {
            out.push(PathBuf::from(p));
            return out;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let stem = exe
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "agent".to_string());
        if let Some(dir) = exe.parent() {
            out.push(dir.join(format!("{stem}.brain.qtsq")));
        }
    }
    out.push(std::env::temp_dir().join(format!("sofuu-embedded-{:08x}.qtsq", payload.crc32)));
    out
}

/// Write the embedded brain beside the executable (or to a temp file when
/// that directory is read-only) and return where it landed.
pub fn materialize_brain(payload: &EmbeddedPayload) -> Result<Option<MountedBrain>, String> {
    let Some(bytes) = payload.brain.as_deref() else {
        return Ok(None);
    };
    let mut last_err = String::new();
    for path in seed_paths(payload) {
        if path.is_file() {
            /* Already seeded (and possibly grown since): use it as it is. */
            return Ok(Some(MountedBrain {
                path: path.to_string_lossy().into_owned(),
                dim: payload.brain_dim,
            }));
        }
        match unpack_brain(bytes, &path) {
            Ok(()) => {
                return Ok(Some(MountedBrain {
                    path: path.to_string_lossy().into_owned(),
                    dim: payload.brain_dim,
                }))
            }
            Err(e) => last_err = format!("{}: {e}", path.display()),
        }
    }
    Err(if last_err.is_empty() {
        "no writable location for the embedded brain".to_string()
    } else {
        last_err
    })
}

/* ------------------------------------------------------------------ */
/* Brain archive                                                       */
/* ------------------------------------------------------------------ */

/// A `.qtsq` store is a manifest file plus `<path>.d/` segments, so carrying
/// "a brain" means carrying both. The payload stores them in one flat archive;
/// the format is deliberately trivial (names, lengths, bytes) because its
/// reader runs before anything else on every launch.
const BRAIN_ARCHIVE_MAGIC: &[u8; 8] = b"SOFUBR01";
const BRAIN_ARCHIVE_VERSION: u16 = 1;

fn pack_brain(path: &str) -> Result<Vec<u8>, CompileError> {
    let manifest = std::fs::read(path)
        .map_err(|e| err("E_BRAIN", format!("cannot read {path}: {e}")))?;
    let mut files: Vec<(String, Vec<u8>)> = vec![("store".to_string(), manifest)];

    let dir = format!("{path}.d");
    match std::fs::read_dir(&dir) {
        Ok(rd) => {
            let mut paths: Vec<PathBuf> = rd
                .flatten()
                .filter(|e| e.path().is_file())
                .map(|e| e.path())
                .collect();
            paths.sort();
            for p in paths {
                let name = p
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default();
                if name.is_empty() {
                    continue;
                }
                let data = std::fs::read(&p)
                    .map_err(|e| err("E_BRAIN", format!("cannot read {}: {e}", p.display())))?;
                files.push((format!("d/{name}"), data));
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => { /* flat v1 brain */ }
        Err(e) => return Err(err("E_BRAIN", format!("cannot read {dir}: {e}"))),
    }

    if files.len() > u16::MAX as usize {
        return Err(err("E_BRAIN", format!("{path}: too many segment files")));
    }
    let mut out = Vec::new();
    out.extend_from_slice(BRAIN_ARCHIVE_MAGIC);
    out.extend_from_slice(&BRAIN_ARCHIVE_VERSION.to_le_bytes());
    out.extend_from_slice(&(files.len() as u16).to_le_bytes());
    for (name, data) in files {
        if name.len() > u16::MAX as usize || data.len() > u32::MAX as usize {
            return Err(err("E_BRAIN", format!("{path}: a segment is too large")));
        }
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&data);
    }
    Ok(out)
}

/// Write an archive back out as the store it came from.
///
/// Never overwrites: `store` is the manifest, `d/<name>` is one segment
/// (plain file names only — a payload cannot reach outside the target).
fn unpack_brain(bytes: &[u8], target: &Path) -> Result<(), String> {
    if bytes.len() < 12 || &bytes[..8] != BRAIN_ARCHIVE_MAGIC {
        return Err("the embedded brain is not a Sofuu brain archive".to_string());
    }
    let ver = u16::from_le_bytes([bytes[8], bytes[9]]);
    if ver != BRAIN_ARCHIVE_VERSION {
        return Err(format!("brain archive format v{ver} is not understood"));
    }
    let count = u16::from_le_bytes([bytes[10], bytes[11]]) as usize;
    let dir = PathBuf::from(format!("{}.d", target.display()));
    let mut off = 12usize;
    for _ in 0..count {
        if off + 6 > bytes.len() {
            return Err("the embedded brain archive is truncated".to_string());
        }
        let name_len = u16::from_le_bytes([bytes[off], bytes[off + 1]]) as usize;
        let data_len =
            u32::from_le_bytes(bytes[off + 2..off + 6].try_into().unwrap()) as usize;
        off += 6;
        let name_end = off
            .checked_add(name_len)
            .ok_or_else(|| "the embedded brain archive is truncated".to_string())?;
        let data_end = name_end
            .checked_add(data_len)
            .ok_or_else(|| "the embedded brain archive is truncated".to_string())?;
        if data_end > bytes.len() {
            return Err("the embedded brain archive is truncated".to_string());
        }
        let name = std::str::from_utf8(&bytes[off..name_end])
            .map_err(|_| "the embedded brain archive has a non-UTF-8 name".to_string())?;
        let data = &bytes[name_end..data_end];
        off = data_end;

        let dest = if name == "store" {
            target.to_path_buf()
        } else if let Some(rest) = name.strip_prefix("d/") {
            if rest.is_empty() || rest.contains('/') || rest.contains('\\') || rest == ".." {
                return Err(format!("the embedded brain archive has an unsafe name '{name}'"));
            }
            dir.join(rest)
        } else {
            return Err(format!("the embedded brain archive has an unknown name '{name}'"));
        };
        if dest.is_file() {
            continue; /* a partially seeded store keeps what it has */
        }
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
        }
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&dest)
        {
            Ok(mut f) => {
                if let Err(e) = f.write_all(data).and_then(|_| f.sync_all()) {
                    let _ = std::fs::remove_file(&dest);
                    return Err(format!("cannot write {}: {e}", dest.display()));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(format!("cannot write {}: {e}", dest.display())),
        }
    }
    Ok(())
}

/* ------------------------------------------------------------------ */
/* Compile                                                             */
/* ------------------------------------------------------------------ */

#[derive(Debug)]
pub struct CompileError {
    pub code: &'static str,
    pub message: String,
}

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for CompileError {}

fn err(code: &'static str, message: impl Into<String>) -> CompileError {
    CompileError {
        code,
        message: message.into(),
    }
}

/// The refusal a strict build prints: every blocking finding with its line,
/// then the explicit escape hatch. Never a bare "strict check failed".
fn strict_refusal(entry: &str, audit: &Audit) -> CompileError {
    let fatal: Vec<_> = audit.fatal().collect();
    let mut message = format!("{entry}: {} blocking finding(s) under --strict\n", fatal.len());
    for issue in fatal.iter().take(12) {
        message.push_str(&format!(
            "  line {} [{}] {}\n",
            issue.line, issue.code, issue.message
        ));
    }
    if fatal.len() > 12 {
        message.push_str(&format!("  … {} more\n", fatal.len() - 12));
    }
    message.push_str(
        "  fix the findings, attach --policy <file>, or pass --dev to ship a prototype \
         (its manifest records 'dev-unverified').",
    );
    err("E_COMPILE_STRICT", message)
}

/// Whether a capability the audit recorded exists only in the lean/full
/// runtimes. SofuuRuntime::init_micro() installs the MCP/tool prelude and
/// omits the memory store, inference (ai), Kaze, UI, wasm, and the agent,
/// RLM and drone stacks.
fn micro_unsupported_surface(op: &str, target: &str) -> bool {
    let domain_surface = op.split_once('.').is_some_and(|(family, _)| {
        crate::sfs::caps::manifests().iter().any(|m| m.families.contains(&family))
    });
    matches!(op, "memory.open" | "ui.render" | "wasm.invoke" | "kaze.run")
        || op.starts_with("ai.")
        || op.starts_with("kaze.")
        || op.starts_with("agent.")
        || op.starts_with("rlm.")
        || domain_surface
        || target.starts_with("kaze.")
}

/// C6: boot the staged artifact with `SOFUU_AOT_VERIFY=1` and a hard deadline.
///
/// The probe loads the payload's bytecode (gzip + `JS_ReadObject`) and mounts
/// the embedded brain, then exits before executing the program. Isolation: the
/// child gets a scratch `HOME`, never inherits `SOFUU_PLAIN`, and is killed at
/// the deadline rather than trusted to return.
fn aot_verify(path: &str) -> Result<(), String> {
    use std::process::{Command, Stdio};
    /* Command::new does a PATH lookup when the path has no slash: a relative
     * `-o hello` would never reach the staged file. Resolve before spawning. */
    let exe = std::fs::canonicalize(path).map_err(|e| format!("cannot resolve {path}: {e}"))?;
    let scratch = std::env::temp_dir().join(format!("sofuu-aot-{}", std::process::id()));
    let home = scratch.join("home");
    let mut child = Command::new(&exe)
        .env("SOFUU_AOT_VERIFY", "1")
        .env("HOME", &home)
        .env_remove("SOFUU_PLAIN")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot execute {path}: {e}"))?;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let out = child
                    .wait_with_output()
                    .map_err(|e| format!("cannot read {path}'s output: {e}"))?;
                let _ = std::fs::remove_dir_all(&scratch);
                if status.success() {
                    return Ok(());
                }
                let stderr = String::from_utf8_lossy(&out.stderr);
                let lines: Vec<&str> = stderr.lines().collect();
                let detail = lines[lines.len().saturating_sub(8)..].join("\n");
                return Err(format!(
                    "exit {}{}",
                    status.code().unwrap_or(-1),
                    if detail.trim().is_empty() {
                        String::new()
                    } else {
                        format!(": {}", detail.trim())
                    }
                ));
            }
            Ok(None) if std::time::Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = std::fs::remove_dir_all(&scratch);
                return Err(
                    "timed out after 5s (a boot probe that cannot finish is a failure, \
                     not a slow pass)"
                        .to_string(),
                );
            }
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(20)),
            Err(e) => {
                let _ = child.kill();
                let _ = std::fs::remove_dir_all(&scratch);
                return Err(format!("cannot wait on {path}: {e}"));
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CompileProfile {
    /// Lean agent base: smallest possible binary, excludes local GGUF inference & full CLI commands.
    #[default]
    Lean,
    /// Full base: includes local inference engine, robotics, and full CLI subcommands.
    Full,
    /// Micro base: ultra-lean MCP server / single-tool runtime.
    Micro,
}

impl CompileProfile {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Lean => "lean",
            Self::Full => "full",
            Self::Micro => "micro",
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct CompileOptions {
    /// `-o` — defaults to the entry's stem in the current directory.
    pub output: Option<String>,
    /// `--embed-brain` — a `.qtsq` file to carry inside the artifact.
    pub embed_brain: Option<String>,
    /// `--no-strip` — keep the base binary's symbols.
    pub no_strip: bool,
    /// Compilation profile: Lean (default, smallest possible) vs Full.
    pub profile: CompileProfile,
    /// Custom base executable path to append the payload to.
    pub base: Option<String>,
    /// C1: fail closed on C2–C4 violations. `sofuu compile` turns this on by
    /// default; `--dev` turns it off and stamps a dev-unverified manifest.
    pub strict: bool,
    /// C1: prototype mode, explicitly marked in the build manifest.
    pub dev: bool,
    /// C2: closed-world policy file (`--policy`).
    pub policy: Option<String>,
    /// C2: explicit opt-out from attaching a policy (`--no-policy`).
    pub no_policy: bool,
    /// C6: run the emitted artifact's AOT boot probe before publishing.
    pub verify: bool,
}

impl CompileOptions {
    /// The CLI defaults: strict analysis and the AOT probe are on.
    pub fn release() -> Self {
        Self {
            strict: true,
            verify: true,
            ..Self::default()
        }
    }
}

#[derive(Clone, Debug)]
pub struct CompileReport {
    pub output: String,
    pub total: u64,
    pub base: u64,
    pub payload: u64,
    pub bytecode_raw: u64,
    pub bytecode_stored: u64,
    pub gzipped: bool,
    pub brain: Option<u64>,
    pub signed: bool,
    pub stripped: bool,
    pub profile: &'static str,
    pub base_source: String,
    /// C1: `strict`, `relaxed`, or `dev-unverified`.
    pub mode: &'static str,
    /// C5: manifest bytes embedded in the payload.
    pub manifest: Option<u64>,
    /// C6: the emitted artifact passed its boot probe before publication.
    pub verified: bool,
}

fn resolve_base_binary(
    opts: &CompileOptions,
    self_path: &Path,
    self_bytes: &[u8],
) -> Result<(Vec<u8>, &'static str, String), CompileError> {
    if let Some(custom) = &opts.base {
        let p = Path::new(custom);
        /* CP-015/CP-024: an operator who names a base gets THAT base or an
         * error. Falling back to the lean profile built an artifact on a
         * runtime they did not choose — and said nothing about it. */
        let bytes = std::fs::read(p).map_err(|e| {
            err(
                "E_BASE_NOT_FOUND",
                format!("--base {custom}: {e} (no base binary to append the payload to)"),
            )
        })?;
        return Ok((bytes, "custom", p.to_string_lossy().into_owned()));
    }

    if opts.profile == CompileProfile::Micro {
        let mut candidates: Vec<PathBuf> = Vec::new();

        // 1. Same directory as the running binary
        if let Some(parent) = self_path.parent() {
            candidates.push(parent.join("sofuu-micro"));
            candidates.push(parent.join("sofuu-mcp"));
        }
        // 2. target/release in workspace
        candidates.push(PathBuf::from("target/release/sofuu-micro"));
        candidates.push(PathBuf::from("target/release/sofuu-mcp"));
        // 3. Current working directory
        candidates.push(PathBuf::from("./sofuu-micro"));
        candidates.push(PathBuf::from("./sofuu-mcp"));
        // 4. ~/.sofuu/bin/sofuu-micro
        if let Ok(home) = std::env::var("HOME") {
            candidates.push(PathBuf::from(home).join(".sofuu/bin/sofuu-micro"));
        }
        // 5. Fallback candidates to lean agent base if micro not yet built
        if let Some(parent) = self_path.parent() {
            candidates.push(parent.join("sofuu-agent"));
        }
        candidates.push(PathBuf::from("target/release/sofuu-agent"));
        candidates.push(PathBuf::from("./sofuu-agent"));

        for candidate in candidates {
            if candidate.is_file() {
                if let Ok(bytes) = std::fs::read(&candidate) {
                    return Ok((bytes, "micro", candidate.to_string_lossy().into_owned()));
                }
            }
        }
    }

    if opts.profile == CompileProfile::Lean {
        // Search candidates for sofuu-agent lean runtime base
        let mut candidates: Vec<PathBuf> = Vec::new();

        // 1. Same directory as the running binary
        if let Some(parent) = self_path.parent() {
            candidates.push(parent.join("sofuu-agent"));
            candidates.push(parent.join("sofuu-lean"));
        }
        // 2. target/release in workspace
        candidates.push(PathBuf::from("target/release/sofuu-agent"));
        // 3. Current working directory
        candidates.push(PathBuf::from("./sofuu-agent"));
        // 4. ~/.sofuu/bin/sofuu-agent
        if let Ok(home) = std::env::var("HOME") {
            candidates.push(PathBuf::from(home).join(".sofuu/bin/sofuu-agent"));
        }

        for candidate in candidates {
            if candidate.is_file() {
                if let Ok(bytes) = std::fs::read(&candidate) {
                    return Ok((bytes, "lean", candidate.to_string_lossy().into_owned()));
                }
            }
        }
    }

    Ok((self_bytes.to_vec(), opts.profile.as_str(), self_path.to_string_lossy().into_owned()))
}

/// Compile `entry` into a standalone executable.
pub fn compile(entry: &str, opts: &CompileOptions) -> Result<CompileReport, CompileError> {
    let entry_path = Path::new(entry);
    if !entry_path.is_file() {
        return Err(err(
            "E_ENTRY",
            format!("{entry} is not a file (sofuu compile needs an entry .js/.ts)"),
        ));
    }

    let output = resolve_output(entry_path, opts.output.as_deref())?;
    let output_str = output.to_string_lossy().into_owned();

    let entry_bytes = std::fs::read(entry_path)
        .map_err(|e| err("E_ENTRY", format!("cannot read {entry}: {e}")))?;

    /* C2: the policy is the SAME document the runtime and `sofuu policy
     * check` read (`.sofuu/policy.json` shape), parsed once before any source
     * work so a malformed policy fails at the flag that caused it. */
    let policy_doc: Option<(serde_json::Value, Vec<u8>)> = match opts.policy.as_deref() {
        Some(path) => {
            let bytes = std::fs::read(path)
                .map_err(|e| err("E_STRICT_POLICY", format!("--policy {path}: {e}")))?;
            let doc: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| {
                err(
                    "E_STRICT_POLICY",
                    format!("--policy {path} is not valid JSON: {e}"),
                )
            })?;
            if !doc.is_object() {
                return Err(err(
                    "E_STRICT_POLICY",
                    format!("--policy {path} must contain a JSON object"),
                ));
            }
            Some((doc, bytes))
        }
        None => None,
    };
    let budget = match policy_doc
        .as_ref()
        .map(|(doc, _)| Budget::from_policy(doc))
        .transpose()
    {
        Ok(b) => b.unwrap_or_default(),
        Err(e) => {
            return Err(err(
                "E_STRICT_POLICY",
                format!(
                    "--policy {}: {e}",
                    opts.policy.as_deref().unwrap_or("<policy>")
                ),
            ))
        }
    };
    let policy_sha = policy_doc
        .as_ref()
        .map(|(_, bytes)| compiler_strict::sha256_hex(bytes));
    let policy_value = policy_doc.as_ref().map(|(doc, _)| doc);
    let enforce = opts.strict && !opts.dev;
    let require_policy = enforce && !opts.no_policy;
    let mode = if opts.dev {
        "dev-unverified"
    } else if opts.strict {
        "strict"
    } else {
        "relaxed"
    };

    /* A micro artifact boots SofuuRuntime::init_micro(), which omits
     * memory/QTSQ and every agent surface. Refuse the request here, not at
     * the artifact's first launch. */
    if opts.profile == CompileProfile::Micro && opts.embed_brain.is_some() {
        return Err(err(
            "E_COMPILE",
            "--profile micro has no memory/QTSQ; --embed-brain needs lean or full",
        ));
    }

    /* C4: verify an embedded brain NOW, not at the artifact's first launch.
     * `verify_report` is the same scrub `sofuu brain verify` runs: manifest,
     * segment digests, missing files. */
    let mut brain_space: Option<String> = None;
    if let Some(path) = opts.embed_brain.as_deref() {
        match crate::brain_cmd::verify_deep(path) {
            Ok(r) => {
                if r.embedding_dim > 0 {
                    let declared = brain_dim(path)?;
                    if r.embedding_dim != declared as u64 {
                        return Err(err(
                            "E_BRAIN_SPACE_MISMATCH",
                            format!(
                                "--embed-brain {path}: the store verifies as dim {} but its \
                                 manifest header opens as dim {declared} — recall would be corrupt",
                                r.embedding_dim
                            ),
                        ));
                    }
                }
                brain_space = Some(r.embedding_id);
            }
            Err(e) => {
                return Err(err(
                    "E_BRAIN",
                    format!(
                        "--embed-brain {path} failed deep verification ({}): {}. \
                         A brain that fails this scrub would fail its first mount too.",
                        e.code, e.message
                    ),
                ));
            }
        }
    }

    let mut audit = Audit::default();
    let mut source_sha: Option<String> = None;
    /* A .kaze entry is audited on the Kaze source, not the generated JS
     * bootstrap (see bundle_entry). */
    let is_kaze = entry_path.extension().is_some_and(|ext| ext == "kaze");

    let (bytecode_stored, gzipped, bytecode_raw, brain, brain_dim) = if let Ok(Some(existing)) = embedded_payload(&entry_bytes) {
        /* Recompiling an existing artifact. Its source is not on hand, so the
         * recorded audit travels forward — and a strict recompile refuses to
         * launder a relaxed/dev build into a "strict" label it never earned. */
        let previous = existing
            .manifest
            .as_deref()
            .and_then(compiler_strict::parse_manifest);
        let previous_mode = previous
            .as_ref()
            .and_then(|m| m.get("mode"))
            .and_then(|v| v.as_str());
        if enforce && previous_mode != Some("strict") {
            return Err(err(
                "E_STRICT_NO_SOURCE",
                format!(
                    "{entry} is a compiled artifact whose build manifest is '{}' — a strict \
                     recompile needs the source entry, not a bytecode payload",
                    previous_mode.unwrap_or("absent")
                ),
            ));
        }
        if let Some(doc) = previous.as_ref() {
            audit.caps = doc
                .get("capabilities")
                .and_then(|v| v.as_array())
                .map(|caps| {
                    caps.iter()
                        .filter_map(|c| {
                            Some(Capability {
                                op: c.get("op")?.as_str()?.to_string(),
                                target: c.get("target")?.as_str()?.to_string(),
                            })
                        })
                        .collect()
                })
                .unwrap_or_default();
            audit.issues = doc
                .get("issues")
                .map(crate::compiler_strict::Audit::issues_from_json)
                .unwrap_or_default();
        }
        if let Some(first) = audit.blocking() {
            return Err(err(
                "E_COMPILE_STRICT",
                format!(
                    "{entry}: the artifact's recorded build manifest failed a check this \
                     recompile requires ({}) — recompile from source",
                    first.code
                ),
            ));
        }
        let (br, dim) = if opts.embed_brain.is_some() {
            let (bytes, dim) = read_brain(opts.embed_brain.as_deref().unwrap())?;
            (Some(bytes), dim)
        } else {
            (existing.brain, existing.brain_dim)
        };
        let raw_len = existing.bytecode.len() as u64;
        (existing.bytecode, existing.gzipped, raw_len, br, dim)
    } else {
        /* 1. Bundle: one self-contained script, TypeScript stripped per module.
         *    `awaiting` is the CP-007 second form (see the retry in step 2);
         *    a Kaze entry has only one form, so the flag is a no-op there. */
        let mut bundle_entry = |awaiting: bool| -> Result<String, CompileError> {
            /* C2–C4 for a .kaze entry run on the Kaze source (needs: + native
             * check), not on the JS bootstrap: the bootstrap is the runtime's
             * own loader and reads --policy/--config through sofuu.fs by
             * construction. Audit FIRST: a syntax error is a strict finding,
             * not a generator failure. */
            if is_kaze {
                let kaze_src = std::str::from_utf8(&entry_bytes).unwrap_or("");
                let scan = crate::lint_cmd::audit_kaze_source(
                    kaze_src,
                    entry,
                    policy_value,
                    require_policy,
                );
                if enforce && scan.blocking().is_some() {
                    return Err(strict_refusal(entry, &scan));
                }
                audit = scan;
            }
            let source = if is_kaze {
                generate_kaze_agent_bootstrap(entry_path, &entry_bytes)?
            } else {
                let bundled = if awaiting {
                    crate::bundler::bundle_await(entry_path, &crate::npm::npm_resolve)
                } else {
                    crate::bundler::bundle(entry_path, &crate::npm::npm_resolve)
                };
                bundled.map_err(|e| {
                    /* A missing import is a COMPILE error, not a bundler failure
                     * (CP-075): the operator sees E_COMPILE and a specifier they
                     * can act on, never an artifact built around a stub. */
                    match e.strip_prefix("E_COMPILE: ") {
                        Some(rest) => err("E_COMPILE", format!("{entry}: {rest}")),
                        None => err("E_BUNDLE", format!("{entry}: {e}")),
                    }
                })?
            };

            /* C2–C4 on the exact source that will be compiled, for both the
             * ordinary and the top-level-await form. */
            if !is_kaze {
                let scan = crate::lint_cmd::audit_source(&source, entry, policy_value, require_policy);
                if enforce && scan.blocking().is_some() {
                    return Err(strict_refusal(entry, &scan));
                }
                audit = scan;
            }
            source_sha = Some(compiler_strict::sha256_hex(source.as_bytes()));
            Ok(source)
        };
        let source = bundle_entry(false)?;

        /* 2. Compile the bundle. A bare QuickJS runtime is enough: this only has
         *    to parse, so booting the engine here would buy nothing.
         *
         *    CP-007/CP-008: a top-level `await` in the ENTRY cannot parse while
         *    the entry's module body is a synchronous factory, and no eval flag
         *    changes that. So the parser decides: emit the ordinary bundle, and
         *    when it does not parse, re-emit the entry as an async factory once.
         *    An entry that never awaits keeps the synchronous factory (and its
         *    synchronous throw); if the retry fails too, the FIRST error is what
         *    the author gets — never the second form's. */
        let bytecode = match unsafe { compile_source(&source, entry) } {
            Ok(bc) => bc,
            Err(first) => {
                /* A strict refusal is not a parse fallback: the second form
                 * gets re-audited, and its refusal is the one that ships.
                 * Any other retry failure keeps the FIRST error (CP-008). */
                let retry_source = match bundle_entry(true) {
                    Ok(s) => Some(s),
                    Err(e) if e.code.starts_with("E_STRICT") => return Err(e),
                    Err(_) => None,
                };
                let retry = retry_source.and_then(|awaiting| unsafe {
                    compile_source(&awaiting, entry)
                }
                .ok());
                match retry {
                    Some(bc) => bc,
                    None => return Err(err("E_COMPILE", first)),
                }
            }
        };
        let bytecode_raw = bytecode.len() as u64;

        /* 3. Store the bytecode compressed when that actually saves bytes.
         *    `eval_compiled_and_run` sniffs the gzip magic, and the driver
         *    snapshots use the same convention (`.bc.gz`). */
        let (bc_stored, gz) = maybe_gzip(&bytecode);

        /* 4. Optional brain. Refuse early rather than emit an artifact that
         *    cannot open it. */
        let (br, dim) = match opts.embed_brain.as_deref() {
            Some(b) => {
                let (bytes, dim) = read_brain(b)?;
                (Some(bytes), dim)
            }
            None => (None, 0),
        };
        (bc_stored, gz, bytecode_raw, br, dim)
    };

    /* Profile honesty: micro omits memory, ai, kaze, ui, wasm and the agent
     * stack. A surface the audited build requires that init_micro() does not
     * install is refused now, instead of failing when the program first
     * calls it. */
    if opts.profile == CompileProfile::Micro {
        if is_kaze {
            return Err(err(
                "E_COMPILE",
                "--profile micro has no Kaze runtime; use --profile lean or full for .kaze",
            ));
        }
        if let Some(c) = audit
            .caps
            .iter()
            .find(|c| micro_unsupported_surface(&c.op, &c.target))
        {
            return Err(err(
                "E_COMPILE",
                format!("--profile micro lacks {} ({}); use lean or full", c.op, c.target),
            ));
        }
    }

    /* 5. Base binary resolution:
     *    By default (CompileProfile::Lean), the compiler selects the leanest
     *    standalone agent base (`sofuu-agent`), dropping interactive TUI chat,
     *    developer CLI subcommands, and heavy inference engines.
     *    If `--full` / `--with-inference` is selected, or if a custom `--base`
     *    is provided, it uses that binary instead. */
    let self_path = std::env::current_exe()
        .map_err(|e| err("E_SELF", format!("cannot locate this executable: {e}")))?;
    let self_bytes = std::fs::read(&self_path)
        .map_err(|e| err("E_SELF", format!("cannot read {}: {e}", self_path.display())))?;

    let (base_source_bytes, profile_str, base_source_desc) =
        resolve_base_binary(opts, &self_path, &self_bytes)?;

    /* Refuse to clobber the binary we are running from: the rename would
     * succeed on Unix and leave the process mapped to a replaced inode. */
    if same_file(&output, &self_path) || opts.base.as_deref().is_some_and(|b| same_file(&output, Path::new(b))) {
        return Err(err(
            "E_OUTPUT",
            format!("{output_str} is the running or base binary — choose another output path"),
        ));
    }
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                err("E_OUTPUT", format!("cannot create {}: {e}", parent.display()))
            })?;
        }
    }

    let tmp = format!("{output_str}.tmp-{}", std::process::id());
    let staged = match stage_base(&tmp, &base_source_bytes) {
        Ok(v) => v,
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
    };

    /* 6. Strip the base (release builds already are; a debug build shrinks a
     *    lot). Re-read afterwards because strip rewrites __LINKEDIT sizes. */
    let stripped = !opts.no_strip && strip_binary(&tmp);
    let base = if stripped {
        std::fs::read(&tmp)
            .map_err(|e| err("E_OUTPUT", format!("cannot re-read {tmp}: {e}")))?
    } else {
        staged
    };

    /* C5: the build manifest travels INSIDE the payload, so `inspect-binary`
     * can answer "what is this, what did it declare, was the gate satisfied?"
     * offline and without executing a single byte of the program. */
    let bytecode_sha = compiler_strict::sha256_hex(&bytecode_stored);
    let brain_sha = brain.as_deref().map(compiler_strict::sha256_hex);
    let brain_meta = brain_sha
        .as_deref()
        .map(|sha| (sha, brain_dim as u64, brain_space.as_deref().unwrap_or("")));
    let manifest = compiler_strict::build_manifest(&ManifestSpec {
        profile: profile_str,
        mode,
        entry: entry_path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| entry.to_string())
            .as_str(),
        source_sha256: source_sha.as_deref(),
        bytecode_sha256: &bytecode_sha,
        bytecode_raw,
        bytecode_stored: bytecode_stored.len() as u64,
        gzipped,
        policy_sha256: policy_sha.as_deref(),
        brain: brain_meta,
        budget: &budget,
        audit: &audit,
        boot_probe_required: opts.verify && !opts.dev,
    });
    for issue in audit.issues.iter().filter(|i| !i.fatal) {
        eprintln!(
            "\x1b[33mwarning:\x1b[0m {}:{} {}",
            Path::new(entry)
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| entry.to_string()),
            issue.line,
            issue.message
        );
    }

    let payload = encode_payload_with_manifest(
        entry_path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| entry.to_string())
            .as_str(),
        &bytecode_stored,
        gzipped,
        brain.as_deref(),
        brain_dim,
        Some(&manifest),
    );

    /* On Mach-O the load commands have to grow with the file, or the kernel
     * and codesign both reject the result. Patching the base BEFORE appending
     * keeps the helper's invariant simple: the last segment ends at EOF now
     * and must end at EOF after the payload lands. A cross-compiled ELF/PE
     * base (--target) is left byte-for-byte intact and is not codesigned. */
    let sig_block = build_payload_signature(&payload).map_err(|e| err("E_SIGN", e))?;
    let base_is_macho = base.len() >= 4
        && base[0] == 0xcf
        && base[1] == 0xfa
        && base[2] == 0xed
        && base[3] == 0xfe;
    #[cfg(target_os = "macos")]
    let mut base = base;
    #[cfg(target_os = "macos")]
    if base_is_macho {
        macho_extend_last_segment(
            &mut base,
            payload.len() as u64 + sig_block.as_ref().map_or(0, |b| b.len() as u64) + TRAILER_LEN as u64,
        )
        .map_err(|e| err("E_SIGN", e))?;
    }

    let artifact = assemble_with_signature(&base, &payload, sig_block.as_deref());
    let mut f = std::fs::File::create(&tmp)
        .map_err(|e| err("E_OUTPUT", format!("cannot write {tmp}: {e}")))?;
    if let Err(e) = f.write_all(&artifact).and_then(|_| f.sync_all()) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err("E_OUTPUT", format!("cannot write {tmp}: {e}")));
    }
    drop(f);

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Err(e) = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755)) {
            let _ = std::fs::remove_file(&tmp);
            return Err(err("E_OUTPUT", format!("cannot chmod {tmp}: {e}")));
        }
    }

    #[cfg(target_os = "macos")]
    let signed = if base_is_macho {
        match adhoc_sign(&tmp) {
            Ok(signed) => signed,
            Err(e) => {
                let _ = std::fs::remove_file(&tmp);
                return Err(e);
            }
        }
    } else {
        false
    };
    #[cfg(not(target_os = "macos"))]
    let signed = false;

    /* C6: never declare compilation done on static analysis alone. The real
     * emitted binary is booted in verification mode BEFORE it is published;
     * a failure deletes the temp artifact and reports what it said. */
    if opts.verify && !opts.dev {
        if let Err(e) = aot_verify(&tmp) {
            let _ = std::fs::remove_file(&tmp);
            return Err(err(
                "E_COMPILE_VERIFY_FAILED",
                format!("the emitted artifact failed its boot probe: {e}"),
            ));
        }
    }

    if let Err(e) = std::fs::rename(&tmp, &output) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err("E_OUTPUT", format!("cannot publish {output_str}: {e}")));
    }

    let total_on_disk = std::fs::metadata(&output)
        .map(|m| m.len())
        .unwrap_or(artifact.len() as u64);

    Ok(CompileReport {
        output: output_str,
        total: total_on_disk,
        base: base.len() as u64,
        payload: payload.len() as u64,
        bytecode_raw,
        bytecode_stored: bytecode_stored.len() as u64,
        gzipped,
        brain: brain.as_ref().map(|b| b.len() as u64),
        signed,
        stripped,
        profile: profile_str,
        base_source: base_source_desc,
        mode,
        manifest: Some(manifest.len() as u64),
        verified: opts.verify && !opts.dev,
    })
}

/// Write the running executable to `tmp` and return the base bytes a payload
/// can be appended to.
///
/// On macOS that means dropping the code signature (`codesign` rewrites the
/// load commands and truncates the blob) and then, if an earlier compile left
/// a payload, truncating it and shrinking __LINKEDIT back to where it was.
/// Elsewhere the trailer is at EOF to begin with and the payload is pure
/// trailing data.
#[cfg(target_os = "macos")]
fn stage_base(tmp: &str, self_bytes: &[u8]) -> Result<Vec<u8>, CompileError> {
    std::fs::write(tmp, self_bytes)
        .map_err(|e| err("E_OUTPUT", format!("cannot stage {tmp}: {e}")))?;
    /* Best effort: an unsigned base has nothing to remove, and that is not an
     * error. A base that IS signed but cannot be stripped fails loudly below
     * (the buried signature makes the final signing step reject the file). */
    let _ = std::process::Command::new("codesign")
        .args(["--remove-signature", tmp])
        .output();

    let mut staged = std::fs::read(tmp)
        .map_err(|e| err("E_OUTPUT", format!("cannot read {tmp}: {e}")))?;
    let n = base_len(&staged);
    if n < staged.len() {
        let dropped = (staged.len() - n) as u64;
        /* Shrink BEFORE truncating: the helper finds the segment by "its file
         * range ends at EOF", which is only true while the old payload is
         * still in the buffer. */
        macho_shrink_last_segment(&mut staged, dropped)
            .map_err(|e| err("E_SIGN", e))?;
        staged.truncate(n);
        std::fs::write(tmp, &staged)
            .map_err(|e| err("E_OUTPUT", format!("cannot stage {tmp}: {e}")))?;
    }
    Ok(staged)
}

#[cfg(not(target_os = "macos"))]
fn stage_base(tmp: &str, self_bytes: &[u8]) -> Result<Vec<u8>, CompileError> {
    /* ELF and PE both tolerate trailing data, so the base is simply the file
     * with any earlier payload truncated off; the temp file carries THAT so
     * the strip pass sees the real base. */
    let base = self_bytes[..base_len(self_bytes)].to_vec();
    std::fs::write(tmp, &base)
        .map_err(|e| err("E_OUTPUT", format!("cannot stage {tmp}: {e}")))?;
    Ok(base)
}

/// Locate the LC_SEGMENT_64 whose file range ends at EOF and return its
/// load-command offset. The last segment is always __LINKEDIT on a linked
/// executable, which is exactly the segment a trailing payload has to live in
/// once the file grows.
#[cfg(target_os = "macos")]
fn last_segment_command(bytes: &[u8]) -> Result<usize, String> {
    const LC_SEGMENT_64: u32 = 0x19;
    const MH_MAGIC_64: u32 = 0xFEED_FACF;
    if bytes.len() < 32 {
        return Err("not a Mach-O executable (too short)".to_string());
    }
    let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    if magic != MH_MAGIC_64 {
        return Err(format!(
            "unsupported Mach-O magic {magic:#010x} — only 64-bit little-endian \
             executables can carry a payload"
        ));
    }
    let ncmds = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
    let eof = bytes.len() as u64;
    let mut off = 32usize;
    let mut found: Option<usize> = None;
    for _ in 0..ncmds {
        if off + 8 > bytes.len() {
            return Err("truncated Mach-O load commands".to_string());
        }
        let cmd = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        let cmdsize = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()) as usize;
        if cmdsize < 8 || off + cmdsize > bytes.len() {
            return Err("corrupt Mach-O load command size".to_string());
        }
        if cmd == LC_SEGMENT_64 && cmdsize >= 72 {
            let fileoff = u64::from_le_bytes(bytes[off + 40..off + 48].try_into().unwrap());
            let filesize = u64::from_le_bytes(bytes[off + 48..off + 56].try_into().unwrap());
            if fileoff.saturating_add(filesize) == eof {
                found = Some(off);
            }
        }
        off += cmdsize;
    }
    found.ok_or_else(|| "no Mach-O segment covers the end of the file".to_string())
}

#[cfg(target_os = "macos")]
fn macho_resize_last_segment(bytes: &mut [u8], delta: i64) -> Result<(), String> {
    let off = last_segment_command(bytes)?;
    let vmsize = u64::from_le_bytes(bytes[off + 32..off + 40].try_into().unwrap()) as i64;
    let filesize = u64::from_le_bytes(bytes[off + 48..off + 56].try_into().unwrap()) as i64;
    let new_vm = vmsize.checked_add(delta).filter(|v| *v >= 0);
    let new_fs = filesize.checked_add(delta).filter(|v| *v >= 0);
    let (Some(new_vm), Some(new_fs)) = (new_vm, new_fs) else {
        return Err("the payload would make the Mach-O segment sizes negative".to_string());
    };
    bytes[off + 32..off + 40].copy_from_slice(&(new_vm as u64).to_le_bytes());
    bytes[off + 48..off + 56].copy_from_slice(&(new_fs as u64).to_le_bytes());
    Ok(())
}

#[cfg(target_os = "macos")]
fn macho_extend_last_segment(bytes: &mut [u8], extra: u64) -> Result<(), String> {
    macho_resize_last_segment(bytes, extra as i64)
}

#[cfg(target_os = "macos")]
fn macho_shrink_last_segment(bytes: &mut [u8], dropped: u64) -> Result<(), String> {
    macho_resize_last_segment(bytes, -(dropped as i64))
}

fn resolve_output(entry: &Path, requested: Option<&str>) -> Result<PathBuf, CompileError> {
    let output = match requested {
        Some(o) if !o.is_empty() => PathBuf::from(o),
        Some(_) => return Err(err("E_USAGE", "-o requires a path")),
        None => {
            let stem = entry.file_stem().ok_or_else(|| {
                err(
                    "E_USAGE",
                    format!("cannot derive an output name from {}", entry.display()),
                )
            })?;
            std::env::current_dir()
                .unwrap_or_else(|_| PathBuf::from("."))
                .join(stem)
        }
    };
    if output.is_dir() {
        return Err(err(
            "E_OUTPUT",
            format!("{} is a directory", output.display()),
        ));
    }
    if same_file(&output, entry) {
        return Err(err(
            "E_OUTPUT",
            format!(
                "the output would overwrite the entry ({}) — pass -o",
                entry.display()
            ),
        ));
    }
    Ok(output)
}

fn same_file(a: &Path, b: &Path) -> bool {
    let ca = std::fs::canonicalize(a).ok();
    let cb = std::fs::canonicalize(b).ok();
    match (ca, cb) {
        (Some(a), Some(b)) => a == b,
        _ => false,
    }
}

fn maybe_gzip(bytecode: &[u8]) -> (Vec<u8>, bool) {
    if bytecode.len() < 1024 {
        return (bytecode.to_vec(), false);
    }
    let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
    if enc.write_all(bytecode).is_err() {
        return (bytecode.to_vec(), false);
    }
    match enc.finish() {
        Ok(z) if z.len() + 64 < bytecode.len() => (z, true),
        _ => (bytecode.to_vec(), false),
    }
}

/// Compile a script to QuickJS bytecode, reporting the parse error verbatim.
unsafe fn compile_source(src: &str, name: &str) -> Result<Vec<u8>, String> {
    use std::ffi::CString;
    let rt = unsafe { qjs::JS_NewRuntime() };
    if rt.is_null() {
        return Err("QuickJS runtime allocation failed".to_string());
    }
    let ctx = unsafe { qjs::JS_NewContext(rt) };
    if ctx.is_null() {
        unsafe { qjs::JS_FreeRuntime(rt) };
        return Err("QuickJS context allocation failed".to_string());
    }
    let result = (|| {
        let c_src = CString::new(src)
            .map_err(|_| "the bundle contains a NUL byte".to_string())?;
        let c_name = CString::new(name).unwrap_or_default();
        /* CP-008: the entry is an ES module (that is what `sofuu run` evals),
         * so its program is compiled the same way. Module scope is where a
         * top-level `await` and `import.meta` are legal at all, and
         * `eval_compiled_and_run` links + evaluates module bytecode through
         * JS_EvalFunction, which handles JS_TAG_MODULE natively. */
        let fun = unsafe {
            qjs::JS_Eval(
                ctx,
                c_src.as_ptr(),
                src.len(),
                c_name.as_ptr(),
                qjs::JS_EVAL_TYPE_MODULE | qjs::JS_EVAL_FLAG_COMPILE_ONLY,
            )
        };
        if unsafe { qjs::is_exception(fun) } {
            let exc = unsafe { qjs::JS_GetException(ctx) };
            let p = unsafe { qjs::sofuu_js_to_cstring(ctx, exc) };
            let msg = if p.is_null() {
                "compile failed".to_string()
            } else {
                let m = unsafe { std::ffi::CStr::from_ptr(p) }
                    .to_string_lossy()
                    .into_owned();
                unsafe { qjs::sofuu_js_free_cstring(ctx, p) };
                m
            };
            unsafe {
                qjs::sofuu_js_free_value(ctx, exc);
                qjs::sofuu_js_free_value(ctx, fun);
            }
            return Err(msg);
        }
        let mut out_len: usize = 0;
        let bc = unsafe { qjs::JS_WriteObject(ctx, &mut out_len, fun, qjs::JS_WRITE_OBJ_BYTECODE) };
        unsafe { qjs::sofuu_js_free_value(ctx, fun) };
        if bc.is_null() || out_len == 0 {
            return Err("QuickJS could not serialize the program".to_string());
        }
        let bytes = unsafe { std::slice::from_raw_parts(bc, out_len) }.to_vec();
        unsafe { qjs::js_free(ctx, bc as *mut std::ffi::c_void) };
        Ok(bytes)
    })();
    unsafe {
        qjs::JS_FreeContext(ctx);
        qjs::JS_FreeRuntime(rt);
    }
    result
}

/// Read the brain file and decide its vector dimension.
///
/// The dimension is part of the artifact because `sofuu.memory.open` requires
/// it and a compiled agent cannot be asked. Both store layouts are read: the
/// segmented manifest carries it in its embedding block, and a flat v1 brain
/// carries it in the `memories` tensor shape.
fn read_brain(path: &str) -> Result<(Vec<u8>, u32), CompileError> {
    let dim = brain_dim(path)?;
    /* The store is the manifest PLUS its `.d/` segments; both travel. */
    let archive = pack_brain(path)?;
    if archive.len() <= 12 {
        return Err(err("E_BRAIN", format!("{path} carries no records")));
    }
    Ok((archive, dim))
}

#[cfg(has_qtsq)]
fn brain_dim(path: &str) -> Result<u32, CompileError> {
    use crate::rt::brain_store as bs;
    unsafe {
        match bs::read_manifest_ex(path) {
            Ok(Some((m, _))) => {
                if let Some(d) = m.embedding.get("dimension").and_then(|v| v.as_u64()) {
                    if d > 0 && d <= u32::MAX as u64 {
                        return Ok(d as u32);
                    }
                }
            }
            /* A container this key cannot open is a real error, not an
             * "unknown shape": embedding it would only move the failure to
             * the artifact's first launch. */
            Err(rc) => {
                return Err(err(
                    "E_BRAIN",
                    format!(
                        "{path}: the container exists but this machine's brain key cannot open it \
                         (codec rc {rc})"
                    ),
                ))
            }
            Ok(None) => { /* flat v1 brain — read the tensor shape below */ }
        }
        if let Ok((c, _)) = bs::container_open_ex(path) {
            let tensor = bs::read_tensor_stream(c, bs::SEGMENT_TENSOR_STREAM);
            bs::container_free(c);
            if let Some((_, dims)) = tensor {
                if dims.len() >= 2 && dims[1] > 0 {
                    return Ok(dims[1]);
                }
            }
        }
    }
    Err(err(
        "E_BRAIN",
        format!("{path}: cannot determine the brain's vector dimension"),
    ))
}

#[cfg(not(has_qtsq))]
fn brain_dim(path: &str) -> Result<u32, CompileError> {
    Err(err(
        "E_BRAIN",
        format!(
            "--embed-brain {path}: this build has no QTSQ codec, so it could neither embed nor \
             open a brain — build with QTSQ first"
        ),
    ))
}

/* Not on Mach-O: `codesign --remove-signature` leaves __LINKEDIT's
 * bookkeeping in a state `strip` refuses ("link edit information does not fill
 * the __LINKEDIT segment"), and re-stripping a binary whose payload lives in
 * that very segment buys nothing — the release profile already strips. ELF and
 * PE keep the best-effort pass. */
#[cfg(all(unix, not(target_os = "macos")))]
fn strip_binary(path: &str) -> bool {
    std::process::Command::new("strip")
        .arg("--strip-unneeded")
        .arg(path)
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

#[cfg(not(all(unix, not(target_os = "macos"))))]
fn strip_binary(path: &str) -> bool {
    let _ = path;
    false
}

/// Ad-hoc signature, required after appending bytes to a Mach-O: the kernel
/// validates the signature over the whole file, and the payload invalidated
/// the one cargo produced.
#[cfg(target_os = "macos")]
fn adhoc_sign(path: &str) -> Result<bool, CompileError> {
    match std::process::Command::new("codesign")
        .args(["-s", "-", "-f", path])
        .output()
    {
        Ok(out) if out.status.success() => Ok(true),
        Ok(out) => Err(err(
            "E_SIGN",
            format!(
                "codesign failed on {path}: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ),
        )),
        Err(e) => Err(err(
            "E_SIGN",
            format!("cannot run codesign ({e}) — the artifact would be killed on launch"),
        )),
    }
}

fn generate_kaze_agent_bootstrap(entry_path: &Path, kaze_bytes: &[u8]) -> Result<String, CompileError> {
    let kaze_src = String::from_utf8(kaze_bytes.to_vec())
        .map_err(|e| err("E_KAZE_SRC", format!("{}: not valid UTF-8: {e}", entry_path.display())))?;

    crate::sfs::check_source(&kaze_src, &entry_path.to_string_lossy())
        .map_err(|e| err("E_KAZE_CHECK", e.render()))?;

    let file_stem = entry_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|&s| s != "agent" && s != "main")
        .or_else(|| {
            entry_path
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
        })
        .unwrap_or("agent");

    let prepared_meta = crate::sfs::prepare(&kaze_src, &entry_path.to_string_lossy()).ok();
    let default_entry = prepared_meta.as_ref().and_then(|p| {
        if p.items.iter().any(|i| i.name == "main") {
            Some("main".to_string())
        } else {
            p.items
                .iter()
                .find(|i| matches!(i.tag.as_str(), "action" | "filter" | "check"))
                .map(|i| i.name.clone())
        }
    });
    let default_entry_json = serde_json::to_string(&default_entry).unwrap_or_else(|_| "null".to_string());

    let mut routine_signatures: std::collections::HashMap<String, Vec<String>> = std::collections::HashMap::new();
    if let Some(ref p) = prepared_meta {
        for item in &p.items {
            routine_signatures.insert(item.name.clone(), item.params.clone());
        }
    }
    let routine_signatures_json = serde_json::to_string(&routine_signatures).unwrap_or_else(|_| "{}".to_string());

    let kaze_needs: Vec<String> = prepared_meta
        .as_ref()
        .map(|p| p.needs.clone())
        .unwrap_or_default();
    let kaze_needs_json = serde_json::to_string(&kaze_needs).unwrap_or_else(|_| "[]".to_string());
    let kaze_source_json = serde_json::to_string(&kaze_src).unwrap_or_else(|_| "\"\"".to_string());
    let kaze_name_json = serde_json::to_string(file_stem).unwrap_or_else(|_| "\"agent\"".to_string());
    /* The name a diagnostic should carry: the entry's own file name. The
     * artifact is portable, so the path it was compiled from is not. */
    let kaze_source_name = entry_path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "agent".to_string());
    let kaze_source_name_json =
        serde_json::to_string(&kaze_source_name).unwrap_or_else(|_| "\"agent\"".to_string());

    let bootstrap = format!(r##"
(function() {{
    // A separately installed lean/custom base may be older than the compiler.
    // Do not let it execute this agent with the old fabricated-result host.
    if (typeof sofuu === 'undefined' || !sofuu.kaze || sofuu.kaze.capabilityGate !== 'fail-closed-1' || sofuu.kaze.embeddedBoundary !== 'fs-and-args-1') {{
        console.error('E_KAZE_RUNTIME: incompatible Kaze runtime; rebuild the Sofuu base binary');
        if (typeof process !== 'undefined' && process.exit) process.exit(1);
        return;
    }}
    var kazeSource = {kaze_source_json};
    var kazeName = {kaze_name_json};
    var kazeSourceName = {kaze_source_name_json};
    var kazeNeeds = {kaze_needs_json};
    var defaultEntry = {default_entry_json};
    var routineSignatures = {routine_signatures_json};

    /* A declared family that leaves the Kaze VM as an owned request needs the
     * asynchronous coordinator. The synchronous host has no model and no MCP
     * connection, so it would refuse the call instead of performing it. */
    function asyncFamily(declared) {{
        if (declared === 'ai' || declared === 'tool' || declared === 'tools' || declared === 'agent' || declared === 'model' || declared === 'llm') return true;
        var open = declared.indexOf('(');
        var close = declared.lastIndexOf(')');
        if (open === -1 || close < open) return false;
        var inner = declared.slice(open + 1, close).replace(/^["']/, '').replace(/["']$/, '');
        return inner === 'ai' || inner === 'tool' || inner === 'tools' || inner === 'agent' || inner === 'model' || inner === 'llm';
    }}
    var needsAsync = false;
    for (var nf = 0; nf < kazeNeeds.length; nf++) {{
        if (asyncFamily(kazeNeeds[nf])) {{ needsAsync = true; break; }}
    }}

    /* ---- resolved options ------------------------------------------------
     * One option set, written by three tiers: the command line, the
     * environment and the configuration file. The command line is final, the
     * environment beats the file, and the file fills what nobody else set.
     * Nothing here names a provider, a model, an endpoint or a business
     * default: the operator's own selection travels through unchanged. */
    var optCaps = Object.create(null);
    var optGrants = [];
    var optCapSource = Object.create(null);
    var optPolicyDoc = null;
    var optPolicyText = null;
    var optPins = Object.create(null);
    var optSim = null;
    var optEntry = defaultEntry;
    var optFuel = 200000;
    var optTimeoutMs = null;
    var optHeapBytes = null;
    var optTicks = null;
    var optTickMs = null;
    var optAi = null;
    var optMcp = null;
    var optSource = Object.create(null);
    var cliArgs = Object.create(null);
    var args = Object.create(null);
    var positionals = [];

    /* The configuration file owns these names; they are never routine
     * arguments. */
    var configKeys = ['args', 'entry', 'fuel', 'interval', 'every', 'daemon', 'caps',
        'grants', 'policy', 'policyJson', 'policyPath', 'pins', 'sim', 'timeoutMs',
        'heapBytes', 'ticks', 'tickMs', 'ai', 'mcp', 'config'];
    /* The environment spells the same options in its own upper-case names. */
    var envKeys = ['args', 'entry', 'fuel', 'interval', 'every', 'daemon', 'caps',
        'grants', 'policy', 'policy_json', 'policy_path', 'pins', 'sim',
        'timeout_ms', 'heap_bytes', 'ticks', 'tick_ms', 'ai', 'mcp', 'config'];

    function fail(code, message) {{
        var line = code + ': ' + message;
        if (typeof process !== 'undefined' && process.stderr && process.stderr.write) {{
            process.stderr.write(line + '\n');
        }} else {{
            console.error(line);
        }}
        if (typeof process !== 'undefined' && process.exit) process.exit(1);
    }}

    /* A numeric option. The runtime enforces its own range; this refuses a
     * value that is not a number, so a typo is an error and not a setting
     * that silently keeps its default. */
    function wholeNumber(value, name, minimum) {{
        if (typeof value === 'number' && isFinite(value) && Math.floor(value) === value && value >= minimum) return value;
        if (typeof value === 'string' && /^[0-9]+$/.test(value.trim())) {{
            var parsed = parseInt(value.trim(), 10);
            if (parsed >= minimum) return parsed;
        }}
        fail('E_KAZE_ARGS', name + ' must be a whole number of at least ' + minimum);
        return null;
    }}

    /* Claim an option for a tier. The command line is final, the environment
     * beats the configuration file, and the file fills the rest. */
    function claim(name, tier) {{
        var current = optSource[name];
        if (current === 'cli') return false;
        if (current === 'env' && tier === 'config') return false;
        optSource[name] = tier;
        return true;
    }}

    function grantCap(family, backend, tier) {{
        var current = optCapSource[family];
        if (current === 'cli') return true;
        if (current === 'env' && tier === 'config') return true;
        optCapSource[family] = tier;
        optCaps[family] = backend ? backend : true;
        if (optGrants.indexOf(family) === -1) optGrants.push(family);
        return true;
    }}

    /* "family" or "family=backend" — the one spelling every tier uses. */
    function parseCapSpec(spec, tier) {{
        var text = String(spec).trim();
        if (!text) {{ fail('E_CAP_INVALID', 'a capability grant needs a family'); return false; }}
        var eq = text.indexOf('=');
        var family = (eq === -1 ? text : text.slice(0, eq)).trim();
        var backend = (eq === -1 ? '' : text.slice(eq + 1)).trim();
        if (!family) {{ fail('E_CAP_INVALID', 'a capability grant needs a family'); return false; }}
        if (eq !== -1 && !backend) {{ fail('E_CAP_INVALID', "'" + family + "' needs a backend name"); return false; }}
        return grantCap(family, backend, tier);
    }}

    function parsePinSpec(spec, name) {{
        var text = String(spec).trim();
        var eq = text.indexOf('=');
        if (eq <= 0) {{ fail('E_KAZE_ARGS', name + ' expects name=<0..65535>'); return null; }}
        var pinName = text.slice(0, eq).trim();
        var pinRaw = text.slice(eq + 1).trim();
        if (!pinName || !/^[0-9]+$/.test(pinRaw) || parseInt(pinRaw, 10) > 65535) {{
            fail('E_KAZE_ARGS', name + ' expects name=<0..65535>');
            return null;
        }}
        return [pinName, parseInt(pinRaw, 10)];
    }}

    function parseSimPairs(spec, name) {{
        var out = {{}};
        var pairs = String(spec).split(',');
        for (var si = 0; si < pairs.length; si++) {{
            var pair = pairs[si].trim();
            if (!pair) continue;
            var eq = pair.indexOf('=');
            if (eq <= 0) {{ fail('E_CAP_INVALID', name + ' expects key=value'); return null; }}
            out[pair.slice(0, eq).trim()] = pair.slice(eq + 1).trim();
        }}
        return out;
    }}

    /* The deny-all policy `--no-policy` selects. It is a policy, not the
     * absence of one: every capability call is refused by a rule the
     * runtime evaluates, so the refusal never depends on a missing document
     * happening to be read as a refusal. */
    function denyAllPolicy() {{
        return {{ tools: {{ deny: ['kaze.*'] }} }};
    }}

    /* The capability families `--sim` must never answer for. The
     * robotics/drone exception covers physical behaviour only: a simulated
     * AI, tool, memory or alert result is not a machine state, and a
     * simulator that could answer for one would be a general-purpose
     * substitute. */
    var nonPhysicalSimKeys = ['ai', 'tool', 'memory', 'alert', 'policy', 'log'];

    function physicalSimOnly(pairs, name) {{
        for (var simKey in pairs) {{
            if (nonPhysicalSimKeys.indexOf(simKey) === -1) continue;
            fail('E_CAP_INVALID', name + " cannot set '" + simKey + "': a simulated " + simKey +
                ' result is not permitted; --sim only sets the initial physical machine state of a drone=sim / rover=sim test');
            return false;
        }}
        return true;
    }}

    /* A structured option spelled as text (the environment and the command
     * line carry JSON). Anything that is not a JSON object is a
     * configuration error, not a value to be ignored. */
    function jsonObjectOption(text, name) {{
        var value = null;
        try {{
            value = JSON.parse(text);
        }} catch (parseErr) {{
            fail('E_CONFIG', name + ' must be a JSON object');
            return null;
        }}
        if (!value || typeof value !== 'object' || Array.isArray(value)) {{
            fail('E_CONFIG', name + ' must be a JSON object');
            return null;
        }}
        return value;
    }}

    function parseInterval(s, name) {{
        var label = name || '--every';
        var text = ('' + s).trim().toLowerCase();
        if (!text) {{ fail('E_KAZE_ARGS', label + ' needs a duration'); return null; }}
        var units = [['ms', 1, 10], ['s', 1000, 100], ['m', 60000, 1000], ['h', 3600000, 1000], ['d', 86400000, 1000]];
        for (var ui = 0; ui < units.length; ui++) {{
            var suffix = units[ui][0];
            if (!text.endsWith(suffix)) continue;
            var amount = durationAmount(text.slice(0, text.length - suffix.length));
            if (amount === null) {{ fail('E_KAZE_ARGS', label + ' expects a positive number of ' + suffix); return null; }}
            return Math.max(units[ui][2], Math.round(amount * units[ui][1]));
        }}
        var plain = durationAmount(text);
        if (plain === null) {{ fail('E_KAZE_ARGS', label + ' expects a duration such as 500ms, 2s, 10m, 1h or 1d'); return null; }}
        return plain >= 100 ? Math.round(plain) : Math.round(plain * 1000);
    }}

    /* A plain, finite, positive number. Anything else is not a duration, and
     * a duration that cannot be read must not silently become the default:
     * a supervisor that runs every 5s because the operator wrote "5x" is not
     * the supervisor the operator asked for. */
    function durationAmount(text) {{
        if (!/^[0-9]+(\.[0-9]+)?$/.test(text)) return null;
        var amount = Number(text);
        if (!isFinite(amount) || amount <= 0) return null;
        return amount;
    }}

    /* A policy file is read as text and handed to the runtime, which parses it
     * strictly: a duplicate key is an error there, not a rule that silently
     * disappears here. */
    function readPolicyFile(path) {{
        try {{
            if (!sofuu.fs || !sofuu.fs.readFileSync) throw new Error('policy file access is unavailable');
            return '' + sofuu.fs.readFileSync(path, 'utf8');
        }} catch (policyErr) {{
            fail('E_CAP_DENIED', 'cannot read policy ' + path + ': ' + (policyErr && policyErr.message ? policyErr.message : policyErr));
            return null;
        }}
    }}

    var argv = (typeof process !== 'undefined' && process.argv) ? process.argv.slice(2) : [];
    if (argv.indexOf('--help') !== -1 || argv.indexOf('-h') !== -1) {{
        console.log("Usage: " + kazeName + " [options] [positional args...]\n\n" +
            "Autonomous AI Agent powered by Kaze & Sofuu.\n\n" +
            "Options:\n" +
            "  -c, --config <file>    Load configuration from JSON file (default: ./agent.config.json)\n" +
            "  --arg key=val          Pass named argument (parsed as JSON primitive if valid)\n" +
            "  --entry <name>         Routine to execute (default: " + (defaultEntry ? "'" + defaultEntry + "'" : "auto") + ")\n" +
            "  -d, --daemon           Run continuous 24/7 autonomous supervisor loop\n" +
            "  --every <interval>     Supervisor cycle interval (e.g. 500ms, 2s, 10s, 1m, 1h; default: 5s)\n" +
            "  --interval <interval>  Alias for --every\n" +
            "  --fuel <n>             Instruction budget limit (default: 200000)\n" +
            "  --cap <family>[=<backend>]  Grant a capability family and the backend behind it\n" +
            "  --policy <file>        Load the explicit capability policy\n" +
            "  --no-policy            Run under a deny-all policy (every capability call is refused)\n" +
            "  --pin <name>=<line>    Configure a device pin\n" +
            "  --sim <key=value,...>  Physical test state; requires an explicit simulator\n" +
            "  --ai <json>            Backend configuration for the ai family\n" +
            "  --mcp <json>           Backend configuration for MCP servers\n" +
            "  --timeout <ms>         Overall run deadline in milliseconds\n" +
            "  --heap-kb <n>          Heap budget in kilobytes\n" +
            "  --ticks <n>            Supervisor ticks after the entry finishes\n" +
            "  --tick-ms <ms>         Supervisor tick interval in milliseconds\n" +
            "  -i, --interactive      Launch interactive Agent TUI shell\n" +
            "  -h, --help             Show this help message\n\n" +
            "Configuration Precedence (Production 12-Factor):\n" +
            "  1. CLI Arguments (--arg / positionals)\n" +
            "  2. Environment Variables (AGENT_<PARAM> / SOFUU_<PARAM>)\n" +
            "  3. Configuration File (--config <path> / ./agent.config.json)\n\n" +
            "Configuration File Keys:\n" +
            "  entry, fuel, every, daemon, caps, grants, policy, policyJson, policyPath,\n" +
            "  pins, sim, timeoutMs, heapBytes, ticks, tickMs, ai, mcp, args\n\n" +
            "Environment: the same names in upper case (AGENT_ENTRY, AGENT_FUEL,\n" +
            "  AGENT_CAPS, AGENT_POLICY, AGENT_AI, ...); ai and mcp carry a JSON object.\n");
        return;
    }}

    var isInteractive = argv.indexOf('--interactive') !== -1 || argv.indexOf('-i') !== -1;
    var isDaemon = argv.indexOf('--daemon') !== -1 || argv.indexOf('-d') !== -1;
    var explicitDaemon = isDaemon;
    var intervalMs = 5000;
    var intervalRaw = '5s';
    var explicitConfigFile = null;
    var policyPath = null;
    var policyRefused = false;

    /* The value of `--name value` or `--name=value`. */
    function flagValue(flag, name, code) {{
        if (flag.indexOf('=') !== -1) return flag.slice(flag.indexOf('=') + 1);
        if (i + 1 < argv.length) return argv[++i];
        fail(code || 'E_KAZE_ARGS', name + ' needs a value');
        return null;
    }}

    for (var i = 0; i < argv.length; i++) {{
        var a = argv[i];
        if (a === '--interactive' || a === '-i') continue;
        if (a === '--daemon' || a === '-d') {{
            isDaemon = true;
            explicitDaemon = true;
            optSource.daemon = 'cli';
            continue;
        }}
        if (a === '--every' || a === '--interval') {{
            intervalRaw = flagValue(a, a);
            if (intervalRaw === null) return;
            intervalMs = parseInterval(intervalRaw, a);
            if (intervalMs === null) return;
            isDaemon = true;
            explicitDaemon = true;
            optSource.interval = 'cli';
        }} else if (a.startsWith('--every=') || a.startsWith('--interval=')) {{
            intervalRaw = a.slice(a.indexOf('=') + 1);
            intervalMs = parseInterval(intervalRaw, a);
            if (intervalMs === null) return;
            isDaemon = true;
            explicitDaemon = true;
            optSource.interval = 'cli';
        }} else if (a === '--config' || a === '-c') {{
            explicitConfigFile = flagValue(a, '--config');
            if (explicitConfigFile === null) return;
        }} else if (a.startsWith('--config=')) {{
            explicitConfigFile = a.slice(9);
        }} else if (a.startsWith('-c=')) {{
            explicitConfigFile = a.slice(3);
        }} else if (a === '--entry') {{
            optEntry = flagValue(a, '--entry');
            if (optEntry === null) return;
            optSource.entry = 'cli';
        }} else if (a.startsWith('--entry=')) {{
            optEntry = a.slice(8);
            optSource.entry = 'cli';
        }} else if (a === '--cap') {{
            var capVal = flagValue(a, '--cap', 'E_CAP_INVALID');
            if (capVal === null) return;
            if (!parseCapSpec(capVal, 'cli')) return;
        }} else if (a.startsWith('--cap=')) {{
            if (!parseCapSpec(a.slice(a.indexOf('=') + 1), 'cli')) return;
        }} else if (a === '--policy') {{
            policyPath = flagValue(a, '--policy', 'E_CAP_DENIED');
            if (policyPath === null) return;
        }} else if (a.startsWith('--policy=')) {{
            policyPath = a.slice(a.indexOf('=') + 1);
        }} else if (a === '--no-policy') {{
            policyRefused = true;
            optSource.policy = 'cli';
            /* A deny-all policy, not an absent one: the run must be refused
             * by a rule, and the refusal must not depend on a missing
             * document being read as a refusal somewhere else. */
            optPolicyDoc = denyAllPolicy();
        }} else if (a === '--pin') {{
            var pinVal = flagValue(a, '--pin');
            if (pinVal === null) return;
            var cliPin = parsePinSpec(pinVal, '--pin');
            if (cliPin === null) return;
            optPins[cliPin[0]] = cliPin[1];
            optSource.pins = 'cli';
        }} else if (a.startsWith('--pin=')) {{
            var cliPin2 = parsePinSpec(a.slice(a.indexOf('=') + 1), '--pin');
            if (cliPin2 === null) return;
            optPins[cliPin2[0]] = cliPin2[1];
            optSource.pins = 'cli';
        }} else if (a === '--sim') {{
            var simVal = flagValue(a, '--sim', 'E_CAP_INVALID');
            if (simVal === null) return;
            var cliSim = parseSimPairs(simVal, '--sim');
            if (cliSim === null) return;
            if (!physicalSimOnly(cliSim, '--sim')) return;
            optSim = cliSim;
            optSource.sim = 'cli';
        }} else if (a.startsWith('--sim=')) {{
            var cliSim2 = parseSimPairs(a.slice(a.indexOf('=') + 1), '--sim');
            if (cliSim2 === null) return;
            if (!physicalSimOnly(cliSim2, '--sim')) return;
            optSim = cliSim2;
            optSource.sim = 'cli';
        }} else if (a === '--ai') {{
            var aiVal = flagValue(a, '--ai', 'E_CONFIG');
            if (aiVal === null) return;
            var cliAi = jsonObjectOption(aiVal, '--ai');
            if (cliAi === null) return;
            optAi = cliAi;
            optSource.ai = 'cli';
        }} else if (a.startsWith('--ai=')) {{
            var cliAi2 = jsonObjectOption(a.slice(a.indexOf('=') + 1), '--ai');
            if (cliAi2 === null) return;
            optAi = cliAi2;
            optSource.ai = 'cli';
        }} else if (a === '--mcp') {{
            var mcpVal = flagValue(a, '--mcp', 'E_CONFIG');
            if (mcpVal === null) return;
            var cliMcp = jsonObjectOption(mcpVal, '--mcp');
            if (cliMcp === null) return;
            optMcp = cliMcp;
            optSource.mcp = 'cli';
        }} else if (a.startsWith('--mcp=')) {{
            var cliMcp2 = jsonObjectOption(a.slice(a.indexOf('=') + 1), '--mcp');
            if (cliMcp2 === null) return;
            optMcp = cliMcp2;
            optSource.mcp = 'cli';
        }} else if (a === '--fuel') {{
            var fuelRaw = flagValue(a, '--fuel');
            if (fuelRaw === null) return;
            var cliFuel = wholeNumber(fuelRaw, '--fuel', 0);
            if (cliFuel === null) return;
            optFuel = cliFuel;
            optSource.fuel = 'cli';
        }} else if (a.startsWith('--fuel=')) {{
            var cliFuel2 = wholeNumber(a.slice(7), '--fuel', 0);
            if (cliFuel2 === null) return;
            optFuel = cliFuel2;
            optSource.fuel = 'cli';
        }} else if (a === '--timeout') {{
            var timeoutRaw = flagValue(a, '--timeout');
            if (timeoutRaw === null) return;
            var cliTimeout = wholeNumber(timeoutRaw, '--timeout', 1);
            if (cliTimeout === null) return;
            optTimeoutMs = cliTimeout;
            optSource.timeout = 'cli';
        }} else if (a.startsWith('--timeout=')) {{
            var cliTimeout2 = wholeNumber(a.slice(10), '--timeout', 1);
            if (cliTimeout2 === null) return;
            optTimeoutMs = cliTimeout2;
            optSource.timeout = 'cli';
        }} else if (a === '--heap-kb') {{
            var heapRaw = flagValue(a, '--heap-kb');
            if (heapRaw === null) return;
            var cliHeap = wholeNumber(heapRaw, '--heap-kb', 0);
            if (cliHeap === null) return;
            optHeapBytes = cliHeap * 1024;
            optSource.heap = 'cli';
        }} else if (a.startsWith('--heap-kb=')) {{
            var cliHeap2 = wholeNumber(a.slice(10), '--heap-kb', 0);
            if (cliHeap2 === null) return;
            optHeapBytes = cliHeap2 * 1024;
            optSource.heap = 'cli';
        }} else if (a === '--ticks') {{
            var ticksRaw = flagValue(a, '--ticks');
            if (ticksRaw === null) return;
            var cliTicks = wholeNumber(ticksRaw, '--ticks', 0);
            if (cliTicks === null) return;
            optTicks = cliTicks;
            optSource.ticks = 'cli';
        }} else if (a.startsWith('--ticks=')) {{
            var cliTicks2 = wholeNumber(a.slice(8), '--ticks', 0);
            if (cliTicks2 === null) return;
            optTicks = cliTicks2;
            optSource.ticks = 'cli';
        }} else if (a === '--tick-ms') {{
            var tickRaw = flagValue(a, '--tick-ms');
            if (tickRaw === null) return;
            var cliTick = wholeNumber(tickRaw, '--tick-ms', 1);
            if (cliTick === null) return;
            optTickMs = cliTick;
            optSource.tick = 'cli';
        }} else if (a.startsWith('--tick-ms=')) {{
            var cliTick2 = wholeNumber(a.slice(10), '--tick-ms', 1);
            if (cliTick2 === null) return;
            optTickMs = cliTick2;
            optSource.tick = 'cli';
        }} else if (a === '--arg') {{
            var argPair = flagValue(a, '--arg');
            if (argPair === null) return;
            var argEq = argPair.indexOf('=');
            if (argEq <= 0) {{ fail('E_KAZE_ARGS', '--arg expects name=value'); return; }}
            var argKey = argPair.slice(0, argEq).trim();
            var argRaw = argPair.slice(argEq + 1).trim();
            if (!argKey) {{ fail('E_KAZE_ARGS', '--arg expects name=value'); return; }}
            try {{ cliArgs[argKey] = JSON.parse(argRaw); }} catch (_) {{ cliArgs[argKey] = argRaw; }}
        }} else if (a.startsWith('--arg=')) {{
            var argPair2 = a.slice(6);
            var argEq2 = argPair2.indexOf('=');
            if (argEq2 <= 0) {{ fail('E_KAZE_ARGS', '--arg expects name=value'); return; }}
            var argKey2 = argPair2.slice(0, argEq2).trim();
            var argRaw2 = argPair2.slice(argEq2 + 1).trim();
            if (!argKey2) {{ fail('E_KAZE_ARGS', '--arg expects name=value'); return; }}
            try {{ cliArgs[argKey2] = JSON.parse(argRaw2); }} catch (_) {{ cliArgs[argKey2] = argRaw2; }}
        }} else if (!a.startsWith('-')) {{
            positionals.push(a);
        }}
    }}

    if (policyPath && policyRefused) {{
        fail('E_CAP_DENIED', '--policy and --no-policy are mutually exclusive');
        return;
    }}
    if (policyPath) {{
        optPolicyText = readPolicyFile(policyPath);
        if (optPolicyText === null) return;
        optSource.policy = 'cli';
    }}

    /* ---- configuration file ---------------------------------------------
     * The file is the lowest tier: it fills the options the command line and
     * the environment left alone, and it is the only place a routine's own
     * arguments are configured. */
    var env = (typeof process !== 'undefined' && process.env) ? process.env : null;
    var envNorm = Object.create(null);
    if (env) {{
        for (var envKey in env) {{
            var normKey = null;
            var normTier = null;
            if (envKey.startsWith('AGENT_')) {{ normKey = envKey.slice(6).toLowerCase(); normTier = 'agent'; }}
            else if (envKey.startsWith('SOFUU_')) {{ normKey = envKey.slice(6).toLowerCase(); normTier = 'sofuu'; }}
            if (!normKey) continue;
            if (!envNorm[normKey]) envNorm[normKey] = Object.create(null);
            envNorm[normKey][normTier] = env[envKey];
        }}
    }}
    function envValue(name) {{
        var entry = envNorm[name];
        if (!entry) return null;
        if (entry.agent !== undefined && entry.agent !== '') return entry.agent;
        if (entry.sofuu !== undefined && entry.sofuu !== '') return entry.sofuu;
        return null;
    }}

    var configFileToLoad = explicitConfigFile;
    var envConfig = envValue('config');
    if (!configFileToLoad && envConfig) configFileToLoad = envConfig;
    if (!configFileToLoad && typeof sofuu !== 'undefined' && sofuu.fs && sofuu.fs.existsSync) {{
        var autoCandidates = [
            './agent.config.json',
            './' + kazeName + '.config.json',
            './config.json'
        ];
        for (var cIdx = 0; cIdx < autoCandidates.length; cIdx++) {{
            if (sofuu.fs.existsSync(autoCandidates[cIdx])) {{
                configFileToLoad = autoCandidates[cIdx];
                break;
            }}
        }}
    }}

    function applyConfig(cfg, path) {{
        if (cfg.entry !== undefined) {{
            if (typeof cfg.entry !== 'string' || !cfg.entry) {{ fail('E_KAZE_ARGS', "configuration 'entry' must be text"); return false; }}
            if (claim('entry', 'config')) optEntry = cfg.entry;
        }}
        if (cfg.fuel !== undefined) {{
            var cfgFuel = wholeNumber(cfg.fuel, "configuration 'fuel'", 0);
            if (cfgFuel === null) return false;
            if (claim('fuel', 'config')) optFuel = cfgFuel;
        }}
        if (cfg.every !== undefined || cfg.interval !== undefined) {{
            if (claim('interval', 'config')) {{
                intervalRaw = '' + (cfg.every !== undefined ? cfg.every : cfg.interval);
                intervalMs = parseInterval(intervalRaw, "configuration 'every'");
                if (intervalMs === null) return false;
                if (!explicitDaemon) isDaemon = true;
            }}
        }}
        if (cfg.daemon !== undefined) {{
            if (typeof cfg.daemon !== 'boolean') {{ fail('E_KAZE_ARGS', "configuration 'daemon' must be true or false"); return false; }}
            if (claim('daemon', 'config') && !explicitDaemon) isDaemon = cfg.daemon;
        }}
        if (cfg.caps !== undefined) {{
            if (!cfg.caps || typeof cfg.caps !== 'object' || Array.isArray(cfg.caps)) {{ fail('E_CAP_INVALID', "configuration 'caps' must be an object"); return false; }}
            for (var capName in cfg.caps) {{
                var capBackend = cfg.caps[capName];
                if (capBackend === true || capBackend === null) {{
                    grantCap(capName, '', 'config');
                }} else if (typeof capBackend === 'string') {{
                    if (!parseCapSpec(capName + '=' + capBackend, 'config')) return false;
                }} else {{
                    fail('E_CAP_INVALID', "configuration 'caps." + capName + "' must be a backend name or true");
                    return false;
                }}
            }}
        }}
        if (cfg.grants !== undefined) {{
            if (!Array.isArray(cfg.grants)) {{ fail('E_CAP_INVALID', "configuration 'grants' must be an array"); return false; }}
            for (var gi = 0; gi < cfg.grants.length; gi++) {{
                if (typeof cfg.grants[gi] !== 'string') {{ fail('E_CAP_INVALID', "configuration 'grants' entries must be text"); return false; }}
                if (!parseCapSpec(cfg.grants[gi], 'config')) return false;
            }}
        }}
        if (cfg.policy !== undefined || cfg.policyJson !== undefined || cfg.policyPath !== undefined) {{
            var policyForms = (cfg.policy !== undefined ? 1 : 0) + (cfg.policyJson !== undefined ? 1 : 0) +
                (cfg.policyPath !== undefined ? 1 : 0);
            if (policyForms > 1) {{
                fail('E_CAP_DENIED', "configuration 'policy', 'policyJson' and 'policyPath' are mutually exclusive");
                return false;
            }}
        }}
        if (cfg.policy !== undefined) {{
            if (!cfg.policy || typeof cfg.policy !== 'object' || Array.isArray(cfg.policy)) {{ fail('E_CAP_DENIED', "configuration 'policy' must be a JSON object"); return false; }}
            if (claim('policy', 'config')) optPolicyDoc = cfg.policy;
        }}
        if (cfg.policyJson !== undefined) {{
            if (typeof cfg.policyJson !== 'string') {{ fail('E_CAP_DENIED', "configuration 'policyJson' must be text"); return false; }}
            if (claim('policy', 'config')) optPolicyText = cfg.policyJson;
        }}
        if (cfg.policyPath !== undefined) {{
            if (typeof cfg.policyPath !== 'string' || !cfg.policyPath) {{ fail('E_CAP_DENIED', "configuration 'policyPath' must be a path"); return false; }}
            var cfgPolicyText = readPolicyFile(cfg.policyPath);
            if (cfgPolicyText === null) return false;
            if (claim('policy', 'config')) optPolicyText = cfgPolicyText;
        }}
        if (cfg.pins !== undefined) {{
            if (!cfg.pins || typeof cfg.pins !== 'object' || Array.isArray(cfg.pins)) {{ fail('E_KAZE_ARGS', "configuration 'pins' must be an object"); return false; }}
            var cfgPins = [];
            for (var pinName in cfg.pins) {{
                var cfgPin = parsePinSpec(pinName + '=' + cfg.pins[pinName], "configuration pin '" + pinName + "'");
                if (cfgPin === null) return false;
                cfgPins.push(cfgPin);
            }}
            if (claim('pins', 'config')) {{
                for (var cpi = 0; cpi < cfgPins.length; cpi++) optPins[cfgPins[cpi][0]] = cfgPins[cpi][1];
            }}
        }}
        if (cfg.sim !== undefined) {{
            if (!cfg.sim || typeof cfg.sim !== 'object' || Array.isArray(cfg.sim)) {{ fail('E_KAZE_ARGS', "configuration 'sim' must be an object"); return false; }}
            if (!physicalSimOnly(cfg.sim, "configuration 'sim'")) return false;
            if (claim('sim', 'config')) optSim = cfg.sim;
        }}
        if (cfg.timeoutMs !== undefined) {{
            var cfgTimeout = wholeNumber(cfg.timeoutMs, "configuration 'timeoutMs'", 1);
            if (cfgTimeout === null) return false;
            if (claim('timeout', 'config')) optTimeoutMs = cfgTimeout;
        }}
        if (cfg.heapBytes !== undefined) {{
            var cfgHeap = wholeNumber(cfg.heapBytes, "configuration 'heapBytes'", 0);
            if (cfgHeap === null) return false;
            if (claim('heap', 'config')) optHeapBytes = cfgHeap;
        }}
        if (cfg.ticks !== undefined) {{
            var cfgTicks = wholeNumber(cfg.ticks, "configuration 'ticks'", 0);
            if (cfgTicks === null) return false;
            if (claim('ticks', 'config')) optTicks = cfgTicks;
        }}
        if (cfg.tickMs !== undefined) {{
            var cfgTick = wholeNumber(cfg.tickMs, "configuration 'tickMs'", 1);
            if (cfgTick === null) return false;
            if (claim('tick', 'config')) optTickMs = cfgTick;
        }}
        if (cfg.ai !== undefined) {{
            if (!cfg.ai || typeof cfg.ai !== 'object' || Array.isArray(cfg.ai)) {{ fail('E_CONFIG', "configuration 'ai' must be an object"); return false; }}
            if (claim('ai', 'config')) optAi = cfg.ai;
        }}
        if (cfg.mcp !== undefined) {{
            if (!cfg.mcp || typeof cfg.mcp !== 'object' || Array.isArray(cfg.mcp)) {{ fail('E_CONFIG', "configuration 'mcp' must be an object"); return false; }}
            if (claim('mcp', 'config')) optMcp = cfg.mcp;
        }}
        /* Routine arguments: the file's own keys, minus the option names. */
        var cfgArgs = cfg;
        if (cfg.args !== undefined) {{
            if (!cfg.args || typeof cfg.args !== 'object' || Array.isArray(cfg.args)) {{ fail('E_KAZE_ARGS', "configuration 'args' must be an object"); return false; }}
            cfgArgs = cfg.args;
        }}
        for (var key in cfgArgs) {{
            if (configKeys.indexOf(key) === -1 && args[key] === undefined) {{
                args[key] = cfgArgs[key];
            }}
        }}
        return true;
    }}

    if (configFileToLoad) {{
        var rawCfg = null;
        try {{
            if (!sofuu.fs || !sofuu.fs.readFileSync) throw new Error('file access is unavailable');
            rawCfg = sofuu.fs.readFileSync(configFileToLoad, 'utf8');
        }} catch (cfgErr) {{
            fail('E_CONFIG', "cannot read configuration '" + configFileToLoad + "': " + (cfgErr && cfgErr.message ? cfgErr.message : cfgErr));
            return;
        }}
        var cfg = null;
        try {{
            cfg = JSON.parse(rawCfg);
        }} catch (parseErr) {{
            fail('E_CONFIG', "cannot parse configuration '" + configFileToLoad + "': " + (parseErr && parseErr.message ? parseErr.message : parseErr));
            return;
        }}
        if (!cfg || typeof cfg !== 'object' || Array.isArray(cfg)) {{
            fail('E_CONFIG', "configuration '" + configFileToLoad + "' must be a JSON object");
            return;
        }}
        if (!applyConfig(cfg, configFileToLoad)) return;
    }}

    /* ---- environment ----------------------------------------------------
     * The environment beats the configuration file and loses to the command
     * line. A routine's own arguments arrive here too, under their parameter
     * names, exactly as the source path resolves them. */
    if (env) {{
        var envEntry = envValue('entry');
        if (envEntry !== null) {{
            if (typeof envEntry !== 'string' || !envEntry) {{ fail('E_KAZE_ARGS', 'AGENT_ENTRY must be text'); return; }}
            if (claim('entry', 'env')) optEntry = envEntry;
        }}
        var envFuel = envValue('fuel');
        if (envFuel !== null) {{
            var envFuelValue = wholeNumber(envFuel, 'AGENT_FUEL', 0);
            if (envFuelValue === null) return;
            if (claim('fuel', 'env')) optFuel = envFuelValue;
        }}
        var envInterval = envValue('interval');
        if (envInterval === null) envInterval = envValue('every');
        if (envInterval !== null) {{
            if (claim('interval', 'env')) {{
                intervalRaw = '' + envInterval;
                intervalMs = parseInterval(intervalRaw, 'AGENT_EVERY');
                if (intervalMs === null) return;
                if (!explicitDaemon) isDaemon = true;
            }}
        }}
        var envDaemon = envValue('daemon');
        if (envDaemon !== null) {{
            if (envDaemon !== 'true' && envDaemon !== '1' && envDaemon !== 'false' && envDaemon !== '0') {{
                fail('E_KAZE_ARGS', 'AGENT_DAEMON must be true or false');
                return;
            }}
            if (claim('daemon', 'env') && !explicitDaemon) isDaemon = (envDaemon === 'true' || envDaemon === '1');
        }}
        var envCaps = envValue('caps');
        if (envCaps === null) envCaps = envValue('grants');
        if (envCaps !== null) {{
            var envCapList = String(envCaps).split(',');
            for (var ec = 0; ec < envCapList.length; ec++) {{
                var envCapSpec = envCapList[ec].trim();
                if (!envCapSpec) continue;
                if (!parseCapSpec(envCapSpec, 'env')) return;
            }}
        }}
        var envPolicy = envValue('policy');
        if (envPolicy !== null) {{
            var envPolicyText = readPolicyFile(String(envPolicy));
            if (envPolicyText === null) return;
            if (claim('policy', 'env')) optPolicyText = envPolicyText;
        }}
        var envPins = envValue('pins');
        if (envPins !== null) {{
            var envPinList = String(envPins).split(',');
            var parsedEnvPins = [];
            for (var ep = 0; ep < envPinList.length; ep++) {{
                var envPinSpec = envPinList[ep].trim();
                if (!envPinSpec) continue;
                var envPin = parsePinSpec(envPinSpec, 'AGENT_PINS');
                if (envPin === null) return;
                parsedEnvPins.push(envPin);
            }}
            if (claim('pins', 'env')) {{
                for (var epi = 0; epi < parsedEnvPins.length; epi++) optPins[parsedEnvPins[epi][0]] = parsedEnvPins[epi][1];
            }}
        }}
        var envSim = envValue('sim');
        if (envSim !== null) {{
            var envSimPairs = parseSimPairs(envSim, 'AGENT_SIM');
            if (envSimPairs === null) return;
            if (!physicalSimOnly(envSimPairs, 'AGENT_SIM')) return;
            if (claim('sim', 'env')) optSim = envSimPairs;
        }}
        /* The backend configuration travels the same way as every other
         * option: the environment beats the configuration file, and the
         * command line beats both. The value is JSON because the option is
         * a structured block. */
        var envAi = envValue('ai');
        if (envAi !== null) {{
            var envAiOptions = jsonObjectOption(envAi, 'AGENT_AI');
            if (envAiOptions === null) return;
            if (claim('ai', 'env')) optAi = envAiOptions;
        }}
        var envMcp = envValue('mcp');
        if (envMcp !== null) {{
            var envMcpOptions = jsonObjectOption(envMcp, 'AGENT_MCP');
            if (envMcpOptions === null) return;
            if (claim('mcp', 'env')) optMcp = envMcpOptions;
        }}
        var envTimeout = envValue('timeout_ms');
        if (envTimeout !== null) {{
            var envTimeoutValue = wholeNumber(envTimeout, 'AGENT_TIMEOUT_MS', 1);
            if (envTimeoutValue === null) return;
            if (claim('timeout', 'env')) optTimeoutMs = envTimeoutValue;
        }}
        var envHeap = envValue('heap_bytes');
        if (envHeap !== null) {{
            var envHeapValue = wholeNumber(envHeap, 'AGENT_HEAP_BYTES', 0);
            if (envHeapValue === null) return;
            if (claim('heap', 'env')) optHeapBytes = envHeapValue;
        }}
        var envTicks = envValue('ticks');
        if (envTicks !== null) {{
            var envTicksValue = wholeNumber(envTicks, 'AGENT_TICKS', 0);
            if (envTicksValue === null) return;
            if (claim('ticks', 'env')) optTicks = envTicksValue;
        }}
        var envTick = envValue('tick_ms');
        if (envTick !== null) {{
            var envTickValue = wholeNumber(envTick, 'AGENT_TICK_MS', 1);
            if (envTickValue === null) return;
            if (claim('tick', 'env')) optTickMs = envTickValue;
        }}
        for (var normName in envNorm) {{
            if (envKeys.indexOf(normName) !== -1) continue;
            if (cliArgs[normName] !== undefined) continue;
            var rawEnv = envNorm[normName].agent !== undefined ? envNorm[normName].agent : envNorm[normName].sofuu;
            if (rawEnv === undefined) continue;
            try {{ args[normName] = JSON.parse(rawEnv); }} catch (_) {{ args[normName] = rawEnv; }}
        }}
    }}

    /* The command line has the last word on a routine's own arguments. */
    for (var cliKey in cliArgs) {{
        args[cliKey] = cliArgs[cliKey];
    }}

    /* No policy anywhere: apply the same layered document the runtime and
     * `sofuu script run` apply, so a compiled agent and its source decide
     * alike. A document that exists but cannot be read is fatal. */
    if (optSource.policy === undefined) {{
        if (sofuu.policy && typeof sofuu.policy.load === 'function') {{
            try {{
                var loadedPolicy = JSON.parse(sofuu.policy.load());
                if (loadedPolicy && loadedPolicy.ok === false) {{
                    fail('E_CAP_DENIED', loadedPolicy.error);
                    return;
                }}
                if (loadedPolicy && loadedPolicy.ok === true && loadedPolicy.policy) {{
                    optPolicyDoc = loadedPolicy.policy;
                }}
            }} catch (loadErr) {{
                /* An unreadable policy document stays "no policy": every Kaze
                 * capability then fails closed instead of running. */
                optPolicyDoc = null;
            }}
        }}
    }}

    /* ---- run options ----------------------------------------------------
     * The same shape the source and bytecode paths hand to the Kaze host:
     * the granted families, the backend behind each of them, the policy and
     * the validated limits. */
    function runOptions() {{
        var opts = {{ ambientArgs: false, sourceName: kazeSourceName, fuel: optFuel, grants: optGrants.slice() }};
        if (optEntry) opts.entry = optEntry;
        if (Object.keys(optCaps).length) opts.caps = optCaps;
        if (optPolicyText !== null) opts.policyJson = optPolicyText;
        else if (optPolicyDoc !== null) opts.policy = optPolicyDoc;
        if (Object.keys(optPins).length) opts.pins = optPins;
        if (optSim !== null) opts.sim = optSim;
        if (optTimeoutMs !== null) opts.timeoutMs = optTimeoutMs;
        if (optHeapBytes !== null) opts.heapBytes = optHeapBytes;
        if (optTicks !== null) opts.ticks = optTicks;
        if (optTickMs !== null) opts.tickMs = optTickMs;
        if (optAi !== null) opts.ai = optAi;
        if (optMcp !== null) opts.mcp = optMcp;
        if (configFileToLoad) opts.configPath = configFileToLoad;
        return opts;
    }}

    function badge(type, text) {{
        var colorMap = {{
            'AGENT': '\x1b[36m',
            'DAEMON': '\x1b[35m',
            'CYCLE': '\x1b[36m',
            'SUMMARY': '\x1b[32m',
            'AI': '\x1b[35m',
            'TOOL': '\x1b[33m',
            'POLICY': '\x1b[34m',
            'MEMORY': '\x1b[36m',
            'STEP': '\x1b[90m',
            'VERDICT': '\x1b[1m',
            'RESULT': '\x1b[32m',
            'STATUS': '\x1b[90m',
            'INFO': '\x1b[36m',
            'WARN': '\x1b[33m',
            'ERROR': '\x1b[31m'
        }};
        var col = colorMap[type] || '\x1b[1m';
        console.log(col + '[' + type + ']\x1b[0m ' + text);
    }}

    function bindPositionals(targetArgs) {{
        if (positionals.length === 0) return;

        /* CP-034/CP-035/CP-040 (AUDIT-2026-11-08): positionals are CLI input,
         * so they outrank the environment and the config file, and each one
         * binds to ONE routine parameter by position. The old code joined
         * every positional into a single space-separated string on 'query'
         * AND only filled names that were still undefined, so
         * AGENT_QUERY=fromenv agent cli-pos 500 BTC ran query=fromenv
         * (and query="cli-pos 500 BTC" when no env was set). A named --arg
         * for the same parameter still wins: it is the more specific
         * spelling of the same tier. */
        var expected = routineSignatures[optEntry] || [];
        for (var p = 0; p < positionals.length; p++) {{
            var pKey = '' + p;
            var rawPos = positionals[p];
            var parsedVal;
            try {{ parsedVal = JSON.parse(rawPos); }} catch (_) {{ parsedVal = rawPos; }}
            targetArgs[pKey] = parsedVal;
            if (p < expected.length) {{
                var paramName = expected[p];
                if (cliArgs[paramName] === undefined) {{
                    targetArgs[paramName] = parsedVal;
                }}
            }}
        }}
        /* A routine with no declared parameters is the script-shaped agent:
         * its single positional is the task text. Only the first one names the
         * conventional aliases — never a joined string. */
        if (expected.length === 0) {{
            var first = targetArgs['0'];
            if (targetArgs['query'] === undefined) targetArgs['query'] = first;
            if (targetArgs['prompt'] === undefined) targetArgs['prompt'] = first;
            if (targetArgs['input'] === undefined) targetArgs['input'] = first;
        }}
    }}

    function validateParameters(targetArgs) {{
        var expected = routineSignatures[optEntry];
        if (!expected || expected.length === 0) return true;

        var missing = [];
        for (var idx = 0; idx < expected.length; idx++) {{
            var pName = expected[idx];
            if (targetArgs[pName] === undefined && targetArgs['' + idx] === undefined) {{
                missing.push(pName);
            }}
        }}
        if (missing.length > 0) {{
            console.error("\x1b[31m[Agent Config Error]\x1b[0m Routine '" + optEntry + "' requires parameter(s):");
            for (var m = 0; m < missing.length; m++) {{
                console.error("  • \x1b[1m" + missing[m] + "\x1b[0m");
            }}
            console.error("\nProvide configuration via any of the following:");
            console.error("  1. Config file:     " + kazeName + " --config <file.json>");
            console.error("  2. Named CLI flags: " + kazeName + " --arg " + missing[0] + "=<value> ...");
            console.error("  3. Environment:     export AGENT_" + missing[0].toUpperCase() + "=<value>");
            if (expected.length <= 6) {{
                console.error("  4. Positional args: " + kazeName + " <" + expected.join("> <") + ">");
            }}
            console.error("");
            if (typeof process !== 'undefined' && process.exit) process.exit(1);
            return false;
        }}
        return true;
    }}

    /* One execution path for every mode. A script that declares ai or tool
     * runs through the asynchronous coordinator so a real model or MCP call
     * suspends the routine instead of blocking the event loop, and a failure
     * comes back as one bounded, typed result. Pure and physical scripts keep
     * the synchronous entry point. */
    function executeKaze(runArgs, opts) {{
        if (!needsAsync) return Promise.resolve(sofuu.kaze.run(kazeSource, runArgs, opts));
        if (typeof sofuu.kaze.runAsync !== 'function') {{
            return Promise.resolve({{
                ok: false,
                code: 'E_KAZE_RUNTIME',
                error: 'this agent declares ai or tool capabilities, but the installed Sofuu runtime has no asynchronous Kaze bridge; rebuild the base binary'
            }});
        }}
        return sofuu.kaze.runAsync(kazeSource, runArgs, opts).then(function (report) {{
            return report;
        }}, function (error) {{
            return {{
                ok: false,
                code: (error && typeof error.code === 'string') ? error.code : 'E_KAZE_HOST',
                error: (error && error.message) ? error.message : String(error),
                diagnostic: error && error.diagnostic ? error.diagnostic : undefined
            }};
        }});
    }}

    function runDaemon() {{
        bindPositionals(args);
        if (!validateParameters(args)) return;

        var cycles = 0;
        var successes = 0;
        var failures = 0;
        var startTime = Date.now();
        var stopping = false;
        var timerId = null;

        badge('DAEMON', "Starting 24/7 supervisor loop for " + kazeName);
        badge('DAEMON', "Interval: " + intervalRaw + " (" + intervalMs + "ms) · Fuel: " + optFuel + " · PID: " + (typeof process !== 'undefined' ? process.pid : 'unknown'));
        badge('DAEMON', "Autonomous recovery active · Press Ctrl+C to stop gracefully.");

        function formatDuration(ms) {{
            var s = Math.floor(ms / 1000);
            var m = Math.floor(s / 60);
            var h = Math.floor(m / 60);
            var d = Math.floor(h / 24);
            if (d > 0) return d + "d " + (h % 24) + "h " + (m % 60) + "m " + (s % 60) + "s";
            if (h > 0) return h + "h " + (m % 24) + "m " + (s % 60) + "s";
            if (m > 0) return m + "m " + (s % 60) + "s";
            return s + "s";
        }}

        function shutdown() {{
            if (stopping) return;
            stopping = true;
            if (timerId !== null) {{
                clearTimeout(timerId);
                timerId = null;
            }}
            var uptime = formatDuration(Date.now() - startTime);
            console.log("");
            badge('DAEMON', "Shutdown signal received. Stopping supervisor loop...");
            badge('SUMMARY', "Cycles: " + cycles + " (" + successes + " succeeded, " + failures + " failed) · Uptime: " + uptime);
            if (typeof process !== 'undefined' && process.exit) {{
                process.exit(0);
            }}
        }}

        if (typeof process !== 'undefined' && process.on) {{
            process.on('SIGINT', shutdown);
            process.on('SIGTERM', shutdown);
        }}

        async function cycle() {{
            if (stopping) return;
            cycles++;
            var ts = (new Date()).toISOString().replace('T', ' ').slice(0, 19);
            badge('CYCLE', "#" + cycles + " · " + ts);
            try {{
                var runArgs = Object.assign({{}}, args);
                runArgs['cycle'] = cycles;
                runArgs['timestamp'] = ts;

                var opts = runOptions();

                var res = await executeKaze(runArgs, opts);
                if (!res.ok) {{
                    failures++;
                    badge('ERROR', "Cycle #" + cycles + " failed: " + (res.error || res.code));
                }} else {{
                    successes++;
                    if (res.simulated_families && res.simulated_families.length) badge('STATUS', 'Simulation (testing): ' + res.simulated_families.join(', '));
                    if (res.actions && res.actions.length > 0) {{
                        for (var j = 0; j < res.actions.length; j++) {{
                            var act = res.actions[j];
                            if (act.indexOf('ai.') !== -1) badge('AI', act);
                            else if (act.indexOf('tool.') !== -1) badge('TOOL', act);
                            else if (act.indexOf('policy.') !== -1) badge('POLICY', act);
                            else if (act.indexOf('memory.') !== -1) badge('MEMORY', act);
                            else badge('STEP', act);
                        }}
                    }}
                    if (res.logs && res.logs.length > 0) {{
                        for (var k = 0; k < res.logs.length; k++) {{
                            var l = res.logs[k];
                            badge(l.level.toUpperCase(), l.message);
                        }}
                    }}
                    if (res.verdict) {{
                        if (res.verdict.allow) {{
                            badge('VERDICT', "\x1b[32mALLOW\x1b[0m " + res.verdict.reason);
                        }} else {{
                            badge('VERDICT', "\x1b[31mREJECT\x1b[0m " + res.verdict.reason);
                        }}
                    }} else if (res.result && res.result !== 'nothing') {{
                        badge('RESULT', res.result);
                    }}
                    console.log("\x1b[90m" + (res.instructions || 0) + " instructions · " + (res.fuel || 0) + " fuel\x1b[0m");
                }}
            }} catch (ex) {{
                failures++;
                badge('ERROR', "Cycle #" + cycles + " exception: " + (ex && ex.message ? ex.message : ex));
            }}
        }}

        function schedule() {{
            if (stopping) return;
            Promise.resolve(cycle()).catch(function (ex) {{
                failures++;
                badge('ERROR', "Cycle #" + cycles + " exception: " + (ex && ex.message ? ex.message : ex));
            }}).then(function () {{
                if (stopping) return;
                timerId = setTimeout(schedule, intervalMs);
            }});
        }}
        schedule();
    }}

    async function runHeadless() {{
        bindPositionals(args);
        if (!validateParameters(args)) return;

        var opts = runOptions();

        var res = await executeKaze(args, opts);
        if (!res.ok) {{
            var diagnostic = res.diagnostic && sofuu.diagnostics && sofuu.diagnostics.render;
            var detail = diagnostic
                ? sofuu.diagnostics.render(JSON.stringify(res.diagnostic))
                : 'Kaze execution failed (diagnostic unavailable).';
            if (typeof process !== 'undefined' && process.stderr && process.stderr.write) {{
                process.stderr.write(detail + (detail.endsWith('\n') ? '' : '\n'));
            }} else {{
                console.error(detail);
            }}
            if (typeof process !== 'undefined' && process.exit) process.exit(1);
            return;
        }}

        badge('AGENT', kazeName + " :: " + res.entry);
        if (res.simulated_families && res.simulated_families.length) badge('STATUS', 'Simulation (testing): ' + res.simulated_families.join(', '));
        if (res.actions && res.actions.length > 0) {{
            for (var j = 0; j < res.actions.length; j++) {{
                var act = res.actions[j];
                if (act.indexOf('ai.') !== -1) badge('AI', act);
                else if (act.indexOf('tool.') !== -1) badge('TOOL', act);
                else if (act.indexOf('policy.') !== -1) badge('POLICY', act);
                else if (act.indexOf('memory.') !== -1) badge('MEMORY', act);
                else badge('STEP', act);
            }}
        }}
        if (res.logs && res.logs.length > 0) {{
            for (var k = 0; k < res.logs.length; k++) {{
                var l = res.logs[k];
                badge(l.level.toUpperCase(), l.message);
            }}
        }}
        if (res.verdict) {{
            if (res.verdict.allow) {{
                badge('VERDICT', "\x1b[32mALLOW\x1b[0m " + res.verdict.reason);
            }} else {{
                badge('VERDICT', "\x1b[31mREJECT\x1b[0m " + res.verdict.reason);
            }}
        }} else if (res.result && res.result !== 'nothing') {{
            badge('RESULT', res.result);
        }}
        console.log("\x1b[90m" + (res.instructions || 0) + " instructions · " + (res.fuel || 0) + " fuel\x1b[0m");
    }}

    function launchInteractiveTUI() {{
        badge('AGENT', "Online: " + kazeName);
        badge('STATUS', "Ready for multi-turn task input. Type a prompt or 'exit'.");

        if (typeof sofuu !== 'undefined' && sofuu.agent && sofuu.agent.interact) {{
            var agentProxy = {{
                name: kazeName,
                run: async function(prompt) {{
                    var runArgs = Object.assign({{}}, args);
                    runArgs['prompt'] = prompt;
                    runArgs['query'] = prompt;
                    runArgs['input'] = prompt;
                    var opts = runOptions();
                    var res = await executeKaze(runArgs, opts);
                    if (!res.ok) throw new Error(res.error || res.code);
                    if (res.simulated_families && res.simulated_families.length) badge('STATUS', 'Simulation (testing): ' + res.simulated_families.join(', '));
                    if (res.actions) {{
                        for (var a = 0; a < res.actions.length; a++) {{
                            var act = res.actions[a];
                            if (act.indexOf('ai.') !== -1) badge('AI', act);
                            else if (act.indexOf('tool.') !== -1) badge('TOOL', act);
                            else if (act.indexOf('policy.') !== -1) badge('POLICY', act);
                        }}
                    }}
                    if (res.verdict) {{
                        return (res.verdict.allow ? "VERDICT ALLOW: " : "VERDICT REJECT: ") + res.verdict.reason;
                    }}
                    return res.result;
                }}
            }};
            sofuu.agent.interact(agentProxy, {{ title: kazeName }}).catch(function(err) {{
                console.error(err);
            }});
        }} else {{
            runHeadless().catch(function(err) {{
                console.error("\x1b[31m[Agent Error]\x1b[0m " + (err && err.message ? err.message : err));
                if (typeof process !== 'undefined' && process.exit) process.exit(1);
            }});
        }}
    }}

    var isTTY = typeof process !== 'undefined' && process.stdout && process.stdout.isTTY;
    (async function () {{
        try {{
            if (isDaemon) {{
                runDaemon();
            }} else if (isInteractive || (positionals.length === 0 && Object.keys(args).length === 0 && isTTY)) {{
                launchInteractiveTUI();
            }} else {{
                await runHeadless();
            }}
        }} catch (err) {{
            console.error("\x1b[31m[Agent Error]\x1b[0m " + (err && err.message ? err.message : err));
            if (typeof process !== 'undefined' && process.exit) process.exit(1);
        }}
    }})();
}})();

"##);

    Ok(bootstrap)
}

/* ------------------------------------------------------------------ */
/* sofuu-web compile --web launcher trailers (SFUUWEB1 / SFUUWEB2)     */
/* ------------------------------------------------------------------ */

/// Legacy `sofuu-web compile --web` launcher trailer magic (no checksum).
pub const WEB_MAGIC_V1: &[u8; 8] = b"SFUUWEB1";
/// Current launcher trailer magic: `[archive][len:u64][sha256:32][magic]`.
pub const WEB_MAGIC_V2: &[u8; 8] = b"SFUUWEB2";
const WEB_TRAILER_WINDOW: usize = 1 << 20;

#[derive(Debug, Clone)]
pub struct WebPayloadInfo {
    /// Trailer version (2 = checksummed, 1 = legacy unchecksummed).
    pub version: u8,
    /// The encoded archive bytes (file list + contents).
    pub payload: Vec<u8>,
    /// Verified SHA-256 digest (v2 only).
    pub sha256: Option<[u8; 32]>,
}

fn web_sha256_raw(data: &[u8]) -> [u8; 32] {
    let hex = compiler_strict::sha256_hex(data);
    let mut out = [0u8; 32];
    if let Some(bytes) = crate::rt::digest::unhex(&hex) {
        if bytes.len() == 32 {
            out.copy_from_slice(&bytes);
        }
    }
    out
}

/// Locate a `sofuu-web compile --web` launcher archive in `bytes`.
///
/// v2 trailers embed a SHA-256 of the archive and are always verified (a
/// mismatch is an error, never a fallback). Legacy v1 trailers are returned
/// only when `require_v2` is false, so `SOFUU_AOT_VERIFY=1` and
/// `sofuu inspect-binary` can refuse unchecksummed artifacts explicitly.
pub fn web_embedded_payload(
    bytes: &[u8],
    require_v2: bool,
) -> Result<Option<WebPayloadInfo>, String> {
    if bytes.len() < 16 {
        return Ok(None);
    }
    let win_start = bytes.len().saturating_sub(WEB_TRAILER_WINDOW);
    let win = &bytes[win_start..];
    /* The magic bytes also exist as string literals in the launcher's own
     * rodata, so a plain binary inside the 1 MiB window matches too (found on
     * the `sofuu-web` CLI: `SFUUWEB2` at 554 KB from the end broke `dev`).
     * A real trailer is `[payload][len u64][sha256 32][SFUUWEB2]`; only a
     * candidate whose length field lands inside the file is a trailer — any
     * other occurrence is skipped, not reported as a corrupted trailer. */
    for (pos, w) in win.windows(WEB_MAGIC_V2.len()).enumerate().rev() {
        if w != WEB_MAGIC_V2 {
            continue;
        }
        let abs_magic = win_start + pos;
        if abs_magic < 40 {
            continue;
        }
        let plen = u64::from_le_bytes(
            bytes[abs_magic - 40..abs_magic - 32]
                .try_into()
                .map_err(|_| "ERR_WEB_TRAILER: bad payload length".to_string())?,
        ) as usize;
        let Some(start) = abs_magic
            .checked_sub(40)
            .and_then(|x| x.checked_sub(plen))
        else {
            continue;
        };
        let mut digest = [0u8; 32];
        digest.copy_from_slice(&bytes[abs_magic - 32..abs_magic]);
        let payload = bytes[start..abs_magic - 40].to_vec();
        let got = web_sha256_raw(&payload);
        if got != digest {
            return Err(format!(
                "ERR_WEB_INTEGRITY: launcher payload checksum mismatch (stored {}, computed {})",
                crate::rt::digest::hex(&digest),
                crate::rt::digest::hex(&got)
            ));
        }
        return Ok(Some(WebPayloadInfo {
            version: 2,
            payload,
            sha256: Some(digest),
        }));
    }
    for (pos, w) in win.windows(WEB_MAGIC_V1.len()).enumerate().rev() {
        if w != WEB_MAGIC_V1 {
            continue;
        }
        let abs_magic = win_start + pos;
        if abs_magic < 8 {
            continue;
        }
        let plen = u64::from_le_bytes(
            bytes[abs_magic - 8..abs_magic]
                .try_into()
                .map_err(|_| "ERR_WEB_TRAILER: bad payload length".to_string())?,
        ) as usize;
        let Some(start) = abs_magic.checked_sub(8).and_then(|x| x.checked_sub(plen)) else {
            continue;
        };
        if require_v2 {
            return Err(
                "ERR_WEB_INTEGRITY: legacy SFUUWEB1 launcher has no payload checksum; \
                 rebuild it with a current `sofuu-web compile --web`"
                    .into(),
            );
        }
        return Ok(Some(WebPayloadInfo {
            version: 1,
            payload: bytes[start..abs_magic - 8].to_vec(),
            sha256: None,
        }));
    }
    Ok(None)
}

#[cfg(test)]
mod web_payload_tests {
    use super::*;

    fn trailer_v2(payload: &[u8]) -> Vec<u8> {
        let mut out = payload.to_vec();
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(&web_sha256_raw(payload));
        out.extend_from_slice(WEB_MAGIC_V2);
        out
    }

    #[test]
    fn v2_trailer_roundtrips_and_detects_tampering() {
        let archive = b"archive-bytes";
        let mut file = b"ELF-binary-prefix".to_vec();
        file.extend_from_slice(&trailer_v2(archive));
        let info = web_embedded_payload(&file, true).unwrap().expect("payload");
        assert_eq!(info.version, 2);
        assert_eq!(info.payload, archive);
        assert!(info.sha256.is_some());

        // Flip one archive byte (after the binary prefix): checksum
        // verification must fail closed.
        file[b"ELF-binary-prefix".len()] ^= 0xff;
        let err = web_embedded_payload(&file, false).unwrap_err();
        assert!(err.contains("ERR_WEB_INTEGRITY"), "{err}");
    }

    #[test]
    fn legacy_v1_trailer_requires_opt_out_and_v2_presence_wins() {
        let archive = b"legacy";
        let mut file = b"ELF".to_vec();
        file.extend_from_slice(archive);
        file.extend_from_slice(&(archive.len() as u64).to_le_bytes());
        file.extend_from_slice(WEB_MAGIC_V1);
        let info = web_embedded_payload(&file, false).unwrap().expect("v1 payload");
        assert_eq!(info.version, 1);
        assert!(info.sha256.is_none());
        assert!(web_embedded_payload(&file, true).is_err());
    }

    #[test]
    fn magic_literals_in_rodata_are_not_mistaken_for_a_trailer() {
        // A normal `sofuu-web` binary carries the SFUUWEB1/2 strings in its
        // rodata inside the trailing 1 MiB window; probing it for an embedded
        // payload must return None, not a corrupted-trailer error.
        let mut file = b"prefix".to_vec();
        file.extend_from_slice(&[0xff; 64]);
        file.extend_from_slice(WEB_MAGIC_V2);
        file.extend_from_slice(b"more rodata with ");
        file.extend_from_slice(WEB_MAGIC_V1);
        file.extend_from_slice(&[0u8; 16]);
        assert!(web_embedded_payload(&file, false).unwrap().is_none());
        assert!(web_embedded_payload(&file, true).unwrap().is_none());
    }
}

/* ------------------------------------------------------------------ */
/* Tests                                                               */
/* ------------------------------------------------------------------ */

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_base(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i % 251) as u8).collect()
    }

    /// What a generated bootstrap did when it ran.
    #[derive(Debug, Default)]
    struct BootstrapRun {
        /// The options object the bootstrap handed to the Kaze host.
        options: Option<serde_json::Value>,
        /// The routine arguments the bootstrap handed to the Kaze host.
        arguments: Option<serde_json::Value>,
        /// Which host entry point the bootstrap chose.
        mode: Option<String>,
        /// The exit code the bootstrap asked for, if it asked for one.
        exit: Option<i64>,
        /// What the bootstrap wrote to stderr.
        errors: Vec<String>,
        /// What the bootstrap wrote to stdout.
        output: Vec<String>,
    }

    /// Read a global string out of the engine.
    fn read_global_string(rt: &sofuu_ffi::SofuuRuntime, name: &str) -> Option<String> {
        let ctx = rt.engine_ctx() as *mut sofuu_ffi::qjs::JSContext;
        if ctx.is_null() {
            return None;
        }
        let key = std::ffi::CString::new(name).ok()?;
        unsafe {
            let global = sofuu_ffi::qjs::sofuu_js_get_global_object(ctx);
            let value = sofuu_ffi::qjs::sofuu_js_get_property_str(ctx, global, key.as_ptr());
            let text = if sofuu_ffi::qjs::is_undefined(value) || sofuu_ffi::qjs::is_null(value) {
                None
            } else {
                let raw = sofuu_ffi::qjs::sofuu_js_to_cstring(ctx, value);
                if raw.is_null() {
                    None
                } else {
                    let owned = std::ffi::CStr::from_ptr(raw).to_string_lossy().into_owned();
                    sofuu_ffi::qjs::sofuu_js_free_cstring(ctx, raw);
                    Some(owned)
                }
            };
            sofuu_ffi::qjs::sofuu_js_free_value(ctx, value);
            sofuu_ffi::qjs::sofuu_js_free_value(ctx, global);
            text
        }
    }

    /// Run a generated bootstrap inside the real engine.
    ///
    /// With `record` the Kaze host entry points are replaced by a recorder, so
    /// the test sees the option plumbing the generated code produced and
    /// nothing else. No model, tool, store or backend is contacted, so this is
    /// evidence about an agent's configuration and not about inference.
    /// Without it the real host runs, which is how the fail-closed check sees
    /// a genuinely unavailable backend refuse the call.
    fn bootstrap_run(agent: &str, argv: &[&str], env: &[(&str, &str)], record: bool) -> BootstrapRun {
        let _guard = crate::rt::test_loop_lock();
        let bootstrap =
            generate_kaze_agent_bootstrap(Path::new("/tmp/sofuu-bootstrap.agent.kaze"), agent.as_bytes())
                .expect("the agent compiles");

        /* argv[0] and argv[1] are the program and the script slot, exactly as
         * the compiled-artifact path builds them. */
        let mut args: Vec<String> = vec!["sofuu-agent".to_string(), "sofuu-agent".to_string()];
        args.extend(argv.iter().map(|a| a.to_string()));
        let owned: Vec<std::ffi::CString> = args
            .iter()
            .map(|a| std::ffi::CString::new(a.as_str()).unwrap_or_default())
            .collect();
        let mut ptrs: Vec<*mut std::ffi::c_char> =
            owned.iter().map(|c| c.as_ptr() as *mut std::ffi::c_char).collect();
        // SAFETY: the CStrings outlive the call; the callee copies them.
        unsafe {
            crate::modules::process::mod_process_set_args(
                owned.len() as std::ffi::c_int,
                ptrs.as_mut_ptr(),
            );
        }

        let rt = sofuu_ffi::SofuuRuntime::init().expect("runtime init");

        let env_json = serde_json::to_string(
            &env.iter()
                .map(|(k, v)| ((*k).to_string(), serde_json::Value::String((*v).to_string())))
                .collect::<serde_json::Map<String, serde_json::Value>>(),
        )
        .unwrap_or_else(|_| "{}".to_string());
        let recorder = if record {
            "    sofuu.kaze.run = function (source, runArgs, opts) { return capture('run', runArgs, opts); };\n\
             \x20   sofuu.kaze.runAsync = function (source, runArgs, opts) { return capture('runAsync', runArgs, opts); };\n"
        } else {
            ""
        };
        let prelude = format!(
            r#"
(function () {{
    var state = {{ capture: null, exit: null, errors: [], output: [] }};
    globalThis.__sofuuBootstrap = state;
    var env = {env_json};
    for (var key in env) process.env[key] = env[key];
    /* A compiled agent must not inherit an ambient model: the fail-closed
     * check needs the backend to be genuinely unavailable. */
    delete process.env.SOFUU_AI_PROVIDER;
    delete process.env.SOFUU_AI_MODEL;
    delete process.env.SOFUU_AI_BASE_URL;
    function report() {{
        return {{ ok: true, entry: 'main', value: 'ok', result: 'ok', actions: [], logs: [],
                  fuel_used: 0, instructions: 0, ticks: 0, verdict: null, simulated_families: [] }};
    }}
    function capture(mode, runArgs, opts) {{
        state.capture = JSON.stringify({{ mode: mode, args: runArgs, opts: opts }});
        return Promise.resolve(report());
    }}
{recorder}    process.stderr.write = function (text) {{ state.errors.push(String(text)); return true; }};
    console.log = function (text) {{ state.output.push(String(text)); }};
    console.error = function (text) {{ state.errors.push(String(text)); }};
    process.exit = function (code) {{ state.exit = code === undefined ? 0 : code; throw new Error('sofuu-bootstrap-exit'); }};
}})();
"#
        );
        assert_eq!(rt.eval_string(&prelude, "<bootstrap-prelude>"), 0, "the prelude installs");
        let _ = rt.eval_string(&bootstrap, "<bootstrap>");
        let _ = rt.eval_string(
            "globalThis.__sofuuBootstrapJson = JSON.stringify(globalThis.__sofuuBootstrap);",
            "<bootstrap-capture>",
        );

        let raw = read_global_string(&rt, "__sofuuBootstrapJson").unwrap_or_default();
        let value: serde_json::Value = serde_json::from_str(&raw).unwrap_or(serde_json::Value::Null);
        let capture = value
            .get("capture")
            .and_then(|c| c.as_str())
            .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok());
        BootstrapRun {
            options: capture.as_ref().and_then(|c| c.get("opts")).cloned(),
            arguments: capture.as_ref().and_then(|c| c.get("args")).cloned(),
            mode: capture
                .as_ref()
                .and_then(|c| c.get("mode"))
                .and_then(|m| m.as_str())
                .map(str::to_string),
            exit: value.get("exit").and_then(|v| v.as_i64()),
            errors: value
                .get("errors")
                .and_then(|v| v.as_array())
                .map(|items| {
                    items
                        .iter()
                        .filter_map(|s| s.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default(),
            output: value
                .get("output")
                .and_then(|v| v.as_array())
                .map(|items| {
                    items
                        .iter()
                        .filter_map(|s| s.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default(),
        }
    }

    /// The options a compiled agent hands to the Kaze host.
    fn bootstrap_options(agent: &str, argv: &[&str], env: &[(&str, &str)]) -> serde_json::Value {
        let run = bootstrap_run(agent, argv, env, true);
        run.options
            .unwrap_or_else(|| panic!("the agent reached the Kaze host: {:?}", run.errors))
    }

    /// The routine arguments the bootstrap handed to the Kaze host. These are
    /// the second argument of `sofuu.kaze.run`, not part of its options.
    fn bootstrap_arguments(agent: &str, argv: &[&str], env: &[(&str, &str)]) -> serde_json::Value {
        let run = bootstrap_run(agent, argv, env, true);
        run.arguments
            .unwrap_or_else(|| panic!("the agent reached the Kaze host: {:?}", run.errors))
    }

    /// A temporary directory holding one file per name.
    fn temp_files(files: &[(&str, &str)]) -> (PathBuf, Vec<String>) {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("sofuu-bootstrap-{}-{}", std::process::id(), seq));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a temporary directory");
        let paths = files
            .iter()
            .map(|(name, body)| {
                let path = dir.join(name);
                std::fs::write(&path, body).expect("the fixture file");
                path.to_string_lossy().into_owned()
            })
            .collect();
        (dir, paths)
    }

    #[test]
    fn an_ai_agent_bootstrap_runs_through_the_async_bridge() {
        let path = std::path::Path::new("/tmp/kaze-async-bootstrap.agent.kaze");
        let ai = generate_kaze_agent_bootstrap(
            path,
            b"needs: ai\naction main():\n    return ai.prompt(\"hello\")\n",
        )
        .expect("an ai agent compiles");
        /* A compiled agent declares ai/tool in its source; the bootstrap must
         * hand that routine to the asynchronous coordinator instead of the
         * synchronous host, which has no model or MCP backend. */
        assert!(ai.contains("var kazeNeeds = [\"ai\"]"), "declared needs are recorded");
        assert!(ai.contains("sofuu.kaze.runAsync(kazeSource, runArgs, opts)"), "ai agents use the async bridge");
        assert!(ai.contains("await executeKaze(args, opts)"), "headless execution awaits the bridge");

        let pure = generate_kaze_agent_bootstrap(
            path,
            b"needs: log\naction main():\n    return 1\n",
        )
        .expect("a pure agent compiles");
        assert!(pure.contains("var kazeNeeds = [\"log\"]"), "declared physical needs are recorded");
        assert!(pure.contains("Promise.resolve(sofuu.kaze.run(kazeSource, runArgs, opts))"), "pure agents keep the synchronous entry point");
    }

    #[test]
    fn a_compiled_agent_reaches_the_async_bridge_for_ai_and_tool() {
        let ai = bootstrap_run(
            "needs: ai\naction main():\n    return ai.prompt(\"hello\")\n",
            &[],
            &[],
            true,
        );
        assert_eq!(ai.mode.as_deref(), Some("runAsync"), "an ai agent uses the asynchronous bridge");

        let tool = bootstrap_run(
            "needs: tool\naction main():\n    return tool.call(\"read\")\n",
            &[],
            &[],
            true,
        );
        assert_eq!(tool.mode.as_deref(), Some("runAsync"), "a tool agent uses the asynchronous bridge");

        let bound = bootstrap_run(
            "needs: tools\naction main():\n    return tool.call(\"read\")\n",
            &[],
            &[],
            true,
        );
        assert_eq!(bound.mode.as_deref(), Some("runAsync"), "a tool-alias agent uses the asynchronous bridge");

        let pure = bootstrap_run(
            "needs: log\naction main():\n    return 1\n",
            &[],
            &[],
            true,
        );
        assert_eq!(pure.mode.as_deref(), Some("run"), "a pure agent keeps the synchronous entry point");
    }

    #[test]
    fn a_compiled_agent_carries_the_backend_policy_and_configuration() {
        let (_dir, paths) = temp_files(&[("policy.json", "{\"tools\":{\"allow\":[\"kaze.*\"]}}")]);
        let options = bootstrap_options(
            "needs: drone\naction main():\n    return drone.telemetry(\"battery\")\n",
            &[
                "--cap",
                "drone=sim",
                "--policy",
                &paths[0],
                "--pin",
                "fan=17",
                "--fuel",
                "1234",
                "--entry",
                "main",
                "--sim",
                "battery=42",
            ],
            &[],
        );
        /* The backend behind a grant is the operator's choice and must reach
         * the host, not just the family's name. */
        assert_eq!(options["caps"]["drone"], "sim", "the backend survives");
        assert_eq!(options["grants"][0], "drone", "the granted family is recorded");
        assert!(options.get("policyJson").is_some(), "the policy travels with the agent");
        assert_eq!(options["pins"]["fan"], 17, "the pin travels with the agent");
        assert_eq!(options["fuel"], 1234, "the budget travels with the agent");
        assert_eq!(options["entry"], "main", "the entry travels with the agent");
        assert_eq!(options["sim"]["battery"], "42", "the physical test state travels with the agent");
        assert_eq!(options["ambientArgs"], false, "the agent resolves its own configuration");
        assert_eq!(options["sourceName"], "sofuu-bootstrap.agent.kaze", "diagnostics name the agent");
    }

    #[test]
    fn a_compiled_agent_keeps_the_configuration_hierarchy() {
        let (_dir, paths) = temp_files(&[(
            "agent.config.json",
            "{\"fuel\": 111, \"caps\": {\"drone\": \"sim\"}, \"args\": {\"topic\": \"from-file\"}}",
        )]);
        let agent = "needs: log\naction main(topic):\n    return topic\n";

        let from_file = bootstrap_options(agent, &["--config", &paths[0]], &[]);
        assert_eq!(from_file["fuel"], 111, "the file fills what nobody else set");
        assert_eq!(from_file["caps"]["drone"], "sim", "the file carries a backend");
        assert_eq!(
            bootstrap_arguments(agent, &["--config", &paths[0]], &[])["topic"],
            "from-file",
            "the file carries a routine argument"
        );

        let from_env = bootstrap_options(
            agent,
            &["--config", &paths[0]],
            &[("AGENT_FUEL", "222"), ("AGENT_TOPIC", "from-env")],
        );
        assert_eq!(from_env["fuel"], 222, "the environment beats the file");
        assert_eq!(
            bootstrap_arguments(
                agent,
                &["--config", &paths[0]],
                &[("AGENT_FUEL", "222"), ("AGENT_TOPIC", "from-env")]
            )["topic"],
            "from-env",
            "the environment beats the file"
        );

        let from_cli = bootstrap_options(
            agent,
            &["--config", &paths[0], "--fuel", "333", "--arg", "topic=from-cli"],
            &[("AGENT_FUEL", "222"), ("AGENT_TOPIC", "from-env")],
        );
        assert_eq!(from_cli["fuel"], 333, "the command line beats the environment");
        assert_eq!(
            bootstrap_arguments(
                agent,
                &["--config", &paths[0], "--fuel", "333", "--arg", "topic=from-cli"],
                &[("AGENT_FUEL", "222"), ("AGENT_TOPIC", "from-env")]
            )["topic"],
            "from-cli",
            "the command line beats the environment"
        );
    }

    #[test]
    fn a_malformed_option_fails_closed_instead_of_being_ignored() {
        let bad_fuel = bootstrap_run(
            "needs: log\naction main():\n    return 1\n",
            &["--fuel", "abc"],
            &[],
            true,
        );
        assert_eq!(bad_fuel.exit, Some(1), "the agent refuses to run");
        assert!(bad_fuel.options.is_none(), "no run happens");
        assert!(
            bad_fuel.errors.iter().any(|e| e.contains("E_KAZE_ARGS")),
            "{:?}",
            bad_fuel.errors
        );

        let bad_cap = bootstrap_run(
            "needs: log\naction main():\n    return 1\n",
            &["--cap", "drone="],
            &[],
            true,
        );
        assert_eq!(bad_cap.exit, Some(1), "the agent refuses to run");
        assert!(
            bad_cap.errors.iter().any(|e| e.contains("E_CAP_INVALID")),
            "{:?}",
            bad_cap.errors
        );

        let bad_env = bootstrap_run(
            "needs: log\naction main():\n    return 1\n",
            &[],
            &[("AGENT_FUEL", "abc")],
            true,
        );
        assert_eq!(bad_env.exit, Some(1), "the agent refuses to run");
        assert!(
            bad_env.errors.iter().any(|e| e.contains("E_KAZE_ARGS")),
            "{:?}",
            bad_env.errors
        );
    }

    /// `--no-policy` is a deny-all policy, not the absence of one: the run
    /// must be refused by a rule the runtime evaluates, and the refusal must
    /// not depend on a missing document being read as a refusal elsewhere.
    #[test]
    fn a_no_policy_bootstrap_carries_a_deny_all_policy() {
        let options = bootstrap_options(
            "needs: log\naction main():\n    return 1\n",
            &["--no-policy"],
            &[],
        );
        assert_eq!(
            options["policy"],
            serde_json::json!({"tools": {"deny": ["kaze.*"]}}),
            "--no-policy must produce a deny-all policy"
        );
        assert!(
            options.get("policyJson").is_none(),
            "the deny-all policy is a document, not a policy text: {options}"
        );
    }

    /// A duration that cannot be read is a mistake in the command line, not
    /// a setting that silently keeps its default: a supervisor that runs
    /// every 5s because the operator wrote "abc" is not the supervisor the
    /// operator asked for.
    #[test]
    fn a_malformed_interval_fails_closed_instead_of_defaulting() {
        for interval in ["abc", "0", "10x", "-5"] {
            let run = bootstrap_run(
                "needs: log\naction main():\n    return 1\n",
                &["--every", interval],
                &[],
                true,
            );
            assert_eq!(run.exit, Some(1), "--every {interval} must refuse");
            assert!(run.options.is_none(), "--every {interval} must not run");
            assert!(
                run.errors.iter().any(|e| e.contains("E_KAZE_ARGS")),
                "--every {interval}: {:?}",
                run.errors
            );
        }
    }

    /// The robotics/drone exception covers physical behaviour only: a
    /// compiled agent must not be able to hand the runtime a canned AI or
    /// tool answer through `--sim`.
    #[test]
    fn a_sim_bootstrap_refuses_a_non_physical_response() {
        for key in ["ai=hello", "tool=ok", "memory=42", "alert=sent"] {
            let run = bootstrap_run(
                "needs: drone\naction main():\n    return drone.telemetry(\"battery\")\n",
                &["--sim", key],
                &[],
                true,
            );
            assert_eq!(run.exit, Some(1), "--sim {key} must refuse");
            assert!(run.options.is_none(), "--sim {key} must not run");
            assert!(
                run.errors
                    .iter()
                    .any(|e| e.contains("E_CAP_INVALID") && e.contains("not permitted")),
                "--sim {key}: {:?}",
                run.errors
            );
        }
    }

    /// The backend configuration travels the documented hierarchy: the
    /// command line beats the environment, the environment beats the
    /// configuration file.
    #[test]
    fn a_compiled_agent_carries_the_backend_configuration_through_the_hierarchy() {
        let (_dir, paths) = temp_files(&[(
            "agent.config.json",
            "{\"ai\": {\"model\": \"from-file\"}}",
        )]);
        let agent = "needs: ai\naction main():\n    return ai.prompt(\"hello\")\n";

        let from_file = bootstrap_options(agent, &["--config", &paths[0]], &[]);
        assert_eq!(from_file["ai"]["model"], "from-file");

        let from_env = bootstrap_options(
            agent,
            &["--config", &paths[0]],
            &[("AGENT_AI", "{\"model\": \"from-env\"}")],
        );
        assert_eq!(from_env["ai"]["model"], "from-env");

        let from_cli = bootstrap_options(
            agent,
            &["--config", &paths[0], "--ai", "{\"model\": \"from-cli\"}"],
            &[("AGENT_AI", "{\"model\": \"from-env\"}")],
        );
        assert_eq!(from_cli["ai"]["model"], "from-cli");

        /* A backend configuration that is not a JSON object is a
         * configuration error, not a value to ignore. */
        let bad = bootstrap_run(agent, &["--ai", "not-json"], &[], true);
        assert_eq!(bad.exit, Some(1));
        assert!(bad.options.is_none());
        assert!(
            bad.errors.iter().any(|e| e.contains("E_CONFIG")),
            "{:?}",
            bad.errors
        );
    }

    #[test]
    fn a_compiled_agent_with_an_unavailable_backend_fails_closed() {
        /* No model is configured and none may be inherited, so the real
         * backend is genuinely unavailable: the agent has to refuse, not
         * answer. */
        let (_dir, paths) = temp_files(&[("policy.json", "{\"tools\":{\"allow\":[\"kaze.*\"]}}")]);
        let run = bootstrap_run(
            "needs: ai\naction main():\n    return ai.prompt(\"hello\")\n",
            &["--cap", "ai", "--policy", &paths[0]],
            &[],
            false,
        );
        assert_eq!(run.exit, Some(1), "the agent fails instead of answering");
        assert!(
            run.errors.iter().any(|e| e.contains("E_CAP_MISSING")),
            "{:?}",
            run.errors
        );
        assert!(
            !run.output.iter().any(|line| line.contains("[RESULT]")),
            "no answer was produced: {:?}",
            run.output
        );
    }

    #[test]
    fn trailer_roundtrips_at_a_fixed_width() {
        let t = Trailer {
            version: TRAILER_VERSION,
            flags: 7,
            payload_len: 1234,
            crc32: 0xDEADBEEF,
            sig_len: 0,
        };
        let bytes = t.to_bytes();
        assert_eq!(bytes.len(), 32);
        assert_eq!(Trailer::parse(&bytes), Some(t));
        /* The magic doubles as the "is this an artifact?" test. */
        assert_eq!(Trailer::parse(&[0u8; 32]), None);
    }

    #[test]
    fn assemble_puts_the_payload_between_base_and_trailer() {
        let base = fake_base(100);
        let payload = encode_payload("agent.ts", b"bytecode", false, None, 0);
        let img = assemble(&base, &payload);
        assert_eq!(&img[..100], &base[..]);
        assert_eq!(&img[100..100 + payload.len()], &payload[..]);
        assert_eq!(img.len(), 100 + payload.len() + 32);

        let got = embedded_payload(&img).unwrap().expect("a payload");
        assert_eq!(got.entry, "agent.ts");
        assert_eq!(got.bytecode, b"bytecode");
        assert!(got.brain.is_none());
    }

    #[test]
    fn embedded_payload_roundtrips_a_brain_and_its_dimension() {
        let base = fake_base(64);
        let payload = encode_payload("bot.js", b"bc", true, Some(b"BRAINBYTES"), 768);
        let img = assemble(&base, &payload);
        let got = embedded_payload(&img).unwrap().unwrap();
        assert!(got.gzipped);
        assert_eq!(got.brain.as_deref(), Some(&b"BRAINBYTES"[..]));
        assert_eq!(got.brain_dim, 768);
    }

    #[test]
    fn a_plain_binary_is_not_an_artifact_and_is_not_an_error() {
        assert!(embedded_payload(&fake_base(200)).unwrap().is_none());
        assert!(embedded_payload(&[]).unwrap().is_none());
    }

    #[test]
    fn a_corrupt_payload_is_refused_not_ignored() {
        let base = fake_base(64);
        let payload = encode_payload("x.js", b"bc", false, None, 0);
        let mut img = assemble(&base, &payload);
        /* Flip one payload byte: the trailer no longer matches. */
        let at = img.len() - TRAILER_LEN - 3;
        img[at] ^= 0xFF;
        let e = embedded_payload(&img).unwrap_err();
        assert!(e.contains("CRC32"), "{e}");
    }

    #[test]
    fn a_truncated_artifact_is_refused_not_ignored() {
        let base = fake_base(64);
        let payload = encode_payload("x.js", b"bc", false, None, 0);
        let mut img = assemble(&base, &payload);
        /* Move the trailer's payload length past the start of the file. */
        let n = img.len();
        let bogus = (n as u64 + 1).to_le_bytes();
        img[n - 16..n - 8].copy_from_slice(&bogus);
        let e = embedded_payload(&img).unwrap_err();
        assert!(e.contains("truncated"), "{e}");
    }

    #[test]
    fn a_truncated_trailer_is_refused_not_taken_for_a_plain_binary() {
        /* MEM-065/CP-024: a copy cut short inside its trailer still ends with
         * the trailer's magic, so it is a DAMAGED artifact. Parsed in memory:
         * on macOS the kernel kills a modified Mach-O before main() runs, so
         * executing a corrupted artifact can never prove this. */
        let base = fake_base(64);
        let payload = encode_payload("cut.js", b"bc", false, None, 0);
        let img = assemble(&base, &payload);
        /* 1..=20 bytes off the end leaves 31..=12 bytes of the 32-byte
         * trailer — the whole magic is still there, the trailer is not. */
        for cut in [1usize, 7, 20] {
            let e = embedded_payload(&img[..img.len() - cut]).unwrap_err();
            assert!(
                e.contains("ERR_BINARY_CORRUPTED") && e.contains("truncated"),
                "cut {cut}: {e}"
            );
        }
        /* Cutting the magic away too leaves nothing to prove: still "not an
         * artifact", and never a panic on a short buffer. */
        assert!(embedded_payload(&img[..img.len() - TRAILER_LEN]).unwrap().is_none());
        assert!(embedded_payload(&img[..4]).unwrap().is_none());
    }

    #[test]
    fn a_future_trailer_version_is_refused_with_an_explanation() {
        let base = fake_base(64);
        let payload = encode_payload("x.js", b"bc", false, None, 0);
        let mut img = assemble(&base, &payload);
        let n = img.len();
        img[n - 20..n - 18].copy_from_slice(&99u16.to_le_bytes());
        let e = embedded_payload(&img).unwrap_err();
        assert!(e.contains("v99") && e.contains("rebuild"), "{e}");
    }

    #[test]
    fn a_payload_with_a_bogus_length_is_refused() {
        /* bc_len larger than the body must not panic or read out of bounds. */
        let mut p = encode_payload("x.js", b"bc", false, None, 0);
        p[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        let e = decode_payload(&p, 0).unwrap_err();
        assert!(e.contains("truncated") || e.contains("corrupt"), "{e}");
    }

    #[test]
    fn recompiling_drops_an_earlier_payload_instead_of_nesting() {
        let base = fake_base(300);
        let p1 = encode_payload("one.js", b"first", false, None, 0);
        let once = assemble(&base, &p1);
        assert_eq!(base_len(&once), 300);

        let p2 = encode_payload("two.js", b"second", false, None, 0);
        let twice = assemble(&once[..base_len(&once)], &p2);
        assert_eq!(base_len(&twice), 300);
        assert_eq!(twice.len(), 300 + p2.len() + 32);
        let got = embedded_payload(&twice).unwrap().unwrap();
        assert_eq!(got.entry, "two.js");
        assert_eq!(got.bytecode, b"second");
    }

    #[test]
    fn a_signed_macho_trailer_is_found_before_the_signature_blob() {
        /* The shape codesign leaves behind: header, LC_CODE_SIGNATURE, base,
         * payload, trailer, signature. The trailer is NOT at EOF, so a naive
         * tail read would report "not an artifact". */
        let base = fake_base(64);
        let payload = encode_payload("mac.js", b"macbc", false, None, 0);
        let header_len = 32 + 16;
        /* codesign pads to 16 bytes: reproduce that, or the test would only
         * prove the easy (aligned) case. */
        let padding = 8usize;
        let sig_off = header_len + base.len() + payload.len() + TRAILER_LEN + padding;

        let mut img = vec![0u8; 32];
        img[0..4].copy_from_slice(&0xFEED_FACFu32.to_le_bytes());
        img[4..8].copy_from_slice(&0x0100_000Cu32.to_le_bytes()); // CPU_TYPE_ARM64
        img[16..20].copy_from_slice(&1u32.to_le_bytes()); // ncmds
        img[20..24].copy_from_slice(&16u32.to_le_bytes()); // sizeofcmds
        img.extend_from_slice(&0x1du32.to_le_bytes()); // LC_CODE_SIGNATURE
        img.extend_from_slice(&16u32.to_le_bytes());
        img.extend_from_slice(&(sig_off as u32).to_le_bytes());
        img.extend_from_slice(&64u32.to_le_bytes());
        img.extend_from_slice(&base);
        let mut img = assemble(&img, &payload);
        img.extend_from_slice(&[0x00; 8]); // alignment padding
        img.extend_from_slice(&[0xAA; 64]); // the signature blob

        assert_eq!(base_len(&img), header_len + base.len());
        let got = embedded_payload(&img).unwrap().unwrap();
        assert_eq!(got.entry, "mac.js");
        assert_eq!(got.bytecode, b"macbc");
    }

    #[test]
    fn a_brain_archive_roundtrips_the_manifest_and_its_segments() {
        let dir = std::env::temp_dir().join(format!("sofuu-brain-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("b.qtsq.d")).unwrap();
        std::fs::write(dir.join("b.qtsq"), b"MANIFEST").unwrap();
        std::fs::write(dir.join("b.qtsq.d/seg-000001-000001.qtsq"), b"SEGMENT").unwrap();
        std::fs::write(dir.join("b.qtsq.d/graph-000001.bin"), b"GRAPH").unwrap();

        let src = dir.join("b.qtsq").to_string_lossy().into_owned();
        let archive = pack_brain(&src).unwrap();
        let out = dir.join("out").join("b.qtsq");
        std::fs::create_dir_all(out.parent().unwrap()).unwrap();
        unpack_brain(&archive, &out).unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), b"MANIFEST");
        assert_eq!(
            std::fs::read(format!("{}.d/seg-000001-000001.qtsq", out.display())).unwrap(),
            b"SEGMENT"
        );
        assert_eq!(
            std::fs::read(format!("{}.d/graph-000001.bin", out.display())).unwrap(),
            b"GRAPH"
        );
        /* Re-seeding an existing store must be a no-op, not a clobber. */
        unpack_brain(&archive, &out).unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), b"MANIFEST");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_archive_name_cannot_escape_the_target() {
        let mut archive = Vec::new();
        archive.extend_from_slice(BRAIN_ARCHIVE_MAGIC);
        archive.extend_from_slice(&BRAIN_ARCHIVE_VERSION.to_le_bytes());
        archive.extend_from_slice(&1u16.to_le_bytes());
        let name = b"d/../evil";
        archive.extend_from_slice(&(name.len() as u16).to_le_bytes());
        archive.extend_from_slice(&1u32.to_le_bytes());
        archive.extend_from_slice(name);
        archive.push(b'x');
        let out = std::env::temp_dir().join("sofuu-evil/b.qtsq");
        let e = unpack_brain(&archive, &out).unwrap_err();
        assert!(e.contains("unsafe"), "{e}");
    }

    #[test]
    fn a_trailer_with_codesign_padding_after_it_is_still_the_trailer() {
        /* The state `codesign --remove-signature` leaves behind: base,
         * payload, trailer, a few bytes of alignment padding, no signature.
         * Missing this made every recompile bake the old payload into the new
         * base (~1 KB growth per compile). */
        let base = fake_base(64);
        let payload = encode_payload("p.js", b"pbc", false, None, 0);
        let mut img = assemble(&base, &payload);
        img.extend_from_slice(&[0u8; 6]);
        assert_eq!(base_len(&img), base.len());
        assert_eq!(embedded_payload(&img).unwrap().unwrap().entry, "p.js");
    }

    #[test]
    fn output_naming_defaults_to_the_entry_stem() {
        let out = resolve_output(Path::new("dir/agent.ts"), None).unwrap();
        assert_eq!(out.file_name().unwrap(), "agent");
        /* `-o` is taken verbatim (relative paths resolve against cwd). */
        let out = resolve_output(Path::new("dir/agent.ts"), Some("dist/bot")).unwrap();
        assert_eq!(out, PathBuf::from("dist/bot"));
        assert!(resolve_output(Path::new("a"), Some("")).is_err());
    }

    #[test]
    fn gzip_is_only_used_when_it_wins() {
        let small = b"tiny".to_vec();
        let (stored, gz) = maybe_gzip(&small);
        assert_eq!(stored, small);
        assert!(!gz);

        let big: Vec<u8> = (0..100_000).map(|i| b"abcabcab"[i % 8]).collect();
        let (stored, gz) = maybe_gzip(&big);
        assert!(gz, "a highly repetitive 100 KB program must compress");
        assert!(stored.len() < big.len() / 2);
    }

    #[test]
    fn compile_source_reports_the_parse_error() {
        let e = unsafe { compile_source("function (", "bad.js") }.unwrap_err();
        assert!(!e.is_empty());
    }

    #[test]
    fn a_v2_payload_carries_the_build_manifest() {
        let manifest = compiler_strict::build_manifest(&ManifestSpec {
            profile: "lean",
            mode: "strict",
            entry: "agent.js",
            source_sha256: Some("aa"),
            bytecode_sha256: "bb",
            bytecode_raw: 4,
            bytecode_stored: 4,
            gzipped: false,
            policy_sha256: None,
            brain: None,
            budget: &Budget::default(),
            audit: &Audit::default(),
            boot_probe_required: true,
        });
        let payload = encode_payload_with_manifest(
            "agent.js",
            b"BYTEC",
            false,
            None,
            0,
            Some(&manifest),
        );
        let img = assemble(&fake_base(32), &payload);
        let got = embedded_payload(&img).unwrap().expect("a payload");
        assert_eq!(got.version, PAYLOAD_VERSION);
        assert_eq!(got.bytecode, b"BYTEC");
        assert_eq!(got.manifest.as_deref(), Some(manifest.as_slice()));
    }

    /// An artifact produced before C5 must keep booting: the v1 header has no
    /// manifest length, and reading the v2 one off it would shift every field.
    #[test]
    fn a_v1_payload_still_loads() {
        let mut p = Vec::new();
        p.extend_from_slice(PAYLOAD_MAGIC);
        p.extend_from_slice(&PAYLOAD_VERSION_V1.to_le_bytes());
        p.extend_from_slice(&0u16.to_le_bytes()); // flags
        p.extend_from_slice(&5u32.to_le_bytes()); // bytecode len
        p.extend_from_slice(&0u32.to_le_bytes()); // brain len
        p.extend_from_slice(&0u32.to_le_bytes()); // brain dim
        p.extend_from_slice(&3u16.to_le_bytes()); // name len
        p.extend_from_slice(&0u16.to_le_bytes()); // reserved
        p.extend_from_slice(b"a.j");
        p.extend_from_slice(b"BYTEC");
        assert_eq!(p.len(), PAYLOAD_HEADER_LEN_V1 + 3 + 5);

        let img = assemble(&fake_base(16), &p);
        let got = embedded_payload(&img).unwrap().expect("a v1 payload");
        assert_eq!(got.version, PAYLOAD_VERSION_V1);
        assert_eq!(got.entry, "a.j");
        assert_eq!(got.bytecode, b"BYTEC");
        assert!(got.manifest.is_none());
    }

    #[test]
    fn a_future_payload_version_is_refused_by_name() {
        let mut p = Vec::new();
        p.extend_from_slice(PAYLOAD_MAGIC);
        p.extend_from_slice(&99u16.to_le_bytes());
        p.extend_from_slice(&[0u8; PAYLOAD_HEADER_LEN - 10]);
        let img = assemble(&fake_base(8), &p);
        let e = embedded_payload(&img).unwrap_err();
        assert!(e.contains("v99"), "{e}");
        assert!(e.contains("recompile"), "{e}");
    }

    #[test]
    fn embedded_dual_signature_roundtrips_and_rejects_tamper_and_key_mismatch() {
        let seed = [42u8; 64];
        let key = sofuu_pqc::envelope::DualSecretKey::from_seed(&seed);
        let payload = encode_payload("signed.js", b"bytecode", false, None, 0);
        let sig = key
            .sign_with_rnd(&payload, SIG_CTX, &[0u8; 32])
            .expect("sign");
        let mut block = Vec::new();
        block.extend_from_slice(SIG_BLOCK_MAGIC);
        block.extend_from_slice(&1u16.to_le_bytes());
        block.push(65);
        block.push(0);
        block.extend_from_slice(&key.public_key().to_bytes());
        block.extend_from_slice(&sig.to_bytes());
        let img = assemble_with_signature(&fake_base(16), &payload, Some(&block));
        let got = embedded_payload(&img).unwrap().expect("signed payload");
        assert_eq!(got.entry, "signed.js");
        let parsed = Trailer::parse(&img[img.len() - TRAILER_LEN..]).unwrap();
        assert_eq!(parsed.sig_len as usize, block.len());
        assert_eq!(parsed.flags & TRAILER_FLAG_PQC_SIGNED, TRAILER_FLAG_PQC_SIGNED);

        // Tampered signature block fails verification.
        let mut bad = img.clone();
        let pos = bad.len() - TRAILER_LEN - block.len() + 12;
        bad[pos] ^= 1;
        assert!(embedded_payload(&bad).unwrap_err().contains("ERR_BINARY_SIGNATURE"));

        // Wrong pinned root key fails closed.
        let other = sofuu_pqc::envelope::DualSecretKey::from_seed(&[9u8; 64]).public_key().to_bytes();
        std::env::set_var("SOFUU_PQC_PUBKEY", crate::rt::digest::hex(&other));
        let res = embedded_payload(&img);
        std::env::remove_var("SOFUU_PQC_PUBKEY");
        assert!(res.is_err());
    }

}
