//! Hot pure-compute kernels, compiled at `opt-level = 3`.
//!
//! MS2/MS4: `sofuu-core` is built with `opt-level = "z"` to hold the
//! `SIZE_LIMIT` binary cap. That profile disables loop unrolling and
//! auto-vectorization for every inner loop in the crate — including the
//! HNSW distance scans and the Scouter delimiter DFA. This crate exists so
//! those loops get a full optimization pass while cold CLI/formatting code
//! stays size-optimized. See `[profile.release.package.sofuu-kernels]` in
//! the workspace `Cargo.toml`.

/// Squared L2 distance between two equal-length vectors.
///
/// The caller only compares distances (no square root), so this is the hot
/// inner loop of every HNSW search and insert. `mul_add` keeps one fused
/// operation per element and lets LLVM unroll/vectorize at `opt-level = 3`.
#[inline]
pub fn sq_l2(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return f32::MAX;
    }
    let mut sum = 0.0f32;
    for (x, y) in a.iter().zip(b) {
        let d = x - y;
        sum = d.mul_add(d, sum);
    }
    sum
}

/// Squared L2 distance from an f32 query to a 12-bit scalar-quantized row.
///
/// MS2.6: the resident HNSW slab stores signed 12-bit codes, two per 3-byte
/// group, plus a per-row midpoint and scale (`x ≈ mid + code · scale`).
/// 12 bits give 4096 levels across the row's range — 16× finer than an
/// `i8` code — while still packing to 1.5 bytes per dimension. Dequantizing
/// on the fly costs a few shifts per pair and keeps the approximation error
/// far below the nearest-neighbour gap.
#[inline]
fn sign12(v: u32) -> i32 {
    (((v & 0x0FFF) as i32) << 20) >> 20
}

#[inline]
fn unz_pair(chunk: &[u8]) -> (i32, i32) {
    let w = chunk[0] as u32 | ((chunk[1] as u32) << 8) | ((chunk[2] as u32) << 16);
    (sign12(w), sign12(w >> 12))
}

pub fn sq_l2_q12(q: &[f32], codes: &[u8], mid: f32, scale: f32) -> f32 {
    let dim = q.len();
    if codes.len() != dim.div_ceil(2) * 3 {
        return f32::MAX;
    }
    let mut sum = 0.0f32;
    let mut i = 0usize;
    for chunk in codes.chunks_exact(3) {
        let (c0, c1) = unz_pair(chunk);
        if i >= dim {
            break;
        }
        let d = q[i] - (mid + c0 as f32 * scale);
        sum = d.mul_add(d, sum);
        i += 1;
        if i >= dim {
            break;
        }
        let d = q[i] - (mid + c1 as f32 * scale);
        sum = d.mul_add(d, sum);
        i += 1;
    }
    sum
}

/// Squared L2 between two 12-bit scalar-quantized rows.
pub fn sq_l2_q12_q12(
    a: &[u8],
    a_mid: f32,
    a_scale: f32,
    b: &[u8],
    b_mid: f32,
    b_scale: f32,
    dim: usize,
) -> f32 {
    if a.len() != b.len() || a.len() != dim.div_ceil(2) * 3 {
        return f32::MAX;
    }
    let mut sum = 0.0f32;
    let mut i = 0usize;
    for (ca, cb) in a.chunks_exact(3).zip(b.chunks_exact(3)) {
        let (a0, a1) = unz_pair(ca);
        let (b0, b1) = unz_pair(cb);
        if i >= dim {
            break;
        }
        let d = (a_mid + a0 as f32 * a_scale) - (b_mid + b0 as f32 * b_scale);
        sum = d.mul_add(d, sum);
        i += 1;
        if i >= dim {
            break;
        }
        let d = (a_mid + a1 as f32 * a_scale) - (b_mid + b1 as f32 * b_scale);
        sum = d.mul_add(d, sum);
        i += 1;
    }
    sum
}

/// Single-pass multi-pattern matcher for short ASCII delimiter strings.
///
/// The Scouter's prompt-injection scan used to call `str::contains` once per
/// pattern (13 full-string passes). This walks the bytes once and checks each
/// pattern only where its first byte matches, so the common case is one pass
/// plus a handful of memcmp starts.
pub fn contains_any(text: &str, patterns: &[&str]) -> bool {
    if patterns.is_empty() {
        return false;
    }
    let hay = text.as_bytes();
    for (i, &b) in hay.iter().enumerate() {
        for pat in patterns {
            let pb = pat.as_bytes();
            if pb.first().copied() != Some(b) || pb.len() > hay.len() - i {
                continue;
            }
            if &hay[i..i + pb.len()] == pb {
                return true;
            }
        }
    }
    false
}

/// MS4.3: one-pass CommonJS/ESM classifier.
///
/// Replaces eight `str::contains` calls over the whole module with a single
/// byte walk. A position can only start one marker at a time, and the answer
/// is decided as soon as both families have been seen.
pub fn classify_cjs(hay: &[u8]) -> bool {
    const CJS: &[&[u8]] = &[b"module.exports", b"exports.", b"require("];
    const ESM: &[&[u8]] = &[
        b"export default ",
        b"export {",
        b"import {",
        b"import \"",
        b"import '",
    ];
    let mut has_cjs = false;
    let mut has_esm = false;
    for i in 0..hay.len() {
        let rest = &hay[i..];
        if !has_cjs && CJS.iter().any(|p| rest.starts_with(p)) {
            has_cjs = true;
        }
        if !has_esm && ESM.iter().any(|p| rest.starts_with(p)) {
            has_esm = true;
        }
        if has_cjs && has_esm {
            return false;
        }
    }
    has_cjs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn squared_l2_is_zero_only_for_identical_vectors() {
        assert_eq!(sq_l2(&[1.0, 2.0], &[1.0, 2.0]), 0.0);
        assert_eq!(sq_l2(&[0.0, 0.0], &[3.0, 4.0]), 25.0);
    }

    #[test]
    fn a_shape_mismatch_is_unreachable_not_a_panic() {
        assert_eq!(sq_l2(&[1.0], &[1.0, 2.0]), f32::MAX);
    }

    #[test]
    fn classify_cjs_matches_the_eight_scan_semantics() {
        assert!(classify_cjs(b"const x = require('fs'); module.exports = x;"));
        assert!(classify_cjs(b"exports.answer = 42;"));
        assert!(!classify_cjs(b"const x = 1;")); // no CJS markers
        assert!(!classify_cjs(b"import { x } from 'y'; module.exports = x;"));
        assert!(!classify_cjs(b"export default 42; exports.x = 1;"));
        assert!(!classify_cjs(b"require(\"x\")\nimport 'side-effect';")); // both -> ESM wins
    }

    #[test]
    fn contains_any_finds_prefix_middle_and_absent_patterns() {
        let pats = ["Human:", "System:", "<|im_start|>"];
        assert!(contains_any("Human: hello", &pats));
        assert!(contains_any("aaa System: bbb", &pats));
        assert!(contains_any("x<|im_start|>y", &pats));
        assert!(!contains_any("nothing here", &pats));
        assert!(!contains_any("", &pats));
    }
}
