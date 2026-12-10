//! ML-DSA-87 (FIPS 204) in pure Rust.
//!
//! Module-Lattice Digital Signature Algorithm, parameter set ML-DSA-87
//! (NIST category 5): `q = 8380417`, `n = 256`, `(k, ℓ) = (8, 7)`,
//! `η = 2`, `τ = 60`, `γ₁ = 2¹⁹`, `γ₂ = (q − 1)/32`, `ω = 75`, `d = 13`,
//! `λ = 256` (64-byte `c̃`).
//!
//! The implementation is shared with [`crate::ml_dsa`] through
//! `ml_dsa_impl.rs`; only the parameter block below differs. Verified against
//! OpenSSL 4.1 ML-DSA-87 vectors (`tests/vectors/mldsa87.vec`); not
//! independently audited.

// The arithmetic mirrors FIPS 204's index-based pseudocode, which is easier to
// check line-by-line against the spec than iterator chains would be.
#![allow(clippy::needless_range_loop)]

use crate::keccak::{shake256, Shake128, Shake256};
use crate::{os_random, Wipe};

/// Ring dimension.
pub const N: usize = 256;
const Q: i32 = 8_380_417;
const QINV: i32 = 58_728_449;
const D: u32 = 13;
const K: usize = 8;
const L: usize = 7;
const ETA: i32 = 2;
const TAU: usize = 60;
const BETA: i32 = 120; // τ · η
const GAMMA1: i32 = 1 << 19;
const GAMMA2: i32 = (Q - 1) / 32;
const OMEGA: usize = 75;
const W1_BITS: usize = 4; // bitlen((q-1)/(2γ2) - 1)
const CTILDE_BYTES: usize = 64; // λ/4, λ = 256

/// Public key length.
pub const PK_LEN: usize = 2592;
/// Secret key length.
pub const SK_LEN: usize = 4896;
/// Signature length.
pub const SIG_LEN: usize = 4627;
/// Seed length.
pub const SEED_LEN: usize = 32;

include!("ml_dsa_impl.rs");
