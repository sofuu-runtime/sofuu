//! ML-DSA-65 (FIPS 204) in pure Rust.
//!
//! Module-Lattice Digital Signature Algorithm, parameter set ML-DSA-65
//! (NIST category 3): `q = 8380417`, `n = 256`, `(k, ℓ) = (6, 5)`,
//! `η = 4`, `τ = 49`, `γ₁ = 2¹⁹`, `γ₂ = (q − 1)/32`, `ω = 55`, `d = 13`.
//!
//! Structure (FIPS 204 Algorithms 1–3):
//!
//! * `KeyGen` expands `ρ, ρ', K` from the 32-byte seed, samples the matrix `Â`
//!   (SHAKE128 rejection) and the short vectors `s₁, s₂`, and stores
//!   `t₁ = Power2Round(Â∘ŝ₁ + s₂)`.
//! * `Sign` is the Fiat–Shamir-with-aborts loop: `y = ExpandMask`,
//!   `w = InvNTT(Â∘NTT(y))`, `c̃ = H(μ ‖ w1Encode(HighBits(w)))`, rejection on
//!   `‖z‖∞`, `‖r₀‖∞`, `‖c·t₀‖∞` and the hint weight.
//! * `Verify` recomputes `w' = InvNTT(Â∘NTT(z) − NTT(c)·t₁·2^d)`, applies
//!   `UseHint`, and compares `c̃`.
//!
//! Keccak is the in-tree FIPS 202 sponge ([`crate::keccak`]). Secret keys are
//! wiped on drop. Verified against OpenSSL 4.1 ML-DSA-65 vectors
//! (`tests/vectors/mldsa65.vec`); not independently audited.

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
const K: usize = 6;
const L: usize = 5;
const ETA: i32 = 4;
const TAU: usize = 49;
const BETA: i32 = 196; // τ · η
const GAMMA1: i32 = 1 << 19;
const GAMMA2: i32 = (Q - 1) / 32;
const OMEGA: usize = 55;
const W1_BITS: usize = 4; // bitlen((q-1)/(2γ2) - 1)
const CTILDE_BYTES: usize = 48; // λ/4, λ = 192

/// Public key length.
pub const PK_LEN: usize = 1952;
/// Secret key length.
pub const SK_LEN: usize = 4032;
/// Signature length.
pub const SIG_LEN: usize = 3309;
/// Seed length.
pub const SEED_LEN: usize = 32;

include!("ml_dsa_impl.rs");
