//! `sofuu-pqc` — hybrid post-quantum primitives for the sofuu UI, mobile
//! hosts and artifact supply chain.
//!
//! NIST-standardized primitives, implemented in pure Rust with no external
//! dependency:
//!
//! * [`ml_kem`] — ML-KEM-768 and ML-KEM-1024 (FIPS 203), from spec,
//!   KAT-verified against OpenSSL-generated vectors.
//! * [`hybrid`] — `X25519MLKEM768`, the hybrid KEM for the LAN/remote UI
//!   tunnel, combined with HKDF-SHA256.
//! * [`ml_dsa`] / [`ml_dsa87`] — ML-DSA-65 and ML-DSA-87 (FIPS 204), sharing
//!   one implementation and cross-checked against OpenSSL 4.1.
//! * [`ed25519`] — Ed25519 (RFC 8032), verified against an OpenSSL vector.
//! * [`envelope`] — dual `Ed25519 + ML-DSA-65` signatures with strict
//!   logical-AND verification for release artifacts.
//! * [`envelope87`] / [`manifest87`] — the ML-DSA-87 (root/release key)
//!   counterparts, with distinct domain separation.
//! * [`keccak`], [`sha256`], [`sha512`], [`curve25519`] — the in-tree
//!   primitives the constructions are built from, each KAT-checked.

#![deny(unsafe_op_in_unsafe_fn)]
#![cfg(feature = "experimental-pqc-rust")]

pub mod aead;
pub mod curve25519;
pub mod ed25519;
pub mod envelope;
pub mod envelope87;
pub mod hybrid;
pub mod keccak;
pub mod manifest;
pub mod manifest87;
pub mod ml_dsa;
pub mod ml_dsa87;
mod ml_dsa_verify;
pub mod ml_kem;
pub mod sha256;
pub mod sha512;

pub use ml_kem::{
    keypair, Ciphertext, DecapsulationKey, EncapsulationKey, Error, Params, SharedSecret,
    ML_KEM_1024, ML_KEM_768, SS_LEN,
};

/// Overwrite a secret buffer with volatile zero writes, then fence.
///
/// Plain assignment can be removed as a dead store, so erasure uses
/// [`core::ptr::write_volatile`]. This is the same mechanism the `zeroize`
/// crate provides; it is in-tree because the crate has no dependencies.
pub(crate) fn wipe(buf: &mut [u8]) {
    for byte in buf.iter_mut() {
        // SAFETY: `byte` is a valid, aligned, exclusive reference to one byte.
        unsafe { core::ptr::write_volatile(byte, 0) };
    }
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

/// Erasure helper for arrays and slices of secret bytes.
pub(crate) trait Wipe {
    /// Zero the value in place.
    fn wipe(&mut self);
}

impl Wipe for [u8] {
    fn wipe(&mut self) {
        wipe(self)
    }
}

/// Fill `out` with system randomness.
///
/// Unix hosts read `/dev/urandom`. Other hosts get
/// [`ml_kem::Error::RandomnessUnavailable`] and must pass randomness in
/// explicitly (every primitive here has a deterministic entry point).
#[cfg(unix)]
pub(crate) fn os_random(out: &mut [u8]) -> Result<(), ml_kem::Error> {
    use std::io::Read;
    let mut f =
        std::fs::File::open("/dev/urandom").map_err(|_| ml_kem::Error::RandomnessUnavailable)?;
    f.read_exact(out)
        .map_err(|_| ml_kem::Error::RandomnessUnavailable)
}

/// Fill `out` with system randomness on Windows via CNG (`bcrypt.dll`).
///
/// `BCryptGenRandom` with a null algorithm handle and
/// `BCRYPT_USE_SYSTEM_PREFERRED_RNG` uses the OS-selected cryptographic RNG
/// and needs no extra crate. Unverified in CI: this host is macOS.
#[cfg(windows)]
pub(crate) fn os_random(out: &mut [u8]) -> Result<(), ml_kem::Error> {
    const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
    #[link(name = "bcrypt")]
    unsafe extern "system" {
        fn BCryptGenRandom(
            h_algorithm: *mut core::ffi::c_void,
            pb_buffer: *mut u8,
            cb_buffer: u32,
            dw_flags: u32,
        ) -> i32;
    }
    let len = u32::try_from(out.len()).map_err(|_| ml_kem::Error::RandomnessUnavailable)?;
    // SAFETY: `out` is a valid mutable slice of exactly `len` bytes and the
    // null algorithm handle with BCRYPT_USE_SYSTEM_PREFERRED_RNG selects the
    // system-preferred RNG per the CNG documentation.
    let status = unsafe {
        BCryptGenRandom(
            core::ptr::null_mut(),
            out.as_mut_ptr(),
            len,
            BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        )
    };
    if status == 0 {
        Ok(())
    } else {
        Err(ml_kem::Error::RandomnessUnavailable)
    }
}

/// Fill `out` with system randomness.
#[cfg(not(any(unix, windows)))]
pub(crate) fn os_random(_out: &mut [u8]) -> Result<(), ml_kem::Error> {
    Err(ml_kem::Error::RandomnessUnavailable)
}

/// Fill `out` from the operating-system CSPRNG.
///
/// Public counterpart of the crate-internal `os_random`, for callers that
/// need system entropy (for example the PQC LAN host identity seed) without
/// depending on a primitive-specific error type.
pub fn fill_os_random(out: &mut [u8]) -> Result<(), Error> {
    os_random(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wipe_zeroes_the_buffer() {
        let mut buf = [0xa5u8; 64];
        buf.wipe();
        assert_eq!(buf, [0u8; 64]);
    }

    #[test]
    fn fill_os_random_public_wrapper_works() {
        let mut a = [0u8; 32];
        fill_os_random(&mut a).expect("os csprng");
        assert_ne!(a, [0u8; 32]);
    }

    #[cfg(unix)]
    #[test]
    fn os_random_fills_and_varies() {
        let mut a = [0u8; 32];
        let mut b = [0u8; 32];
        os_random(&mut a).expect("random");
        os_random(&mut b).expect("random");
        assert_ne!(a, b);
        assert_ne!(a, [0u8; 32]);
    }
}
