//! Dual `Ed25519 + ML-DSA-65` signature envelope.
//!
//! Release artifacts, plugins, `libsofuu_gpu` and compiled UI bundles are
//! accepted only when **both** signatures verify against pinned keys:
//!
//! ```text
//! public key  = Ed25519(32) ‖ ML-DSA-65(1952)                 = 1984 B
//! signature   = Ed25519(64) ‖ ML-DSA-65(3309)                 = 3373 B
//! ```
//!
//! The logical AND is evaluated without short-circuiting, so a caller cannot
//! observe which half failed from timing.
//!
//! Domain separation: Ed25519 signs `"sofuu-dual-sig-v1" ‖ ctx ‖ msg`; ML-DSA
//! signs `msg` with `ctx` as its FIPS 204 context string. Both bind the same
//! context, and neither signature can be replayed as the other primitive.

use crate::ed25519;
use crate::ml_dsa::{self, PublicKey, SecretKey, Signature as MlSignature};
use crate::{os_random, Wipe};

const ED_SEED_LEN: usize = 32;
const DOMAIN: &[u8] = b"sofuu-dual-sig-v1";

/// Serialized dual public key length.
pub const DUAL_PK_LEN: usize = 32 + ml_dsa::PK_LEN;
/// Dual secret key seed length (`Ed25519 seed ‖ ML-DSA seed`).
pub const DUAL_SEED_LEN: usize = 32 + ml_dsa::SEED_LEN;
/// Serialized dual signature length.
pub const DUAL_SIG_LEN: usize = 64 + ml_dsa::SIG_LEN;

/// Errors from dual-signature operations.
pub type Error = ml_dsa::Error;

/// A dual public key.
#[derive(Clone)]
pub struct DualPublicKey {
    ed: [u8; 32],
    ml: PublicKey,
}

impl DualPublicKey {
    /// Parse `Ed25519 ‖ ML-DSA` bytes.
    pub fn from_bytes(bytes: &[u8; DUAL_PK_LEN]) -> Result<Self, Error> {
        let mut ed = [0u8; 32];
        ed.copy_from_slice(&bytes[..32]);
        Ok(Self {
            ed,
            ml: PublicKey::from_bytes(&bytes[32..])?,
        })
    }

    /// Serialize as `Ed25519 ‖ ML-DSA`.
    pub fn to_bytes(&self) -> [u8; DUAL_PK_LEN] {
        let mut out = [0u8; DUAL_PK_LEN];
        out[..32].copy_from_slice(&self.ed);
        out[32..].copy_from_slice(self.ml.as_bytes());
        out
    }

    /// Verify a dual signature. Both halves must pass; the results are
    /// combined with `&`, never `&&`.
    pub fn verify(&self, msg: &[u8], ctx: &[u8], sig: &DualSignature) -> bool {
        let mut bound = Vec::with_capacity(DOMAIN.len() + ctx.len() + msg.len());
        bound.extend_from_slice(DOMAIN);
        bound.extend_from_slice(ctx);
        bound.extend_from_slice(msg);
        let ed_ok = ed25519::verify(&self.ed, &bound, &sig.ed);
        let ml_ok = ml_dsa::verify(&self.ml, msg, &sig.ml, ctx);
        ed_ok & ml_ok
    }
}

/// A dual secret key. Wiped on drop.
pub struct DualSecretKey {
    ed: [u8; ED_SEED_LEN],
    ml: SecretKey,
    ml_pk: PublicKey,
}

impl Drop for DualSecretKey {
    fn drop(&mut self) {
        self.ed.wipe();
    }
}

impl DualSecretKey {
    /// Derive from a 64-byte seed: `Ed25519 seed ‖ ML-DSA seed`.
    pub fn from_seed(seed: &[u8; DUAL_SEED_LEN]) -> Self {
        let mut ed = [0u8; ED_SEED_LEN];
        ed.copy_from_slice(&seed[..32]);
        let ml_seed: [u8; ml_dsa::SEED_LEN] = seed[32..].try_into().expect("ML-DSA seed");
        let (ml_pk, ml) = ml_dsa::keygen_from_seed(&ml_seed);
        Self { ed, ml, ml_pk }
    }

    /// Generate from system randomness.
    pub fn generate() -> Result<Self, Error> {
        let mut seed = [0u8; DUAL_SEED_LEN];
        os_random(&mut seed).map_err(|_| Error::RandomnessUnavailable)?;
        let out = Self::from_seed(&seed);
        seed.wipe();
        Ok(out)
    }

    /// The matching dual public key.
    pub fn public_key(&self) -> DualPublicKey {
        DualPublicKey {
            ed: ed25519::public_key(&self.ed),
            ml: self.ml_pk.clone(),
        }
    }

    /// Sign with hedging randomness.
    pub fn sign(&self, msg: &[u8], ctx: &[u8]) -> Result<DualSignature, Error> {
        let mut rnd = [0u8; 32];
        os_random(&mut rnd).map_err(|_| Error::RandomnessUnavailable)?;
        let out = self.sign_with_rnd(msg, ctx, &rnd);
        rnd.wipe();
        out
    }

    /// Sign with explicit ML-DSA hedging randomness (`0³²` is deterministic).
    pub fn sign_with_rnd(
        &self,
        msg: &[u8],
        ctx: &[u8],
        rnd: &[u8; 32],
    ) -> Result<DualSignature, Error> {
        let mut bound = Vec::with_capacity(DOMAIN.len() + ctx.len() + msg.len());
        bound.extend_from_slice(DOMAIN);
        bound.extend_from_slice(ctx);
        bound.extend_from_slice(msg);
        let ed = ed25519::sign(&self.ed, &bound);
        let ml = ml_dsa::sign_with_rnd(&self.ml, msg, ctx, rnd)?;
        Ok(DualSignature { ed, ml })
    }
}

/// A dual signature: `Ed25519 ‖ ML-DSA`.
#[derive(Clone)]
pub struct DualSignature {
    ed: ed25519::Signature,
    ml: MlSignature,
}

impl DualSignature {
    /// Parse `Ed25519 ‖ ML-DSA` bytes.
    pub fn from_bytes(bytes: &[u8; DUAL_SIG_LEN]) -> Result<Self, Error> {
        let ed_bytes: [u8; 64] = bytes[..64].try_into().expect("64-byte Ed25519 sig");
        Ok(Self {
            ed: ed25519::Signature::from_bytes(ed_bytes),
            ml: MlSignature::from_bytes(&bytes[64..])?,
        })
    }

    /// Serialize as `Ed25519 ‖ ML-DSA`.
    pub fn to_bytes(&self) -> [u8; DUAL_SIG_LEN] {
        let mut out = [0u8; DUAL_SIG_LEN];
        out[..64].copy_from_slice(&self.ed.to_bytes());
        out[64..].copy_from_slice(self.ml.as_bytes());
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seed() -> [u8; DUAL_SEED_LEN] {
        let mut s = [0u8; DUAL_SEED_LEN];
        for (i, b) in s.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(5).wrapping_add(2);
        }
        s
    }

    #[test]
    fn roundtrip() {
        let key = DualSecretKey::from_seed(&seed());
        let pk = key.public_key();
        let sig = key
            .sign_with_rnd(b"release v1", b"", &[3u8; 32])
            .expect("sign");
        assert!(pk.verify(b"release v1", b"", &sig));

        let parsed = DualSignature::from_bytes(&sig.to_bytes()).expect("parse sig");
        let parsed_pk = DualPublicKey::from_bytes(&pk.to_bytes()).expect("parse pk");
        assert!(parsed_pk.verify(b"release v1", b"", &parsed));
        assert!(!parsed_pk.verify(b"release v2", b"", &parsed));
        assert!(!parsed_pk.verify(b"release v1", b"ctx", &parsed));
    }

    #[test]
    fn both_halves_are_required() {
        let key = DualSecretKey::from_seed(&seed());
        let pk = key.public_key();
        let sig = key
            .sign_with_rnd(b"artifact", b"", &[9u8; 32])
            .expect("sign");
        assert!(pk.verify(b"artifact", b"", &sig));

        // Flip one bit in the Ed25519 half.
        let mut bytes = sig.to_bytes();
        bytes[0] ^= 1;
        let bad = DualSignature::from_bytes(&bytes).expect("parse");
        assert!(!pk.verify(b"artifact", b"", &bad), "Ed25519 half must gate");

        // Flip one bit in the ML-DSA half (z region).
        let mut bytes = sig.to_bytes();
        bytes[64 + 60] ^= 1;
        let bad = DualSignature::from_bytes(&bytes).expect("parse");
        assert!(!pk.verify(b"artifact", b"", &bad), "ML-DSA half must gate");
    }

    #[test]
    fn wrong_key_fails() {
        let a = DualSecretKey::from_seed(&seed());
        let b = DualSecretKey::from_seed(&[0x33; DUAL_SEED_LEN]);
        let sig = a.sign_with_rnd(b"x", b"", &[1u8; 32]).expect("sign");
        assert!(!b.public_key().verify(b"x", b"", &sig));
    }
}
