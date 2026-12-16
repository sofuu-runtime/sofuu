//! Dual `Ed25519 + ML-DSA-87` signature envelope.
//!
//! The ML-DSA-87 counterpart of [`crate::envelope`], for root/release
//! signing keys (FIPS 204 category 5):
//!
//! ```text
//! public key  = Ed25519(32) ‖ ML-DSA-87(2592)                = 2624 B
//! signature   = Ed25519(64) ‖ ML-DSA-87(4627)                = 4691 B
//! ```
//!
//! The seed format is identical to the ML-DSA-65 envelope
//! (`Ed25519 seed ‖ ML-DSA seed`, 64 B), so one seed file can derive either
//! parameter set. Domain separation differs (`sofuu-dual-sig-v1-ml87`), and
//! the ML-DSA halves have different lengths, so a signature made for one
//! parameter set can never verify under the other.

use crate::ed25519;
use crate::ml_dsa87::{self, PublicKey, SecretKey, Signature as MlSignature};
use crate::{os_random, Wipe};

const ED_SEED_LEN: usize = 32;
const DOMAIN: &[u8] = b"sofuu-dual-sig-v1-ml87";

/// Serialized dual-87 public key length.
pub const DUAL87_PK_LEN: usize = 32 + ml_dsa87::PK_LEN;
/// Dual-87 secret key seed length (`Ed25519 seed ‖ ML-DSA seed`).
pub const DUAL87_SEED_LEN: usize = 32 + ml_dsa87::SEED_LEN;
/// Serialized dual-87 signature length.
pub const DUAL87_SIG_LEN: usize = 64 + ml_dsa87::SIG_LEN;

/// Errors from dual-87 signature operations.
pub type Error = ml_dsa87::Error;

/// A dual-87 public key.
#[derive(Clone)]
pub struct Dual87PublicKey {
    ed: [u8; 32],
    ml: PublicKey,
}

impl Dual87PublicKey {
    /// Parse `Ed25519 ‖ ML-DSA-87` bytes.
    pub fn from_bytes(bytes: &[u8; DUAL87_PK_LEN]) -> Result<Self, Error> {
        let mut ed = [0u8; 32];
        ed.copy_from_slice(&bytes[..32]);
        Ok(Self {
            ed,
            ml: PublicKey::from_bytes(&bytes[32..])?,
        })
    }

    /// Serialize as `Ed25519 ‖ ML-DSA-87`.
    pub fn to_bytes(&self) -> [u8; DUAL87_PK_LEN] {
        let mut out = [0u8; DUAL87_PK_LEN];
        out[..32].copy_from_slice(&self.ed);
        out[32..].copy_from_slice(self.ml.as_bytes());
        out
    }

    /// Verify a dual-87 signature. Both halves must pass; the results are
    /// combined with `&`, never `&&`.
    pub fn verify(&self, msg: &[u8], ctx: &[u8], sig: &Dual87Signature) -> bool {
        let mut bound = Vec::with_capacity(DOMAIN.len() + ctx.len() + msg.len());
        bound.extend_from_slice(DOMAIN);
        bound.extend_from_slice(ctx);
        bound.extend_from_slice(msg);
        let ed_ok = ed25519::verify(&self.ed, &bound, &sig.ed);
        let ml_ok = ml_dsa87::verify(&self.ml, msg, &sig.ml, ctx);
        ed_ok & ml_ok
    }
}

/// A dual-87 secret key. Wiped on drop.
pub struct Dual87SecretKey {
    ed: [u8; ED_SEED_LEN],
    ml: SecretKey,
    ml_pk: PublicKey,
}

impl Drop for Dual87SecretKey {
    fn drop(&mut self) {
        self.ed.wipe();
    }
}

impl Dual87SecretKey {
    /// Derive from a 64-byte seed: `Ed25519 seed ‖ ML-DSA-87 seed`.
    pub fn from_seed(seed: &[u8; DUAL87_SEED_LEN]) -> Self {
        let mut ed = [0u8; ED_SEED_LEN];
        ed.copy_from_slice(&seed[..32]);
        let ml_seed: [u8; ml_dsa87::SEED_LEN] = seed[32..].try_into().expect("ML-DSA-87 seed");
        let (ml_pk, ml) = ml_dsa87::keygen_from_seed(&ml_seed);
        Self { ed, ml, ml_pk }
    }

    /// Generate from system randomness.
    pub fn generate() -> Result<Self, Error> {
        let mut seed = [0u8; DUAL87_SEED_LEN];
        os_random(&mut seed).map_err(|_| Error::RandomnessUnavailable)?;
        let out = Self::from_seed(&seed);
        seed.wipe();
        Ok(out)
    }

    /// The matching dual-87 public key.
    pub fn public_key(&self) -> Dual87PublicKey {
        Dual87PublicKey {
            ed: ed25519::public_key(&self.ed),
            ml: self.ml_pk.clone(),
        }
    }

    /// Sign with hedging randomness.
    pub fn sign(&self, msg: &[u8], ctx: &[u8]) -> Result<Dual87Signature, Error> {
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
    ) -> Result<Dual87Signature, Error> {
        let mut bound = Vec::with_capacity(DOMAIN.len() + ctx.len() + msg.len());
        bound.extend_from_slice(DOMAIN);
        bound.extend_from_slice(ctx);
        bound.extend_from_slice(msg);
        let ed = ed25519::sign(&self.ed, &bound);
        let ml = ml_dsa87::sign_with_rnd(&self.ml, msg, ctx, rnd)?;
        Ok(Dual87Signature { ed, ml })
    }
}

/// A dual-87 signature: `Ed25519 ‖ ML-DSA-87`.
#[derive(Clone)]
pub struct Dual87Signature {
    ed: ed25519::Signature,
    ml: MlSignature,
}

impl Dual87Signature {
    /// Parse `Ed25519 ‖ ML-DSA-87` bytes.
    pub fn from_bytes(bytes: &[u8; DUAL87_SIG_LEN]) -> Result<Self, Error> {
        let ed_bytes: [u8; 64] = bytes[..64].try_into().expect("64-byte Ed25519 sig");
        Ok(Self {
            ed: ed25519::Signature::from_bytes(ed_bytes),
            ml: MlSignature::from_bytes(&bytes[64..])?,
        })
    }

    /// Serialize as `Ed25519 ‖ ML-DSA-87`.
    pub fn to_bytes(&self) -> [u8; DUAL87_SIG_LEN] {
        let mut out = [0u8; DUAL87_SIG_LEN];
        out[..64].copy_from_slice(&self.ed.to_bytes());
        out[64..].copy_from_slice(self.ml.as_bytes());
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seed() -> [u8; DUAL87_SEED_LEN] {
        let mut s = [0u8; DUAL87_SEED_LEN];
        for (i, b) in s.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(5).wrapping_add(2);
        }
        s
    }

    #[test]
    fn roundtrip() {
        let key = Dual87SecretKey::from_seed(&seed());
        let pk = key.public_key();
        let sig = key
            .sign_with_rnd(b"release v1", b"", &[3u8; 32])
            .expect("sign");
        assert!(pk.verify(b"release v1", b"", &sig));

        let parsed = Dual87Signature::from_bytes(&sig.to_bytes()).expect("parse sig");
        let parsed_pk = Dual87PublicKey::from_bytes(&pk.to_bytes()).expect("parse pk");
        assert!(parsed_pk.verify(b"release v1", b"", &parsed));
        assert!(!parsed_pk.verify(b"release v2", b"", &parsed));
        assert!(!parsed_pk.verify(b"release v1", b"ctx", &parsed));
    }

    #[test]
    fn both_halves_are_required() {
        let key = Dual87SecretKey::from_seed(&seed());
        let pk = key.public_key();
        let sig = key
            .sign_with_rnd(b"artifact", b"", &[9u8; 32])
            .expect("sign");
        assert!(pk.verify(b"artifact", b"", &sig));

        let mut bytes = sig.to_bytes();
        bytes[0] ^= 1;
        let bad = Dual87Signature::from_bytes(&bytes).expect("parse");
        assert!(!pk.verify(b"artifact", b"", &bad), "Ed25519 half must gate");

        let mut bytes = sig.to_bytes();
        bytes[64 + 60] ^= 1;
        let bad = Dual87Signature::from_bytes(&bytes).expect("parse");
        assert!(!pk.verify(b"artifact", b"", &bad), "ML-DSA-87 half must gate");
    }

    #[test]
    fn wrong_key_fails() {
        let a = Dual87SecretKey::from_seed(&seed());
        let b = Dual87SecretKey::from_seed(&[0x33; DUAL87_SEED_LEN]);
        let sig = a.sign_with_rnd(b"x", b"", &[1u8; 32]).expect("sign");
        assert!(!b.public_key().verify(b"x", b"", &sig));
    }

    #[test]
    fn parameter_sets_do_not_cross_verify() {
        // Same seed, ML-DSA-65 envelope: its Ed25519 half binds a different
        // domain and its ML-DSA half is a different parameter set, so the
        // 87 public key must reject it (and the serialized lengths differ).
        let seed64 = seed();
        let key87 = Dual87SecretKey::from_seed(&seed64);
        let key65 = crate::envelope::DualSecretKey::from_seed(&seed64);
        let sig65 = key65
            .sign_with_rnd(b"release v1", b"", &[3u8; 32])
            .expect("sign 65");
        assert_eq!(sig65.to_bytes().len(), crate::envelope::DUAL_SIG_LEN);
        assert_eq!(key87.public_key().to_bytes().len(), DUAL87_PK_LEN);
        // The 65 signature cannot even be parsed as an 87 signature.
        let mut padded = [0u8; DUAL87_SIG_LEN];
        padded[..sig65.to_bytes().len()].copy_from_slice(&sig65.to_bytes());
        let parsed87 = Dual87Signature::from_bytes(&padded).expect("parse padded");
        assert!(!key87.public_key().verify(b"release v1", b"", &parsed87));
    }
}
