//! `X25519MLKEM768` — the hybrid key encapsulation used for the LAN / remote
//! UI tunnel.
//!
//! Construction (B.2 of the catalog-expansion plan):
//!
//! * `ss_x` = X25519(ephemeral, peer_static)
//! * `(ct_pq, ss_pq)` = ML-KEM-768 encapsulate to the peer's static key
//! * `ss = HKDF-SHA256(ikm = ss_x ‖ ss_pq ‖ transcript, info = "sofuu-lan-pqc-v1")`
//!
//! where `transcript = SHA-256(pk_x ‖ pk_pq ‖ ct_x ‖ ct_pq)`. The combiner is
//! safe if *either* primitive survives: an attacker must break both to recover
//! `ss`.

use crate::curve25519::{x25519, BASE_POINT};
use crate::ml_kem::{
    ct_eq, Ciphertext, DecapsulationKey, EncapsulationKey, Error, SharedSecret, ML_KEM_768,
};
use crate::sha256::{hkdf, sha256};
use crate::{os_random, Wipe};

/// HKDF `info` string for this protocol version.
pub const LABEL: &[u8] = b"sofuu-lan-pqc-v1";
/// Serialized hybrid public key: X25519 (32) ‖ ML-KEM-768 ek (1184).
pub const PK_LEN: usize = 32 + ML_KEM_768.ek_len();
/// Serialized hybrid ciphertext: X25519 ephemeral (32) ‖ ML-KEM-768 ct (1088).
pub const CT_LEN: usize = 32 + ML_KEM_768.ct_len();
/// Shared secret length.
pub const SS_LEN: usize = 32;
/// Secret key seed length: X25519 scalar (32) ‖ ML-KEM seed (64).
pub const SEED_LEN: usize = 96;

/// A hybrid shared secret, wiped on drop.
#[derive(Clone)]
pub struct HybridSharedSecret([u8; SS_LEN]);

impl Drop for HybridSharedSecret {
    fn drop(&mut self) {
        self.0.wipe();
    }
}

impl HybridSharedSecret {
    /// Raw bytes.
    pub fn as_bytes(&self) -> &[u8; SS_LEN] {
        &self.0
    }
}

impl PartialEq for HybridSharedSecret {
    fn eq(&self, other: &Self) -> bool {
        ct_eq(&self.0, &other.0) == 1
    }
}
impl Eq for HybridSharedSecret {}

impl core::fmt::Debug for HybridSharedSecret {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("HybridSharedSecret(<redacted>)")
    }
}

/// The static hybrid public key.
#[derive(Clone)]
pub struct HybridPublicKey {
    x: [u8; 32],
    pq: EncapsulationKey,
}

impl HybridPublicKey {
    /// Parse `X25519 ‖ ML-KEM` bytes.
    pub fn from_bytes(bytes: &[u8; PK_LEN]) -> Result<Self, Error> {
        let mut x = [0u8; 32];
        x.copy_from_slice(&bytes[..32]);
        let pq = EncapsulationKey::from_bytes(ML_KEM_768, &bytes[32..])?;
        Ok(Self { x, pq })
    }

    /// Serialize as `X25519 ‖ ML-KEM`.
    pub fn to_bytes(&self) -> [u8; PK_LEN] {
        let mut out = [0u8; PK_LEN];
        out[..32].copy_from_slice(&self.x);
        out[32..].copy_from_slice(self.pq.as_bytes());
        out
    }

    fn transcript(&self, eph: &[u8; 32], ct: &Ciphertext) -> [u8; 32] {
        let mut buf = [0u8; PK_LEN + CT_LEN];
        let pk = self.to_bytes();
        buf[..PK_LEN].copy_from_slice(&pk);
        buf[PK_LEN..PK_LEN + 32].copy_from_slice(eph);
        buf[PK_LEN + 32..].copy_from_slice(ct.as_bytes());
        let out = sha256(&buf);
        buf.wipe();
        out
    }

    /// Encapsulate deterministically.
    ///
    /// `eph_scalar` is the ephemeral X25519 secret and `pq_randomness` the
    /// ML-KEM message. Both must come from a CSPRNG in production.
    pub fn encapsulate(
        &self,
        eph_scalar: &[u8; 32],
        pq_randomness: &[u8; 32],
    ) -> (HybridCiphertext, HybridSharedSecret) {
        let eph_pub = x25519(eph_scalar, &BASE_POINT);
        let ss_x = x25519(eph_scalar, &self.x);
        let (pq_ct, ss_pq) = self.pq.encapsulate(pq_randomness);
        let transcript = self.transcript(&eph_pub, &pq_ct);
        let ss = combine(&ss_x, &ss_pq, &transcript);
        (
            HybridCiphertext {
                x: eph_pub,
                pq: pq_ct,
            },
            ss,
        )
    }

    /// Encapsulate with system randomness.
    pub fn encapsulate_random(&self) -> Result<(HybridCiphertext, HybridSharedSecret), Error> {
        let mut eph = [0u8; 32];
        let mut m = [0u8; 32];
        os_random(&mut eph)?;
        os_random(&mut m)?;
        let out = self.encapsulate(&eph, &m);
        eph.wipe();
        m.wipe();
        Ok(out)
    }
}

/// The static hybrid secret key. Wiped on drop.
pub struct HybridSecretKey {
    x: [u8; 32],
    pq: DecapsulationKey,
}

impl Drop for HybridSecretKey {
    fn drop(&mut self) {
        self.x.wipe();
    }
}

impl HybridSecretKey {
    /// Derive from a 96-byte seed: X25519 scalar ‖ ML-KEM seed.
    pub fn from_seed(seed: &[u8; SEED_LEN]) -> Self {
        let mut x = [0u8; 32];
        x.copy_from_slice(&seed[..32]);
        let pq_seed: [u8; 64] = seed[32..].try_into().expect("64-byte ML-KEM seed");
        Self {
            x,
            pq: DecapsulationKey::from_seed(ML_KEM_768, &pq_seed),
        }
    }

    /// Generate from system randomness.
    pub fn generate() -> Result<Self, Error> {
        let mut seed = [0u8; SEED_LEN];
        os_random(&mut seed)?;
        let out = Self::from_seed(&seed);
        seed.wipe();
        Ok(out)
    }

    /// The matching public key.
    pub fn public_key(&self) -> HybridPublicKey {
        HybridPublicKey {
            x: x25519(&self.x, &BASE_POINT),
            pq: self.pq.encapsulation_key(),
        }
    }

    /// Decapsulate a hybrid ciphertext.
    pub fn decapsulate(&self, ct: &HybridCiphertext) -> Result<HybridSharedSecret, Error> {
        let ss_x = x25519(&self.x, &ct.x);
        let ss_pq = self.pq.decapsulate(&ct.pq)?;
        let transcript = {
            let pk = self.public_key();
            pk.transcript(&ct.x, &ct.pq)
        };
        Ok(combine(&ss_x, &ss_pq, &transcript))
    }
}

/// A hybrid ciphertext.
#[derive(Clone)]
pub struct HybridCiphertext {
    x: [u8; 32],
    pq: Ciphertext,
}

impl HybridCiphertext {
    /// Parse `X25519 ephemeral ‖ ML-KEM ct`.
    pub fn from_bytes(bytes: &[u8; CT_LEN]) -> Self {
        let mut x = [0u8; 32];
        x.copy_from_slice(&bytes[..32]);
        let pq = Ciphertext::from_bytes(&bytes[32..]);
        Self { x, pq }
    }

    /// Serialize as `X25519 ephemeral ‖ ML-KEM ct`.
    pub fn to_bytes(&self) -> [u8; CT_LEN] {
        let mut out = [0u8; CT_LEN];
        out[..32].copy_from_slice(&self.x);
        out[32..].copy_from_slice(self.pq.as_bytes());
        out
    }
}

/// HKDF-SHA256 over `ss_x ‖ ss_pq ‖ transcript` with the protocol label.
pub fn combine(ss_x: &[u8; 32], ss_pq: &SharedSecret, transcript: &[u8; 32]) -> HybridSharedSecret {
    let mut ikm = [0u8; 96];
    ikm[..32].copy_from_slice(ss_x);
    ikm[32..64].copy_from_slice(ss_pq.as_bytes());
    ikm[64..].copy_from_slice(transcript);
    let mut out = [0u8; SS_LEN];
    hkdf(&[], &ikm, LABEL, &mut out);
    ikm.wipe();
    HybridSharedSecret(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seed() -> [u8; SEED_LEN] {
        let mut s = [0u8; SEED_LEN];
        for (i, b) in s.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(3).wrapping_add(1);
        }
        s
    }

    #[test]
    fn roundtrip() {
        let alice = HybridSecretKey::from_seed(&seed());
        let bob = HybridSecretKey::from_seed(&[0x5au8; SEED_LEN]);
        let (ct, ss1) = bob.public_key().encapsulate(&[7u8; 32], &[9u8; 32]);
        let ss2 = bob.decapsulate(&ct).expect("valid ct");
        assert_eq!(ss1, ss2, "bob's secret matches");

        let (ct2, ss3) = alice.public_key().encapsulate(&[1u8; 32], &[2u8; 32]);
        assert_eq!(alice.decapsulate(&ct2).expect("valid ct"), ss3);
        assert_ne!(ss1, ss3, "different peers produce different secrets");
    }

    #[test]
    fn tampering_either_half_changes_the_secret() {
        let key = HybridSecretKey::from_seed(&seed());
        let (ct, ss) = key.public_key().encapsulate(&[3u8; 32], &[4u8; 32]);

        let mut bytes = ct.to_bytes();
        bytes[0] ^= 1; // X25519 half
        let bad = HybridCiphertext::from_bytes(&bytes);
        assert_ne!(key.decapsulate(&bad).expect("ct length"), ss);

        let mut bytes = ct.to_bytes();
        bytes[40] ^= 1; // ML-KEM half
        let bad = HybridCiphertext::from_bytes(&bytes);
        assert_ne!(key.decapsulate(&bad).expect("ct length"), ss);
    }

    #[test]
    fn public_key_roundtrip() {
        let key = HybridSecretKey::from_seed(&seed());
        let pk = key.public_key();
        let parsed = HybridPublicKey::from_bytes(&pk.to_bytes()).expect("valid pk");
        let (ct, ss) = parsed.encapsulate(&[5u8; 32], &[6u8; 32]);
        assert_eq!(key.decapsulate(&ct).expect("valid ct"), ss);
    }
}
