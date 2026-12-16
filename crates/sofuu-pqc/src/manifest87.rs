//! Artifact manifests for the ML-DSA-87 envelope: a SHA-256 binding plus
//! the dual `Ed25519 + ML-DSA-87` signature, in the same strict canonical
//! JSON form as [`crate::manifest`].
//!
//! ```text
//! message = "sofuu-artifact-manifest87-v1" ‖ SHA-256(artifact bytes)
//! ```
//!
//! The domain differs from the ML-DSA-65 manifest and the `ml_dsa` field
//! is 4627 bytes, so an 87 manifest can never be parsed (let alone
//! verified) as a 65 manifest or vice versa.

use crate::envelope87::{Dual87PublicKey, Dual87SecretKey, Dual87Signature};
use crate::manifest::ManifestError;
use crate::sha256::sha256;

/// Domain separation for manifest-87 signatures.
pub const DOMAIN: &[u8] = b"sofuu-artifact-manifest87-v1";
/// The only supported manifest-87 version.
pub const VERSION: u32 = 1;
/// Longest accepted artifact name.
const MAX_NAME: usize = 255;

/// A pinned dual-87 public key.
#[derive(Clone)]
pub struct PinnedKeys87(Dual87PublicKey);

impl PinnedKeys87 {
    /// Parse the 2624-byte `Ed25519 ‖ ML-DSA-87` public key.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ManifestError> {
        if bytes.len() != crate::envelope87::DUAL87_PK_LEN {
            return Err(ManifestError::InvalidKey);
        }
        let arr: &[u8; crate::envelope87::DUAL87_PK_LEN] =
            bytes.try_into().map_err(|_| ManifestError::InvalidKey)?;
        Dual87PublicKey::from_bytes(arr)
            .map(Self)
            .map_err(|_| ManifestError::InvalidKey)
    }

    /// Parse the hex form used in release tooling.
    pub fn from_hex(s: &str) -> Result<Self, ManifestError> {
        Self::from_bytes(&from_hex_exact(s, crate::envelope87::DUAL87_PK_LEN)?)
    }

    /// The pinned key bytes.
    pub fn to_bytes(&self) -> [u8; crate::envelope87::DUAL87_PK_LEN] {
        self.0.to_bytes()
    }
}

/// A signed artifact manifest (ML-DSA-87 envelope).
#[derive(Clone)]
pub struct ArtifactManifest87 {
    artifact: String,
    sha256: [u8; 32],
    signature: Dual87Signature,
}

impl ArtifactManifest87 {
    /// Sign `artifact` under `name` with hedging randomness.
    pub fn sign(
        key: &Dual87SecretKey,
        artifact: &[u8],
        name: &str,
    ) -> Result<Self, ManifestError> {
        let mut rnd = [0u8; 32];
        crate::os_random(&mut rnd).map_err(|_| ManifestError::InvalidSignature)?;
        let out = Self::sign_with_rnd(key, artifact, name, &rnd);
        rnd.fill(0);
        out
    }

    /// Sign deterministically (`rnd = 0³²`, the FIPS 204 deterministic variant).
    pub fn sign_deterministic(
        key: &Dual87SecretKey,
        artifact: &[u8],
        name: &str,
    ) -> Result<Self, ManifestError> {
        Self::sign_with_rnd(key, artifact, name, &[0u8; 32])
    }

    fn sign_with_rnd(
        key: &Dual87SecretKey,
        artifact: &[u8],
        name: &str,
        rnd: &[u8; 32],
    ) -> Result<Self, ManifestError> {
        if name.is_empty() || name.len() > MAX_NAME || !name_valid(name) {
            return Err(ManifestError::InvalidJson);
        }
        let sha256 = sha256(artifact);
        let mut msg = Vec::with_capacity(DOMAIN.len() + 32);
        msg.extend_from_slice(DOMAIN);
        msg.extend_from_slice(&sha256);
        let signature = key
            .sign_with_rnd(&msg, b"", rnd)
            .map_err(|_| ManifestError::InvalidSignature)?;
        Ok(Self {
            artifact: name.to_string(),
            sha256,
            signature,
        })
    }

    /// The artifact's SHA-256.
    pub fn sha256(&self) -> &[u8; 32] {
        &self.sha256
    }

    /// The artifact name the manifest was signed for.
    pub fn artifact(&self) -> &str {
        &self.artifact
    }

    /// Verify the digest and both signatures.
    pub fn verify(&self, artifact: &[u8], keys: &PinnedKeys87) -> Result<(), ManifestError> {
        if sha256(artifact) != self.sha256 {
            return Err(ManifestError::DigestMismatch);
        }
        let mut msg = Vec::with_capacity(DOMAIN.len() + 32);
        msg.extend_from_slice(DOMAIN);
        msg.extend_from_slice(&self.sha256);
        if keys.0.verify(&msg, b"", &self.signature) {
            Ok(())
        } else {
            Err(ManifestError::InvalidSignature)
        }
    }

    /// Canonical JSON.
    pub fn to_json(&self) -> String {
        let sig = self.signature.to_bytes();
        format!(
            "{{\"artifact\":\"{}\",\"ed25519\":\"{}\",\"ml_dsa\":\"{}\",\"sha256\":\"{}\",\"version\":{}}}",
            self.artifact,
            to_hex(&sig[..64]),
            to_hex(&sig[64..]),
            to_hex(&self.sha256),
            VERSION
        )
    }

    /// Parse canonical JSON.
    pub fn from_json(s: &str) -> Result<Self, ManifestError> {
        let mut cur = Cursor { s, pos: 0 };
        cur.expect("{\"artifact\":\"")?;
        let name = cur.take_name()?;
        cur.expect("\",\"ed25519\":\"")?;
        let ed = cur.take_hex(64)?;
        cur.expect("\",\"ml_dsa\":\"")?;
        let ml = cur.take_hex(crate::ml_dsa87::SIG_LEN)?;
        cur.expect("\",\"sha256\":\"")?;
        let sha = cur.take_hex(32)?;
        cur.expect(&format!("\",\"version\":{VERSION}}}"))?;
        if cur.pos != s.len() {
            return Err(ManifestError::InvalidJson);
        }
        let mut sig = [0u8; crate::envelope87::DUAL87_SIG_LEN];
        sig[..64].copy_from_slice(&ed);
        sig[64..].copy_from_slice(&ml);
        let signature =
            Dual87Signature::from_bytes(&sig).map_err(|_| ManifestError::InvalidSignature)?;
        let mut sha256 = [0u8; 32];
        sha256.copy_from_slice(&sha);
        Ok(Self {
            artifact: name,
            sha256,
            signature,
        })
    }
}

fn name_valid(name: &str) -> bool {
    name.bytes()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-' | b'+'))
}

fn to_hex(b: &[u8]) -> String {
    let mut s = String::with_capacity(b.len() * 2);
    for x in b {
        s.push_str(&format!("{x:02x}"));
    }
    s
}

fn from_hex_exact(s: &str, len: usize) -> Result<Vec<u8>, ManifestError> {
    if s.len() != len * 2 {
        return Err(ManifestError::InvalidHex);
    }
    if !s
        .bytes()
        .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
    {
        return Err(ManifestError::InvalidHex);
    }
    Ok((0..len)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("validated hex"))
        .collect())
}

struct Cursor<'a> {
    s: &'a str,
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn expect(&mut self, lit: &str) -> Result<(), ManifestError> {
        if self.s[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(ManifestError::InvalidJson)
        }
    }

    fn take_name(&mut self) -> Result<String, ManifestError> {
        let start = self.pos;
        while let Some(c) = self.s[self.pos..].chars().next() {
            if c == '"' {
                break;
            }
            if !(c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '+')) {
                return Err(ManifestError::InvalidJson);
            }
            self.pos += c.len_utf8();
        }
        let name = &self.s[start..self.pos];
        if name.is_empty() || name.len() > MAX_NAME {
            return Err(ManifestError::InvalidJson);
        }
        Ok(name.to_string())
    }

    fn take_hex(&mut self, len: usize) -> Result<Vec<u8>, ManifestError> {
        let end = self.pos + len * 2;
        if end > self.s.len() {
            return Err(ManifestError::InvalidJson);
        }
        let out = from_hex_exact(&self.s[self.pos..end], len)?;
        self.pos = end;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key() -> Dual87SecretKey {
        let mut seed = [0u8; crate::envelope87::DUAL87_SEED_LEN];
        for (i, b) in seed.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(11).wrapping_add(1);
        }
        Dual87SecretKey::from_seed(&seed)
    }

    #[test]
    fn sign_verify_roundtrip() {
        let k = key();
        let pk = PinnedKeys87(k.public_key());
        let artifact = b"libsofuu_gpu contents";
        let m = ArtifactManifest87::sign_deterministic(&k, artifact, "libsofuu_gpu.dylib")
            .unwrap();
        m.verify(artifact, &pk).unwrap();

        let json = m.to_json();
        let parsed = ArtifactManifest87::from_json(&json).unwrap();
        assert_eq!(parsed.to_json(), json);
        parsed.verify(artifact, &pk).unwrap();
    }

    #[test]
    fn rejects_tampered_artifact_and_signature() {
        let k = key();
        let pk = PinnedKeys87(k.public_key());
        let m = ArtifactManifest87::sign_deterministic(&k, b"good", "a.bin").unwrap();
        assert_eq!(m.verify(b"evil", &pk), Err(ManifestError::DigestMismatch));

        let json = m.to_json();
        let marker = "\"ml_dsa\":\"";
        let i = json.find(marker).unwrap() + marker.len();
        let mut bad = json.clone();
        bad.replace_range(i..i + 1, if &json[i..i + 1] == "0" { "1" } else { "0" });
        let parsed = ArtifactManifest87::from_json(&bad).unwrap();
        assert_eq!(
            parsed.verify(b"good", &pk),
            Err(ManifestError::InvalidSignature)
        );
    }

    #[test]
    fn rejects_65_manifest_and_wrong_key() {
        // A canonical ML-DSA-65 manifest must not parse as an 87 manifest.
        let seed = {
            let mut s = [0u8; crate::envelope::DUAL_SEED_LEN];
            for (i, b) in s.iter_mut().enumerate() {
                *b = (i as u8).wrapping_mul(11).wrapping_add(1);
            }
            s
        };
        let k65 = crate::envelope::DualSecretKey::from_seed(&seed);
        let m65 = crate::manifest::ArtifactManifest::sign_deterministic(
            &k65,
            b"x",
            "a.bin",
        )
        .unwrap();
        assert!(ArtifactManifest87::from_json(&m65.to_json()).is_err());

        let other = {
            let mut seed = [0u8; crate::envelope87::DUAL87_SEED_LEN];
            seed.fill(9);
            Dual87SecretKey::from_seed(&seed)
        };
        let m = ArtifactManifest87::sign_deterministic(&key(), b"x", "a").unwrap();
        assert_eq!(
            m.verify(b"x", &PinnedKeys87(other.public_key())),
            Err(ManifestError::InvalidSignature)
        );
    }
}
