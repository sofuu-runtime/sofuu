//! Adapters to the library providers used by runtime cryptography.

use ring::{digest, rand, signature};

pub(crate) struct CryptoBackend;

impl CryptoBackend {
    pub(crate) fn posture() -> serde_json::Value {
        let pqc = if cfg!(feature = "crypto-aws-lc") {
            "aws-lc"
        } else if cfg!(feature = "experimental-pqc-rust") {
            "experimental-rust-pqc"
        } else {
            "unavailable"
        };
        serde_json::json!({
            "provider": "ring",
            "random": "os-native",
            "pqc_signatures": pqc,
            "release_helper_provider": "ring+aws-lc",
            "experimental_rust_pqc_un_audited": cfg!(feature = "experimental-pqc-rust"),
        })
    }

    pub(crate) fn random(out: &mut [u8]) -> std::io::Result<()> {
        use rand::SecureRandom;
        rand::SystemRandom::new()
            .fill(out)
            .map_err(|_| std::io::Error::other("OS entropy unavailable"))
    }

    pub(crate) fn verify_rsa(n: &[u8], e: &[u8], message: &[u8], sig: &[u8]) -> bool {
        signature::RsaPublicKeyComponents { n, e }
            .verify(&signature::RSA_PKCS1_2048_8192_SHA256, message, sig)
            .is_ok()
    }

    pub(crate) fn verify_ed25519(key: &[u8], message: &[u8], sig: &[u8]) -> bool {
        signature::UnparsedPublicKey::new(&signature::ED25519, key)
            .verify(message, sig)
            .is_ok()
    }

    #[cfg(any(test, feature = "pqc-lan"))]
    pub(crate) fn seal_chacha20(
        key: &[u8; 32],
        nonce: [u8; 12],
        aad: &[u8],
        plaintext: &[u8],
    ) -> Option<Vec<u8>> {
        use ring::aead::{Aad, LessSafeKey, Nonce, UnboundKey, CHACHA20_POLY1305};
        let key = LessSafeKey::new(UnboundKey::new(&CHACHA20_POLY1305, key).ok()?);
        let mut body = plaintext.to_vec();
        key.seal_in_place_append_tag(
            Nonce::assume_unique_for_key(nonce),
            Aad::from(aad),
            &mut body,
        )
        .ok()?;
        Some(body)
    }

    #[cfg(any(test, feature = "pqc-lan"))]
    pub(crate) fn open_chacha20(
        key: &[u8; 32],
        nonce: [u8; 12],
        aad: &[u8],
        ciphertext: &[u8],
    ) -> Option<Vec<u8>> {
        use ring::aead::{Aad, LessSafeKey, Nonce, UnboundKey, CHACHA20_POLY1305};
        let key = LessSafeKey::new(UnboundKey::new(&CHACHA20_POLY1305, key).ok()?);
        let mut body = ciphertext.to_vec();
        let n = key
            .open_in_place(
                Nonce::assume_unique_for_key(nonce),
                Aad::from(aad),
                &mut body,
            )
            .ok()?
            .len();
        body.truncate(n);
        Some(body)
    }

    pub(crate) fn verify_ec(p384: bool, x: &[u8], y: &[u8], message: &[u8], sig: &[u8]) -> bool {
        let (expected_len, algorithm) = if p384 {
            (48, &signature::ECDSA_P384_SHA384_FIXED)
        } else {
            (32, &signature::ECDSA_P256_SHA256_FIXED)
        };
        if x.len() != expected_len || y.len() != expected_len {
            return false;
        }
        let mut key = [0; 97];
        key[0] = 4;
        key[1..1 + expected_len].copy_from_slice(x);
        key[1 + expected_len..1 + 2 * expected_len].copy_from_slice(y);
        signature::UnparsedPublicKey::new(algorithm, &key[..1 + 2 * expected_len])
            .verify(message, sig)
            .is_ok()
    }

    pub(crate) const fn mldsa_lengths(params: u8) -> Option<(usize, usize)> {
        match params {
            65 => Some((1952, 3309)),
            87 => Some((2592, 4627)),
            _ => None,
        }
    }

    pub(crate) fn verify_mldsa(
        params: u8,
        key: &[u8],
        message: &[u8],
        context: &[u8],
        sig: &[u8],
    ) -> Option<bool> {
        #[cfg(feature = "crypto-aws-lc")]
        {
            use aws_lc_rs::signature::{ParsedPublicKey, PqdsaVerifier, ML_DSA_65, ML_DSA_87};
            let algorithm = match params {
                65 => &ML_DSA_65,
                87 => &ML_DSA_87,
                _ => return None,
            };
            let Ok(key) = ParsedPublicKey::new(algorithm, key) else {
                return Some(false);
            };
            Some(
                PqdsaVerifier::new(&key).is_ok_and(|verifier| {
                    verifier.verify_with_context(message, context, sig).is_ok()
                }),
            )
        }
        #[cfg(all(not(feature = "crypto-aws-lc"), feature = "experimental-pqc-rust"))]
        {
            match params {
                65 => Some(sofuu_pqc::ml_dsa::verify_bytes(key, message, sig, context)),
                87 => Some(sofuu_pqc::ml_dsa87::verify_bytes(
                    key, message, sig, context,
                )),
                _ => None,
            }
        }
        #[cfg(not(any(feature = "crypto-aws-lc", feature = "experimental-pqc-rust")))]
        {
            let _ = (params, key, message, context, sig);
            None
        }
    }
}

macro_rules! streaming_digest {
    ($name:ident, $algorithm:ident, $len:literal) => {
        pub struct $name(digest::Context);

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl $name {
            pub fn new() -> Self {
                Self(digest::Context::new(&digest::$algorithm))
            }

            pub fn update(&mut self, bytes: &[u8]) {
                self.0.update(bytes);
            }

            pub fn finalize(self) -> [u8; $len] {
                let mut bytes = [0; $len];
                bytes.copy_from_slice(self.0.finish().as_ref());
                bytes
            }
        }
    };
}

streaming_digest!(Sha256, SHA256, 32);
streaming_digest!(Sha512, SHA512, 64);

#[cfg(test)]
mod tests {
    use super::CryptoBackend as Crypto;

    fn hex(src: &str) -> Vec<u8> {
        (0..src.len())
            .step_by(2)
            .map(|offset| u8::from_str_radix(&src[offset..offset + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn ed25519_rfc8032_and_negative_vectors() {
        let key = hex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a");
        let sig = hex(concat!(
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155",
            "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        ));
        assert!(Crypto::verify_ed25519(&key, b"", &sig));
        assert!(!Crypto::verify_ed25519(&key, b"", &sig[..63]));
        assert!(!Crypto::verify_ed25519(&key, b"changed", &sig));
        let mut identity = [0; 32];
        identity[0] = 1;
        assert!(!Crypto::verify_ed25519(&identity, b"", &sig));
    }

    #[test]
    fn chacha20_poly1305_rfc8439() {
        let key = hex("808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f")
            .try_into()
            .unwrap();
        let nonce = hex("070000004041424344454647").try_into().unwrap();
        let aad = hex("50515253c0c1c2c3c4c5c6c7");
        let plaintext = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
        let mut sealed = Crypto::seal_chacha20(&key, nonce, &aad, plaintext).unwrap();
        assert_eq!(
            &sealed[sealed.len() - 16..],
            hex("1ae10b594f09e26a7e902ecbd0600691")
        );
        assert_eq!(
            Crypto::open_chacha20(&key, nonce, &aad, &sealed).unwrap(),
            plaintext
        );
        sealed[0] ^= 1;
        assert!(Crypto::open_chacha20(&key, nonce, &aad, &sealed).is_none());
    }

    #[test]
    fn verify_ec_rejects_invalid_coordinate_lengths() {
        assert!(!Crypto::verify_ec(false, &[0; 64], &[0; 64], b"m", &[0; 64]));
        assert!(!Crypto::verify_ec(false, &[0; 48], &[0; 48], b"m", &[0; 64]));
        assert!(!Crypto::verify_ec(true, &[0; 32], &[0; 32], b"m", &[0; 96]));
        assert!(!Crypto::verify_ec(true, &[0; 48], &[0; 47], b"m", &[0; 96]));
    }
}
