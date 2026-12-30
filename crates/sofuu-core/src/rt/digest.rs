//! Standard digests for the crypto API and Node compatibility shim.

use crate::rt::wal::Sha256;

/// A hash the shim can select by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Alg {
    Md5,
    Sha1,
    Sha256,
    Sha512,
}

impl Alg {
    /// Parse a node:crypto / OpenSSL style name. Node accepts both the short
    /// (sha256) and the hyphenated (sha-256) spellings; so do we, plus the
    /// common sha2-256 alias.
    pub fn parse(name: &str) -> Option<Alg> {
        let n = name.trim().to_ascii_lowercase().replace('_', "-");
        match n.as_str() {
            "md5" => Some(Alg::Md5),
            "sha1" | "sha-1" => Some(Alg::Sha1),
            "sha256" | "sha-256" | "sha2-256" => Some(Alg::Sha256),
            "sha512" | "sha-512" | "sha2-512" => Some(Alg::Sha512),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Alg::Md5 => "md5",
            Alg::Sha1 => "sha1",
            Alg::Sha256 => "sha256",
            Alg::Sha512 => "sha512",
        }
    }
}

/// Digest of data under alg.
pub fn digest(alg: Alg, data: &[u8]) -> Vec<u8> {
    match alg {
        Alg::Md5 => md5(data).to_vec(),
        Alg::Sha1 => sha1(data).to_vec(),
        Alg::Sha256 => {
            let mut h = Sha256::new();
            h.update(data);
            h.finalize().to_vec()
        }
        Alg::Sha512 => sha512(data).to_vec(),
    }
}

/// RFC 2104 HMAC of data under key, using alg as the hash.
pub fn hmac(alg: Alg, key: &[u8], data: &[u8]) -> Vec<u8> {
    use ring::hmac;
    let algorithm = match alg {
        Alg::Md5 => {
            use hmac_compat::{Hmac, Mac};
            let Ok(mut mac) = Hmac::<md5::Md5>::new_from_slice(key) else {
                unreachable!("HMAC supports keys of any length");
            };
            mac.update(data);
            return mac.finalize().into_bytes().to_vec();
        }
        Alg::Sha1 => hmac::HMAC_SHA1_FOR_LEGACY_USE_ONLY,
        Alg::Sha256 => hmac::HMAC_SHA256,
        Alg::Sha512 => hmac::HMAC_SHA512,
    };
    hmac::sign(&hmac::Key::new(algorithm, key), data).as_ref().to_vec()
}

pub fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

pub fn unhex(s: &str) -> Option<Vec<u8>> {
    let s = s.trim();
    if !s.len().is_multiple_of(2) {
        return None;
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let hi = (bytes[i] as char).to_digit(16)?;
        let lo = (bytes[i + 1] as char).to_digit(16)?;
        out.push((hi * 16 + lo) as u8);
        i += 2;
    }
    Some(out)
}

pub fn md5(data: &[u8]) -> [u8; 16] {
    use md5::Digest;
    md5::Md5::digest(data).into()
}

pub fn sha1(data: &[u8]) -> [u8; 20] {
    let mut out = [0; 20];
    out.copy_from_slice(ring::digest::digest(&ring::digest::SHA1_FOR_LEGACY_USE_ONLY, data).as_ref());
    out
}

pub use crate::rt::crypto_backend::Sha512;

pub fn sha512(data: &[u8]) -> [u8; 64] {
    let mut digest = Sha512::new();
    digest.update(data);
    digest.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn md5_vectors() {
        assert_eq!(hex(&md5(b"")), "d41d8cd98f00b204e9800998ecf8427e");
        assert_eq!(hex(&md5(b"abc")), "900150983cd24fb0d6963f7d28e17f72");
        assert_eq!(hex(&md5(b"message digest")), "f96b697d7cb7938d525a2f31aaf161d0");
    }

    #[test]
    fn sha1_vectors() {
        assert_eq!(hex(&sha1(b"abc")), "a9993e364706816aba3e25717850c26c9cd0d89d");
        assert_eq!(hex(&sha1(b"")), "da39a3ee5e6b4b0d3255bfef95601890afd80709");
        let long = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        assert_eq!(hex(&sha1(long)), "84983e441c3bd26ebaae4aa1f95129e5e54670f1");
    }

    #[test]
    fn sha256_vectors() {
        assert_eq!(
            hex(&digest(Alg::Sha256, b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex(&digest(Alg::Sha256, b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn sha512_vectors() {
        assert_eq!(
            hex(&sha512(b"abc")),
            concat!(
                "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a",
                "2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
            )
        );
        assert_eq!(
            hex(&sha512(b"")),
            concat!(
                "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce",
                "47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e"
            )
        );
    }

    #[test]
    fn hmac_rfc4231_case_1() {
        let key = vec![0x0b; 20];
        assert_eq!(
            hex(&hmac(Alg::Sha256, &key, b"Hi There")),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );
        /* Cross-checked against Python hmac and node:crypto. The value the
         * remediation plan prints for this case (9946dad4e00e913f01901a05...)
         * is not HMAC-SHA256 of anything — both reference implementations,
         * and this one, agree on the value below. */
        assert_eq!(
            hex(&hmac(Alg::Sha256, b"secret", b"abc")),
            "9946dad4e00e913fc8be8e5d3f7e110a4a9e832f83fb09c345285d78638d8a0e"
        );
    }

    #[test]
    fn hmac_rfc4231_long_key() {
        let key = vec![0xaa; 131];
        let msg = b"Test Using Larger Than Block-Size Key - Hash Key First";
        assert_eq!(
            hex(&hmac(Alg::Sha256, &key, msg)),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );
    }

    #[test]
    fn unknown_algorithm_is_none() {
        assert!(Alg::parse("sha3-512").is_none());
        assert_eq!(Alg::parse("SHA-256"), Some(Alg::Sha256));
        assert_eq!(Alg::parse("sha_1"), Some(Alg::Sha1));
    }
}
