//! ChaCha20-Poly1305 AEAD (RFC 8439 §2.8) in pure Rust.
//!
//! The frame cipher for the PQC LAN tunnel (`sofuu-lan-pqc-v1`): session
//! keys come from the hybrid KEM combiner ([`crate::hybrid`]), frames are
//! sealed with a 96-bit nonce and a 128-bit Poly1305 tag over
//! `aad ‖ pad ‖ ciphertext ‖ pad ‖ len(aad) ‖ len(ciphertext)`.
//!
//! Correctness is pinned to the RFC 8439 Appendix A.5 test vector
//! (cross-generated with OpenSSL via Node's `chacha20-poly1305`).

const CONSTANTS: [u32; 4] = [0x6170_7865, 0x3320_646e, 0x7962_2d32, 0x6b20_6574];

fn quarter_round(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    s[a] = s[a].wrapping_add(s[b]);
    s[d] ^= s[a];
    s[d] = s[d].rotate_left(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] ^= s[c];
    s[b] = s[b].rotate_left(12);
    s[a] = s[a].wrapping_add(s[b]);
    s[d] ^= s[a];
    s[d] = s[d].rotate_left(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] ^= s[c];
    s[b] = s[b].rotate_left(7);
}

fn load_le32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// One 64-byte ChaCha20 block for `(key, nonce, counter)`.
fn chacha20_block(key: &[u8; 32], nonce: &[u8; 12], counter: u32) -> [u8; 64] {
    let mut state = [0u32; 16];
    state[..4].copy_from_slice(&CONSTANTS);
    for i in 0..8 {
        state[4 + i] = load_le32(&key[i * 4..]);
    }
    state[12] = counter;
    for i in 0..3 {
        state[13 + i] = load_le32(&nonce[i * 4..]);
    }
    let mut working = state;
    for _ in 0..10 {
        quarter_round(&mut working, 0, 4, 8, 12);
        quarter_round(&mut working, 1, 5, 9, 13);
        quarter_round(&mut working, 2, 6, 10, 14);
        quarter_round(&mut working, 3, 7, 11, 15);
        quarter_round(&mut working, 0, 5, 10, 15);
        quarter_round(&mut working, 1, 6, 11, 12);
        quarter_round(&mut working, 2, 7, 8, 13);
        quarter_round(&mut working, 3, 4, 9, 14);
    }
    let mut out = [0u8; 64];
    for i in 0..16 {
        let v = working[i].wrapping_add(state[i]);
        out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    out
}

fn chacha20_xor(
    key: &[u8; 32],
    nonce: &[u8; 12],
    initial_counter: u32,
    data: &mut [u8],
) {
    let mut counter = initial_counter;
    for chunk in data.chunks_mut(64) {
        let block = chacha20_block(key, nonce, counter);
        counter = counter.wrapping_add(1);
        for (b, k) in chunk.iter_mut().zip(block.iter()) {
            *b ^= *k;
        }
    }
}

const MASK26: u64 = (1 << 26) - 1;

/// Poly1305 one-time authenticator (donna-style 26-bit limbs).
fn poly1305_mac(msg: &[u8], key: &[u8; 32]) -> [u8; 16] {
    let t0 = load_le32(&key[0..]) as u64;
    let t1 = load_le32(&key[4..]) as u64;
    let t2 = load_le32(&key[8..]) as u64;
    let t3 = load_le32(&key[12..]) as u64;
    let r0 = t0 & 0x3ff_ffff;
    let r1 = ((t0 >> 26) | (t1 << 6)) & 0x3ff_ff03;
    let r2 = ((t1 >> 20) | (t2 << 12)) & 0x3ff_c0ff;
    let r3 = ((t2 >> 14) | (t3 << 18)) & 0x3f0_3fff;
    let r4 = (t3 >> 8) & 0x00f_ffff;
    let (s1, s2, s3, s4) = (r1 * 5, r2 * 5, r3 * 5, r4 * 5);

    let (mut h0, mut h1, mut h2, mut h3, mut h4) = (0u64, 0u64, 0u64, 0u64, 0u64);
    for block in msg.chunks(16) {
        let mut padded = [0u8; 17];
        padded[..block.len()].copy_from_slice(block);
        let hibit: u64 = if block.len() == 16 {
            padded[16] = 1;
            1 << 24
        } else {
            padded[block.len()] = 1;
            0
        };
        let b0 = load_le32(&padded[0..]) as u64;
        let b1 = load_le32(&padded[4..]) as u64;
        let b2 = load_le32(&padded[8..]) as u64;
        let b3 = load_le32(&padded[12..]) as u64;
        h0 += b0 & MASK26;
        h1 += ((b0 >> 26) | (b1 << 6)) & MASK26;
        h2 += ((b1 >> 20) | (b2 << 12)) & MASK26;
        h3 += ((b2 >> 14) | (b3 << 18)) & MASK26;
        h4 += ((b3 >> 8) & MASK26) | hibit;

        let d0 = h0 * r0 + h1 * s4 + h2 * s3 + h3 * s2 + h4 * s1;
        let mut d1 = h0 * r1 + h1 * r0 + h2 * s4 + h3 * s3 + h4 * s2;
        let mut d2 = h0 * r2 + h1 * r1 + h2 * r0 + h3 * s4 + h4 * s3;
        let mut d3 = h0 * r3 + h1 * r2 + h2 * r1 + h3 * r0 + h4 * s4;
        let mut d4 = h0 * r4 + h1 * r3 + h2 * r2 + h3 * r1 + h4 * r0;

        let mut c = d0 >> 26;
        h0 = d0 & MASK26;
        d1 += c;
        c = d1 >> 26;
        h1 = d1 & MASK26;
        d2 += c;
        c = d2 >> 26;
        h2 = d2 & MASK26;
        d3 += c;
        c = d3 >> 26;
        h3 = d3 & MASK26;
        d4 += c;
        c = d4 >> 26;
        h4 = d4 & MASK26;
        h0 += c * 5;
        c = h0 >> 26;
        h0 &= MASK26;
        h1 += c;
    }

    // Fully carry h.
    let mut c = h1 >> 26;
    h1 &= MASK26;
    h2 += c;
    c = h2 >> 26;
    h2 &= MASK26;
    h3 += c;
    c = h3 >> 26;
    h3 &= MASK26;
    h4 += c;
    c = h4 >> 26;
    h4 &= MASK26;
    h0 += c * 5;
    c = h0 >> 26;
    h0 &= MASK26;
    h1 += c;

    // Compute g = h + 5 - 2^130 (i.e. h - p) limbwise; select g when
    // h >= p (g4 does not borrow), else keep h.
    let mut g0 = h0 + 5;
    c = g0 >> 26;
    g0 &= MASK26;
    let mut g1 = h1 + c;
    c = g1 >> 26;
    g1 &= MASK26;
    let mut g2 = h2 + c;
    c = g2 >> 26;
    g2 &= MASK26;
    let mut g3 = h3 + c;
    c = g3 >> 26;
    g3 &= MASK26;
    let g4 = (h4 + c).wrapping_sub(1 << 26);
    // mask = all-ones when h >= p (g4 non-negative).
    let mask: u64 = if g4 >> 63 == 0 { u64::MAX } else { 0 };
    h0 = (h0 & !mask) | (g0 & mask);
    h1 = (h1 & !mask) | (g1 & mask);
    h2 = (h2 & !mask) | (g2 & mask);
    h3 = (h3 & !mask) | (g3 & mask);
    h4 = (h4 & !mask) | (g4 & mask);

    // tag = (h + s) mod 2^128, s = key[16..32] little-endian.
    let mut s_bytes = [0u8; 16];
    s_bytes.copy_from_slice(&key[16..32]);
    let acc: u128 = (h0 as u128)
        .wrapping_add((h1 as u128) << 26)
        .wrapping_add((h2 as u128) << 52)
        .wrapping_add((h3 as u128) << 78)
        .wrapping_add((h4 as u128) << 104);
    let s = u128::from_le_bytes(s_bytes);
    acc.wrapping_add(s).to_le_bytes()
}

fn pad16(data: &[u8], out: &mut Vec<u8>) {
    let rem = data.len() % 16;
    if rem != 0 {
        out.extend(std::iter::repeat(0u8).take(16 - rem));
    }
}

fn compute_tag(key: &[u8; 32], nonce: &[u8; 12], aad: &[u8], ciphertext: &[u8]) -> [u8; 16] {
    let block0 = chacha20_block(key, nonce, 0);
    let mut poly_key = [0u8; 32];
    poly_key.copy_from_slice(&block0[..32]);
    let mut mac_data = Vec::with_capacity(aad.len() + ciphertext.len() + 48);
    mac_data.extend_from_slice(aad);
    pad16(aad, &mut mac_data);
    mac_data.extend_from_slice(ciphertext);
    pad16(ciphertext, &mut mac_data);
    mac_data.extend_from_slice(&(aad.len() as u64).to_le_bytes());
    mac_data.extend_from_slice(&(ciphertext.len() as u64).to_le_bytes());
    poly1305_mac(&mac_data, &poly_key)
}

/// Seal `plaintext` under `aad`; returns `(ciphertext, tag)`.
pub fn seal(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    plaintext: &[u8],
) -> (Vec<u8>, [u8; 16]) {
    let mut ciphertext = plaintext.to_vec();
    chacha20_xor(key, nonce, 1, &mut ciphertext);
    let tag = compute_tag(key, nonce, aad, &ciphertext);
    (ciphertext, tag)
}

/// Open a sealed frame. Returns `None` on any authentication failure
/// (tag compared in constant time); the plaintext is only produced
/// after the tag verifies.
pub fn open(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    ciphertext: &[u8],
    tag: &[u8; 16],
) -> Option<Vec<u8>> {
    let expected = compute_tag(key, nonce, aad, ciphertext);
    let mut diff: u8 = 0;
    for i in 0..16 {
        diff |= expected[i] ^ tag[i];
    }
    if diff != 0 {
        return None;
    }
    let mut plaintext = ciphertext.to_vec();
    chacha20_xor(key, nonce, 1, &mut plaintext);
    Some(plaintext)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len() / 2)
            .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex"))
            .collect()
    }

    fn arr32(s: &str) -> [u8; 32] {
        unhex(s).try_into().expect("32 bytes")
    }

    fn arr12(s: &str) -> [u8; 12] {
        unhex(s).try_into().expect("12 bytes")
    }

    #[test]
    fn rfc8439_a5_vector() {
        // RFC 8439 Appendix A.5 (also reproduced via OpenSSL/Node).
        let key = arr32("808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f");
        let nonce = arr12("070000004041424344454647");
        let aad = unhex("50515253c0c1c2c3c4c5c6c7");
        let pt = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
        let (ct, tag) = seal(&key, &nonce, &aad, pt);
        assert_eq!(
            ct.iter().map(|b| format!("{b:02x}")).collect::<String>(),
            "d31a8d34648e60db7b86afbc53ef7ec2a4aded51296e08fea9e2b5a736ee62d63dbea45e8ca9671282fafb69da92728b1a71de0a9e060b2905d6a5b67ecd3b3692ddbd7f2d778b8c9803aee328091b58fab324e4fad675945585808b4831d7bc3ff4def08e4b7a9de576d26586cec64b6116"
        );
        assert_eq!(
            tag.iter().map(|b| format!("{b:02x}")).collect::<String>(),
            "1ae10b594f09e26a7e902ecbd0600691"
        );
        assert_eq!(open(&key, &nonce, &aad, &ct, &tag).expect("open"), pt);
    }

    #[test]
    fn empty_plaintext_tag() {
        let (ct, tag) = seal(&[0u8; 32], &[0u8; 12], b"", b"");
        assert!(ct.is_empty());
        assert_eq!(
            tag.iter().map(|b| format!("{b:02x}")).collect::<String>(),
            "4eb972c9a8fb3a1b382bb4d36f5ffad1"
        );
    }

    #[test]
    fn tampering_anywhere_fails() {
        let key = [7u8; 32];
        let nonce = [3u8; 12];
        let (ct, tag) = seal(&key, &nonce, b"aad", b"secret frame");

        let mut bad_ct = ct.clone();
        bad_ct[0] ^= 1;
        assert!(open(&key, &nonce, b"aad", &bad_ct, &tag).is_none());

        let mut bad_tag = tag;
        bad_tag[15] ^= 1;
        assert!(open(&key, &nonce, b"aad", &ct, &bad_tag).is_none());

        assert!(open(&key, &nonce, b"other", &ct, &tag).is_none());
        assert!(open(&[9u8; 32], &nonce, b"aad", &ct, &tag).is_none());
        assert!(open(&key, &[4u8; 12], b"aad", &ct, &tag).is_none());
    }

    #[test]
    fn roundtrip_various_lengths() {
        let key = [42u8; 32];
        let nonce = [1u8; 12];
        for len in [0usize, 1, 15, 16, 17, 63, 64, 65, 1000] {
            let pt: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            let (ct, tag) = seal(&key, &nonce, b"context", &pt);
            assert_eq!(open(&key, &nonce, b"context", &ct, &tag), Some(pt));
        }
    }
}
