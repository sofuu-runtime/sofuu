//! Known-answer tests for ML-KEM against OpenSSL-generated vectors.
//!
//! The vector files record their provenance; regenerate them with the commands
//! in their headers if OpenSSL's parameter sets ever change.

use sofuu_pqc::ml_kem::{
    Ciphertext, DecapsulationKey, EncapsulationKey, Params, ML_KEM_1024, ML_KEM_768,
};

fn hex(s: &str) -> Vec<u8> {
    assert!(s.len().is_multiple_of(2), "odd hex length");
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex"))
        .collect()
}

struct Vector {
    seed: Vec<u8>,
    ek: Vec<u8>,
    dk: Vec<u8>,
    ct: Vec<u8>,
    ss: Vec<u8>,
}

fn load(raw: &str) -> Vector {
    let mut v = Vector {
        seed: vec![],
        ek: vec![],
        dk: vec![],
        ct: vec![],
        ss: vec![],
    };
    for line in raw.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (k, val) = line.split_once('=').expect("key=value");
        let bytes = hex(val);
        match k {
            "seed" => v.seed = bytes,
            "ek" => v.ek = bytes,
            "dk" => v.dk = bytes,
            "ct" => v.ct = bytes,
            "ss" => v.ss = bytes,
            other => panic!("unknown vector field {other}"),
        }
    }
    v
}

fn check(params: Params, raw: &str) {
    let v = load(raw);
    let seed: [u8; 64] = v.seed.as_slice().try_into().expect("64-byte seed");

    // Key generation, byte for byte.
    let dk = DecapsulationKey::from_seed(params, &seed);
    assert_eq!(dk.as_bytes(), &v.dk[..], "{} dk mismatch", params.name());
    assert_eq!(
        dk.encapsulation_key().as_bytes(),
        &v.ek[..],
        "{} ek mismatch",
        params.name()
    );

    // Decapsulation. Matching OpenSSL's shared secret also exercises K-PKE
    // encryption: FIPS 203 decapsulation re-encrypts m' and compares
    // ciphertexts, so a mismatch would surface as the implicit-rejection key.
    let ct = Ciphertext::from_bytes(&v.ct);
    let ss = dk.decapsulate(&ct).expect("valid ciphertext");
    assert_eq!(ss.as_bytes(), &v.ss[..], "{} ss mismatch", params.name());

    // Parse the serialized keys back.
    let ek = EncapsulationKey::from_bytes(params, &v.ek).expect("valid ek");
    let dk2 = DecapsulationKey::from_bytes(params, &v.dk).expect("valid dk");

    // Roundtrip for fixed messages.
    for m in [[0u8; 32], [0x42; 32], [0xff; 32]] {
        let (ct, ss) = ek.encapsulate(&m);
        assert_eq!(dk2.decapsulate(&ct).expect("roundtrip ct"), ss);
    }

    // Tampering must not decode.
    let mut tampered = v.ct.clone();
    tampered[0] ^= 1;
    let bad = dk
        .decapsulate(&Ciphertext::from_bytes(&tampered))
        .expect("ct length");
    assert_ne!(
        bad.as_bytes(),
        &v.ss[..],
        "{} tamper must not decode",
        params.name()
    );

    // Inconsistent secret key: flip the stored H(ek).
    let mut broken = v.dk.clone();
    let h_index = broken.len() - 64;
    broken[h_index] ^= 1;
    assert!(DecapsulationKey::from_bytes(params, &broken).is_err());

    // Non-canonical public key: first 12-bit coefficient = 0xfff >= q.
    let mut ek_bad = v.ek.clone();
    ek_bad[0] = 0xff;
    ek_bad[1] = (ek_bad[1] & 0xf0) | 0x0f;
    assert!(EncapsulationKey::from_bytes(params, &ek_bad).is_err());
}

#[test]
fn ml_kem_768_matches_openssl() {
    check(ML_KEM_768, include_str!("vectors/mlkem768.vec"));
}

#[test]
fn ml_kem_1024_matches_openssl() {
    check(ML_KEM_1024, include_str!("vectors/mlkem1024.vec"));
}

#[test]
fn parameter_sets_reject_cross_lengths() {
    let v768 = load(include_str!("vectors/mlkem768.vec"));
    assert!(DecapsulationKey::from_bytes(ML_KEM_1024, &v768.dk).is_err());
    assert!(EncapsulationKey::from_bytes(ML_KEM_1024, &v768.ek).is_err());
    let dk = DecapsulationKey::from_bytes(ML_KEM_768, &v768.dk).expect("valid dk");
    let ct = Ciphertext::from_bytes(&v768.ct);
    assert!(DecapsulationKey::from_seed(ML_KEM_1024, &[0u8; 64])
        .decapsulate(&ct)
        .is_err());
    assert!(dk.decapsulate(&ct).is_ok());
}
