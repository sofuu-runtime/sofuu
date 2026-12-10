//! ML-DSA-65 known-answer and OpenSSL interoperability tests.
//!
//! The vector file and public-key PEM record their provenance; regenerate them
//! with the commands in the vector header.

use std::process::Command;

use sofuu_pqc::ml_dsa::{
    keygen_from_seed, sign_with_rnd, verify, PublicKey, SecretKey, Signature, PK_LEN, SEED_LEN,
    SIG_LEN, SK_LEN,
};

fn hex(s: &str) -> Vec<u8> {
    assert!(s.len().is_multiple_of(2), "odd hex length");
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex"))
        .collect()
}

struct Vector {
    seed: Vec<u8>,
    pk: Vec<u8>,
    sk: Vec<u8>,
    msg: Vec<u8>,
    sig: Vec<u8>,
}

fn load() -> Vector {
    let raw = include_str!("vectors/mldsa65.vec");
    let mut v = Vector {
        seed: vec![],
        pk: vec![],
        sk: vec![],
        msg: vec![],
        sig: vec![],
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
            "pk" => v.pk = bytes,
            "sk" => v.sk = bytes,
            "msg" => v.msg = bytes,
            "sig" => v.sig = bytes,
            other => panic!("unknown vector field {other}"),
        }
    }
    v
}

#[test]
fn keygen_matches_openssl() {
    let v = load();
    let seed: [u8; SEED_LEN] = v.seed.as_slice().try_into().expect("32-byte seed");
    let (pk, sk) = keygen_from_seed(&seed);
    assert_eq!(pk.as_bytes().as_slice(), &v.pk[..], "pk mismatch");
    assert_eq!(sk.as_bytes().as_slice(), &v.sk[..], "sk mismatch");
    assert_eq!(v.pk.len(), PK_LEN);
    assert_eq!(v.sk.len(), SK_LEN);
}

#[test]
fn verifies_openssl_signature() {
    let v = load();
    let pk = PublicKey::from_bytes(&v.pk).expect("pk");
    let sig = Signature::from_bytes(&v.sig).expect("sig");
    assert_eq!(v.sig.len(), SIG_LEN);
    assert!(
        verify(&pk, &v.msg, &sig, b""),
        "OpenSSL signature must verify"
    );
    assert!(
        !verify(&pk, b"other message", &sig, b""),
        "wrong message must fail"
    );
    assert!(
        !verify(&pk, &v.msg, &sig, b"ctx"),
        "wrong context must fail"
    );
}

#[test]
fn sign_roundtrips_and_rejects_tampering() {
    let v = load();
    let sk = SecretKey::from_bytes(&v.sk).expect("sk");
    let pk = PublicKey::from_bytes(&v.pk).expect("pk");
    let sig = sign_with_rnd(&sk, &v.msg, b"", &[0u8; 32]).expect("sign");
    assert!(verify(&pk, &v.msg, &sig, b""), "own signature must verify");

    let mut bad = sig.as_bytes().to_vec();
    bad[100] ^= 1;
    if let Ok(bad) = Signature::from_bytes(&bad) {
        assert!(
            !verify(&pk, &v.msg, &bad, b""),
            "tampered signature must fail"
        );
    }
}

#[test]
fn signature_encoding_rejects_bad_hints() {
    let v = load();
    let mut bytes = v.sig.clone();
    let h = bytes.len() - 61;
    // Counts must be monotonic and <= OMEGA.
    bytes[h + 55] = 200;
    assert!(Signature::from_bytes(&bytes).is_err());
}

#[test]
fn context_is_bound_into_signing() {
    let v = load();
    let sk = SecretKey::from_bytes(&v.sk).expect("sk");
    let pk = PublicKey::from_bytes(&v.pk).expect("pk");
    let sig = sign_with_rnd(&sk, &v.msg, b"app", &[1u8; 32]).expect("sign");
    assert!(verify(&pk, &v.msg, &sig, b"app"));
    assert!(!verify(&pk, &v.msg, &sig, b""));
    assert!(sign_with_rnd(&sk, &v.msg, &[0u8; 256], &[0u8; 32]).is_err());
}

/// Cross-check the other direction: OpenSSL must accept a signature produced
/// here. Skipped when the local OpenSSL has no ML-DSA support.
#[test]
fn openssl_verifies_our_signature() {
    let has_mldsa = Command::new("openssl")
        .args(["list", "-signature-algorithms"])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).contains("ML-DSA-65"))
        .unwrap_or(false);
    if !has_mldsa {
        eprintln!("skipping: local openssl has no ML-DSA-65");
        return;
    }

    let v = load();
    let sk = SecretKey::from_bytes(&v.sk).expect("sk");
    let pk = PublicKey::from_bytes(&v.pk).expect("pk");
    let sig = sign_with_rnd(&sk, &v.msg, b"", &[0u8; 32]).expect("sign");
    assert!(verify(&pk, &v.msg, &sig, b""));

    let dir = std::env::temp_dir();
    let msg_path = dir.join("sofuu-mldsa-msg.bin");
    let sig_path = dir.join("sofuu-mldsa-sig.bin");
    std::fs::write(&msg_path, &v.msg).expect("write msg");
    std::fs::write(&sig_path, sig.as_bytes()).expect("write sig");

    let out = Command::new("openssl")
        .args([
            "pkeyutl",
            "-verify",
            "-pubin",
            "-inkey",
            concat!(env!("CARGO_MANIFEST_DIR"), "/tests/vectors/mldsa65_pub.pem"),
            "-rawin",
            "-in",
        ])
        .arg(&msg_path)
        .arg("-sigfile")
        .arg(&sig_path)
        .output()
        .expect("run openssl");
    assert!(
        out.status.success(),
        "openssl rejected our signature:\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}
