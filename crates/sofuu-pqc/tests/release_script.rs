//! End-to-end test of `scripts/sign_release.sh`'s hybrid PQC envelope:
//! sign a manifest with `pqc-artifact`, then verify it through the script's
//! `--verify` path, and prove a tampered manifest is rejected.
//!
//! `minisign` is stubbed on `PATH` because the script's PQC half is what is
//! under test and minisign is not a Rust dependency. Unix-only (the stub is a
//! shell script).

#![cfg(unix)]

use std::os::unix::fs::PermissionsExt;
use std::process::Command;

use sofuu_pqc::envelope::DualSecretKey;

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

#[test]
fn script_emits_and_verifies_the_pqc_manifest() {
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/../../scripts/sign_release.sh");
    let helper = env!("CARGO_BIN_EXE_pqc-artifact");

    let dir = std::env::temp_dir().join(format!("sofuu-pqc-release-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");

    // Stub minisign: writes a placeholder at the -x path and exits 0.
    let stub = dir.join("minisign");
    std::fs::write(
        &stub,
        "#!/bin/sh\nout=\"\"; prev=\"\"\nfor a in \"$@\"; do [ \"$prev\" = \"-x\" ] && out=\"$a\"; prev=\"$a\"; done\n[ -n \"$out\" ] && echo stub > \"$out\"\nexit 0\n",
    )
    .expect("stub");
    std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).expect("chmod");

    let seed = [0x2bu8; 64];
    let seed_path = dir.join("seed.hex");
    std::fs::write(&seed_path, hex(&seed) + "\n").expect("seed file");

    let manifest = dir.join("SHA256SUMS");
    std::fs::write(&manifest, "abc123  libsofuu_gpu.dylib\n").expect("manifest");

    let path_env = format!(
        "{}:{}",
        dir.display(),
        std::env::var("PATH").unwrap_or_default()
    );
    let key_path = dir.join("minisign.key");
    std::fs::write(&key_path, "stub").expect("key file");

    let sign = Command::new("sh")
        .arg(script)
        .arg(&manifest)
        .env("PATH", &path_env)
        .env("SOFUU_MINISIGN_SECRET_KEY", &key_path)
        .env("SOFUU_PQC_SEED_FILE", &seed_path)
        .env("SOFUU_PQC_BIN", helper)
        .output()
        .expect("run sign_release.sh");
    assert!(
        sign.status.success(),
        "sign failed:\n{}\n{}",
        String::from_utf8_lossy(&sign.stdout),
        String::from_utf8_lossy(&sign.stderr)
    );
    assert!(
        dir.join("SHA256SUMS.sig.pqc.json").exists(),
        "script did not emit the PQC envelope"
    );

    // The pinned public key derived from the same seed.
    let public_hex = hex(&DualSecretKey::from_seed(&seed).public_key().to_bytes());

    let verify = Command::new("sh")
        .arg(script)
        .arg("--verify")
        .arg(&manifest)
        .arg("RWQfake")
        .env("PATH", &path_env)
        .env("SOFUU_PQC_PUBKEY", &public_hex)
        .env("SOFUU_PQC_BIN", helper)
        .output()
        .expect("run verify");
    assert!(
        verify.status.success(),
        "verify failed:\n{}\n{}",
        String::from_utf8_lossy(&verify.stdout),
        String::from_utf8_lossy(&verify.stderr)
    );

    // Tampering with the artifact must fail the verify path.
    std::fs::write(&manifest, "abc123  libsofuu_gpu.dylib\nextra\n").expect("tamper");
    let verify = Command::new("sh")
        .arg(script)
        .arg("--verify")
        .arg(&manifest)
        .arg("RWQfake")
        .env("PATH", &path_env)
        .env("SOFUU_PQC_PUBKEY", &public_hex)
        .env("SOFUU_PQC_BIN", helper)
        .output()
        .expect("run verify");
    assert!(
        !verify.status.success(),
        "tampered manifest must not verify"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
