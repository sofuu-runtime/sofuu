//! C1–C6 end to end: a real `compile()` run.
//!
//! A LIB test module, not `tests/`: an integration test makes cargo build
//! every bin of the package, and one of them links a library the test harness
//! does not. `cargo test --lib` exercises exactly the code under test.

use crate::compiler::{self, CompileOptions, CompileProfile};

fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "sofuu-compile-gate-{name}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The lean base this workspace built, or `None` when it is absent.
fn agent_base() -> Option<String> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/debug/sofuu-agent");
    p.is_file().then(|| p.to_string_lossy().into_owned())
}

fn opts(base: &str, out: &std::path::Path) -> CompileOptions {
    CompileOptions {
        output: Some(out.to_string_lossy().into_owned()),
        base: Some(base.to_string()),
        profile: CompileProfile::Lean,
        no_strip: true,
        ..CompileOptions::release()
    }
}

const NET_SCRIPT: &str = "fetch('https://api.example.com/v1/ping', { timeout: 1000 })\n\
                          \x20 .then(function (r) { console.log(r.status); });\n";

#[test]
fn a_sensitive_entry_without_a_policy_is_refused_and_writes_nothing() {
    let Some(base) = agent_base() else {
        eprintln!("skipping: target/debug/sofuu-agent is not built");
        return;
    };
    let dir = scratch("no-policy");
    let entry = dir.join("agent.js");
    std::fs::write(&entry, NET_SCRIPT).unwrap();
    let out = dir.join("artifact");

    let e = compiler::compile(entry.to_str().unwrap(), &opts(&base, &out))
        .expect_err("a strict build must refuse an unattached sensitive surface");
    assert_eq!(e.code, "E_COMPILE_STRICT", "got {}: {}", e.code, e.message);
    assert!(
        e.message.contains("net.fetch") && e.message.contains("api.example.com"),
        "the refusal must name the requirement: {}",
        e.message
    );
    assert!(
        e.message.contains("--dev"),
        "the refusal must name the escape hatch: {}",
        e.message
    );
    assert!(!out.exists(), "no artifact may be published");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_matching_policy_builds_a_manifested_verified_artifact() {
    let Some(base) = agent_base() else {
        eprintln!("skipping: target/debug/sofuu-agent is not built");
        return;
    };
    let dir = scratch("ok");
    let entry = dir.join("agent.js");
    std::fs::write(&entry, NET_SCRIPT).unwrap();
    let policy = dir.join("policy.json");
    std::fs::write(&policy, br#"{"net":{"allow":["api.example.com"]}}"#).unwrap();
    let out = dir.join("artifact");

    let mut o = opts(&base, &out);
    o.policy = Some(policy.to_string_lossy().into_owned());
    let report = compiler::compile(entry.to_str().unwrap(), &o)
        .unwrap_or_else(|e| panic!("a permitted build must succeed: {}: {}", e.code, e.message));

    assert_eq!(report.mode, "strict");
    assert!(report.verified, "C6 must have booted the emitted artifact");
    assert!(report.manifest.unwrap_or(0) > 0, "C5 manifest must be embedded");

    let bytes = std::fs::read(&out).unwrap();
    let payload = compiler::embedded_payload(&bytes)
        .expect("the artifact must carry a readable payload")
        .expect("a payload");
    let manifest = crate::compiler_strict::parse_manifest(
        payload.manifest.as_deref().expect("a C5 manifest"),
    )
    .expect("the manifest must parse");
    assert_eq!(manifest["mode"], "strict");
    assert_eq!(manifest["profile"], report.profile);
    assert_eq!(manifest["bootProbeRequired"], true);
    assert_eq!(
        manifest["capabilities"][0]["op"], "net.fetch",
        "the declared surface travels with the build: {manifest}"
    );
    assert_eq!(manifest["capabilities"][0]["target"], "api.example.com");
    assert_eq!(
        manifest["policySha256"].as_str().map(str::len),
        Some(64),
        "the policy hash is recorded"
    );
    assert_eq!(
        manifest["bytecode"]["sha256"].as_str().map(str::len),
        Some(64)
    );
    assert_eq!(manifest["issues"].as_array().map(|a| a.len()), Some(0));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_dev_build_is_marked_and_still_embeds_its_manifest() {
    let Some(base) = agent_base() else {
        eprintln!("skipping: target/debug/sofuu-agent is not built");
        return;
    };
    let dir = scratch("dev");
    let entry = dir.join("agent.js");
    /* No policy on purpose: --dev is the documented escape hatch. */
    std::fs::write(&entry, NET_SCRIPT).unwrap();
    let out = dir.join("artifact");

    let mut o = opts(&base, &out);
    o.dev = true;
    let report = compiler::compile(entry.to_str().unwrap(), &o)
        .expect("--dev must not be blocked by the strict gate");
    assert_eq!(report.mode, "dev-unverified");
    assert!(!report.verified, "a dev build is not boot-probed");

    let bytes = std::fs::read(&out).unwrap();
    let payload = compiler::embedded_payload(&bytes).unwrap().unwrap();
    let manifest = crate::compiler_strict::parse_manifest(
        payload.manifest.as_deref().expect("dev builds still carry a manifest"),
    )
    .unwrap();
    assert_eq!(manifest["mode"], "dev-unverified");
    assert_eq!(manifest["bootProbeRequired"], false);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_unbounded_loop_is_refused_under_strict() {
    let Some(base) = agent_base() else {
        eprintln!("skipping: target/debug/sofuu-agent is not built");
        return;
    };
    let dir = scratch("loop");
    let entry = dir.join("agent.js");
    std::fs::write(&entry, "while (true) { tick(); }\n").unwrap();
    let out = dir.join("artifact");

    let e = compiler::compile(entry.to_str().unwrap(), &opts(&base, &out))
        .expect_err("an unbounded loop must not ship under --strict");
    assert_eq!(e.code, "E_COMPILE_STRICT");
    assert!(
        e.message.contains("LINT_UNBOUNDED_LOOP") || e.message.contains("unbounded"),
        "got: {}",
        e.message
    );
    assert!(!out.exists());
    let _ = std::fs::remove_dir_all(&dir);
}
