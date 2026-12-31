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

/// The micro base this workspace built, or `None` when it is absent.
fn micro_base() -> Option<String> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/debug/sofuu-micro");
    p.is_file().then(|| p.to_string_lossy().into_owned())
}

const KAZE_OK: &str = "needs: log\n\naction main():\n    return 1\n";

#[test]
fn a_kaze_entry_compiles_with_its_needs_manifested_under_a_matching_policy() {
    let Some(base) = agent_base() else {
        eprintln!("skipping: target/debug/sofuu-agent is not built");
        return;
    };
    let dir = scratch("kaze-ok");
    let entry = dir.join("agent.kaze");
    std::fs::write(&entry, KAZE_OK).unwrap();
    let policy = dir.join("policy.json");
    std::fs::write(&policy, br#"{"tools":{"allow":["kaze.log.*"]}}"#).unwrap();
    let out = dir.join("artifact");
    let mut o = opts(&base, &out);
    o.policy = Some(policy.to_string_lossy().into_owned());

    let report = compiler::compile(entry.to_str().unwrap(), &o)
        .unwrap_or_else(|e| panic!("a permitted Kaze build must succeed: {}: {}", e.code, e.message));
    assert_eq!(report.mode, "strict");
    assert!(report.verified, "C6 must have booted the emitted Kaze artifact");

    let bytes = std::fs::read(&out).unwrap();
    let payload = compiler::embedded_payload(&bytes).unwrap().unwrap();
    let manifest = crate::compiler_strict::parse_manifest(
        payload.manifest.as_deref().expect("a C5 manifest"),
    )
    .unwrap();
    assert_eq!(manifest["capabilities"][0]["op"], "tool.run");
    assert_eq!(manifest["capabilities"][0]["target"], "kaze.log.*");
    assert_eq!(manifest["issues"].as_array().map(|a| a.len()), Some(0));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_broken_kaze_entry_is_refused_with_its_native_code() {
    let Some(base) = agent_base() else {
        eprintln!("skipping: target/debug/sofuu-agent is not built");
        return;
    };
    let dir = scratch("kaze-bad");
    let entry = dir.join("bad.kaze");
    std::fs::write(&entry, "action main(:\n").unwrap();
    let out = dir.join("artifact");

    let e = compiler::compile(entry.to_str().unwrap(), &opts(&base, &out))
        .expect_err("a syntactically broken Kaze entry must be refused");
    assert_eq!(e.code, "E_COMPILE_STRICT", "got {}: {}", e.code, e.message);
    assert!(e.message.contains("E_STRICT_KAZE"), "got: {}", e.message);
    assert!(!out.exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_kaze_policy_that_misses_a_declared_family_is_refused() {
    let Some(base) = agent_base() else {
        eprintln!("skipping: target/debug/sofuu-agent is not built");
        return;
    };
    let dir = scratch("kaze-denied");
    let entry = dir.join("agent.kaze");
    std::fs::write(&entry, KAZE_OK).unwrap();
    let policy = dir.join("policy.json");
    std::fs::write(&policy, br#"{"tools":{"allow":["kaze.drone.*"]}}"#).unwrap();
    let out = dir.join("artifact");
    let mut o = opts(&base, &out);
    o.policy = Some(policy.to_string_lossy().into_owned());

    let e = compiler::compile(entry.to_str().unwrap(), &o)
        .expect_err("a policy that does not cover needs: must refuse the build");
    assert_eq!(e.code, "E_COMPILE_STRICT", "got {}: {}", e.code, e.message);
    assert!(e.message.contains("E_STRICT_CAPABILITY"), "got: {}", e.message);
    assert!(e.message.contains("kaze.log.*"), "got: {}", e.message);
    assert!(!out.exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_micro_profile_refuses_a_surface_it_does_not_install() {
    let Some(base) = micro_base().or_else(agent_base) else {
        eprintln!("skipping: no micro or agent base is built");
        return;
    };
    for (src, needle) in [
        ("sofuu.memory.open('m');\n", "memory.open"),
        ("sofuu.ai.prompt('hi');\n", "ai.invoke"),
        ("sofuu.agent.run('a');\n", "agent.run"),
        ("sofuu.rlm.query('c', 'q');\n", "rlm.query"),
        #[cfg(feature = "robotics")]
        ("sofuu.drone.mission(d, m);\n", "drone.run"),
    ] {
        let dir = scratch("micro-surface");
        let entry = dir.join("agent.js");
        std::fs::write(&entry, src).unwrap();
        let out = dir.join("artifact");
        let mut o = opts(&base, &out);
        o.profile = CompileProfile::Micro;
        o.no_policy = true;

        let e = compiler::compile(entry.to_str().unwrap(), &o)
            .expect_err("micro must refuse a surface its runtime does not install");
        assert_eq!(e.code, "E_COMPILE", "got {}: {}", e.code, e.message);
        assert!(e.message.contains(needle), "got: {}", e.message);
        assert!(!out.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn the_micro_profile_refuses_an_embedded_brain() {
    let Some(base) = micro_base().or_else(agent_base) else {
        eprintln!("skipping: no micro or agent base is built");
        return;
    };
    let dir = scratch("micro-brain");
    let entry = dir.join("agent.js");
    std::fs::write(&entry, "console.log(1);\n").unwrap();
    let out = dir.join("artifact");
    let mut o = opts(&base, &out);
    o.profile = CompileProfile::Micro;
    o.no_policy = true;
    o.embed_brain = Some(dir.join("brain.qtsq").to_string_lossy().into_owned());

    let e = compiler::compile(entry.to_str().unwrap(), &o)
        .expect_err("micro has no memory store to mount a brain in");
    assert_eq!(e.code, "E_COMPILE", "got {}: {}", e.code, e.message);
    assert!(e.message.contains("embed-brain"), "got: {}", e.message);
    assert!(!out.exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_relative_output_name_is_resolved_before_the_boot_probe() {
    let exe = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/debug/sofuu");
    if !exe.is_file() {
        eprintln!("skipping: target/debug/sofuu is not built");
        return;
    }
    let dir = scratch("relative-o");
    std::fs::write(dir.join("hello.js"), "console.log(1);\n").unwrap();

    let out = std::process::Command::new(&exe)
        .current_dir(&dir)
        .args(["compile", "hello.js", "--profile", "lean", "--no-policy", "-o", "hello"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "a relative -o must still reach the staged file: {}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(dir.join("hello").is_file(), "the artifact must be published at ./hello");
    let _ = std::fs::remove_dir_all(&dir);
}
