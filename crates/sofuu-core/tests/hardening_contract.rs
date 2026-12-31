#![cfg(unix)]

struct TempProject(std::path::PathBuf);
impl TempProject {
    fn new() -> Self {
        Self::in_dir(&std::env::temp_dir())
    }

    fn in_dir(dir: &std::path::Path) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        loop {
            let id = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let serial = NEXT.fetch_add(1, Ordering::Relaxed);
            let p = dir.join(format!("sofuu-h1-{}-{id}-{serial}", std::process::id()));
            match std::fs::create_dir(&p) {
                Ok(()) => return Self(p),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("create temp project: {e}"),
            }
        }
    }
}
impl Drop for TempProject {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn cli(project: &TempProject, tmp: &std::path::Path) -> std::process::Command {
    let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_sofuu"));
    cmd.current_dir(&project.0)
        .env("HOME", &project.0)
        .env("SOFUU_HOME", project.0.join("home"))
        .env("SOFUU_CONFIG_ROOT", &project.0)
        .env("TMPDIR", tmp)
        .env("SOFUU_RUNTIME_DIR", tmp.join("run"))
        .env("SOFUU_COORDINATOR", "1")
        .env("SOFUU_SERVE_TOKEN", "local-test-token")
        .env_remove("SOFUU_BRAIN_WORKER")
        .env_remove("SOFUU_STORAGE_BACKEND");
    cmd
}

fn wait_bounded(child: &mut std::process::Child, label: &str) {
    wait_with_limit(child, label, std::time::Duration::from_secs(2));
}

fn wait_with_limit(child: &mut std::process::Child, label: &str, timeout: std::time::Duration) {
    use std::time::{Duration, Instant};
    let deadline = Instant::now() + timeout;
    while child.try_wait().unwrap().is_none() {
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("{label} did not exit in {timeout:?}");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn corrupt_brains_are_refused_before_serve_listens() {
    use std::fs;

    let project = TempProject::new();
    let tmp = project.0.join("tmp");
    fs::create_dir(&tmp).unwrap();
    let mut wrong_header = *b"SQLite format 3\0";
    wrong_header[15] = b'X';
    let mut truncated_sqlite = b"SQLite format 3\0".to_vec();
    truncated_sqlite.resize(64, 0);
    let fixtures: [(&str, &[u8]); 5] = [
        ("unknown", &[0xde; 64]),
        ("empty", &[]),
        ("truncated", b"QTS\x01"),
        ("wrong-header", &wrong_header),
        ("truncated-sqlite", &truncated_sqlite),
    ];

    for (name, data) in fixtures {
        let path = project.0.join(format!("{name}.qtsq"));
        fs::write(&path, data).unwrap();
        for subcommand in ["serve", "brain"] {
            let mut cmd = cli(&project, &tmp);
            let stdout = project.0.join("stdout");
            let stderr = project.0.join("stderr");
            cmd.stdout(fs::File::create(&stdout).unwrap())
                .stderr(fs::File::create(&stderr).unwrap());
            if subcommand == "serve" {
                cmd.args(["serve", "--host", "127.0.0.1", "--port", "0", "--brain"])
                    .arg(&path);
            } else {
                cmd.args(["brain", "verify", "--json"]).arg(&path);
            }
            let mut child = cmd.spawn().unwrap();
            wait_bounded(&mut child, &format!("{subcommand} on {name}"));
            let status = child.wait().unwrap();
            let stdout = fs::read(&stdout).unwrap();
            let stderr = fs::read_to_string(&stderr).unwrap();
            assert_eq!(status.code(), Some(1), "{subcommand} {name}: {stderr}");
            if subcommand == "serve" {
                assert!(stderr.contains("[E_CORRUPT]"), "{name}: {stderr}");
                assert!(!String::from_utf8_lossy(&stdout).contains("listening on"));
            } else {
                let report: serde_json::Value = serde_json::from_slice(&stdout).unwrap();
                assert_eq!(report["ok"], false);
                assert!(report["error"]["code"]
                    .as_str()
                    .unwrap()
                    .starts_with("sofuu.brain."));
            }
            assert_eq!(fs::read(&path).unwrap(), data);
            assert!(!project.0.join(format!("{name}.qtsq.worker")).exists());
            assert_eq!(
                fs::read_dir(&tmp).unwrap().count(),
                0,
                "after {subcommand} on {name}"
            );
        }
    }
}

#[test]
fn repeated_serve_shutdown_clears_or_prunes_coordinator_files() {
    use std::fs;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::os::unix::net::UnixStream;
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    // Keep the sockets in TMPDIR on Darwin, where longer paths fall back
    // to a shared per-user socket directory.
    let project = TempProject::in_dir(std::path::Path::new("/tmp"));
    let tmp = project.0.join("tmp");
    fs::create_dir(&tmp).unwrap();
    let brain = project.0.join("real.sqlite");

    for signal in [libc::SIGTERM, libc::SIGTERM, libc::SIGTERM, libc::SIGKILL] {
        let reserve = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = reserve.local_addr().unwrap();
        drop(reserve);
        let mut child = cli(&project, &tmp)
            .args([
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                &addr.port().to_string(),
                "--brain",
            ])
            .arg(&brain)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(4);
        let ready = loop {
            if let Ok(mut conn) = TcpStream::connect_timeout(&addr, Duration::from_millis(50)) {
                conn.set_read_timeout(Some(Duration::from_millis(200)))
                    .unwrap();
                let mut body = String::new();
                if conn
                    .write_all(
                        b"GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
                    )
                    .is_ok()
                    && conn.read_to_string(&mut body).is_ok()
                    && body.starts_with("HTTP/1.1 200")
                {
                    break true;
                }
            }
            if Instant::now() >= deadline || child.try_wait().unwrap().is_some() {
                break false;
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        if !ready {
            let _ = child.kill();
            let output = child.wait_with_output().unwrap();
            panic!(
                "serve never became ready: {}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        let registry = tmp
            .join("run")
            .join(format!("coordinator-{}.json", child.id()));
        let registered = registry.exists();
        // An incomplete control frame must be cancelled when serve shuts down.
        let _stalled = if signal == libc::SIGTERM {
            (|| {
                let entry: serde_json::Value =
                    serde_json::from_slice(&fs::read(&registry).ok()?).ok()?;
                let mut conn = UnixStream::connect(entry["socket"].as_str()?).ok()?;
                conn.write_all(br#"{"cmd":"status"#).ok()?;
                Some(conn)
            })()
        } else {
            None
        };
        assert_eq!(unsafe { libc::kill(child.id() as libc::pid_t, signal) }, 0);
        wait_bounded(&mut child, "idle serve after signal");
        let output = child.wait_with_output().unwrap();
        assert!(registered, "coordinator never registered");
        if signal == libc::SIGTERM {
            assert!(_stalled.is_some(), "failed to connect the stalled control client");
            assert_eq!(output.status.code(), Some(143));
        } else {
            use std::os::unix::process::ExitStatusExt;
            assert_eq!(output.status.signal(), Some(libc::SIGKILL));
            assert!(registry.exists(), "SIGKILL bypasses coordinator teardown");
            let status = cli(&project, &tmp)
                .args(["runtime", "status", "--json"])
                .output()
                .unwrap();
            assert!(status.status.success());
        }
        let leftovers: Vec<_> = fs::read_dir(&tmp)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        assert!(leftovers.is_empty(), "leftover temp entries after signal {signal}: {leftovers:?}");
    }
}

#[test]
fn invalid_policy_denies_cli_serve_agent_and_mcp() {
    use std::fs;
    use std::os::unix::fs::{symlink, PermissionsExt};
    use std::os::unix::ffi::OsStrExt;
    use std::process::Stdio;

    let project = TempProject::in_dir(std::path::Path::new("/tmp"));
    let tmp = project.0.join("tmp");
    let config = project.0.join(".sofuu");
    fs::create_dir(&tmp).unwrap();
    fs::create_dir(&config).unwrap();
    let policy = config.join("policy.json");
    let report = project.0.join("stderr");
    let surfaces: [&[&str]; 4] = [
        &["run", "-e", "throw new Error('policy never ran')"],
        &["serve", "--host", "127.0.0.1", "--port", "0"],
        &["agent", "run", "policy-probe", "check"],
        &["mcp", "test", "/usr/bin/true"],
    ];
    for case in ["malformed", "empty", "oversized", "schema", "unreadable", "fifo", "dangling"] {
        match case {
            "malformed" => fs::write(&policy, b"{").unwrap(),
            "empty" => fs::write(&policy, b"").unwrap(),
            "oversized" => fs::write(&policy, vec![b' '; 1024 * 1024 + 1]).unwrap(),
            "schema" => fs::write(&policy, br#"{"net":{"enabled":"no"}}"#).unwrap(),
            "unreadable" => {
                fs::write(&policy, "{}").unwrap();
                fs::set_permissions(&policy, fs::Permissions::from_mode(0o000)).unwrap();
                if fs::File::open(&policy).is_ok() {
                    fs::remove_file(&policy).unwrap();
                    continue; // A privileged test process can read this file.
                }
            }
            "fifo" => {
                let path = std::ffi::CString::new(policy.as_os_str().as_bytes()).unwrap();
                assert_eq!(unsafe { libc::mkfifo(path.as_ptr(), 0o600) }, 0);
            }
            "dangling" => symlink(config.join("missing.json"), &policy).unwrap(),
            _ => unreachable!(),
        }
        for args in surfaces {
            for explicit in [false, true] {
                let mut cmd = cli(&project, &tmp);
                cmd.args(args)
                    .env_remove("SOFUU_POLICY")
                    .stdout(Stdio::null())
                    .stderr(fs::File::create(&report).unwrap());
                if explicit {
                    cmd.arg("--policy").arg(&policy);
                }
                let mut child = cmd.spawn().unwrap();
                wait_bounded(&mut child, args[0]);
                let err = fs::read_to_string(&report).unwrap();
                assert!(!child.wait().unwrap().success(), "{case} {args:?}");
                assert!(err.contains("[E_POLICY_DENIED]") && err.contains("policy.json"),
                    "{case} {args:?} explicit={explicit}: {err}");
                assert_eq!(fs::read_dir(&tmp).unwrap().count(), 0, "{case} {args:?}");
            }
        }
        fs::remove_file(&policy).unwrap();
    }
}

#[test]
fn mcp_stalled_initialize_times_out_and_reaps_its_process_group() {
    use std::fs;
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    let project = TempProject::in_dir(std::path::Path::new("/tmp"));
    let tmp = project.0.join("tmp");
    fs::create_dir(&tmp).unwrap();
    let peer = project.0.join("peer.sh");
    let pid_file = project.0.join("peer.pid");
    let report = project.0.join("stdout");
    fs::write(&peer, "trap '' TERM\nprintf '%s' \"$$\" > \"$1\"\nexec /bin/sleep 120\n").unwrap();
    let source = r#"
        (async () => {
            try {
                await sofuu.mcp.connect({command:'/bin/sh', args:[
                    process.env.SOFUU_TEST_MCP_PEER, process.env.SOFUU_TEST_MCP_PID
                ]});
                throw new Error('initialized without a reply');
            } catch (error) {
                console.log(JSON.stringify({code:error.code, message:error.message}));
                if (error.code !== -32001 || !error.message.includes('E_TIMEOUT')) process.exitCode = 1;
            }
        })();
    "#;
    let mut child = cli(&project, &tmp)
        .args(["run", "-e", source])
        .env("SOFUU_TEST_MCP_PEER", peer)
        .env("SOFUU_TEST_MCP_PID", &pid_file)
        .stderr(Stdio::inherit())
        .stdout(fs::File::create(&report).unwrap())
        .spawn().unwrap();
    wait_with_limit(&mut child, "MCP initialize", Duration::from_secs(7));
    let out = fs::read_to_string(report).unwrap();
    assert!(child.wait().unwrap().success(), "{out}");
    assert!(out.contains("E_TIMEOUT") && out.contains("-32001"), "{out}");
    let pid: libc::pid_t = fs::read_to_string(pid_file).unwrap().parse().unwrap();
    let end = Instant::now() + Duration::from_secs(2);
    while unsafe { libc::kill(-pid, 0) } == 0 {
        assert!(Instant::now() < end, "MCP process group {pid} survived");
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(fs::read_dir(&tmp).unwrap().count(), 0);
}
