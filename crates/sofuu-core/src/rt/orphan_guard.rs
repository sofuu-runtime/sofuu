//! LC4: parent-death orphan containment for `uv_spawn` children on Unix.
//!
//! `UV_PROCESS_DETACHED` makes every child a session/process-group leader
//! (`setsid()`), so its entire descendant tree shares `pgid == pid`. A
//! `SIGKILL` of this process cannot run a Rust hook, so a tiny companion
//! process (`sofuu __orphan-guard`) holds the read end of a CLOEXEC pipe
//! whose write end lives in this process. Spawned children are announced
//! over the pipe; when the parent exits for any reason (including SIGKILL)
//! the kernel closes the write end, the guard reads EOF and sends `SIGKILL`
//! to each recorded `-pgid`, taking grandchildren such as `sleep` down with
//! their shell. The guard runs in its own session so a group-directed kill
//! of the server's process group cannot hit it first.
//!
//! Linux uses the same pipe guard on the `uv_spawn` path because libuv has
//! no `preexec` hook to install `PR_SET_PDEATHSIG`; Rust `Command` children
//! (`ui_worker`, `brain_worker`, `emu_cli`) additionally install
//! `PR_SET_PDEATHSIG` in their existing `pre_exec` hooks.

#[cfg(unix)]
mod imp {
    use std::collections::BTreeSet;
    use std::fs::File;
    use std::io::{BufRead, Write};
    use std::os::unix::io::{FromRawFd, RawFd};
    use std::process::{Child, Command, Stdio};
    use std::sync::Mutex;
    use std::time::Duration;

    struct Guard {
        pipe: File,
        process: Child,
        tracked: BTreeSet<u32>,
        coordinator_key: Option<String>,
    }

    static GUARD: Mutex<Option<Guard>> = Mutex::new(None);

    fn guard_enabled() -> bool {
        std::env::current_exe()
            .ok()
            .and_then(|p| p.file_stem().map(|s| s.to_string_lossy() == "sofuu"))
            .unwrap_or(false)
    }

    fn set_cloexec(fd: RawFd) {
        // SAFETY: fcntl on an fd we just created.
        unsafe {
            let flags = libc::fcntl(fd, libc::F_GETFD);
            if flags >= 0 {
                libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC);
            }
        }
    }

    fn spawn_guard() -> Option<Guard> {
        if !guard_enabled() {
            return None;
        }
        let mut fds = [0 as RawFd; 2];
        // SAFETY: fds is a two-element array for pipe(2).
        if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
            return None;
        }
        set_cloexec(fds[0]);
        set_cloexec(fds[1]);
        let read_file = unsafe { File::from_raw_fd(fds[0]) };
        let pipe = unsafe { File::from_raw_fd(fds[1]) };
        let exe = std::env::current_exe().ok()?;
        let mut cmd = Command::new(exe);
        cmd.arg("__orphan-guard")
            .stdin(Stdio::from(read_file))
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        // The guard must survive a killpg() aimed at the server's group.
        unsafe {
            use std::os::unix::process::CommandExt;
            cmd.pre_exec(|| {
                libc::setsid();
                Ok(())
            });
        }
        let process = cmd.spawn().ok()?;
        let coordinator_key = crate::rt::runtime_control::track_ephemeral(
            crate::rt::budget_governor::WorkerClass::Subprocess,
            "orphan-guard",
            process.id(),
        );
        Some(Guard {
            pipe,
            process,
            tracked: BTreeSet::new(),
            coordinator_key,
        })
    }

    /// Announce a freshly spawned child (session/process-group leader).
    pub fn track(pid: u32) {
        if pid <= 1 {
            return;
        }
        let mut slot = GUARD.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = spawn_guard();
        }
        if let Some(guard) = slot.as_mut() {
            if guard.tracked.insert(pid) {
                let _ = guard.pipe.write_all(format!("+{pid}\n").as_bytes());
            }
        }
    }

    /// Forget an exited child so its PID cannot be reused in the kill list.
    pub fn untrack(pid: u32) {
        let mut slot = GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let Some(guard) = slot.as_mut() else {
            return;
        };
        if guard.tracked.remove(&pid) {
            let _ = guard.pipe.write_all(format!("-{pid}\n").as_bytes());
        }
        if !guard.tracked.is_empty() {
            return;
        }
        let Some(Guard {
            pipe,
            mut process,
            coordinator_key,
            ..
        }) = slot.take() else {
            return;
        };
        // EOF ends the guard once the last child is gone. Reap it before
        // the event loop reports an idle process tree.
        drop(slot);
        drop(pipe);
        let timeout = Duration::from_millis(250);
        if crate::rt::deadline::reap_child(&mut process, timeout).is_err() {
            let _ = process.kill();
            if let Err(e) = crate::rt::deadline::reap_child(&mut process, timeout) {
                eprintln!("orphan guard {}: {e}", process.id());
            }
        }
        crate::rt::runtime_control::untrack_ephemeral_opt(coordinator_key);
    }

    /// Entry point of `sofuu __orphan-guard`: read tracked PIDs from stdin
    /// until EOF, then SIGKILL every tracked process group.
    pub fn run_guard() -> i32 {
        // SAFETY: getppid returns the real owner at guard startup.
        let owner = unsafe { libc::getppid() } as u32;
        let stdin = std::io::stdin();
        let mut reader = std::io::BufReader::new(stdin.lock());
        let mut tracked: Vec<libc::pid_t> = Vec::new();
        let mut line = String::new();
        loop {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {
                    let raw = line.trim();
                    let mut chars = raw.chars();
                    let op = chars.next().unwrap_or(' ');
                    let pid = chars.as_str().parse::<libc::pid_t>().unwrap_or(0);
                    if pid <= 1 {
                        continue;
                    }
                    if op == '-' {
                        tracked.retain(|&p| p != pid);
                    } else if op == '+' && !tracked.contains(&pid) {
                        tracked.push(pid);
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        let abandoned = !tracked.is_empty();
        for pid in tracked {
            // SAFETY: negative pid signals the process group led by the
            // DETACHED child; we also signal the leader itself.
            unsafe {
                libc::kill(-pid, libc::SIGKILL);
                libc::kill(pid, libc::SIGKILL);
            }
        }
        // EOF with tracked children means that the owning process has
        // abandoned them. Its PID may still be visible as a zombie.
        if owner > 1 && abandoned {
            crate::rt::brain_worker::remove_worker_sockets(owner);
            let _ = std::fs::remove_dir(crate::rt::brain_worker::runtime_dir());
        }
        let _ = std::io::stdout().flush();
        0
    }
}

#[cfg(not(unix))]
mod imp {
    pub fn track(_pid: u32) {}
    pub fn untrack(_pid: u32) {}
    pub fn run_guard() -> i32 {
        0
    }
}

pub use imp::{run_guard, track, untrack};

