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
    use std::ffi::c_void;
    use std::io::{BufRead, Write};
    use std::os::unix::io::{FromRawFd, RawFd};
    use std::process::{Command, Stdio};
    use std::sync::Mutex;

    struct Guard {
        write_fd: RawFd,
    }

    // The fd is only written under `GUARD`'s mutex; it is closed when the
    // process exits (never explicitly, so the guard sees EOF exactly once).
    unsafe impl Send for Guard {}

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

    fn ensure_guard() -> Option<RawFd> {
        let mut guard = GUARD.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(g) = guard.as_ref() {
            return Some(g.write_fd);
        }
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
        let read_file = unsafe { std::fs::File::from_raw_fd(fds[0]) };
        let Ok(exe) = std::env::current_exe() else {
            // `read_file` drops and closes fds[0]; close the write end too.
            unsafe { libc::close(fds[1]) };
            return None;
        };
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
        match cmd.spawn() {
            Ok(child) => {
                guard.replace(Guard { write_fd: fds[1] });
                /* The guard is a real, live Sofuu-spawned process: register
                 * it with the coordinator so `sofuu runtime status --json`
                 * lists it instead of hiding it (Tier-2 I1: zero invisible
                 * background execution). No-op for one-shot commands with no
                 * coordinator. */
                crate::rt::runtime_control::track_ephemeral(
                    crate::rt::budget_governor::WorkerClass::Subprocess,
                    "orphan-guard",
                    child.id(),
                );
                Some(fds[1])
            }
            Err(_) => {
                // SAFETY: both pipe ends are ours; read_file already closed 0.
                unsafe { libc::close(fds[1]) };
                None
            }
        }
    }

    fn write_msg(pid: u32, op: u8) {
        let fd = match ensure_guard() {
            Some(fd) => fd,
            None => return,
        };
        let mut buf = [0u8; 13];
        buf[0] = op;
        let mut n = pid;
        let mut i = 1usize;
        let mut rev = [0u8; 10];
        let mut rlen = 0usize;
        while n > 0 {
            rev[rlen] = b'0' + (n % 10) as u8;
            rlen += 1;
            n /= 10;
        }
        while rlen > 0 {
            rlen -= 1;
            buf[i] = rev[rlen];
            i += 1;
        }
        buf[i] = b'\n';
        let bytes = &buf[..i + 1];
        let mut sent = 0usize;
        // SAFETY: write on the guard pipe; EINTR is retried, EPIPE ignored.
        unsafe {
            while sent < bytes.len() {
                let w = libc::write(
                    fd,
                    bytes[sent..].as_ptr() as *const c_void,
                    bytes.len() - sent,
                );
                if w < 0 {
                    if std::io::Error::last_os_error().kind()
                        == std::io::ErrorKind::Interrupted
                    {
                        continue;
                    }
                    break;
                }
                sent += w as usize;
            }
        }
    }

    /// Announce a freshly spawned child (session/process-group leader).
    pub fn track(pid: u32) {
        if pid > 1 {
            write_msg(pid, b'+');
        }
    }

    /// Forget an exited child so its PID cannot be reused in the kill list.
    pub fn untrack(pid: u32) {
        if pid > 1 {
            write_msg(pid, b'-');
        }
    }

    /// Entry point of `sofuu __orphan-guard`: read tracked PIDs from stdin
    /// until EOF, then SIGKILL every tracked process group.
    pub fn run_guard() -> i32 {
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
        for pid in tracked {
            // SAFETY: negative pid signals the process group led by the
            // DETACHED child; we also signal the leader itself.
            unsafe {
                libc::kill(-pid, libc::SIGKILL);
                libc::kill(pid, libc::SIGKILL);
            }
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

