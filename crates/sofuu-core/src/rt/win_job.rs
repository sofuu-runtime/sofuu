//! U4: Windows Job Object containment for every child the runtime starts.
//!
//! Unix gets `RLIMIT_AS` in a `preexec` hook (U1) and `kill(2)` from the
//! supervisor. Windows has neither: a process cannot cap its own address
//! space per-child, and a crashed coordinator leaves its workers running.
//! A Job Object supplies both halves:
//!
//! * `JOB_OBJECT_LIMIT_PROCESS_MEMORY` is the kernel-enforced ceiling — the
//!   same job `RLIMIT_AS` does on Unix, except Windows honours it.
//! * `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` makes the OS kill every member when
//!   the last handle to the job closes. The coordinator holds that handle for
//!   its whole lifetime, so a `SIGKILL`-equivalent (`TerminateProcess` on the
//!   coordinator, or a crash) tears the worker tree down instead of orphaning
//!   renderers and companions.
//!
//! One job per child keeps the accounting honest: a shared job would let one
//! worker's spike kill its siblings. The handles live in a process-global
//! registry, so they are closed exactly once, at process exit.
//!
//! Assignment can legitimately fail: a process already inside a job that
//! predates Windows 8 nesting rules cannot join a second one. That is
//! reported through the trace channel and the child stays uncontained rather
//! than being killed — the 250 ms RSS watchdog still bounds it.
//!
//! The module compiles on every host: the spawn seams are shared, so they
//! call one function and the platform decides.

#[cfg(windows)]
mod imp {
    use std::ffi::c_void;

    /// `JOB_OBJECT_LIMIT_PROCESS_MEMORY`
    const JOB_OBJECT_LIMIT_PROCESS_MEMORY: u32 = 0x0000_0100;
    /// `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;
    /// `JobObjectExtendedLimitInformation`
    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: i32 = 9;
    /// `PROCESS_SET_QUOTA | PROCESS_TERMINATE`
    const JOB_ASSIGN_ACCESS: u32 = 0x0100 | 0x0001;

    #[repr(C)]
    struct JobBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        _pad0: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        _pad1: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    struct JobExtendedLimitInformation {
        basic_limit_information: JobBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    impl JobExtendedLimitInformation {
        fn new(limit_flags: u32, process_memory_limit: usize) -> Self {
            Self {
                basic_limit_information: JobBasicLimitInformation {
                    per_process_user_time_limit: 0,
                    per_job_user_time_limit: 0,
                    limit_flags,
                    _pad0: 0,
                    minimum_working_set_size: 0,
                    maximum_working_set_size: 0,
                    active_process_limit: 0,
                    _pad1: 0,
                    affinity: 0,
                    priority_class: 0,
                    scheduling_class: 0,
                },
                io_info: IoCounters::default(),
                process_memory_limit,
                job_memory_limit: 0,
                peak_process_memory_used: 0,
                peak_job_memory_used: 0,
            }
        }
    }

    const SYNCHRONIZE: u32 = 0x0010_0000;
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const WAIT_OBJECT_0: u32 = 0;
    const MAX_JOB_HANDLES: usize = 1024;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateJobObjectW(attributes: *mut c_void, name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(
            job: *mut c_void,
            info_class: i32,
            info: *mut c_void,
            info_len: u32,
        ) -> i32;
        fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
        fn OpenProcess(access: u32, inherit: i32, process_id: u32) -> *mut c_void;
        fn CloseHandle(handle: *mut c_void) -> i32;
        fn WaitForSingleObject(handle: *mut c_void, ms: u32) -> u32;
    }

    #[derive(Clone, Copy)]
    struct JobHandle {
        pid: u32,
        job: isize,
    }

    /// Bounded process-global registry keyed by child PID. Unlike the old
    /// unbounded `Vec`, an entry is removed (and the kernel handle closed)
    /// once the child exits: `CloseHandle` on a dead member fires nothing,
    /// while leaking a handle per spawn would exhaust the handle table on a
    /// long-running Windows host. A live child is never closed early because
    /// `KILL_ON_JOB_CLOSE` would terminate it.
    static JOB_HANDLES: std::sync::Mutex<Vec<JobHandle>> = std::sync::Mutex::new(Vec::new());

    unsafe fn child_exited(pid: u32) -> bool {
        // SAFETY: the handle is closed before returning on every path.
        let h = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if h.is_null() {
            // The process is gone or cannot be opened; a job cannot still be
            // alive if its PID no longer resolves.
            return true;
        }
        let waited = WaitForSingleObject(h, 0);
        CloseHandle(h);
        waited == WAIT_OBJECT_0
    }

    unsafe fn close_job(job: isize) {
        CloseHandle(job as *mut c_void);
    }

    /// Close and remove every job whose member process has exited.
    pub fn sweep() {
        let mut guard = JOB_HANDLES.lock().unwrap_or_else(|e| e.into_inner());
        let mut i = 0;
        while i < guard.len() {
            let entry = guard[i];
            if unsafe { child_exited(entry.pid) } {
                unsafe { close_job(entry.job) };
                guard.remove(i);
            } else {
                i += 1;
            }
        }
    }

    /// Close and drop the job recorded for `pid` (called after the child was
    /// reaped by its owner). Unknown pids and already-swept entries are
    /// ignored.
    pub fn release(pid: u32) {
        let removed = {
            let mut guard = JOB_HANDLES.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(index) = guard.iter().position(|e| e.pid == pid) {
                Some(guard.remove(index))
            } else {
                None
            }
        };
        if let Some(entry) = removed {
            // SAFETY: handle was created by CreateJobObjectW and removed
            // from the registry exactly once.
            unsafe { close_job(entry.job) };
        }
    }

    /// Put `pid` in its own job with an optional kernel memory ceiling.
    ///
    /// Returns true when the child is contained. A false result is not fatal:
    /// the caller's RSS watchdog is the second line of defence.
    pub fn contain(pid: u32, mem_limit_bytes: Option<u64>) -> bool {
        if pid == 0 {
            return false;
        }
        // Reclaim finished entries and enforce the bound before creating a
        // new kernel handle.
        sweep();
        {
            let guard = JOB_HANDLES.lock().unwrap_or_else(|e| e.into_inner());
            if guard.len() >= MAX_JOB_HANDLES {
                return false;
            }
            if guard.iter().any(|e| e.pid == pid) {
                // Already contained (duplicate call); keep the existing job.
                return true;
            }
        }
        // SAFETY: the job is created with no name and no security attributes;
        // every pointer is either null or points at a live local.
        unsafe {
            let job = CreateJobObjectW(std::ptr::null_mut(), std::ptr::null());
            if job.is_null() {
                return false;
            }
            let mut flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let limit = mem_limit_bytes
                .and_then(|bytes| usize::try_from(bytes).ok())
                // A zero `ProcessMemoryLimit` means "no limit" to the kernel,
                // so the flag and the number must move together.
                .filter(|bytes| *bytes > 0);
            if limit.is_some() {
                flags |= JOB_OBJECT_LIMIT_PROCESS_MEMORY;
            }
            let mut info = JobExtendedLimitInformation::new(flags, limit.unwrap_or(0));
            let info_len = std::mem::size_of::<JobExtendedLimitInformation>() as u32;
            let configured = SetInformationJobObject(
                job,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                &mut info as *mut _ as *mut c_void,
                info_len,
            );
            if configured == 0 {
                CloseHandle(job);
                return false;
            }
            let process = OpenProcess(JOB_ASSIGN_ACCESS, 0, pid);
            if process.is_null() {
                CloseHandle(job);
                return false;
            }
            let assigned = AssignProcessToJobObject(job, process);
            CloseHandle(process);
            if assigned == 0 {
                // Already in a non-nestable job (pre-Win8) or the child
                // exited between spawn and assignment. Closing here is safe:
                // the child never joined, so KILL_ON_JOB_CLOSE has nothing to
                // kill.
                CloseHandle(job);
                return false;
            }
            JOB_HANDLES
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(JobHandle {
                    pid,
                    job: job as isize,
                });
            true
        }
    }

    /// How many jobs this process currently owns. Diagnostics and tests only.
    #[cfg(debug_assertions)]
    pub fn job_count() -> usize {
        JOB_HANDLES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }
}

#[cfg(windows)]
pub use imp::{contain, release, sweep};
#[cfg(all(windows, debug_assertions))]
pub use imp::job_count;

#[cfg(not(windows))]
pub fn contain(_pid: u32, _mem_limit_bytes: Option<u64>) -> bool {
    false
}

#[cfg(not(windows))]
pub fn release(_pid: u32) {}

#[cfg(not(windows))]
pub fn sweep() {}

#[cfg(all(not(windows), debug_assertions))]
pub fn job_count() -> usize {
    0
}
