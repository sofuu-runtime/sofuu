// A0 — cross-platform OS virtual memory & reclamation substrate.
//
// Semantics that matter:
//   - Darwin: decommit with MADV_FREE_REUSABLE (fallback MADV_FREE) so pages
//     leave `ri_phys_footprint`; MADV_DONTNEED on Darwin does not discard
//     anonymous pages the way Linux does, so it is only the last resort.
//   - Linux/Android: MADV_DONTNEED drops RSS immediately and zero-fills on
//     the next access. Anonymous regions are named via
//     PR_SET_VMA_ANON_NAME so `/proc/<pid>/smaps` is self-describing.
//   - Windows: VirtualAlloc/MEM_COMMIT and VirtualFree/MEM_DECOMMIT, with
//     MEM_RELEASE for the reservation.
//
// `Region` is an RAII reservation. `reserve` leaves the range inaccessible
// (PROT_NONE / PAGE_NOACCESS); `commit_all` makes it readable/writable.

use crate::error::AllocError;
use std::ptr::NonNull;
use std::sync::OnceLock;

#[cfg(unix)]
use std::os::unix::io::AsRawFd;

// ── Page geometry ────────────────────────────────────────────────────────

pub fn page_size() -> usize {
    static PAGE: OnceLock<usize> = OnceLock::new();
    *PAGE.get_or_init(|| {
        #[cfg(unix)]
        {
            let v = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            if v > 0 {
                v as usize
            } else {
                4096
            }
        }
        #[cfg(windows)]
        {
            win::system_info().dw_page_size as usize
        }
        #[cfg(not(any(unix, windows)))]
        {
            4096
        }
    })
}

/// Preferred alignment for large chunks.
///
/// On Windows this is the allocation granularity (64 KiB). On Unix no huge
/// pages are requested implicitly, so this is the ordinary page size; callers
/// that want 2 MiB alignment pass it to `Region::reserve` explicitly.
pub fn huge_page_size() -> usize {
    #[cfg(windows)]
    {
        win::system_info().dw_allocation_granularity as usize
    }
    #[cfg(not(windows))]
    {
        page_size()
    }
}

fn round_up(value: usize, align: usize) -> Option<usize> {
    if align == 0 || !align.is_power_of_two() {
        return None;
    }
    value.checked_add(align - 1).map(|v| v & !(align - 1))
}

// ── Region ───────────────────────────────────────────────────────────────

/// An OS reservation. On Unix `base == ptr` after head/tail trimming; on
/// Windows an over-aligned reservation keeps its base so `MEM_RELEASE` can
/// free the whole allocation.
pub struct Region {
    ptr: NonNull<u8>,
    len: usize,
    base: *mut u8,
    alloc_len: usize,
    system_layout: Option<std::alloc::Layout>,
}

// The region is ownership of address space, not of aliased Rust references.
unsafe impl Send for Region {}
unsafe impl Sync for Region {}

impl Region {
    /// Reserve `len` bytes aligned to `align` (rounded up to at least one
    /// page). The returned region is reserved but not committed.
    pub fn reserve(len: usize, align: usize, tag: &'static str) -> Result<Self, AllocError> {
        if len == 0 {
            return Err(AllocError::ZeroSize);
        }
        let page = page_size();
        let align = align.max(page);
        if !align.is_power_of_two() {
            return Err(AllocError::InvalidLayout { size: len, align });
        }
        let len = round_up(len, page).ok_or(AllocError::InvalidLayout { size: len, align })?;
        let region = platform_reserve(len, align, tag)?;
        region.tag(tag);
        Ok(region)
    }

    /// Reserve and commit in one step.
    pub fn reserve_committed(
        len: usize,
        align: usize,
        tag: &'static str,
    ) -> Result<Self, AllocError> {
        let region = Self::reserve(len, align, tag)?;
        region.commit_all()?;
        Ok(region)
    }

    /// Runtime heap regions use the configured provider. Direct VM requests
    /// such as guarded reservations continue to use the VM-specific API.
    pub(crate) fn reserve_runtime(len: usize, align: usize, tag: &'static str) -> Result<Self, AllocError> {
        if crate::mode().vm_decommit() {
            return Self::reserve_committed(len, align, tag);
        }
        let align = align.max(page_size());
        let len = round_up(len, page_size()).ok_or(AllocError::InvalidLayout { size: len, align })?;
        if len == 0 {
            return Err(AllocError::ZeroSize);
        }
        let layout = std::alloc::Layout::from_size_align(len, align)
            .map_err(|_| AllocError::InvalidLayout { size: len, align })?;
        use std::alloc::{GlobalAlloc, System};
        let ptr = NonNull::new(unsafe { System.alloc_zeroed(layout) })
            .ok_or(AllocError::Os { op: "system allocation", code: 0 })?;
        Ok(Self { ptr, len, base: ptr.as_ptr(), alloc_len: len, system_layout: Some(layout) })
    }

    /// The raw C heap pool uses only page alignment and a stable process mode.
    pub(crate) unsafe fn from_runtime_pool_raw(ptr: *mut u8, len: usize) -> Self {
        let mut region = unsafe { Self::from_raw(ptr, len) };
        if !crate::mode().vm_decommit() {
            region.system_layout = Some(unsafe {
                std::alloc::Layout::from_size_align_unchecked(len, page_size())
            });
        }
        region
    }

    pub fn ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Make the whole region readable/writable. Pages are zero-filled by the
    /// OS on first touch.
    pub fn commit_all(&self) -> Result<(), AllocError> {
        self.commit_range(0, self.len)
    }

    pub fn commit_range(&self, offset: usize, len: usize) -> Result<(), AllocError> {
        let (ptr, len) = self.subrange(offset, len)?;
        if self.system_layout.is_some() { Ok(()) } else { platform_commit(ptr, len) }
    }

    /// Return pages to the OS without unmapping them. The range reads as
    /// zeroes after the next commit/touch.
    pub fn decommit_all(&self) -> Result<(), AllocError> {
        self.decommit_range(0, self.len)
    }

    pub fn decommit_range(&self, offset: usize, len: usize) -> Result<(), AllocError> {
        let (ptr, len) = self.subrange(offset, len)?;
        if self.system_layout.is_some() {
            return Err(AllocError::Os { op: "VM decommit in system allocator mode", code: 0 });
        }
        platform_decommit(ptr, len)
    }

    /// Make one page inaccessible (Kaze/WASM/sandbox bounds).
    pub fn guard_page(&self, offset: usize) -> Result<(), AllocError> {
        let page = page_size();
        if self.system_layout.is_some() || !offset.is_multiple_of(page) || page > self.len.saturating_sub(offset) {
            return Err(AllocError::InvalidLayout {
                size: offset,
                align: page,
            });
        }
        let ptr = unsafe { self.ptr.as_ptr().add(offset) };
        platform_guard(ptr, page)
    }

    /// Drop every page and the mapping. Consumes the region.
    pub fn release(self) -> Result<(), AllocError> {
        let this = std::mem::ManuallyDrop::new(self);
        this.release_backing()
    }

    fn release_backing(&self) -> Result<(), AllocError> {
        if let Some(layout) = self.system_layout {
            use std::alloc::{GlobalAlloc, System};
            unsafe { System.dealloc(self.base, layout) };
            Ok(())
        } else {
            platform_release(self.base, self.alloc_len)
        }
    }

    /// Give up ownership: the caller must eventually call `from_raw` with the
    /// same pointer and length and drop the result.
    ///
    /// Note: callers that reconstruct via [`Region::from_raw`] must only pass
    /// OS-VM regions whose allocation base equals `ptr` and whose allocation
    /// length equals `len` (no over-aligned padding). System-backed runtime pool
    /// regions must be reconstructed via `from_runtime_pool_raw`.
    pub fn into_raw(self) -> (*mut u8, usize) {
        debug_assert_eq!(self.base, self.ptr.as_ptr(), "into_raw loses over-aligned base");
        debug_assert_eq!(self.alloc_len, self.len, "into_raw loses over-aligned alloc_len");
        let ptr = self.ptr.as_ptr();
        let len = self.len;
        std::mem::forget(self);
        (ptr, len)
    }

    /// Reconstruct a region previously produced by `into_raw`.
    ///
    /// # Safety
    /// `ptr`/`len` must come from `Region::into_raw` on a non-system OS-VM
    /// region where `base == ptr` and `alloc_len == len` (no over-aligned
    /// padding), and must not be aliased by another owner.
    pub unsafe fn from_raw(ptr: *mut u8, len: usize) -> Self {
        let nn = unsafe { NonNull::new_unchecked(ptr) };
        Region {
            ptr: nn,
            len,
            base: ptr,
            alloc_len: len,
            system_layout: None,
        }
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    fn subrange(&self, offset: usize, len: usize) -> Result<(*mut u8, usize), AllocError> {
        let page = page_size();
        if !offset.is_multiple_of(page) || len == 0 || len > self.len.saturating_sub(offset) {
            return Err(AllocError::InvalidLayout {
                size: offset.saturating_add(len),
                align: page,
            });
        }
        let ptr = unsafe { self.ptr.as_ptr().add(offset) };
        Ok((ptr, len))
    }

    fn tag(&self, tag: &'static str) {
        platform_tag(self.ptr.as_ptr(), self.len, tag);
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        let _ = self.release_backing();
    }
}

impl std::fmt::Debug for Region {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Region({:p}, {} bytes)", self.ptr.as_ptr(), self.len)
    }
}

// ── Read-only demand-paged segments ──────────────────────────────────────

/// A read-only file mapping. Sealed `.qtsq` tensor segments are attached this
/// way so the kernel can evict clean pages under pressure with no copy.
pub struct MappedSegment {
    inner: SegmentInner,
}

enum SegmentInner {
    #[cfg(unix)]
    Mapped {
        ptr: NonNull<u8>,
        len: usize,
        base: *mut u8,
        map_len: usize,
        _skip: usize,
    },
    #[cfg(not(unix))]
    Owned(Vec<u8>),
}

// A read-only mapping has no Rust aliasing hazards across threads.
unsafe impl Send for MappedSegment {}
unsafe impl Sync for MappedSegment {}

impl MappedSegment {
    /// Map `len` bytes at `offset`. `offset` must be page-aligned on Unix;
    /// `len == 0` maps to end of file. Returns `None` when the file is shorter
    /// than requested (the caller may treat that as "no sealed segment").
    pub fn open(path: &std::path::Path, offset: usize, len: usize) -> Result<Option<Self>, AllocError> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            let file = match std::fs::File::open(path) {
                Ok(f) => f,
                Err(_) => return Ok(None),
            };
            let file_len = match file.metadata() {
                Ok(m) => m.len() as usize,
                Err(_) => return Ok(None),
            };
            if offset >= file_len {
                return Ok(None);
            }
            let len = if len == 0 {
                file_len - offset
            } else if offset + len > file_len {
                return Ok(None);
            } else {
                len
            };
            if len == 0 {
                return Ok(None);
            }
            let page = page_size();
            let skip = offset % page;
            let map_off = offset - skip;
            let map_len = round_up(len + skip, page)
                .ok_or(AllocError::InvalidLayout { size: len, align: page })?;
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    map_len,
                    libc::PROT_READ,
                    libc::MAP_PRIVATE,
                    file.as_raw_fd(),
                    map_off as libc::off_t,
                )
            };
            if ptr == libc::MAP_FAILED {
                return Err(AllocError::Os {
                    op: "mmap(file)",
                    code: std::io::Error::last_os_error()
                        .raw_os_error()
                        .unwrap_or(-1),
                });
            }
            let _ = file.read_at(&mut [], 0);
            unsafe {
                libc::madvise(ptr, map_len, libc::MADV_WILLNEED);
                // A sealed lookup segment is read randomly, not sequentially.
                #[cfg(target_os = "linux")]
                libc::madvise(ptr, map_len, libc::MADV_RANDOM);
            }
            let base = ptr as *mut u8;
            let data = unsafe { base.add(skip) };
            Ok(Some(Self {
                inner: SegmentInner::Mapped {
                    ptr: NonNull::new(data).ok_or(AllocError::ForeignPointer)?,
                    len,
                    base,
                    map_len,
                    _skip: skip,
                },
            }))
        }
        #[cfg(not(unix))]
        {
            let mut data = match std::fs::read(path) {
                Ok(d) => d,
                Err(_) => return Ok(None),
            };
            if offset >= data.len() {
                return Ok(None);
            }
            let end = if len == 0 {
                data.len()
            } else {
                (offset + len).min(data.len())
            };
            let slice = data[offset..end].to_vec();
            let _ = &mut data;
            Ok(Some(Self {
                inner: SegmentInner::Owned(slice),
            }))
        }
    }

    pub fn as_slice(&self) -> &[u8] {
        match &self.inner {
            #[cfg(unix)]
            SegmentInner::Mapped { ptr, len, .. } => unsafe {
                std::slice::from_raw_parts(ptr.as_ptr(), *len)
            },
            #[cfg(not(unix))]
            SegmentInner::Owned(v) => v,
        }
    }

    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Drop for MappedSegment {
    fn drop(&mut self) {
        #[cfg(unix)]
        match &self.inner {
            SegmentInner::Mapped {
                base, map_len, ..
            } => unsafe {
                libc::munmap(*base as *mut libc::c_void, *map_len);
            },
        }
    }
}

// ── Unix implementation ──────────────────────────────────────────────────

#[cfg(unix)]
fn platform_reserve(len: usize, align: usize, _tag: &'static str) -> Result<Region, AllocError> {
    // Over-reserve by `align`, then trim the unaligned head/tail. `mmap` has
    // no alignment parameter, so this is the portable way to get 64 KiB /
    // 2 MiB aligned regions.
    let total = len
        .checked_add(align)
        .ok_or(AllocError::InvalidLayout { size: len, align })?;
    let raw = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            total,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        )
    };
    if raw == libc::MAP_FAILED {
        return Err(AllocError::Os {
            op: "mmap",
            code: std::io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(-1),
        });
    }
    let base = raw as usize;
    let aligned = (base + align - 1) & !(align - 1);
    let head = aligned - base;
    let tail = total - head - len;
    if head > 0 {
        unsafe {
            libc::munmap(raw, head);
        }
    }
    if tail > 0 {
        unsafe {
            libc::munmap((aligned + len) as *mut libc::c_void, tail);
        }
    }
    Ok(Region {
        ptr: unsafe { NonNull::new_unchecked(aligned as *mut u8) },
        len,
        base: aligned as *mut u8,
        alloc_len: len,
        system_layout: None,
    })
}

#[cfg(unix)]
fn platform_commit(ptr: *mut u8, len: usize) -> Result<(), AllocError> {
    let rc = unsafe { libc::mprotect(ptr as *mut libc::c_void, len, libc::PROT_READ | libc::PROT_WRITE) };
    if rc != 0 {
        return Err(AllocError::Os {
            op: "mprotect(commit)",
            code: std::io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(-1),
        });
    }
    Ok(())
}

#[cfg(unix)]
fn platform_decommit(ptr: *mut u8, len: usize) -> Result<(), AllocError> {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        let rc = unsafe { libc::madvise(ptr as *mut libc::c_void, len, libc::MADV_FREE_REUSABLE) };
        if rc == 0 {
            return Ok(());
        }
        let rc = unsafe { libc::madvise(ptr as *mut libc::c_void, len, libc::MADV_FREE) };
        if rc == 0 {
            return Ok(());
        }
        // Last resort: drop the pages. The caller may reuse the range only
        // through a fresh commit, which is a no-op on an anonymous mapping.
        let rc = unsafe { libc::madvise(ptr as *mut libc::c_void, len, libc::MADV_DONTNEED) };
        if rc != 0 {
            return Err(AllocError::Os {
                op: "madvise(decommit)",
                code: std::io::Error::last_os_error()
                    .raw_os_error()
                    .unwrap_or(-1),
            });
        }
        Ok(())
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        let rc = unsafe { libc::madvise(ptr as *mut libc::c_void, len, libc::MADV_DONTNEED) };
        if rc != 0 {
            return Err(AllocError::Os {
                op: "madvise(decommit)",
                code: std::io::Error::last_os_error()
                    .raw_os_error()
                    .unwrap_or(-1),
            });
        }
        Ok(())
    }
}

#[cfg(unix)]
fn platform_release(base: *mut u8, len: usize) -> Result<(), AllocError> {
    let rc = unsafe { libc::munmap(base as *mut libc::c_void, len) };
    if rc != 0 {
        return Err(AllocError::Os {
            op: "munmap",
            code: std::io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(-1),
        });
    }
    Ok(())
}

#[cfg(unix)]
fn platform_guard(ptr: *mut u8, len: usize) -> Result<(), AllocError> {
    let rc = unsafe { libc::mprotect(ptr as *mut libc::c_void, len, libc::PROT_NONE) };
    if rc != 0 {
        return Err(AllocError::Os {
            op: "mprotect(guard)",
            code: std::io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(-1),
        });
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn platform_tag(ptr: *mut u8, len: usize, tag: &'static str) {
    // The kernel keeps the name string alive; tags are a fixed, bounded set,
    // so leaking one CString per tag is intentional and bounded.
    static CACHE: OnceLock<std::sync::Mutex<Vec<(&'static str, &'static std::ffi::CStr)>>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| std::sync::Mutex::new(Vec::new()));
    let cstr = {
        let mut guard = match cache.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        if let Some((_, c)) = guard.iter().find(|(t, _)| *t == tag) {
            *c
        } else {
            let Ok(c) = std::ffi::CString::new(tag) else {
                return;
            };
            let leaked: &'static std::ffi::CStr = Box::leak(c.into_boxed_c_str());
            guard.push((tag, leaked));
            leaked
        }
    };
    const PR_SET_VMA: libc::c_int = 0x53564d41;
    const PR_SET_VMA_ANON_NAME: libc::c_ulong = 0;
    unsafe {
        libc::prctl(
            PR_SET_VMA,
            PR_SET_VMA_ANON_NAME,
            ptr as libc::c_ulong,
            len as libc::c_ulong,
            cstr.as_ptr() as libc::c_ulong,
        );
    }
}

#[cfg(all(unix, not(target_os = "linux")))]
fn platform_tag(_ptr: *mut u8, _len: usize, _tag: &'static str) {}

#[cfg(unix)]
fn platform_tag_enabled() -> bool {
    true
}

// ── Windows implementation ───────────────────────────────────────────────

#[cfg(windows)]
mod win {
    use std::ffi::c_void;

    #[repr(C)]
    pub struct SystemInfo {
        pub w_processor_architecture: u16,
        pub w_reserved: u16,
        pub dw_page_size: u32,
        pub lp_minimum_application_address: *mut c_void,
        pub lp_maximum_application_address: *mut c_void,
        pub dw_active_processor_mask: usize,
        pub dw_number_of_processors: u32,
        pub dw_processor_type: u32,
        pub dw_allocation_granularity: u32,
        pub w_processor_level: u16,
        pub w_processor_revision: u16,
    }

    #[link(name = "kernel32")]
    extern "system" {
        pub fn VirtualAlloc(
            lp_address: *mut c_void,
            dw_size: usize,
            fl_allocation_type: u32,
            fl_protect: u32,
        ) -> *mut c_void;
        pub fn VirtualFree(lp_address: *mut c_void, dw_size: usize, dw_free_type: u32) -> i32;
        pub fn VirtualProtect(
            lp_address: *mut c_void,
            dw_size: usize,
            fl_new_protect: u32,
            lpfl_old_protect: *mut u32,
        ) -> i32;
        pub fn GetSystemInfo(lp_system_info: *mut SystemInfo);
        pub fn GetLastError() -> u32;
    }

    pub const MEM_COMMIT: u32 = 0x1000;
    pub const MEM_RESERVE: u32 = 0x2000;
    pub const MEM_DECOMMIT: u32 = 0x4000;
    pub const MEM_RELEASE: u32 = 0x8000;
    pub const PAGE_NOACCESS: u32 = 0x01;
    pub const PAGE_READWRITE: u32 = 0x04;

    pub fn system_info() -> &'static SystemInfo {
        static INFO: std::sync::OnceLock<SystemInfo> = std::sync::OnceLock::new();
        INFO.get_or_init(|| {
            let mut info = SystemInfo {
                w_processor_architecture: 0,
                w_reserved: 0,
                dw_page_size: 4096,
                lp_minimum_application_address: std::ptr::null_mut(),
                lp_maximum_application_address: std::ptr::null_mut(),
                dw_active_processor_mask: 0,
                dw_number_of_processors: 0,
                dw_processor_type: 0,
                dw_allocation_granularity: 65536,
                w_processor_level: 0,
                w_processor_revision: 0,
            };
            unsafe { GetSystemInfo(&mut info) };
            info
        })
    }
}

#[cfg(windows)]
fn platform_reserve(len: usize, align: usize, _tag: &'static str) -> Result<Region, AllocError> {
    use win::*;
    let granularity = huge_page_size();
    let total = len
        .checked_add(align)
        .ok_or(AllocError::InvalidLayout { size: len, align })?;
    let raw = unsafe { VirtualAlloc(std::ptr::null_mut(), total, MEM_RESERVE, PAGE_NOACCESS) };
    if raw.is_null() {
        return Err(AllocError::Os {
            op: "VirtualAlloc(reserve)",
            code: unsafe { GetLastError() } as i32,
        });
    }
    let base = raw as usize;
    let aligned = (base + align - 1) & !(align - 1);
    if align <= granularity {
        // VirtualAlloc is already granularity-aligned.
        let _ = aligned;
        return Ok(Region {
            ptr: unsafe { NonNull::new_unchecked(raw as *mut u8) },
            len,
            base: raw as *mut u8,
            alloc_len: total,
            system_layout: None,
        });
    }
    Ok(Region {
        ptr: unsafe { NonNull::new_unchecked(aligned as *mut u8) },
        len,
        base: raw as *mut u8,
        alloc_len: total,
        system_layout: None,
    })
}

#[cfg(windows)]
fn platform_commit(ptr: *mut u8, len: usize) -> Result<(), AllocError> {
    use win::*;
    let rc = unsafe { VirtualAlloc(ptr as *mut std::ffi::c_void, len, MEM_COMMIT, PAGE_READWRITE) };
    if rc.is_null() {
        return Err(AllocError::Os {
            op: "VirtualAlloc(commit)",
            code: unsafe { GetLastError() } as i32,
        });
    }
    Ok(())
}

#[cfg(windows)]
fn platform_decommit(ptr: *mut u8, len: usize) -> Result<(), AllocError> {
    use win::*;
    let rc = unsafe { VirtualFree(ptr as *mut std::ffi::c_void, len, MEM_DECOMMIT) };
    if rc == 0 {
        return Err(AllocError::Os {
            op: "VirtualFree(decommit)",
            code: unsafe { GetLastError() } as i32,
        });
    }
    Ok(())
}

#[cfg(windows)]
fn platform_release(base: *mut u8, _len: usize) -> Result<(), AllocError> {
    use win::*;
    let rc = unsafe { VirtualFree(base as *mut std::ffi::c_void, 0, MEM_RELEASE) };
    if rc == 0 {
        return Err(AllocError::Os {
            op: "VirtualFree(release)",
            code: unsafe { GetLastError() } as i32,
        });
    }
    Ok(())
}

#[cfg(windows)]
fn platform_guard(ptr: *mut u8, len: usize) -> Result<(), AllocError> {
    use win::*;
    let mut old = 0u32;
    let rc = unsafe {
        VirtualProtect(
            ptr as *mut std::ffi::c_void,
            len,
            PAGE_NOACCESS,
            &mut old,
        )
    };
    if rc == 0 {
        return Err(AllocError::Os {
            op: "VirtualProtect(guard)",
            code: unsafe { GetLastError() } as i32,
        });
    }
    Ok(())
}

#[cfg(windows)]
fn platform_tag(_ptr: *mut u8, _len: usize, _tag: &'static str) {}

// Silence the "never used" for the helper on platforms without tagging.
#[allow(dead_code)]
fn _tag_capability() -> bool {
    #[cfg(unix)]
    {
        platform_tag_enabled()
    }
    #[cfg(not(unix))]
    {
        false
    }
}

// ── Tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_size_is_a_page() {
        let page = page_size();
        assert!(page >= 4096);
        assert!(page.is_power_of_two());
    }

    #[test]
    fn reserve_is_aligned_and_committed_pages_are_usable() {
        let page = page_size();
        let mut region = Region::reserve_committed(page * 4, page * 16, "sofuu:test").unwrap();
        assert_eq!(region.ptr() as usize % (page * 16), 0);
        assert_eq!(region.len(), page * 4);
        let slice = region.as_mut_slice();
        slice[0] = 1;
        slice[page * 4 - 1] = 2;
        assert_eq!(slice[0], 1);
        assert_eq!(slice[page * 4 - 1], 2);
        region.decommit_all().unwrap();
        region.commit_all().unwrap();
        // Darwin MADV_FREE_REUSABLE may keep the old bytes until the pages are
        // reused, so the contract is "accessible", not "zero". Write again to
        // prove the recommitted range still works.
        region.as_mut_slice()[0] = 3;
        assert_eq!(region.as_slice()[0], 3);
        region.release().unwrap();
    }

    #[test]
    fn reserve_without_commit_is_inaccessible_by_contract() {
        let page = page_size();
        let region = Region::reserve(page, page, "sofuu:test").unwrap();
        assert_eq!(region.ptr() as usize % page, 0);
        // We do not touch the pages here: doing so would fault by design.
        region.release().unwrap();
    }

    #[test]
    fn guard_page_rejects_unaligned_offsets() {
        let page = page_size();
        let region = Region::reserve_committed(page * 2, page, "sofuu:test").unwrap();
        assert!(region.guard_page(1).is_err());
        region.guard_page(0).unwrap();
        region.release().unwrap();
    }

    #[test]
    fn zero_and_bad_alignment_are_typed_errors() {
        assert_eq!(Region::reserve(0, page_size(), "x").unwrap_err(), AllocError::ZeroSize);
        assert!(matches!(
            Region::reserve(4096, 24576, "x"),
            Err(AllocError::InvalidLayout { .. })
        ));
    }

    #[test]
    fn read_only_segment_maps_file_contents() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("sofuu-alloc-seg-{}", std::process::id()));
        std::fs::write(&path, b"sealed-segment-bytes").unwrap();
        let seg = MappedSegment::open(&path, 0, 0).unwrap().unwrap();
        assert_eq!(seg.as_slice(), b"sealed-segment-bytes");
        drop(seg);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn read_only_segment_handles_short_files() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("sofuu-alloc-short-{}", std::process::id()));
        std::fs::write(&path, b"abc").unwrap();
        assert!(MappedSegment::open(&path, 10, 1).unwrap().is_none());
        assert!(MappedSegment::open(&path, 0, 100).unwrap().is_none());
        let _ = std::fs::remove_file(path);
    }
}
