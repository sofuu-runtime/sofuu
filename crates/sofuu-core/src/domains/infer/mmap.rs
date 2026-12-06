// crates/sofuu-core/src/infer/mmap.rs — Zero-copy memory mapped file reader.
//
// Implemented via libc::mmap to avoid external crate dependencies and keep
// binary size strictly under the 5 MB limit.

use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::ptr;

// The zero-copy Metal buffer below exists on macOS + iOS (see the header
// of infer/metal.rs).
pub struct MmapFile {
    ptr: *const u8,
    len: usize,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    metal_buf: std::sync::OnceLock<Option<std::sync::Arc<crate::infer::metal::MetalBuffer>>>,
}

// SAFETY: MmapFile provides read-only access to immutable mapped bytes.
unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl MmapFile {
    pub fn open<P: AsRef<Path>>(path: P) -> std::io::Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "cannot mmap empty file",
            ));
        }

        let fd = file.as_raw_fd();
        let ptr = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };

        if ptr == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }

        // Eagerly prefetch the metadata header (first 32 MB) to eliminate page faults on startup
        unsafe {
            let header_len = len.min(32 * 1024 * 1024);
            libc::madvise(ptr, header_len, libc::MADV_WILLNEED);
        }

        Ok(Self {
            ptr: ptr as *const u8,
            len,
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            metal_buf: std::sync::OnceLock::new(),
        })
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub fn get_or_create_metal_buffer(
        &self,
        engine: &crate::infer::metal::MetalEngine,
    ) -> Option<std::sync::Arc<crate::infer::metal::MetalBuffer>> {
        self.metal_buf
            .get_or_init(|| {
                engine
                    .register_zerocopy_buffer(self.as_slice())
                    .map(std::sync::Arc::new)
            })
            .clone()
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn slice(&self, offset: usize, length: usize) -> Option<&[u8]> {
        if offset.checked_add(length)? <= self.len {
            unsafe {
                Some(std::slice::from_raw_parts(self.ptr.add(offset), length))
            }
        } else {
            None
        }
    }

    /// Advise the OS kernel that model weights will be read sequentially.
    /// On Unix (macOS, Linux), this triggers MADV_SEQUENTIAL, enabling aggressive
    /// kernel readahead while freeing read pages immediately to prevent multi-gigabyte
    /// weights from polluting the OS page cache and evicting hot inference memory.
    pub fn advise_sequential(&self) {
        #[cfg(unix)]
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                libc::madvise(self.ptr as *mut libc::c_void, self.len, libc::MADV_SEQUENTIAL);
            }
        }
    }

    /// Advise the OS kernel to restore normal page caching behavior.
    pub fn advise_normal(&self) {
        #[cfg(unix)]
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                libc::madvise(self.ptr as *mut libc::c_void, self.len, libc::MADV_NORMAL);
            }
        }
    }

    /// Prefault the whole mapping without copying it (MS1.3). The kernel
    /// reads the file into the page cache and maps it read-only; RSS stays
    /// bounded by what the process actually touches, unlike the old
    /// `std::fs::read` resident copy.
    pub fn advise_willneed(&self) {
        #[cfg(unix)]
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                libc::madvise(
                    self.ptr as *mut libc::c_void,
                    self.len,
                    libc::MADV_WILLNEED,
                );
            }
        }
    }

    /// Advise sequential access for a specific byte range.
    pub fn advise_sequential_range(&self, offset: usize, length: usize) {
        #[cfg(unix)]
        if !self.ptr.is_null() && offset.checked_add(length).map_or(false, |end| end <= self.len) {
            unsafe {
                libc::madvise(self.ptr.add(offset) as *mut libc::c_void, length, libc::MADV_SEQUENTIAL);
            }
        }
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            /* The packed-tile cache is keyed by weight pointers into this
             * mapping. Release those entries BEFORE unmapping: otherwise an
             * engine drop leaves ~1x the model bytes of repacked tiles in the
             * process (measured: 927 MB retained after unloading a 0.6B
             * model) and a later load can alias a recycled address. */
            crate::infer::quant::tile_release_range(self.ptr, self.len);
            unsafe {
                libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
        }
    }
}
