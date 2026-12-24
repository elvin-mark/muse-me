//! Safe zero-copy read-only memory mapping for large weight files (safetensors).
//!
//! Uses POSIX `mmap`/`munmap` directly on Unix platforms with zero external crates,
//! falling back to `std::fs::read` on non-Unix targets.

use std::fs::File;
use std::ops::Deref;
use std::path::Path;

use crate::core::error::Result;

#[cfg(unix)]
mod unix_mmap {
    use std::ffi::c_void;
    use std::fs::File;
    use std::io;
    use std::os::fd::AsRawFd;

    const PROT_READ: i32 = 1;
    const MAP_PRIVATE: i32 = 2;
    const MAP_FAILED: *mut c_void = !0usize as *mut c_void;
    const MADV_WILLNEED: i32 = 3;
    #[cfg(target_os = "linux")]
    const MADV_HUGEPAGE: i32 = 14;

    extern "C" {
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> i32;
        fn madvise(addr: *mut c_void, length: usize, advice: i32) -> i32;
    }

    pub struct MmapInner {
        ptr: *mut c_void,
        len: usize,
    }

    // SAFETY: The mapped region is read-only (PROT_READ, MAP_PRIVATE) and lives
    // until `Drop` calls `munmap`. Sharing `&[u8]` across threads is sound.
    unsafe impl Send for MmapInner {}
    unsafe impl Sync for MmapInner {}

    impl MmapInner {
        pub fn map(file: &File, len: usize) -> io::Result<Self> {
            if len == 0 {
                return Ok(Self {
                    ptr: std::ptr::null_mut(),
                    len: 0,
                });
            }
            // SAFETY: Valid file descriptor, read-only private mapping of `len` bytes.
            let ptr = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    len,
                    PROT_READ,
                    MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr == MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            // Best-effort kernel hints: reduce TLB misses and prefault sequential weight pages.
            unsafe {
                #[cfg(target_os = "linux")]
                {
                    let _ = madvise(ptr, len, MADV_HUGEPAGE);
                }
                let _ = madvise(ptr, len, MADV_WILLNEED);
            }
            Ok(Self { ptr, len })
        }

        pub fn as_slice(&self) -> &[u8] {
            if self.len == 0 {
                &[]
            } else {
                // SAFETY: `self.ptr` is valid for `self.len` immutable bytes.
                unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
            }
        }
    }

    impl Drop for MmapInner {
        fn drop(&mut self) {
            if self.len > 0 && !self.ptr.is_null() {
                // SAFETY: `self.ptr` and `self.len` came directly from `mmap`.
                unsafe {
                    munmap(self.ptr, self.len);
                }
            }
        }
    }
}

/// Read-only memory-mapped file buffer.
pub struct MmapFile {
    #[cfg(unix)]
    inner: unix_mmap::MmapInner,
    #[cfg(not(unix))]
    inner: Vec<u8>,
}

impl MmapFile {
    /// Open and memory-map `path` read-only.
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len() as usize;
        #[cfg(unix)]
        {
            let inner = unix_mmap::MmapInner::map(&file, len)?;
            Ok(Self { inner })
        }
        #[cfg(not(unix))]
        {
            let _ = (file, len);
            let inner = std::fs::read(path)?;
            Ok(Self { inner })
        }
    }

    /// Borrow the entire mapped file as a byte slice.
    pub fn as_slice(&self) -> &[u8] {
        #[cfg(unix)]
        {
            self.inner.as_slice()
        }
        #[cfg(not(unix))]
        {
            &self.inner
        }
    }
}

impl Deref for MmapFile {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}
