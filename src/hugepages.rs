//! Linux transparent huge page hints for the big RAM regions.
//!
//! The dataset (2 GiB) and cache (256 MiB) are randomly accessed; backing them
//! with 2 MiB pages cuts TLB misses dramatically. `madvise(MADV_HUGEPAGE)` is
//! best-effort: if THP is off or the syscall fails the allocation simply stays
//! on 4 KiB pages, so nothing here can break correctness.

#[cfg(target_os = "linux")]
pub fn advise_range(ptr: *const u8, len: usize) -> bool {
    const MADV_HUGEPAGE: i32 = 14;
    extern "C" {
        fn madvise(addr: *mut core::ffi::c_void, len: usize, advice: i32) -> i32;
    }
    if len == 0 || ptr.is_null() {
        return false;
    }
    // madvise wants a page-aligned start, and rounds a non-aligned length up
    // (which would spill into unrelated memory), so round the end down instead.
    let page = 4096usize;
    let start = (ptr as usize + page - 1) & !(page - 1);
    let end = (ptr as usize + len) & !(page - 1);
    if end <= start {
        return false;
    }
    unsafe { madvise(start as *mut core::ffi::c_void, end - start, MADV_HUGEPAGE) == 0 }
}

#[cfg(not(target_os = "linux"))]
pub fn advise_range(_ptr: *const u8, _len: usize) -> bool {
    false
}

/// Whether kernel transparent huge pages are configured to `always` or `madvise`.
pub fn transparent_hugepages_available() -> bool {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled").unwrap_or_default();
        text.contains("[always]") || text.contains("[madvise]")
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}


// ---------------------------------------------------------------------------
// Real huge pages (MAP_HUGETLB), like the reference's allocLargePagesMemory.
// Falls back to a normal mmap + MADV_HUGEPAGE when the kernel has no
// hugetlbfs pool configured, so callers can always use the returned region.
// ---------------------------------------------------------------------------

/// Allocate `bytes` (rounded up to 2 MiB) in a MAP_HUGETLB mapping. Returns
/// `None` if the kernel has no huge pages available (then the caller should
/// fall back to `alloc_with_thp`).
#[cfg(target_os = "linux")]
pub fn alloc_large_pages(bytes: usize) -> Option<(*mut u8, usize)> {
    extern "C" {
        fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    }
    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const MAP_PRIVATE: i32 = 0x02;
    const MAP_ANONYMOUS: i32 = 0x20;
    const MAP_HUGETLB: i32 = 0x40000;
    const MAP_POPULATE: i32 = 0x8000;
    let huge = 2 * 1024 * 1024usize;
    let len = (bytes + huge - 1) & !(huge - 1);
    unsafe {
        let p = mmap(
            std::ptr::null_mut(),
            len,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_POPULATE,
            -1,
            0,
        );
        if p as isize == -1 {
            return None;
        }
        Some((p, len))
    }
}

#[cfg(target_os = "linux")]
pub unsafe fn free_large_pages(ptr: *mut u8, len: usize) {
    extern "C" {
        fn munmap(addr: *mut u8, len: usize) -> i32;
    }
    if !ptr.is_null() {
        munmap(ptr, len);
    }
}

/// Report how many 2 MiB huge pages the kernel has free (0 when hugetlbfs is
/// not configured, which is the common case on desktop Linux).
pub fn hugepages_free() -> usize {
    #[cfg(target_os = "linux")]
    {
        for path in ["/sys/kernel/mm/hugepages/hugepages-2048kB/free_hugepages", "/proc/meminfo"] {
            if let Ok(text) = std::fs::read_to_string(path) {
                if path.ends_with("free_hugepages") {
                    return text.trim().parse().unwrap_or(0);
                }
                for line in text.lines() {
                    if let Some(rest) = line.strip_prefix("HugePages_Free:") {
                        return rest.split_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or(0);
                    }
                }
            }
        }
        0
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}
