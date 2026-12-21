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
