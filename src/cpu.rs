//! Tiny CPU feature cache. RandomX requires SSE2 on x86-64 (always present)
//! and uses AES-NI when available.

use std::sync::OnceLock;

fn detect_aes() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        // Check CPUID.1:ECX.AES[bit 25] directly; std's detection may be
        // disabled in some sandboxes but the instruction is still there.
        let std_ok = std::is_x86_feature_detected!("aes");
        if std_ok {
            return true;
        }
        unsafe {
            let ecx: u32;
            std::arch::asm!(
                "push rbx",
                "mov eax, 1",
                "cpuid",
                "pop rbx",
                out("ecx") ecx,
                out("eax") _, out("edx") _,
                options(nostack),
            );
            (ecx & (1 << 25)) != 0
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub fn has_aes() -> bool {
    static AES: OnceLock<bool> = OnceLock::new();
    *AES.get_or_init(detect_aes)
}
