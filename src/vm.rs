//! The RandomX virtual machine (interpreter).
//!
//! Semantics follow the reference `bytecode_machine.cpp` + `vm_interpreted.cpp`.
//! Floating point uses f64 with explicit rounding-mode handling. On x86-64 SSE2
//! the MXCSR rounding mode controls every add/sub/mul/div/sqrt, so CFROUND
//! simply changes MXCSR; FP values themselves are held as bit patterns to keep
//! full control and avoid any compiler reassociation (Rust never does FP
//! reassociation anyway).

use crate::aes::Block;
use crate::dataset::{Cache, Dataset, Memory, ITEM_SIZE};
use crate::program::*;
use crate::superscalar::mulh;

pub const MXCSR_DEFAULT: u32 = 0x9FC0; // FTZ, DAZ, round-to-nearest, all exceptions masked

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn get_mxcsr() -> u32 {
    let mut v: u32 = 0;
    unsafe {
        std::arch::asm!("stmxcsr [{0}]", in(reg) &mut v as *mut u32, options(nostack, preserves_flags));
    }
    v
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn set_mxcsr(v: u32) {
    unsafe {
        std::arch::asm!("ldmxcsr [{0}]", in(reg) &v as *const u32, options(nostack, readonly));
    }
}

#[inline]
fn prefetch(addr: *const u8) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::asm!(
            "prefetchnta [{a}]",
            a = in(reg) addr,
            options(nostack, readonly),
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = addr;
    }
}

impl Memory {
    #[inline]
    pub fn prefetch(&self, byte_offset: u64) {
        let ptr: *const u8 = match self {
            Memory::Full(ds) => unsafe { ds.memory.as_ptr().cast::<u8>().add(byte_offset as usize) },
            Memory::Light(c) => unsafe { (c.memory.as_ptr() as *const u8).add(byte_offset as usize) },
        };
        prefetch(ptr);
    }

    #[inline]
    pub fn dataset_read(&self, byte_offset: u64, r: &mut [u64; 8]) {
        match self {
            Memory::Full(ds) => {
                let item = unsafe {
                    std::slice::from_raw_parts(ds.memory.as_ptr().add((byte_offset / 8) as usize), 8)
                };
                for i in 0..8 {
                    r[i] ^= item[i];
                }
            }
            Memory::Light(c) => {
                let item = c.dataset_item(byte_offset / ITEM_SIZE as u64);
                for i in 0..8 {
                    r[i] ^= item[i];
                }
            }
        }
    }
}

/// Which scratchpad level (mask) a memory access uses.
#[derive(Clone, Copy)]
pub(crate) enum MemMask {
    L1 = 0,
    L2 = 1,
    L3 = 2,
}

impl MemMask {
    #[inline(always)]
    fn mask(self) -> u64 {
        match self {
            MemMask::L1 => SCRATCHPAD_L1_MASK,
            MemMask::L2 => SCRATCHPAD_L2_MASK,
            MemMask::L3 => SCRATCHPAD_L3_MASK,
        }
    }
}

/// Decoded instruction: pointers/indices are replaced by register indices.
#[derive(Clone, Copy)]
pub(crate) enum Op {
    IAddRS { dst: u8, src: u8, shift: u8, imm: u64 },
    IAddM { dst: u8, src: u8, imm: i64, mask: MemMask },
    ISubR { dst: u8, src: u8, imm: u64, imm_src: bool },
    ISubM { dst: u8, src: u8, imm: i64, mask: MemMask },
    IMulR { dst: u8, src: u8, imm: u64, imm_src: bool },
    IMulM { dst: u8, src: u8, imm: i64, mask: MemMask },
    IMulHR { dst: u8, src: u8 },
    IMulHM { dst: u8, src: u8, imm: i64, mask: MemMask },
    ISMulHR { dst: u8, src: u8 },
    ISMulHM { dst: u8, src: u8, imm: i64, mask: MemMask },
    INegR { dst: u8 },
    IXorR { dst: u8, src: u8, imm: u64, imm_src: bool },
    IXorM { dst: u8, src: u8, imm: i64, mask: MemMask },
    IRorR { dst: u8, src: u8, imm: u64, imm_src: bool },
    IrolR { dst: u8, src: u8, imm: u64, imm_src: bool },
    ISwapR { dst: u8, src: u8 },
    FSwapR { dst: u8 },
    FAddR { dst: u8, src: u8 },
    FAddM { dst: u8, src: u8, imm: i64, mask: MemMask },
    FSubR { dst: u8, src: u8 },
    FSubM { dst: u8, src: u8, imm: i64, mask: MemMask },
    FScalR { dst: u8 },
    FMulR { dst: u8, src: u8 },
    FDivM { dst: u8, src: u8, imm: i64, mask: MemMask },
    FSqrtR { dst: u8 },
    CBranch { dst: u8, target: i32, imm: u64, cond_mask: u64 },
    CFround { src: u8, imm: u64 },
    IStore { dst: u8, src: u8, imm: i64, mask: MemMask },
    Nop,
}

#[allow(dead_code)]
pub(crate) fn decode_for_test(program: &Program) -> Vec<Op> { decode(program) }
#[allow(dead_code)]
fn decode(program: &Program) -> Vec<Op> {
    let mut ops = Vec::with_capacity(program.size);
    let mut register_usage = [-1i32; REGISTERS_COUNT];
    for (i, instr) in program.instructions[..program.size].iter().enumerate() {
        let op = instr.opcode as u16;
        let dst = (instr.dst as usize % REGISTERS_COUNT) as u8;
        let src = (instr.src as usize % REGISTERS_COUNT) as u8;
        let imm = instr.imm() as u64;
        let mem_mask = |_cond_l3: bool| -> MemMask {
            if instr.mod_mem() != 0 {
                MemMask::L1
            } else {
                MemMask::L2
            }
        };
        let op = if op < ceil::IADD_RS {
            register_usage[dst as usize] = i as i32;
            Op::IAddRS {
                dst,
                src,
                shift: instr.mod_shift(),
                imm: if dst as usize == REGISTER_NEEDS_DISPLACEMENT { imm } else { 0 },
            }
        } else if op < ceil::IADD_M {
            register_usage[dst as usize] = i as i32;
            let m = if src != dst { mem_mask(false) } else { MemMask::L3 };
            Op::IAddM { dst, src, imm: imm as i64, mask: m }
        } else if op < ceil::ISUB_R {
            register_usage[dst as usize] = i as i32;
            Op::ISubR { dst, src, imm: if src != dst { 0 } else { imm }, imm_src: src == dst }
        } else if op < ceil::ISUB_M {
            register_usage[dst as usize] = i as i32;
            let m = if src != dst { mem_mask(false) } else { MemMask::L3 };
            Op::ISubM { dst, src, imm: imm as i64, mask: m }
        } else if op < ceil::IMUL_R {
            register_usage[dst as usize] = i as i32;
            Op::IMulR { dst, src, imm: if src != dst { 0 } else { imm }, imm_src: src == dst }
        } else if op < ceil::IMUL_M {
            register_usage[dst as usize] = i as i32;
            let m = if src != dst { mem_mask(false) } else { MemMask::L3 };
            Op::IMulM { dst, src, imm: imm as i64, mask: m }
        } else if op < ceil::IMULH_R {
            register_usage[dst as usize] = i as i32;
            Op::IMulHR { dst, src }
        } else if op < ceil::IMULH_M {
            register_usage[dst as usize] = i as i32;
            let m = if src != dst { mem_mask(false) } else { MemMask::L3 };
            Op::IMulHM { dst, src, imm: imm as i64, mask: m }
        } else if op < ceil::ISMULH_R {
            register_usage[dst as usize] = i as i32;
            Op::ISMulHR { dst, src }
        } else if op < ceil::ISMULH_M {
            register_usage[dst as usize] = i as i32;
            let m = if src != dst { mem_mask(false) } else { MemMask::L3 };
            Op::ISMulHM { dst, src, imm: imm as i64, mask: m }
        } else if op < ceil::IMUL_RCP {
            let divisor = instr.imm32;
            if divisor != 0 && (divisor & (divisor - 1)) != 0 {
                register_usage[dst as usize] = i as i32;
                // Executed as IMUL_R with imm = reciprocal(divisor)
                Op::IMulR { dst, src: dst, imm: crate::dataset::reciprocal(divisor), imm_src: true }
            } else {
                Op::Nop
            }
        } else if op < ceil::INEG_R {
            register_usage[dst as usize] = i as i32;
            Op::INegR { dst }
        } else if op < ceil::IXOR_R {
            register_usage[dst as usize] = i as i32;
            Op::IXorR { dst, src, imm: if src != dst { 0 } else { imm }, imm_src: src == dst }
        } else if op < ceil::IXOR_M {
            register_usage[dst as usize] = i as i32;
            let m = if src != dst { mem_mask(false) } else { MemMask::L3 };
            Op::IXorM { dst, src, imm: imm as i64, mask: m }
        } else if op < ceil::IROR_R {
            register_usage[dst as usize] = i as i32;
            Op::IRorR { dst, src, imm: if src != dst { 0 } else { imm }, imm_src: src == dst }
        } else if op < ceil::IROL_R {
            register_usage[dst as usize] = i as i32;
            Op::IrolR { dst, src, imm: if src != dst { 0 } else { imm }, imm_src: src == dst }
        } else if op < ceil::ISWAP_R {
            if src != dst {
                register_usage[dst as usize] = i as i32;
                register_usage[src as usize] = i as i32;
                Op::ISwapR { dst, src }
            } else {
                Op::Nop
            }
        } else if op < ceil::FSWAP_R {
            // dst in F+E: 0..3 => f, 4..7 => e; both identical indexing here
            Op::FSwapR { dst: (dst % 8) as u8 }
        } else if op < ceil::FADD_R {
            Op::FAddR { dst: dst % REGISTER_COUNT_FLT as u8, src: src % REGISTER_COUNT_FLT as u8 }
        } else if op < ceil::FADD_M {
            Op::FAddM { dst: dst % REGISTER_COUNT_FLT as u8, src, imm: imm as i64, mask: mem_mask(false) }
        } else if op < ceil::FSUB_R {
            Op::FSubR { dst: dst % REGISTER_COUNT_FLT as u8, src: src % REGISTER_COUNT_FLT as u8 }
        } else if op < ceil::FSUB_M {
            Op::FSubM { dst: dst % REGISTER_COUNT_FLT as u8, src, imm: imm as i64, mask: mem_mask(false) }
        } else if op < ceil::FSCAL_R {
            Op::FScalR { dst: dst % REGISTER_COUNT_FLT as u8 }
        } else if op < ceil::FMUL_R {
            Op::FMulR { dst: dst % REGISTER_COUNT_FLT as u8, src: src % REGISTER_COUNT_FLT as u8 }
        } else if op < ceil::FDIV_M {
            Op::FDivM { dst: dst % REGISTER_COUNT_FLT as u8, src, imm: imm as i64, mask: mem_mask(false) }
        } else if op < ceil::FSQRT_R {
            Op::FSqrtR { dst: dst % REGISTER_COUNT_FLT as u8 }
        } else if op < ceil::CBRANCH {
            let creg = dst;
            let target = register_usage[creg as usize];
            let shift = instr.mod_cond() as u32 + JUMP_OFFSET;
            let mut cimm = imm | (1u64 << shift);
            if JUMP_OFFSET > 0 || shift > 0 {
                cimm &= !(1u64 << (shift - 1));
            }
            let cond_mask = CONDITION_MASK << shift;
            for j in 0..REGISTERS_COUNT {
                register_usage[j] = i as i32;
            }
            Op::CBranch { dst: creg, target, imm: cimm, cond_mask }
        } else if op < ceil::CFROUND {
            Op::CFround { src, imm: (instr.imm32 & 63) as u64 }
        } else if op < ceil::ISTORE {
            let m = if instr.mod_cond() < STORE_L3_CONDITION { mem_mask(false) } else { MemMask::L3 };
            Op::IStore { dst, src, imm: imm as i64, mask: m }
        } else {
            Op::Nop
        };
        ops.push(op);
    }
    ops
}

#[inline(always)]
fn fround(v: f64) -> f64 {
    v
}


/// Run the decoded ops once over `reg`/`sp`: the instruction loop of one
/// iteration, without the scratchpad preamble or the dataset tail.
pub(crate) fn exec_ops(
    reg: &mut RegisterFile,
    sp: &mut [u8],
    ops: &[Op],
    v2: bool,
    config: &ProgramConfig,
) {
let mut pc: usize = 0;
let n = ops.len();
while pc < n {
    match ops[pc] {
        Op::IAddRS { dst, src, shift, imm } => {
            let d = dst as usize;
            let s = src as usize;
            reg.r[d] = reg.r[d].wrapping_add(reg.r[s] << shift).wrapping_add(imm);
        }
        Op::IAddM { dst, src, imm, mask } => {
            let d = dst as usize;
            let base = if src == dst { 0 } else { reg.r[src as usize] };
            let addr = ((base.wrapping_add(imm as u64)) & mask.mask()) as usize;
            let v = u64::from_le_bytes(sp[addr..addr + 8].try_into().unwrap());
            reg.r[d] = reg.r[d].wrapping_add(v);
        }
        Op::ISubR { dst, src, imm, imm_src } => {
            let d = dst as usize;
            let subtrahend = if imm_src { imm } else { reg.r[src as usize] };
            reg.r[d] = reg.r[d].wrapping_sub(subtrahend);
        }
        Op::ISubM { dst, src, imm, mask } => {
            let d = dst as usize;
            let base = if src == dst { 0 } else { reg.r[src as usize] };
            let addr = ((base.wrapping_add(imm as u64)) & mask.mask()) as usize;
            let v = u64::from_le_bytes(sp[addr..addr + 8].try_into().unwrap());
            reg.r[d] = reg.r[d].wrapping_sub(v);
        }
        Op::IMulR { dst, src, imm, imm_src } => {
            let d = dst as usize;
            let m = if imm_src { imm } else { reg.r[src as usize] };
            reg.r[d] = reg.r[d].wrapping_mul(m);
        }
        Op::IMulM { dst, src, imm, mask } => {
            let d = dst as usize;
            let base = if src == dst { 0 } else { reg.r[src as usize] };
            let addr = ((base.wrapping_add(imm as u64)) & mask.mask()) as usize;
            let v = u64::from_le_bytes(sp[addr..addr + 8].try_into().unwrap());
            reg.r[d] = reg.r[d].wrapping_mul(v);
        }
        Op::IMulHR { dst, src } => {
            let d = dst as usize;
            let s = src as usize;
            reg.r[d] = mulh(reg.r[d], reg.r[s]);
        }
        Op::IMulHM { dst, src, imm, mask } => {
            let d = dst as usize;
            let base = if src == dst { 0 } else { reg.r[src as usize] };
            let addr = ((base.wrapping_add(imm as u64)) & mask.mask()) as usize;
            let v = u64::from_le_bytes(sp[addr..addr + 8].try_into().unwrap());
            reg.r[d] = mulh(reg.r[d], v);
        }
        Op::ISMulHR { dst, src } => {
            let d = dst as usize;
            let s = src as usize;
            reg.r[d] = crate::superscalar::smulh(reg.r[d] as i64, reg.r[s] as i64) as u64;
        }
        Op::ISMulHM { dst, src, imm, mask } => {
            let d = dst as usize;
            let base = if src == dst { 0 } else { reg.r[src as usize] };
            let addr = ((base.wrapping_add(imm as u64)) & mask.mask()) as usize;
            let v = u64::from_le_bytes(sp[addr..addr + 8].try_into().unwrap());
            reg.r[d] = crate::superscalar::smulh(reg.r[d] as i64, v as i64) as u64;
        }
        Op::INegR { dst } => {
            let d = dst as usize;
            reg.r[d] = reg.r[d].wrapping_neg();
        }
        Op::IXorR { dst, src, imm, imm_src } => {
            let d = dst as usize;
            let x = if imm_src { imm } else { reg.r[src as usize] };
            reg.r[d] ^= x;
        }
        Op::IXorM { dst, src, imm, mask } => {
            let d = dst as usize;
            let base = if src == dst { 0 } else { reg.r[src as usize] };
            let addr = ((base.wrapping_add(imm as u64)) & mask.mask()) as usize;
            let v = u64::from_le_bytes(sp[addr..addr + 8].try_into().unwrap());
            reg.r[d] ^= v;
        }
        Op::IRorR { dst, src, imm, imm_src } => {
            let d = dst as usize;
            let cnt = if imm_src { imm } else { reg.r[src as usize] };
            reg.r[d] = reg.r[d].rotate_right((cnt & 63) as u32);
        }
        Op::IrolR { dst, src, imm, imm_src } => {
            let d = dst as usize;
            let cnt = if imm_src { imm } else { reg.r[src as usize] };
            reg.r[d] = reg.r[d].rotate_left((cnt & 63) as u32);
        }
        Op::ISwapR { dst, src } => {
            reg.r.swap(dst as usize, src as usize);
        }
        Op::FSwapR { dst } => {
            let v = if dst < 4 { &mut reg.f[dst as usize] } else { &mut reg.e[(dst - 4) as usize] };
            std::mem::swap(&mut v.lo, &mut v.hi);
        }
        Op::FAddR { dst, src } => {
            let d = &mut reg.f[dst as usize];
            let s = &reg.a[src as usize];
            d.lo = fround(d.lo + s.lo);
            d.hi = fround(d.hi + s.hi);
        }
        Op::FAddM { dst, src, imm, mask } => {
            let addr = ((reg.r[src as usize].wrapping_add(imm as u64)) & mask.mask()) as usize;
            let raw: [u8; 8] = sp[addr..addr + 8].try_into().unwrap();
            let s = cvt_packed_int_f128(raw);
            let d = &mut reg.f[dst as usize];
            d.lo = fround(d.lo + s.lo);
            d.hi = fround(d.hi + s.hi);
        }
        Op::FSubR { dst, src } => {
            let d = &mut reg.f[dst as usize];
            let s = &reg.a[src as usize];
            d.lo = fround(d.lo - s.lo);
            d.hi = fround(d.hi - s.hi);
        }
        Op::FSubM { dst, src, imm, mask } => {
            let addr = ((reg.r[src as usize].wrapping_add(imm as u64)) & mask.mask()) as usize;
            let raw: [u8; 8] = sp[addr..addr + 8].try_into().unwrap();
            let s = cvt_packed_int_f128(raw);
            let d = &mut reg.f[dst as usize];
            d.lo = fround(d.lo - s.lo);
            d.hi = fround(d.hi - s.hi);
        }
        Op::FScalR { dst } => {
            let d = &mut reg.f[dst as usize];
            d.lo = bits_to_f64(f64_to_bits(d.lo) ^ 0x80F0_0000_0000_0000);
            d.hi = bits_to_f64(f64_to_bits(d.hi) ^ 0x80F0_0000_0000_0000);
        }
        Op::FMulR { dst, src } => {
            let d = &mut reg.e[dst as usize];
            let s = &reg.a[src as usize];
            d.lo = fround(d.lo * s.lo);
            d.hi = fround(d.hi * s.hi);
        }
        Op::FDivM { dst, src, imm, mask } => {
            let addr = ((reg.r[src as usize].wrapping_add(imm as u64)) & mask.mask()) as usize;
            let raw: [u8; 8] = sp[addr..addr + 8].try_into().unwrap();
            let mut s = cvt_packed_int_f128(raw);
            let em = config.e_mask;
            s.lo = bits_to_f64((f64_to_bits(s.lo) & DYNAMIC_MANTISSA_MASK) | em[0]);
            s.hi = bits_to_f64((f64_to_bits(s.hi) & DYNAMIC_MANTISSA_MASK) | em[1]);
            let d = &mut reg.e[dst as usize];
            d.lo = fround(d.lo / s.lo);
            d.hi = fround(d.hi / s.hi);
        }
        Op::FSqrtR { dst } => {
            let d = &mut reg.e[dst as usize];
            d.lo = fround(d.lo.sqrt());
            d.hi = fround(d.hi.sqrt());
        }
        Op::CBranch { dst, target, imm, cond_mask } => {
            let d = dst as usize;
            reg.r[d] = reg.r[d].wrapping_add(imm);
            if reg.r[d] & cond_mask == 0 {
                // The reference does pc = ibc.target and then still runs the
                // loop's ++pc, so the jump lands on target + 1 (target is the
                // index of the last write to creg, -1 before any write).
                pc = (target + 1) as usize;
                continue;
            }
        }
        Op::CFround { src, imm } => {
            let v = reg.r[src as usize].rotate_right(imm as u32);
            if !v2 || (v & 60) == 0 {
                let mode = (v & 3) as u32;
                #[cfg(target_arch = "x86_64")]
                set_mxcsr(MXCSR_DEFAULT | (mode << 13));
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let _ = mode;
                }
            }
        }
        Op::IStore { dst, src, imm, mask } => {
            let addr = ((reg.r[dst as usize].wrapping_add(imm as u64)) & mask.mask()) as usize;
            sp[addr..addr + 8].copy_from_slice(&reg.r[src as usize].to_le_bytes());
        }
        Op::Nop => {}
    }
    pc += 1;
}
}

pub struct Vm {
    pub reg: RegisterFile,
    pub config: ProgramConfig,
    pub vm_flags: u32,
    pub dataset_offset: u64,
    pub scratchpad: Box<[u8]>,
    pub program: Option<Program>,
    pub(crate) ops: Vec<Op>,
    pub temp_hash: [u8; 64],
    pub ma: u32,
    pub mx: u32,
    /// Test hook: force the interpreter path.
    pub disable_jit: bool,
    /// Test hook: number of iterations (default PROGRAM_ITERATIONS).
    pub iterations: u32,
    /// Reusable JIT code buffer (one mapping per VM).
    jit_buf: Option<crate::jit::JitCode>,
    /// True when `jit_buf` already holds the machine code for the current
    /// `ops`/`v2`/mode, so `run()` can skip the recompile and the RW->RX flip.
    /// `calculate_hash` runs the same program 8 times in a row, and an
    /// mprotect round trip on the code mapping costs ~144us (TLB shootdown),
    /// which is significant next to a ~450us run.
    jit_valid: bool,
}

pub const FLAG_V2: u32 = 1 << 8;

impl Vm {
    pub fn new(flags: u32) -> Vm {
        Vm {
            reg: RegisterFile::default(),
            config: ProgramConfig { e_mask: [0; 2], read_reg: [0, 2, 4, 6] },
            vm_flags: flags,
            dataset_offset: 0,
            scratchpad: vec![0u8; SCRATCHPAD_L3_SIZE].into_boxed_slice(),
            program: None,
            ops: Vec::new(),
            temp_hash: [0; 64],
            ma: 0,
            mx: 0,
            disable_jit: false,
            iterations: PROGRAM_ITERATIONS,
            jit_buf: None,
            jit_valid: false,
        }
    }

    #[inline]
    pub fn v2(&self) -> bool {
        self.vm_flags & FLAG_V2 != 0
    }

    /// Switch the VM between v1 and v2 program layouts mid-life, like the
    /// reference's setFlagV2 / clearFlagV2 used by its tests.
    pub fn set_v2(&mut self, on: bool) {
        let was = self.v2();
        if on {
            self.vm_flags |= FLAG_V2;
        } else {
            self.vm_flags &= !FLAG_V2;
        }
        if was != self.v2() {
            self.jit_valid = false;
        }
    }

    /// Fill the scratchpad from the 64-byte seed using AesGenerator1R.
    /// Like the reference `fillAes1Rx4`, the final generator state is written
    /// back into `seed`.
    pub fn init_scratchpad(&mut self, seed: &mut [u8; 64]) {
        let mut state: [Block; 4] = [
            Block(seed[0..16].try_into().unwrap()),
            Block(seed[16..32].try_into().unwrap()),
            Block(seed[32..48].try_into().unwrap()),
            Block(seed[48..64].try_into().unwrap()),
        ];
        fill_aes_1r_x4(&mut state, &mut self.scratchpad);
        for i in 0..4 {
            seed[i * 16..i * 16 + 16].copy_from_slice(&state[i].0);
        }
    }

    /// Generate program from the current temp_hash and initialize registers/config.
    pub(crate) fn generate_and_init(&mut self) {
        let prog = Program::from_seed(&self.temp_hash, self.v2());
        let e = &prog.entropy;
        for i in 0..4 {
            self.reg.a[i].lo = bits_to_f64(get_small_positive_float_bits(e[2 * i]));
            self.reg.a[i].hi = bits_to_f64(get_small_positive_float_bits(e[2 * i + 1]));
        }
        self.ma = (e[8] & CACHE_LINE_ALIGN_MASK) as u32;
        self.mx = e[10] as u32;
        self.config = config_from_entropy(e);
        self.dataset_offset = (e[13] % (DATASET_EXTRA_ITEMS + 1)) * ITEM_SIZE as u64;
        self.ops = decode(&prog);
        self.program = Some(prog);
        self.jit_valid = false;
    }

    /// Run one VM program (the reference's `run(seed)`): generate + execute.
    pub fn run(&mut self, memory: &Memory, hash: &[u8; 64]) {
        self.temp_hash = *hash;
        self.generate_and_init();
        if !self.disable_jit && self.execute_jit(memory) {
            return;
        }
        self.execute(memory);
    }

    /// Run the program through the x86-64 JIT. Returns false if the JIT is
    /// unavailable (unsupported platform, compile failure, or a light-mode
    /// cache without a compiled item function).
    pub(crate) fn execute_jit(&mut self, memory: &Memory) -> bool {
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = memory;
            return false;
        }
        #[cfg(target_arch = "x86_64")]
        {
            use crate::jit_vm::*;
            let (dataset, item_fn, is_light) = match memory {
                Memory::Full(ds) => (ds.memory.as_ptr() as *const u8, 0usize, 0u32),
                Memory::Light(cache) => match &cache.item_jit {
                    Some(j) => (cache.memory.as_ptr() as *const u8, j.as_ptr() as usize, 1u32),
                    None => return false,
                },
            };
            // Reuse one mapping per VM: one mmap for the whole life of the VM,
            // one RW->RX flip per run instead of a fresh mmap/mprotect/munmap.
            let v2 = self.v2();
            let needed = self.ops.len() * 120 + 32 * 1024;
            if self.jit_buf.as_ref().map_or(true, |b| b.len() < needed) {
                self.jit_buf = crate::jit::JitCode::new(needed);
            }
            let mut buf = match self.jit_buf.take() {
                Some(b) => b,
                None => return false,
            };
            if !self.jit_valid {
                let ok = buf.make_writable()
                    && crate::jit_vm::compile_vm_into(&self.ops, &self.config, v2, is_light != 0, &mut buf)
                    && buf.make_executable();
                if !ok {
                    // keep the (possibly writable) buffer around so the next call can retry
                    let _ = buf.make_executable();
                    self.jit_buf = Some(buf);
                    self.jit_valid = false;
                    return false;
                }
                self.jit_valid = true;
            }
            let code_ptr = buf.as_ptr();
            self.jit_buf = Some(buf);
            let mut ctx = VmCtx {
                r: [0u64; 8],
                f: [[0u64; 2]; 4],
                e: [[0u64; 2]; 4],
                a: [[0u64; 2]; 4],
                e_mask: [self.config.e_mask[0], self.config.e_mask[1]],
                ma: self.ma,
                mx: self.mx,
                dataset_offset: self.dataset_offset,
                scratchpad: self.scratchpad.as_mut_ptr(),
                dataset,
                item_fn,
                is_light,
                ic: 0,
                sp_addr0: self.mx as u64,
                sp_addr1: self.ma as u64,
                read_reg: [
                    self.config.read_reg[0] as u32,
                    self.config.read_reg[1] as u32,
                    self.config.read_reg[2] as u32,
                    self.config.read_reg[3] as u32,
                ],
                v2: if v2 { 1 } else { 0 },
            };
            for i in 0..4 {
                ctx.a[i][0] = self.reg.a[i].lo.to_bits();
                ctx.a[i][1] = self.reg.a[i].hi.to_bits();
            }
            // Like the interpreter, CFROUND's rounding mode persists into the next
            // run() (calculate_hash resets it once per hash).
            let f: extern "C" fn(*mut VmCtx) = unsafe { std::mem::transmute(code_ptr) };
            f(&mut ctx as *mut VmCtx);
            self.reg.r = ctx.r;
            for i in 0..4 {
                self.reg.f[i].lo = f64::from_bits(ctx.f[i][0]);
                self.reg.f[i].hi = f64::from_bits(ctx.f[i][1]);
                self.reg.e[i].lo = f64::from_bits(ctx.e[i][0]);
                self.reg.e[i].hi = f64::from_bits(ctx.e[i][1]);
                self.reg.a[i].lo = f64::from_bits(ctx.a[i][0]);
                self.reg.a[i].hi = f64::from_bits(ctx.a[i][1]);
            }
            self.ma = ctx.ma;
            self.mx = ctx.mx;
            true
        }
    }

    pub(crate) fn execute(&mut self, memory: &Memory) {
        // The reference builds a fresh NativeRegisterFile per run(): integer and
        // float registers start at zero, only the group-A registers carry over
        // from `reg.a` (set by generate_and_init).
        self.reg.r = [0u64; REGISTERS_COUNT];
        self.reg.f = [VecF64 { lo: 0.0, hi: 0.0 }; REGISTER_COUNT_FLT];
        self.reg.e = [VecF64 { lo: 0.0, hi: 0.0 }; REGISTER_COUNT_FLT];
        let reg = &mut self.reg;
        let config = &self.config;
        let ops = &self.ops;
        let sp = &mut self.scratchpad;
        let v2 = self.vm_flags & FLAG_V2 != 0;
        let mut ma = self.ma;
        let mut mx = self.mx;
        let dataset_offset = self.dataset_offset;

        let mut sp_addr0 = mx as u64;
        let mut sp_addr1 = ma as u64;

        for _ic in 0..self.iterations {
            let sp_mix = reg.r[config.read_reg[0]] ^ reg.r[config.read_reg[1]];
            sp_addr0 ^= sp_mix;
            sp_addr0 &= SCRATCHPAD_L3_MASK64;
            sp_addr1 ^= sp_mix >> 32;
            sp_addr1 &= SCRATCHPAD_L3_MASK64;

            // r0..r7 ^= scratchpad[sp_addr0 .. +64]
            {
                let line = &sp[sp_addr0 as usize..sp_addr0 as usize + 64];
                for i in 0..8 {
                    let v = u64::from_le_bytes(line[i * 8..i * 8 + 8].try_into().unwrap());
                    reg.r[i] ^= v;
                }
            }
            // f0..f3 = cvt(scratchpad[sp_addr1 + 0..32])
            // e0..e3 = mask(cvt(scratchpad[sp_addr1 + 32..64]))
            {
                let line = &sp[sp_addr1 as usize..sp_addr1 as usize + 64];
                for i in 0..4 {
                    let raw: [u8; 8] = line[i * 8..i * 8 + 8].try_into().unwrap();
                    reg.f[i] = cvt_packed_int_f128(raw);
                }
                for i in 0..4 {
                    let raw: [u8; 8] = line[32 + i * 8..32 + i * 8 + 8].try_into().unwrap();
                    let mut v = cvt_packed_int_f128(raw);
                    // eMask[0] is the low lane, eMask[1] the high lane (for every E register)
                    let apply = |x: u64, m: u64| -> f64 {
                        bits_to_f64((x & DYNAMIC_MANTISSA_MASK) | m)
                    };
                    v.lo = apply(f64_to_bits(v.lo), config.e_mask[0]);
                    v.hi = apply(f64_to_bits(v.hi), config.e_mask[1]);
                    reg.e[i] = v;
                }
            }

            // ---- instruction loop ----
            exec_ops(reg, sp, ops, v2, config);

            // ---- end of iteration ----
            // The dataset item for this iteration is at the *current* ma.
            let read_ptr = dataset_offset + (ma as u64 & CACHE_LINE_ALIGN_MASK);

            // Prefetch the line the next iteration (v1) or two iterations later (v2) will read.
            if v2 {
                ma ^= (reg.r[config.read_reg[2]] ^ reg.r[config.read_reg[3]]) as u32;
                memory.prefetch(dataset_offset + (ma as u64 & CACHE_LINE_ALIGN_MASK));
            } else {
                mx ^= (reg.r[config.read_reg[2]] ^ reg.r[config.read_reg[3]]) as u32;
                memory.prefetch(dataset_offset + (mx as u64 & CACHE_LINE_ALIGN_MASK));
            }

            // Dataset read at read_ptr; xor into r0..r7
            memory.dataset_read(read_ptr, &mut reg.r);

            std::mem::swap(&mut mx, &mut ma);

            // store r0..r7 at sp_addr1
            {
                let line = &mut sp[sp_addr1 as usize..sp_addr1 as usize + 64];
                for i in 0..8 {
                    line[i * 8..i * 8 + 8].copy_from_slice(&reg.r[i].to_le_bytes());
                }
            }

            // mix F with E
            if v2 {
                let mut ekey = [Block::default(); 4];
                let mut freg = [Block::default(); 4];
                for i in 0..4 {
                    ekey[i] = Block::from_u64s(reg.e[i].lo.to_bits(), reg.e[i].hi.to_bits());
                    freg[i] = Block::from_u64s(reg.f[i].lo.to_bits(), reg.f[i].hi.to_bits());
                }
                for i in 0..4 {
                    freg[0] = crate::aes::aesenc(freg[0], ekey[i]);
                    freg[1] = crate::aes::aesdec(freg[1], ekey[i]);
                    freg[2] = crate::aes::aesenc(freg[2], ekey[i]);
                    freg[3] = crate::aes::aesdec(freg[3], ekey[i]);
                }
                for i in 0..4 {
                    let (lo, hi) = freg[i].to_u64s();
                    reg.f[i].lo = bits_to_f64(lo);
                    reg.f[i].hi = bits_to_f64(hi);
                }
            } else {
                for i in 0..4 {
                    reg.f[i].lo = bits_to_f64(f64_to_bits(reg.f[i].lo) ^ f64_to_bits(reg.e[i].lo));
                    reg.f[i].hi = bits_to_f64(f64_to_bits(reg.f[i].hi) ^ f64_to_bits(reg.e[i].hi));
                }
            }

            // store f0..f3 at sp_addr0
            {
                let line = &mut sp[sp_addr0 as usize..sp_addr0 as usize + 64];
                for i in 0..4 {
                    line[i * 16..i * 16 + 8].copy_from_slice(&reg.f[i].lo.to_bits().to_le_bytes());
                    line[i * 16 + 8..i * 16 + 16].copy_from_slice(&reg.f[i].hi.to_bits().to_le_bytes());
                }
            }

            sp_addr0 = 0;
            sp_addr1 = 0;
        }

        self.ma = ma;
        self.mx = mx;
    }

    /// Final result: AesHash1R(scratchpad) into a[0..4], then Blake2b-256(register file).
    pub fn get_final_result(&mut self, memory: &Memory) -> [u8; 32] {
        let _ = memory;
        let mut hash = [0u8; 64];
        hash_aes_1r_x4(&self.scratchpad, &mut hash);
        for i in 0..4 {
            self.reg.a[i].lo = bits_to_f64(u64::from_le_bytes(hash[i * 16..i * 16 + 8].try_into().unwrap()));
            self.reg.a[i].hi = bits_to_f64(u64::from_le_bytes(hash[i * 16 + 8..i * 16 + 16].try_into().unwrap()));
        }
        let mut out = [0u8; 32];
        crate::blake2b::blake2b(&mut out, self.reg.as_bytes());
        out
    }
}

/// Full RandomX hash (single input): the reference `randomx_calculate_hash`.
pub fn calculate_hash(vm: &mut Vm, memory: &Memory, input: &[u8]) -> [u8; 32] {
    let mut temp_hash = crate::blake2b::blake2b_512(input);
    vm.init_scratchpad(&mut temp_hash);
    #[cfg(target_arch = "x86_64")]
    let saved_mxcsr = get_mxcsr();
    #[cfg(target_arch = "x86_64")]
    set_mxcsr(MXCSR_DEFAULT);
    for _ in 0..PROGRAM_COUNT - 1 {
        vm.run(memory, &temp_hash);
        temp_hash = crate::blake2b::blake2b_512(vm.reg.as_bytes());
    }
    vm.run(memory, &temp_hash);
    let out = vm.get_final_result(memory);
    #[cfg(target_arch = "x86_64")]
    set_mxcsr(saved_mxcsr);
    out
}

/// Batched hashing, mirroring `randomx_calculate_hash_first`.
/// Starts the scratchpad for `input` and saves the hash state in `vm`.
pub fn calculate_hash_first(vm: &mut Vm, input: &[u8]) {
    let mut temp_hash = crate::blake2b::blake2b_512(input);
    vm.init_scratchpad(&mut temp_hash);
    vm.temp_hash = temp_hash;
}

/// Batched hashing, mirroring `randomx_calculate_hash_next`.
/// Finishes the hash started by `first`/`next`, writes it into `out`, and starts
/// the next hash for `next_input` while refilling the scratchpad.
pub fn calculate_hash_next(vm: &mut Vm, memory: &Memory, next_input: &[u8], out: &mut [u8; 32]) {
    #[cfg(target_arch = "x86_64")]
    let saved_mxcsr = get_mxcsr();
    #[cfg(target_arch = "x86_64")]
    set_mxcsr(MXCSR_DEFAULT);
    let mut temp_hash = vm.temp_hash;
    for _ in 0..PROGRAM_COUNT - 1 {
        vm.run(memory, &temp_hash);
        temp_hash = crate::blake2b::blake2b_512(vm.reg.as_bytes());
    }
    vm.run(memory, &temp_hash);
    // Finish the hash and start the next one in the same pass: the next input's
    // Blake2b becomes the fill state, and hashAndFill writes a 64-byte hash into
    // the A registers before the final 32-byte Blake2b over the register file.
    let next_hash = crate::blake2b::blake2b_512(next_input);
    let mut state: [Block; 4] = [
        Block(next_hash[0..16].try_into().unwrap()),
        Block(next_hash[16..32].try_into().unwrap()),
        Block(next_hash[32..48].try_into().unwrap()),
        Block(next_hash[48..64].try_into().unwrap()),
    ];
    let mut scratch_hash = [0u8; 64];
    crate::program::hash_and_fill_aes_1r_x4(&mut vm.scratchpad, &mut scratch_hash, &mut state);
    for i in 0..4 {
        vm.reg.a[i].lo = bits_to_f64(u64::from_le_bytes(scratch_hash[i * 16..i * 16 + 8].try_into().unwrap()));
        vm.reg.a[i].hi = bits_to_f64(u64::from_le_bytes(scratch_hash[i * 16 + 8..i * 16 + 16].try_into().unwrap()));
    }
    crate::blake2b::blake2b(out, vm.reg.as_bytes());
    let mut next_seed = [0u8; 64];
    for i in 0..4 {
        next_seed[i * 16..i * 16 + 16].copy_from_slice(&state[i].0);
    }
    vm.temp_hash = next_seed;
    #[cfg(target_arch = "x86_64")]
    set_mxcsr(saved_mxcsr);
}

/// Batched hashing, mirroring `randomx_calculate_hash_last`.
/// Finishes the hash started by `first`/`next` and writes it into `out`.
pub fn calculate_hash_last(vm: &mut Vm, memory: &Memory, out: &mut [u8; 32]) {
    #[cfg(target_arch = "x86_64")]
    let saved_mxcsr = get_mxcsr();
    #[cfg(target_arch = "x86_64")]
    set_mxcsr(MXCSR_DEFAULT);
    let mut temp_hash = vm.temp_hash;
    for _ in 0..PROGRAM_COUNT - 1 {
        vm.run(memory, &temp_hash);
        temp_hash = crate::blake2b::blake2b_512(vm.reg.as_bytes());
    }
    vm.run(memory, &temp_hash);
    let final_hash = vm.get_final_result(memory);
    out.copy_from_slice(&final_hash);
    #[cfg(target_arch = "x86_64")]
    set_mxcsr(saved_mxcsr);
}

/// Commitment = Blake2b-256(input || hash).
pub fn calculate_commitment(input: &[u8], hash: &[u8; 32]) -> [u8; 32] {
    let mut st = crate::blake2b::Blake2bState::new(32);
    st.update(input);
    st.update(hash);
    let full = st.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&full[..32]);
    out
}

pub type SharedCache = std::sync::Arc<Cache>;
pub type SharedDataset = std::sync::Arc<Dataset>;






#[cfg(test)]
mod rounding_tests {
    use super::*;

    /// Reference tests.cpp FADD_R rounding-mode vectors: the same operands
    /// added under RoundToNearest / RoundDown / RoundUp / RoundToZero.
    #[test]
    fn fadd_r_rounding_modes() {
        let cases: [(u32, [u8; 16]); 4] = [
            (0x0000, [0xb9, 0x32, 0xe0, 0x48, 0xa7, 0x30, 0xce, 0xc1, 0xfe, 0xa6, 0xea, 0x63, 0x3b, 0xcc, 0x2d, 0x40]),
            (0x2000, [0xb9, 0x32, 0xe0, 0x48, 0xa7, 0x30, 0xce, 0xc1, 0xfd, 0xa6, 0xea, 0x63, 0x3b, 0xcc, 0x2d, 0x40]),
            (0x4000, [0xb8, 0x32, 0xe0, 0x48, 0xa7, 0x30, 0xce, 0xc1, 0xfe, 0xa6, 0xea, 0x63, 0x3b, 0xcc, 0x2d, 0x40]),
            (0x6000, [0xb8, 0x32, 0xe0, 0x48, 0xa7, 0x30, 0xce, 0xc1, 0xfd, 0xa6, 0xea, 0x63, 0x3b, 0xcc, 0x2d, 0x40]),
        ];
        let ops = [Op::FAddR { dst: 0, src: 1 }];
        let config = ProgramConfig { e_mask: [0, 0], read_reg: [0, 2, 4, 6] };
        let mut sp = vec![0u8; 64];
        for (rc, expect) in cases {
            #[cfg(target_arch = "x86_64")]
            let saved = get_mxcsr();
            #[cfg(target_arch = "x86_64")]
            set_mxcsr((MXCSR_DEFAULT & !0x6000) | rc);
            let mut reg = RegisterFile::default();
            reg.f[0] = VecF64 {
                lo: f64::from_bits(0xc1ce30b3c4223576),
                hi: f64::from_bits(0x3ffd2c97cc4ef015),
            };
            reg.a[1] = VecF64 {
                lo: f64::from_bits(0x40b8f684057a59e1),
                hi: f64::from_bits(0x402a26a86a60c8fb),
            };
            exec_ops(&mut reg, &mut sp, &ops, false, &config);
            #[cfg(target_arch = "x86_64")]
            set_mxcsr(saved);
            let mut got = [0u8; 16];
            got[..8].copy_from_slice(&reg.f[0].lo.to_bits().to_le_bytes());
            got[8..].copy_from_slice(&reg.f[0].hi.to_bits().to_le_bytes());
            assert_eq!(got, expect, "rounding control 0x{:04x}", rc);
        }
    }

    #[test]
    fn isub_r_and_imul_r_execute_vectors() {
        // tests.cpp: ISUB_R wraps at 32 bits into the upper half.
        let config = ProgramConfig { e_mask: [0, 0], read_reg: [0, 2, 4, 6] };
        let mut sp = vec![0u8; 64];
        let mut reg = RegisterFile::default();
        reg.r[3] = 1;
        reg.r[4] = 0xFFFFFFFF;
        exec_ops(&mut reg, &mut sp, &[Op::ISubR { dst: 3, src: 4, imm: 0, imm_src: false }], false, &config);
        assert_eq!(reg.r[3], 0xFFFFFFFF00000002);

        // IMUL_R execute
        let mut reg = RegisterFile::default();
        reg.r[3] = 0xBC550E96BA88A72B;
        reg.r[4] = 0xF5391FA9F18D6273;
        exec_ops(&mut reg, &mut sp, &[Op::IMulR { dst: 3, src: 4, imm: 0, imm_src: false }], false, &config);
        assert_eq!(reg.r[3], 0x28723424A9108E51);

        // IMUL_R with immediate: 1 * sign_extend(3234567890) == 0xffffffffc0cb96d2
        let mut reg = RegisterFile::default();
        reg.r[3] = 1;
        exec_ops(&mut reg, &mut sp, &[Op::IMulR { dst: 3, src: 3, imm: 0xffffffffc0cb96d2, imm_src: true }], false, &config);
        assert_eq!(reg.r[3], 0xffffffffc0cb96d2);

        // ISUB_R with immediate: 0 - imm64 == ~imm64 + 1 == 0x3f34692e
        let mut reg = RegisterFile::default();
        reg.r[3] = 0;
        exec_ops(&mut reg, &mut sp, &[Op::ISubR { dst: 3, src: 3, imm: 0xffffffffc0cb96d2, imm_src: true }], false, &config);
        assert_eq!(reg.r[3], 0x3f34692e);

        // IADD_RS overflow: 0x8000... + (0x1000... << 3) == 0
        let mut reg = RegisterFile::default();
        reg.r[3] = 0x8000000000000000;
        reg.r[4] = 0x1000000000000000;
        exec_ops(&mut reg, &mut sp, &[Op::IAddRS { dst: 3, src: 4, shift: 3, imm: 0 }], false, &config);
        assert_eq!(reg.r[3], 0);
    }
}
