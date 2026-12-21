//! RandomX programs: the 64-byte PRNG stream → instruction buffer + configuration.

use crate::aes::{aesdec, aesenc, Block};
use crate::superscalar::mulh;

pub const PROGRAM_SIZE_V1: usize = 256;
pub const PROGRAM_SIZE_V2: usize = 384;
pub const PROGRAM_MAX_SIZE: usize = 384;
pub const PROGRAM_ITERATIONS: u32 = 2048;
pub const PROGRAM_COUNT: usize = 8;

pub const SCRATCHPAD_L3_SIZE: usize = 2_097_152;
pub const SCRATCHPAD_L2_SIZE: usize = 262_144;
pub const SCRATCHPAD_L1_SIZE: usize = 16_384;

pub const SCRATCHPAD_L1_MASK: u64 = ((SCRATCHPAD_L1_SIZE / 8) - 1) as u64 * 8;
pub const SCRATCHPAD_L2_MASK: u64 = ((SCRATCHPAD_L2_SIZE / 8) - 1) as u64 * 8;
pub const SCRATCHPAD_L3_MASK: u64 = ((SCRATCHPAD_L3_SIZE / 8) - 1) as u64 * 8;
pub const SCRATCHPAD_L3_MASK64: u64 = ((SCRATCHPAD_L3_SIZE / 64) - 1) as u64 * 64;

pub const DATASET_BASE_SIZE: u64 = 2_147_483_648;
pub const DATASET_EXTRA_SIZE: u64 = 33_554_368;
pub const DATASET_EXTRA_ITEMS: u64 = DATASET_EXTRA_SIZE / 64;
pub const CACHE_LINE_ALIGN_MASK: u64 = (DATASET_BASE_SIZE - 1) & !63;

pub const JUMP_BITS: u32 = 8;
pub const JUMP_OFFSET: u32 = 8;
pub const CONDITION_MASK: u64 = (1 << JUMP_BITS) - 1;
pub const STORE_L3_CONDITION: u8 = 14;

pub const REGISTERS_COUNT: usize = 8;
pub const REGISTER_COUNT_FLT: usize = 4;
pub const REGISTER_NEEDS_DISPLACEMENT: usize = 5;

pub const MANTISSA_MASK: u64 = (1u64 << 52) - 1;
pub const EXPONENT_MASK: u64 = (1u64 << 11) - 1;
pub const EXPONENT_BIAS: u64 = 1023;
pub const CONST_EXPONENT_BITS: u64 = 0x300;
pub const DYNAMIC_MANTISSA_MASK: u64 = (1u64 << (52 + 4)) - 1;

/// A decoded VM instruction. Same 8-byte layout as the reference `Instruction`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Instruction {
    pub opcode: u8,
    pub dst: u8,
    pub src: u8,
    pub mod_: u8,
    pub imm32: u32,
}

impl Instruction {
    #[inline]
    pub fn from_word(w: u64) -> Self {
        Instruction {
            opcode: (w & 0xff) as u8,
            dst: ((w >> 8) & 0xff) as u8,
            src: ((w >> 16) & 0xff) as u8,
            mod_: ((w >> 24) & 0xff) as u8,
            imm32: (w >> 32) as u32,
        }
    }
    #[inline]
    pub fn imm(&self) -> i64 {
        self.imm32 as i32 as i64
    }
    #[inline]
    pub fn mod_mem(&self) -> u8 {
        self.mod_ & 3
    }
    #[inline]
    pub fn mod_shift(&self) -> u8 {
        (self.mod_ >> 2) & 3
    }
    #[inline]
    pub fn mod_cond(&self) -> u8 {
        self.mod_ >> 4
    }
}

/// Opcode ceilings (cumulative frequencies using default weights in configuration.h).
pub mod ceil {
    pub const IADD_RS: u16 = 16;
    pub const IADD_M: u16 = 16 + 7;
    pub const ISUB_R: u16 = 23 + 16;
    pub const ISUB_M: u16 = 39 + 7;
    pub const IMUL_R: u16 = 46 + 16;
    pub const IMUL_M: u16 = 62 + 4;
    pub const IMULH_R: u16 = 66 + 4;
    pub const IMULH_M: u16 = 70 + 1;
    pub const ISMULH_R: u16 = 71 + 4;
    pub const ISMULH_M: u16 = 75 + 1;
    pub const IMUL_RCP: u16 = 76 + 8;
    pub const INEG_R: u16 = 84 + 2;
    pub const IXOR_R: u16 = 86 + 15;
    pub const IXOR_M: u16 = 101 + 5;
    pub const IROR_R: u16 = 106 + 8;
    pub const IROL_R: u16 = 114 + 2;
    pub const ISWAP_R: u16 = 116 + 4;
    pub const FSWAP_R: u16 = 120 + 4;
    pub const FADD_R: u16 = 124 + 16;
    pub const FADD_M: u16 = 140 + 5;
    pub const FSUB_R: u16 = 145 + 16;
    pub const FSUB_M: u16 = 161 + 5;
    pub const FSCAL_R: u16 = 166 + 6;
    pub const FMUL_R: u16 = 172 + 32;
    pub const FDIV_M: u16 = 204 + 4;
    pub const FSQRT_R: u16 = 208 + 6;
    pub const CBRANCH: u16 = 214 + 25;
    pub const CFROUND: u16 = 239 + 1;
    pub const ISTORE: u16 = 240 + 16;
    pub const NOP: u16 = 256;
}

/// Program configuration (initial values derived from the 128-byte config part).
#[derive(Clone, Copy, Debug)]
pub struct ProgramConfig {
    pub e_mask: [u64; 2],
    pub read_reg: [usize; 4],
}

/// The generated program buffer (as raw bytes from fillAes4Rx4) plus decoded instructions.
pub struct Program {
    pub entropy: [u64; 16],
    pub instructions: [Instruction; PROGRAM_MAX_SIZE],
    pub size: usize,
}

impl Program {
    pub fn from_seed(seed: &[u8; 64], v2: bool) -> Self {
        // fillAes4Rx4 over the concatenation of entropy + instructions; the reference
        // fills the whole 64-byte-aligned Program struct (entropy[16] + instructions[384]),
        // so we generate the full stream and take what we need. The stream is a pure
        // PRNG (no feedback from the output), so generating slightly more than needed
        // gives identical bytes.
        let size = if v2 { PROGRAM_SIZE_V2 } else { PROGRAM_SIZE_V1 };
        let out_bytes = (16 + size) * 8;
        let mut raw = vec![0u8; (out_bytes + 63) / 64 * 64];
        let state: [Block; 4] = [
            Block(seed[0..16].try_into().unwrap()),
            Block(seed[16..32].try_into().unwrap()),
            Block(seed[32..48].try_into().unwrap()),
            Block(seed[48..64].try_into().unwrap()),
        ];
        fill_aes_4r_x4(&state, &mut raw);
        let mut entropy = [0u64; 16];
        for i in 0..16 {
            entropy[i] = u64::from_le_bytes(raw[i * 8..i * 8 + 8].try_into().unwrap());
        }
        let mut instructions = [Instruction::default(); PROGRAM_MAX_SIZE];
        for i in 0..size {
            let w = u64::from_le_bytes(raw[(16 + i) * 8..(16 + i) * 8 + 8].try_into().unwrap());
            instructions[i] = Instruction::from_word(w);
        }
        Program { entropy, instructions, size }
    }
}

// ---------------------------------------------------------------------------
// AES PRNGs
// ---------------------------------------------------------------------------

pub const AES_GEN_1R_KEYS: [Block; 4] = [
    Block([0x53, 0xa5, 0xac, 0x6d, 0x09, 0x66, 0x71, 0x62, 0x2b, 0x55, 0xb5, 0xdb, 0x17, 0x49, 0xf4, 0xb4]),
    Block([0x07, 0xaf, 0x7c, 0x6d, 0x0d, 0x71, 0x6a, 0x84, 0x78, 0xd3, 0x25, 0x17, 0x4e, 0xdc, 0xa1, 0x0d]),
    Block([0xf1, 0x62, 0x12, 0x3f, 0xc6, 0x7e, 0x94, 0x9f, 0x4f, 0x79, 0xc0, 0xf4, 0x45, 0xe3, 0x20, 0x3e]),
    Block([0x35, 0x81, 0xef, 0x6a, 0x7c, 0x31, 0xba, 0xb1, 0x88, 0x4c, 0x31, 0x16, 0x54, 0x91, 0x16, 0x49]),
];

pub const AES_GEN_4R_KEYS: [Block; 8] = [
    Block([0xdd, 0xaa, 0x21, 0x64, 0xdb, 0x3d, 0x83, 0xd1, 0x2b, 0x6d, 0x54, 0x2f, 0x3f, 0xd2, 0xe5, 0x99]),
    Block([0x50, 0x34, 0x0e, 0xb2, 0x55, 0x3f, 0x91, 0xb6, 0x53, 0x9d, 0xf7, 0x06, 0xe5, 0xcd, 0xdf, 0xa5]),
    Block([0x04, 0xd9, 0x3e, 0x5c, 0xaf, 0x7b, 0x5e, 0x51, 0x9f, 0x67, 0xa4, 0x0a, 0xbf, 0x02, 0x1c, 0x17]),
    Block([0x63, 0x37, 0x62, 0x85, 0x08, 0x5d, 0x8f, 0xe7, 0x85, 0x37, 0x67, 0xcd, 0x91, 0xd2, 0xde, 0xd8]),
    Block([0x73, 0x6f, 0x82, 0xb5, 0xa6, 0xa7, 0xd6, 0xe3, 0x6d, 0x8b, 0x51, 0x3d, 0xb4, 0xff, 0x9e, 0x22]),
    Block([0xf3, 0x6b, 0x56, 0xc7, 0xd9, 0xb3, 0x10, 0x9c, 0x4e, 0x4d, 0x02, 0xe9, 0xd2, 0xb7, 0x72, 0xb2]),
    Block([0xe7, 0xc9, 0x73, 0xf2, 0x8b, 0xa3, 0x65, 0xf7, 0x0a, 0x66, 0xa9, 0x2b, 0xa7, 0xef, 0x3b, 0xf6]),
    Block([0x09, 0xd6, 0x7c, 0x7a, 0xde, 0x39, 0x58, 0x91, 0xfd, 0xd1, 0x06, 0x0c, 0x2d, 0x76, 0xb0, 0xc0]),
];

pub const AES_HASH_1R_STATE: [Block; 4] = [
    Block([0x0d, 0x2c, 0xb5, 0x92, 0xde, 0x56, 0xa8, 0x9f, 0x47, 0xdb, 0x82, 0xcc, 0xad, 0x3a, 0x98, 0xd7]),
    Block([0x6e, 0x99, 0x8d, 0x33, 0x98, 0xb7, 0xc7, 0x15, 0x5a, 0x12, 0x9e, 0xf5, 0x57, 0x80, 0xe7, 0xac]),
    Block([0x17, 0x00, 0x77, 0x6a, 0xd0, 0xc7, 0x62, 0xae, 0x6b, 0x50, 0x79, 0x50, 0xe4, 0x7c, 0xa0, 0xe8]),
    Block([0x0c, 0x24, 0x0a, 0x63, 0x8d, 0x82, 0xad, 0x07, 0x05, 0x00, 0xa1, 0x79, 0x48, 0x49, 0x99, 0x7e]),
];

pub const AES_HASH_1R_XKEY: [Block; 2] = [
    Block([0x89, 0x83, 0xfa, 0xf6, 0x9f, 0x94, 0x24, 0x8b, 0xbf, 0x56, 0xdc, 0x90, 0x01, 0x02, 0x89, 0x06]),
    Block([0xd1, 0x63, 0xb2, 0x61, 0x3c, 0xe0, 0xf4, 0x51, 0xc6, 0x43, 0x10, 0xee, 0x9b, 0xf9, 0x18, 0xed]),
];


// ---------------------------------------------------------------------------
// Fast AES-NI paths: the generic Block-based loops above dispatch through
// `aesenc()` on every single round, which costs a OnceLock check + memory
// operands per AES op. These intrinsic versions keep state in XMM registers
// and are an order of magnitude faster for the 2 MiB scratchpad passes.
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
unsafe fn fill_aes_1r_hw(state: &mut [Block; 4], out: &mut [u8]) {
    use std::arch::x86_64::*;
    let k = &AES_GEN_1R_KEYS;
    let k0 = _mm_loadu_si128(k[0].0.as_ptr() as *const __m128i);
    let k1 = _mm_loadu_si128(k[1].0.as_ptr() as *const __m128i);
    let k2 = _mm_loadu_si128(k[2].0.as_ptr() as *const __m128i);
    let k3 = _mm_loadu_si128(k[3].0.as_ptr() as *const __m128i);
    let mut s0 = _mm_loadu_si128(state[0].0.as_ptr() as *const __m128i);
    let mut s1 = _mm_loadu_si128(state[1].0.as_ptr() as *const __m128i);
    let mut s2 = _mm_loadu_si128(state[2].0.as_ptr() as *const __m128i);
    let mut s3 = _mm_loadu_si128(state[3].0.as_ptr() as *const __m128i);
    let ptr = out.as_mut_ptr();
    let mut off = 0usize;
    while off < out.len() {
        s0 = _mm_aesdec_si128(s0, k0);
        s1 = _mm_aesenc_si128(s1, k1);
        s2 = _mm_aesdec_si128(s2, k2);
        s3 = _mm_aesenc_si128(s3, k3);
        let p = ptr.add(off);
        _mm_storeu_si128(p as *mut __m128i, s0);
        _mm_storeu_si128(p.add(16) as *mut __m128i, s1);
        _mm_storeu_si128(p.add(32) as *mut __m128i, s2);
        _mm_storeu_si128(p.add(48) as *mut __m128i, s3);
        off += 64;
    }
    _mm_storeu_si128(state[0].0.as_mut_ptr() as *mut __m128i, s0);
    _mm_storeu_si128(state[1].0.as_mut_ptr() as *mut __m128i, s1);
    _mm_storeu_si128(state[2].0.as_mut_ptr() as *mut __m128i, s2);
    _mm_storeu_si128(state[3].0.as_mut_ptr() as *mut __m128i, s3);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
unsafe fn fill_aes_4r_hw(state: &[Block; 4], out: &mut [u8]) {
    use std::arch::x86_64::*;
    let karr: Vec<__m128i> = AES_GEN_4R_KEYS
        .iter()
        .map(|b| _mm_loadu_si128(b.0.as_ptr() as *const __m128i))
        .collect();
    let mut s0 = _mm_loadu_si128(state[0].0.as_ptr() as *const __m128i);
    let mut s1 = _mm_loadu_si128(state[1].0.as_ptr() as *const __m128i);
    let mut s2 = _mm_loadu_si128(state[2].0.as_ptr() as *const __m128i);
    let mut s3 = _mm_loadu_si128(state[3].0.as_ptr() as *const __m128i);
    let ptr = out.as_mut_ptr();
    let mut off = 0usize;
    while off < out.len() {
        for i in 0..4 {
            s0 = _mm_aesdec_si128(s0, karr[i]);
            s1 = _mm_aesenc_si128(s1, karr[i]);
            s2 = _mm_aesdec_si128(s2, karr[4 + i]);
            s3 = _mm_aesenc_si128(s3, karr[4 + i]);
        }
        let p = ptr.add(off);
        _mm_storeu_si128(p as *mut __m128i, s0);
        _mm_storeu_si128(p.add(16) as *mut __m128i, s1);
        _mm_storeu_si128(p.add(32) as *mut __m128i, s2);
        _mm_storeu_si128(p.add(48) as *mut __m128i, s3);
        off += 64;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
unsafe fn hash_aes_1r_hw(input: &[u8], out: &mut [u8; 64]) {
    use std::arch::x86_64::*;
    let mut s0 = _mm_loadu_si128(AES_HASH_1R_STATE[0].0.as_ptr() as *const __m128i);
    let mut s1 = _mm_loadu_si128(AES_HASH_1R_STATE[1].0.as_ptr() as *const __m128i);
    let mut s2 = _mm_loadu_si128(AES_HASH_1R_STATE[2].0.as_ptr() as *const __m128i);
    let mut s3 = _mm_loadu_si128(AES_HASH_1R_STATE[3].0.as_ptr() as *const __m128i);
    let ptr = input.as_ptr();
    let mut off = 0usize;
    while off < input.len() {
        let p = ptr.add(off);
        s0 = _mm_aesenc_si128(s0, _mm_loadu_si128(p as *const __m128i));
        s1 = _mm_aesdec_si128(s1, _mm_loadu_si128(p.add(16) as *const __m128i));
        s2 = _mm_aesenc_si128(s2, _mm_loadu_si128(p.add(32) as *const __m128i));
        s3 = _mm_aesdec_si128(s3, _mm_loadu_si128(p.add(48) as *const __m128i));
        off += 64;
    }
    for xk in &AES_HASH_1R_XKEY {
        let k = _mm_loadu_si128(xk.0.as_ptr() as *const __m128i);
        s0 = _mm_aesenc_si128(s0, k);
        s1 = _mm_aesdec_si128(s1, k);
        s2 = _mm_aesenc_si128(s2, k);
        s3 = _mm_aesdec_si128(s3, k);
    }
    let o = out.as_mut_ptr();
    _mm_storeu_si128(o as *mut __m128i, s0);
    _mm_storeu_si128(o.add(16) as *mut __m128i, s1);
    _mm_storeu_si128(o.add(32) as *mut __m128i, s2);
    _mm_storeu_si128(o.add(48) as *mut __m128i, s3);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
unsafe fn hash_and_fill_1r_hw(scratchpad: &mut [u8], hash_out: &mut [u8; 64], fill_state: &mut [Block; 4]) {
    use std::arch::x86_64::*;
    let k = &AES_GEN_1R_KEYS;
    let k0 = _mm_loadu_si128(k[0].0.as_ptr() as *const __m128i);
    let k1 = _mm_loadu_si128(k[1].0.as_ptr() as *const __m128i);
    let k2 = _mm_loadu_si128(k[2].0.as_ptr() as *const __m128i);
    let k3 = _mm_loadu_si128(k[3].0.as_ptr() as *const __m128i);
    let mut hs0 = _mm_loadu_si128(AES_HASH_1R_STATE[0].0.as_ptr() as *const __m128i);
    let mut hs1 = _mm_loadu_si128(AES_HASH_1R_STATE[1].0.as_ptr() as *const __m128i);
    let mut hs2 = _mm_loadu_si128(AES_HASH_1R_STATE[2].0.as_ptr() as *const __m128i);
    let mut hs3 = _mm_loadu_si128(AES_HASH_1R_STATE[3].0.as_ptr() as *const __m128i);
    let mut fs0 = _mm_loadu_si128(fill_state[0].0.as_ptr() as *const __m128i);
    let mut fs1 = _mm_loadu_si128(fill_state[1].0.as_ptr() as *const __m128i);
    let mut fs2 = _mm_loadu_si128(fill_state[2].0.as_ptr() as *const __m128i);
    let mut fs3 = _mm_loadu_si128(fill_state[3].0.as_ptr() as *const __m128i);
    let ptr = scratchpad.as_mut_ptr();
    let mut off = 0usize;
    while off < scratchpad.len() {
        let p = ptr.add(off);
        hs0 = _mm_aesenc_si128(hs0, _mm_loadu_si128(p as *const __m128i));
        hs1 = _mm_aesdec_si128(hs1, _mm_loadu_si128(p.add(16) as *const __m128i));
        hs2 = _mm_aesenc_si128(hs2, _mm_loadu_si128(p.add(32) as *const __m128i));
        hs3 = _mm_aesdec_si128(hs3, _mm_loadu_si128(p.add(48) as *const __m128i));

        fs0 = _mm_aesdec_si128(fs0, k0);
        fs1 = _mm_aesenc_si128(fs1, k1);
        fs2 = _mm_aesdec_si128(fs2, k2);
        fs3 = _mm_aesenc_si128(fs3, k3);
        _mm_storeu_si128(p as *mut __m128i, fs0);
        _mm_storeu_si128(p.add(16) as *mut __m128i, fs1);
        _mm_storeu_si128(p.add(32) as *mut __m128i, fs2);
        _mm_storeu_si128(p.add(48) as *mut __m128i, fs3);
        off += 64;
    }
    _mm_storeu_si128(fill_state[0].0.as_mut_ptr() as *mut __m128i, fs0);
    _mm_storeu_si128(fill_state[1].0.as_mut_ptr() as *mut __m128i, fs1);
    _mm_storeu_si128(fill_state[2].0.as_mut_ptr() as *mut __m128i, fs2);
    _mm_storeu_si128(fill_state[3].0.as_mut_ptr() as *mut __m128i, fs3);
    for xk in &AES_HASH_1R_XKEY {
        let key = _mm_loadu_si128(xk.0.as_ptr() as *const __m128i);
        hs0 = _mm_aesenc_si128(hs0, key);
        hs1 = _mm_aesdec_si128(hs1, key);
        hs2 = _mm_aesenc_si128(hs2, key);
        hs3 = _mm_aesdec_si128(hs3, key);
    }
    let o = hash_out.as_mut_ptr();
    _mm_storeu_si128(o as *mut __m128i, hs0);
    _mm_storeu_si128(o.add(16) as *mut __m128i, hs1);
    _mm_storeu_si128(o.add(32) as *mut __m128i, hs2);
    _mm_storeu_si128(o.add(48) as *mut __m128i, hs3);
}

/// AesGenerator1R: fill `out` (multiple of 64 bytes) from `state`, updating `state`.
pub fn fill_aes_1r_x4(state: &mut [Block; 4], out: &mut [u8]) {
    assert_eq!(out.len() % 64, 0);
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::has_aes() {
        unsafe { fill_aes_1r_hw(state, out) };
        return;
    }
    let k = &AES_GEN_1R_KEYS;
    let mut s = *state;
    for chunk in out.chunks_exact_mut(64) {
        s[0] = aesdec(s[0], k[0]);
        s[1] = aesenc(s[1], k[1]);
        s[2] = aesdec(s[2], k[2]);
        s[3] = aesenc(s[3], k[3]);
        chunk[0..16].copy_from_slice(&s[0].0);
        chunk[16..32].copy_from_slice(&s[1].0);
        chunk[32..48].copy_from_slice(&s[2].0);
        chunk[48..64].copy_from_slice(&s[3].0);
    }
    *state = s;
}

/// AesGenerator4R: fill `out` (multiple of 64 bytes) from `state`.
pub fn fill_aes_4r_x4(state: &[Block; 4], out: &mut [u8]) {
    assert_eq!(out.len() % 64, 0);
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::has_aes() {
        unsafe { fill_aes_4r_hw(state, out) };
        return;
    }
    let k = &AES_GEN_4R_KEYS;
    let mut s = *state;
    for chunk in out.chunks_exact_mut(64) {
        for i in 0..4 {
            s[0] = aesdec(s[0], k[i]);
            s[1] = aesenc(s[1], k[i]);
            s[2] = aesdec(s[2], k[4 + i]);
            s[3] = aesenc(s[3], k[4 + i]);
        }
        chunk[0..16].copy_from_slice(&s[0].0);
        chunk[16..32].copy_from_slice(&s[1].0);
        chunk[32..48].copy_from_slice(&s[2].0);
        chunk[48..64].copy_from_slice(&s[3].0);
    }
}

/// AesHash1R: 512-bit fingerprint of `input` (multiple of 64 bytes).
pub fn hash_aes_1r_x4(input: &[u8], out: &mut [u8; 64]) {
    assert_eq!(input.len() % 64, 0);
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::has_aes() {
        unsafe { hash_aes_1r_hw(input, out) };
        return;
    }
    let mut s = AES_HASH_1R_STATE;
    for chunk in input.chunks_exact(64) {
        let k0 = Block(chunk[0..16].try_into().unwrap());
        let k1 = Block(chunk[16..32].try_into().unwrap());
        let k2 = Block(chunk[32..48].try_into().unwrap());
        let k3 = Block(chunk[48..64].try_into().unwrap());
        s[0] = aesenc(s[0], k0);
        s[1] = aesdec(s[1], k1);
        s[2] = aesenc(s[2], k2);
        s[3] = aesdec(s[3], k3);
    }
    for xk in &AES_HASH_1R_XKEY {
        s[0] = aesenc(s[0], *xk);
        s[1] = aesdec(s[1], *xk);
        s[2] = aesenc(s[2], *xk);
        s[3] = aesdec(s[3], *xk);
    }
    for i in 0..4 {
        out[i * 16..i * 16 + 16].copy_from_slice(&s[i].0);
    }
}

/// Combined hash + refill of the scratchpad (used by the batched hash API).
/// Hashes `scratchpad` into `hash_out` while refilling it with AesGenerator1R
/// from `fill_state`.
pub fn hash_and_fill_aes_1r_x4(scratchpad: &mut [u8], hash_out: &mut [u8; 64], fill_state: &mut [Block; 4]) {
    assert_eq!(scratchpad.len() % 64, 0);
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::has_aes() {
        unsafe { hash_and_fill_1r_hw(scratchpad, hash_out, fill_state) };
        return;
    }
    let mut hs = AES_HASH_1R_STATE;
    let k = &AES_GEN_1R_KEYS;
    let mut fs = *fill_state;
    // One logical pass over the scratchpad: hash each 64-byte chunk, then
    // overwrite it with the refilled stream (the reference splits the loop in
    // two only to keep its prefetch pointer in bounds).
    for chunk in scratchpad.chunks_exact_mut(64) {
        hs[0] = aesenc(hs[0], Block(chunk[0..16].try_into().unwrap()));
        hs[1] = aesdec(hs[1], Block(chunk[16..32].try_into().unwrap()));
        hs[2] = aesenc(hs[2], Block(chunk[32..48].try_into().unwrap()));
        hs[3] = aesdec(hs[3], Block(chunk[48..64].try_into().unwrap()));

        fs[0] = aesdec(fs[0], k[0]);
        fs[1] = aesenc(fs[1], k[1]);
        fs[2] = aesdec(fs[2], k[2]);
        fs[3] = aesenc(fs[3], k[3]);
        chunk[0..16].copy_from_slice(&fs[0].0);
        chunk[16..32].copy_from_slice(&fs[1].0);
        chunk[32..48].copy_from_slice(&fs[2].0);
        chunk[48..64].copy_from_slice(&fs[3].0);
    }
    *fill_state = fs;
    for xk in &AES_HASH_1R_XKEY {
        hs[0] = aesenc(hs[0], *xk);
        hs[1] = aesdec(hs[1], *xk);
        hs[2] = aesenc(hs[2], *xk);
        hs[3] = aesdec(hs[3], *xk);
    }
    for i in 0..4 {
        hash_out[i * 16..i * 16 + 16].copy_from_slice(&hs[i].0);
    }
}

// ---------------------------------------------------------------------------
// Register file and FP conversions
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VecF64 {
    pub lo: f64,
    pub hi: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct RegisterFile {
    pub r: [u64; REGISTERS_COUNT],
    pub f: [VecF64; REGISTER_COUNT_FLT],
    pub e: [VecF64; REGISTER_COUNT_FLT],
    pub a: [VecF64; REGISTER_COUNT_FLT],
}

impl RegisterFile {
    pub fn as_bytes(&self) -> &[u8; 256] {
        unsafe { &*(self as *const RegisterFile as *const [u8; 256]) }
    }
    pub fn as_bytes_mut(&mut self) -> &mut [u8; 256] {
        unsafe { &mut *(self as *mut RegisterFile as *mut [u8; 256]) }
    }
}

/// Convert the raw little-endian 8 bytes at `addr` into two doubles
/// (each 32-bit signed integer converted exactly to f64).
#[inline(always)]
pub fn cvt_packed_int_f128(raw: [u8; 8]) -> VecF64 {
    let lo = i32::from_le_bytes(raw[0..4].try_into().unwrap()) as f64;
    let hi = i32::from_le_bytes(raw[4..8].try_into().unwrap()) as f64;
    VecF64 { lo, hi }
}

#[inline(always)]
pub fn f64_to_bits(x: f64) -> u64 {
    x.to_bits()
}

#[inline(always)]
pub fn bits_to_f64(x: u64) -> f64 {
    f64::from_bits(x)
}

/// Group A register initialization: +1.fraction * 2^exponent, exponent 0..31.
#[inline]
pub fn get_small_positive_float_bits(entropy: u64) -> u64 {
    let mut exponent = entropy >> 59; // 0..31
    let mantissa = entropy & MANTISSA_MASK;
    exponent += EXPONENT_BIAS;
    exponent &= EXPONENT_MASK;
    exponent <<= 52;
    exponent | mantissa
}

/// Group E exponent mask: bits 4..7 of exponent from entropy bits 60..63,
/// bits 8..10 = 0b011.
#[inline]
pub fn get_float_mask(entropy: u64) -> u64 {
    let mask22 = (1u64 << 22) - 1;
    let mut exponent = CONST_EXPONENT_BITS; // 0x300 -> bits 8,9
    exponent |= (entropy >> 60) << 4; // dynamic exponent bits 4..7
    exponent <<= 52;
    (entropy & mask22) | exponent
}

/// Build ProgramConfig from the 16 entropy quadwords.
pub fn config_from_entropy(entropy: &[u64; 16]) -> ProgramConfig {
    let mut ar = entropy[12];
    let read_reg = [
        (ar & 1) as usize,
        {
            ar >>= 1;
            (2 + (ar & 1)) as usize
        },
        {
            ar >>= 1;
            (4 + (ar & 1)) as usize
        },
        {
            ar >>= 1;
            (6 + (ar & 1)) as usize
        },
    ];
    ProgramConfig {
        e_mask: [get_float_mask(entropy[14]), get_float_mask(entropy[15])],
        read_reg,
    }
}

fn _unused(_: u64) -> u64 {
    mulh(0, 0)
}
