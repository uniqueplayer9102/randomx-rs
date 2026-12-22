//! x86-64 JIT for the RandomX VM loop.
//!
//! One decoded program compiles into a native function that runs all 2048
//! iterations in machine code: r8..r15 hold the integer registers, xmm0..3 f,
//! xmm4..7 e, xmm8..11 a, xmm13 the E mantissa mask, xmm14 the E exponent mask
//! and xmm15 the FSCAL_R mask. The code mirrors `vm.rs::execute` instruction
//! for instruction (including the CBRANCH/CFROUND/division semantics).

use crate::jit::JitCode;
use crate::program::*;
use crate::program::ProgramConfig;
use crate::vm::{MemMask, Op};

/// Context handed to the generated loop. Layout is fixed (see the OFF_* consts).
#[repr(C)]
pub struct VmCtx {
    pub r: [u64; 8],         // 0
    pub f: [[u64; 2]; 4],    // 64
    pub e: [[u64; 2]; 4],    // 128
    pub a: [[u64; 2]; 4],    // 192
    pub e_mask: [u64; 2],    // 256  (and mask, or mask)
    pub ma: u32,             // 272
    pub mx: u32,             // 276
    pub dataset_offset: u64, // 280
    pub scratchpad: *mut u8, // 288
    pub dataset: *const u8,  // 296  full: dataset memory; light: cache memory
    pub item_fn: usize,      // 304  fn(u64, *mut [u64; 8], *const u64) or 0
    pub is_light: u32,       // 312
    pub ic: u32,             // 316
    pub sp_addr0: u64,       // 320
    pub sp_addr1: u64,       // 328
    pub read_reg: [u32; 4],  // 336
    pub v2: u32,             // 352
}

pub const OFF_R: i32 = 0;
pub const OFF_F: i32 = 64;
pub const OFF_E: i32 = 128;
pub const OFF_A: i32 = 192;
pub const OFF_EMASK: i32 = 256;
pub const OFF_MA: i32 = 272;
pub const OFF_MX: i32 = 276;
pub const OFF_DATASET_OFFSET: i32 = 280;
pub const OFF_SCRATCHPAD: i32 = 288;
pub const OFF_DATASET: i32 = 296;
pub const OFF_ITEM_FN: i32 = 304;
pub const OFF_IS_LIGHT: i32 = 312;
pub const OFF_IC: i32 = 316;
pub const OFF_SP0: i32 = 320;
pub const OFF_SP1: i32 = 328;
pub const OFF_READ: i32 = 336;
pub const OFF_V2: i32 = 352;

const REG_R: [u8; 8] = [8, 9, 10, 11, 12, 13, 14, 15];
const XMM_MANT: u8 = 13;
const XMM_EMASK: u8 = 14;
const XMM_SCALE: u8 = 15;
const XMM_TMP: u8 = 12;

const RAX: u8 = 0;
const RCX: u8 = 1;
const RDX: u8 = 2;
const RBX: u8 = 3;
const RSP: u8 = 4;
const RBP: u8 = 5;
const RSI: u8 = 6;
const RDI: u8 = 7;

// Scratch stack layout inside the 456-byte frame:
//   [rsp+0..4]    CFROUND ldmxcsr scratch
//   [rsp+64..128] dataset item temp [u64; 8]
const TMP_ITEM: i32 = 64;

// ---- encoders --------------------------------------------------------------

#[inline]
fn rex(w: bool, r: u8, x: u8, b: u8) -> u8 {
    0x40 | ((w as u8) << 3) | (((r >> 3) & 1) << 2) | (((x >> 3) & 1) << 1) | ((b >> 3) & 1)
}
#[inline]
fn rex_opt(w: bool, r: u8, x: u8, b: u8) -> Option<u8> {
    let v = rex(w, r, x, b);
    if v == 0x40 { None } else { Some(v) }
}
#[inline]
fn modrm_disp(c: &mut JitCode, reg_field: u8, base: u8, disp: i32) {
    let b = base & 7;
    let r = reg_field & 7;
    if b == 4 {
        c.emit8(0x80 | (r << 3) | 4);
        c.emit8(0x24);
        c.emit32(disp as u32);
    } else if disp == 0 && b != 5 {
        c.emit8((r << 3) | b);
    } else if disp >= -128 && disp <= 127 {
        c.emit8(0x40 | (r << 3) | b);
        c.emit8(disp as i8 as u8);
    } else {
        c.emit8(0x80 | (r << 3) | b);
        c.emit32(disp as u32);
    }
}
#[inline]
#[allow(dead_code)]
fn modrm_index(c: &mut JitCode, reg_field: u8, base: u8, index: u8) {
    c.emit8(((reg_field & 7) << 3) | 4);
    c.emit8(((index & 7) << 3) | (base & 7));
}

fn mov_rr(c: &mut JitCode, dst: u8, src: u8) {
    if let Some(r) = rex_opt(true, dst, 0, src) { c.emit8(r); }
    c.emit8(0x8b);
    c.emit8(0xc0 | ((dst & 7) << 3) | (src & 7));
}
fn mov_ri(c: &mut JitCode, dst: u8, imm: u64) {
    if imm <= u32::MAX as u64 {
        if dst >= 8 { c.emit8(0x41); }
        c.emit8(0xb8 + (dst & 7));
        c.emit32(imm as u32);
    } else {
        c.emit8(rex(true, 0, 0, dst));
        c.emit8(0xb8 + (dst & 7));
        c.emit64(imm);
    }
}
fn mov_rm(c: &mut JitCode, dst: u8, base: u8, disp: i32) {
    if let Some(r) = rex_opt(true, dst, 0, base) { c.emit8(r); }
    c.emit8(0x8b);
    modrm_disp(c, dst, base, disp);
}
fn mov_mr(c: &mut JitCode, base: u8, disp: i32, src: u8) {
    if let Some(r) = rex_opt(true, src, 0, base) { c.emit8(r); }
    c.emit8(0x89);
    modrm_disp(c, src, base, disp);
}
fn mov32_rm(c: &mut JitCode, dst: u8, base: u8, disp: i32) {
    if let Some(r) = rex_opt(false, dst, 0, base) { c.emit8(r); }
    c.emit8(0x8b);
    modrm_disp(c, dst, base, disp);
}
fn mov32_mr(c: &mut JitCode, base: u8, disp: i32, src: u8) {
    if let Some(r) = rex_opt(false, src, 0, base) { c.emit8(r); }
    c.emit8(0x89);
    modrm_disp(c, src, base, disp);
}
fn mov32_ri(c: &mut JitCode, dst: u8, imm: u32) {
    if dst >= 8 { c.emit8(0x41); }
    c.emit8(0xb8 + (dst & 7));
    c.emit32(imm);
}
fn xor_rr(c: &mut JitCode, dst: u8, src: u8) {
    if let Some(r) = rex_opt(true, dst, 0, src) { c.emit8(r); }
    c.emit8(0x33);
    c.emit8(0xc0 | ((dst & 7) << 3) | (src & 7));
}
fn xor32_rr(c: &mut JitCode, dst: u8, src: u8) {
    if let Some(r) = rex_opt(false, dst, 0, src) { c.emit8(r); }
    c.emit8(0x33);
    c.emit8(0xc0 | ((dst & 7) << 3) | (src & 7));
}
#[allow(dead_code)]
fn xor32_rr32(c: &mut JitCode, dst: u8, src: u8) { xor32_rr(c, dst, src); }
fn add_rr(c: &mut JitCode, dst: u8, src: u8) {
    if let Some(r) = rex_opt(true, dst, 0, src) { c.emit8(r); }
    c.emit8(0x03);
    c.emit8(0xc0 | ((dst & 7) << 3) | (src & 7));
}
fn sub_rr(c: &mut JitCode, dst: u8, src: u8) {
    if let Some(r) = rex_opt(true, dst, 0, src) { c.emit8(r); }
    c.emit8(0x2b);
    c.emit8(0xc0 | ((dst & 7) << 3) | (src & 7));
}
fn and_rr(c: &mut JitCode, dst: u8, src: u8) {
    if let Some(r) = rex_opt(true, dst, 0, src) { c.emit8(r); }
    c.emit8(0x23);
    c.emit8(0xc0 | ((dst & 7) << 3) | (src & 7));
}
#[allow(dead_code)]
fn or_rr(c: &mut JitCode, dst: u8, src: u8) {
    if let Some(r) = rex_opt(true, dst, 0, src) { c.emit8(r); }
    c.emit8(0x0b);
    c.emit8(0xc0 | ((dst & 7) << 3) | (src & 7));
}
fn imul_rr(c: &mut JitCode, dst: u8, src: u8) {
    if let Some(r) = rex_opt(true, dst, 0, src) { c.emit8(r); }
    c.emit(&[0x0f, 0xaf]);
    c.emit8(0xc0 | ((dst & 7) << 3) | (src & 7));
}
fn imul_ri(c: &mut JitCode, dst: u8, imm: i32) {
    c.emit8(rex(true, dst, 0, dst));
    c.emit8(0x69);
    c.emit8(0xc0 | ((dst & 7) << 3) | (dst & 7));
    c.emit32(imm as u32);
}
fn add_rm(c: &mut JitCode, dst: u8, base: u8, disp: i32) {
    if let Some(r) = rex_opt(true, dst, 0, base) { c.emit8(r); }
    c.emit8(0x03);
    modrm_disp(c, dst, base, disp);
}
fn sub_rm(c: &mut JitCode, dst: u8, base: u8, disp: i32) {
    if let Some(r) = rex_opt(true, dst, 0, base) { c.emit8(r); }
    c.emit8(0x2b);
    modrm_disp(c, dst, base, disp);
}
fn xor_rm(c: &mut JitCode, dst: u8, base: u8, disp: i32) {
    if let Some(r) = rex_opt(true, dst, 0, base) { c.emit8(r); }
    c.emit8(0x33);
    modrm_disp(c, dst, base, disp);
}
fn mov32_rr(c: &mut JitCode, dst: u8, src: u8) {
    if let Some(r) = rex_opt(false, dst, 0, src) { c.emit8(r); }
    c.emit8(0x8b);
    c.emit8(0xc0 | ((dst & 7) << 3) | (src & 7));
}
/// xor r64, [base + index + disp]  (index must not be rsp)
fn xor_rm_idx(c: &mut JitCode, dst: u8, base: u8, index: u8, disp: i32) {
    c.emit8(rex(true, dst, index, base));
    c.emit8(0x33);
    if disp == 0 && (base & 7) != 5 {
        c.emit8(((dst & 7) << 3) | 4);
        c.emit8(((index & 7) << 3) | (base & 7));
    } else if disp >= -128 && disp <= 127 {
        c.emit8(0x40 | ((dst & 7) << 3) | 4);
        c.emit8(((index & 7) << 3) | (base & 7));
        c.emit8(disp as i8 as u8);
    } else {
        c.emit8(0x80 | ((dst & 7) << 3) | 4);
        c.emit8(((index & 7) << 3) | (base & 7));
        c.emit32(disp as u32);
    }
}
fn imul_rm(c: &mut JitCode, dst: u8, base: u8, disp: i32) {
    if let Some(r) = rex_opt(true, dst, 0, base) { c.emit8(r); }
    c.emit(&[0x0f, 0xaf]);
    modrm_disp(c, dst, base, disp);
}
fn mul_r(c: &mut JitCode, src: u8) {
    c.emit8(rex(true, 0, 0, src));
    c.emit8(0xf7);
    c.emit8(0xe0 | (src & 7));
}
fn mul_m(c: &mut JitCode, base: u8, disp: i32) {
    c.emit8(rex(true, 0, 0, base));
    c.emit8(0xf7);
    modrm_disp(c, 4, base, disp);
}
fn imul_m1_r(c: &mut JitCode, src: u8) {
    c.emit8(rex(true, 0, 0, src));
    c.emit8(0xf7);
    c.emit8(0xe8 | (src & 7));
}
fn imul_m1_m(c: &mut JitCode, base: u8, disp: i32) {
    c.emit8(rex(true, 0, 0, base));
    c.emit8(0xf7);
    modrm_disp(c, 5, base, disp);
}
fn add_ri(c: &mut JitCode, dst: u8, imm: i32) {
    if imm >= -128 && imm <= 127 {
        if let Some(r) = rex_opt(true, 0, 0, dst) { c.emit8(r); }
        c.emit8(0x83);
        c.emit8(0xc0 | (dst & 7));
        c.emit8(imm as i8 as u8);
    } else {
        if let Some(r) = rex_opt(true, 0, 0, dst) { c.emit8(r); }
        c.emit8(0x81);
        c.emit8(0xc0 | (dst & 7));
        c.emit32(imm as u32);
    }
}
fn sub_ri(c: &mut JitCode, dst: u8, imm: i32) {
    if imm >= -128 && imm <= 127 {
        if let Some(r) = rex_opt(true, 0, 0, dst) { c.emit8(r); }
        c.emit8(0x83);
        c.emit8(0xe8 | (dst & 7));
        c.emit8(imm as i8 as u8);
    } else {
        if let Some(r) = rex_opt(true, 0, 0, dst) { c.emit8(r); }
        c.emit8(0x81);
        c.emit8(0xe8 | (dst & 7));
        c.emit32(imm as u32);
    }
}
fn xor_ri(c: &mut JitCode, dst: u8, imm: i32) {
    if imm >= -128 && imm <= 127 {
        if let Some(r) = rex_opt(true, 0, 0, dst) { c.emit8(r); }
        c.emit8(0x83);
        c.emit8(0xf0 | (dst & 7));
        c.emit8(imm as i8 as u8);
    } else {
        if let Some(r) = rex_opt(true, 0, 0, dst) { c.emit8(r); }
        c.emit8(0x81);
        c.emit8(0xf0 | (dst & 7));
        c.emit32(imm as u32);
    }
}
fn and_ri(c: &mut JitCode, dst: u8, imm: i32) {
    if imm >= -128 && imm <= 127 {
        if let Some(r) = rex_opt(true, 0, 0, dst) { c.emit8(r); }
        c.emit8(0x83);
        c.emit8(0xe0 | (dst & 7));
        c.emit8(imm as i8 as u8);
    } else {
        if let Some(r) = rex_opt(true, 0, 0, dst) { c.emit8(r); }
        c.emit8(0x81);
        c.emit8(0xe0 | (dst & 7));
        c.emit32(imm as u32);
    }
}
fn ror_i(c: &mut JitCode, dst: u8, imm: u8) {
    if let Some(r) = rex_opt(true, 0, 0, dst) { c.emit8(r); }
    c.emit8(0xc1);
    c.emit8(0xc8 | (dst & 7));
    c.emit8(imm & 63);
}
fn rol_i(c: &mut JitCode, dst: u8, imm: u8) {
    if let Some(r) = rex_opt(true, 0, 0, dst) { c.emit8(r); }
    c.emit8(0xc1);
    c.emit8(0xc0 | (dst & 7));
    c.emit8(imm & 63);
}
fn ror_cl(c: &mut JitCode, dst: u8) {
    if let Some(r) = rex_opt(true, 0, 0, dst) { c.emit8(r); }
    c.emit8(0xd3);
    c.emit8(0xc8 | (dst & 7));
}
fn rol_cl(c: &mut JitCode, dst: u8) {
    if let Some(r) = rex_opt(true, 0, 0, dst) { c.emit8(r); }
    c.emit8(0xd3);
    c.emit8(0xc0 | (dst & 7));
}
fn shl_i(c: &mut JitCode, dst: u8, imm: u8) {
    if imm == 0 { return; }
    if let Some(r) = rex_opt(true, 0, 0, dst) { c.emit8(r); }
    c.emit8(0xc1);
    c.emit8(0xe0 | (dst & 7));
    c.emit8(imm & 63);
}
fn shr_i(c: &mut JitCode, dst: u8, imm: u8) {
    if imm == 0 { return; }
    if let Some(r) = rex_opt(true, 0, 0, dst) { c.emit8(r); }
    c.emit8(0xc1);
    c.emit8(0xe8 | (dst & 7));
    c.emit8(imm & 63);
}
fn neg_r(c: &mut JitCode, dst: u8) {
    if let Some(r) = rex_opt(true, 0, 0, dst) { c.emit8(r); }
    c.emit8(0xf7);
    c.emit8(0xd8 | (dst & 7));
}
fn lea_sib(c: &mut JitCode, dst: u8, base: u8, index: u8, scale: u8, disp: i32) {
    c.emit8(rex(true, dst, index, base));
    c.emit8(0x8d);
    let s = match scale { 1 => 0, 2 => 1, 4 => 2, 8 => 3, _ => 0 };
    let sib = (s << 6) | ((index & 7) << 3) | (base & 7);
    if disp == 0 && (base & 7) != 5 {
        c.emit8(((dst & 7) << 3) | 4);
        c.emit8(sib);
    } else if disp >= -128 && disp <= 127 {
        c.emit8(0x40 | ((dst & 7) << 3) | 4);
        c.emit8(sib);
        c.emit8(disp as i8 as u8);
    } else {
        c.emit8(0x80 | ((dst & 7) << 3) | 4);
        c.emit8(sib);
        c.emit32(disp as u32);
    }
}
fn lea_disp(c: &mut JitCode, dst: u8, base: u8, disp: i32) {
    if let Some(r) = rex_opt(true, dst, 0, base) { c.emit8(r); }
    c.emit8(0x8d);
    modrm_disp(c, dst, base, disp);
}
fn push_r(c: &mut JitCode, r: u8) {
    if r >= 8 { c.emit8(0x41); }
    c.emit8(0x50 + (r & 7));
}
fn pop_r(c: &mut JitCode, r: u8) {
    if r >= 8 { c.emit8(0x41); }
    c.emit8(0x58 + (r & 7));
}
fn ret(c: &mut JitCode) { c.emit8(0xc3); }
fn test_ri(c: &mut JitCode, r: u8, imm: u32) {
    if let Some(p) = rex_opt(true, 0, 0, r) { c.emit8(p); }
    c.emit8(0xf7);
    c.emit8(0xc0 | (r & 7));
    c.emit32(imm);
}
#[allow(dead_code)]
fn cmp32_ri(c: &mut JitCode, dst: u8, imm: i32) {
    if let Some(r) = rex_opt(false, 0, 0, dst) { c.emit8(r); }
    if imm >= -128 && imm <= 127 {
        c.emit8(0x83);
        c.emit8(0xf8 | (dst & 7));
        c.emit8(imm as i8 as u8);
    } else {
        c.emit8(0x81);
        c.emit8(0xf8 | (dst & 7));
        c.emit32(imm as u32);
    }
}
fn call_rax(c: &mut JitCode) { c.emit(&[0xff, 0xd0]); }

// SSE ------------------------------------------------------------------------

fn sse_rr(c: &mut JitCode, p: Option<u8>, op: &[u8], dst: u8, src: u8) {
    if let Some(p) = p { c.emit8(p); }
    if let Some(r) = rex_opt(false, dst, 0, src) { c.emit8(r); }
    c.emit(op);
    c.emit8(0xc0 | ((dst & 7) << 3) | (src & 7));
}
fn sse_md(c: &mut JitCode, p: Option<u8>, op: &[u8], dst: u8, base: u8, disp: i32) {
    if let Some(p) = p { c.emit8(p); }
    if let Some(r) = rex_opt(false, dst, 0, base) { c.emit8(r); }
    c.emit(op);
    modrm_disp(c, dst, base, disp);
}
fn cvtdq2pd_m(c: &mut JitCode, dst: u8, base: u8, disp: i32) {
    sse_md(c, Some(0xf3), &[0x0f, 0xe6], dst, base, disp);
}
fn movapd_load(c: &mut JitCode, dst: u8, base: u8, disp: i32) {
    sse_md(c, Some(0x66), &[0x0f, 0x28], dst, base, disp);
}
fn movapd_store(c: &mut JitCode, base: u8, disp: i32, src: u8) {
    sse_md(c, Some(0x66), &[0x0f, 0x29], src, base, disp);
}
fn movdqu_load(c: &mut JitCode, dst: u8, base: u8, disp: i32) {
    sse_md(c, Some(0xf3), &[0x0f, 0x6f], dst, base, disp);
}
fn movdqu_store(c: &mut JitCode, base: u8, disp: i32, src: u8) {
    sse_md(c, Some(0xf3), &[0x0f, 0x7f], src, base, disp);
}
fn pxor(c: &mut JitCode, dst: u8, src: u8) { sse_rr(c, Some(0x66), &[0x0f, 0xef], dst, src); }
fn movq_gpr_xmm(c: &mut JitCode, xmm: u8, gpr: u8) {
    c.emit8(0x66);
    c.emit8(rex(true, xmm, 0, gpr));
    c.emit(&[0x0f, 0x6e]);
    c.emit8(0xc0 | ((xmm & 7) << 3) | (gpr & 7));
}
fn punpcklqdq(c: &mut JitCode, dst: u8, src: u8) {
    sse_rr(c, Some(0x66), &[0x0f, 0x6c], dst, src);
}
fn shufpd_1(c: &mut JitCode, dst: u8) {
    c.emit8(0x66);
    if let Some(r) = rex_opt(false, dst, 0, dst) { c.emit8(r); }
    c.emit(&[0x0f, 0xc6]);
    c.emit8(0xc0 | ((dst & 7) << 3) | (dst & 7));
    c.emit8(0x01);
}
fn addpd(c: &mut JitCode, dst: u8, src: u8) { sse_rr(c, Some(0x66), &[0x0f, 0x58], dst, src); }
fn subpd(c: &mut JitCode, dst: u8, src: u8) { sse_rr(c, Some(0x66), &[0x0f, 0x5c], dst, src); }
fn mulpd(c: &mut JitCode, dst: u8, src: u8) { sse_rr(c, Some(0x66), &[0x0f, 0x59], dst, src); }
fn divpd(c: &mut JitCode, dst: u8, src: u8) { sse_rr(c, Some(0x66), &[0x0f, 0x5e], dst, src); }
fn sqrtpd(c: &mut JitCode, dst: u8) { sse_rr(c, Some(0x66), &[0x0f, 0x51], dst, dst); }
fn xorpd(c: &mut JitCode, dst: u8, src: u8) { sse_rr(c, Some(0x66), &[0x0f, 0x57], dst, src); }
fn andpd(c: &mut JitCode, dst: u8, src: u8) { sse_rr(c, Some(0x66), &[0x0f, 0x54], dst, src); }
fn orpd(c: &mut JitCode, dst: u8, src: u8) { sse_rr(c, Some(0x66), &[0x0f, 0x56], dst, src); }

// ---- helpers ---------------------------------------------------------------

#[inline]
fn rr(i: u8) -> u8 { REG_R[(i & 7) as usize] }
#[inline]
fn fx(i: u8) -> u8 { i & 3 }
#[inline]
fn ex(i: u8) -> u8 { 4 + (i & 3) }
#[inline]
fn ax(i: u8) -> u8 { 8 + (i & 3) }
fn mask_of(m: MemMask) -> u64 {
    match m {
        MemMask::L1 => SCRATCHPAD_L1_MASK,
        MemMask::L2 => SCRATCHPAD_L2_MASK,
        MemMask::L3 => SCRATCHPAD_L3_MASK,
    }
}
#[inline]
fn imm_scratch(dst: u8) -> u8 {
    if dst == RCX { RDX } else { RCX }
}
/// lea r32, [base + disp]  (32-bit destination: zero-extends)
fn lea_disp32(c: &mut JitCode, dst: u8, base: u8, disp: i32) {
    if let Some(r) = rex_opt(false, dst, 0, base) { c.emit8(r); }
    c.emit8(0x8d);
    modrm_disp(c, dst, base, disp);
}
/// and r32, imm32
fn and32_ri(c: &mut JitCode, dst: u8, imm: i32) {
    if let Some(r) = rex_opt(false, 0, 0, dst) { c.emit8(r); }
    c.emit8(0x81);
    c.emit8(0xe0 | (dst & 7));
    c.emit32(imm as u32);
}
fn and_imm64(c: &mut JitCode, dst: u8, imm: u64) {
    if imm <= i32::MAX as u64 {
        and_ri(c, dst, imm as i32);
    } else {
        let t = imm_scratch(dst);
        mov_ri(c, t, imm);
        and_rr(c, dst, t);
    }
}
fn xor_imm64(c: &mut JitCode, dst: u8, imm: u64) {
    if imm <= i32::MAX as u64 {
        xor_ri(c, dst, imm as i32);
    } else {
        let t = imm_scratch(dst);
        mov_ri(c, t, imm);
        xor_rr(c, dst, t);
    }
}
fn add_imm64(c: &mut JitCode, dst: u8, imm: u64) {
    if imm == 0 { return; }
    if imm <= i32::MAX as u64 {
        add_ri(c, dst, imm as i32);
    } else {
        let t = imm_scratch(dst);
        mov_ri(c, t, imm);
        add_rr(c, dst, t);
    }
}

/// Sets RCX to `scratchpad + ((r[src] (or 0 if src==dst) + imm) & mask)`.
fn scratch_addr(c: &mut JitCode, src: u8, dst: u8, imm: u64, mask: u64) {
    if src == dst {
        // lea ecx, [imm & mask]  (32-bit, zero-extended)
        let v = (imm & mask) as u32;
        mov32_ri(c, RCX, v);
        add_rr(c, RCX, RSI);
    } else {
        scratch_addr_raw(c, src, imm, mask);
    }
}
/// lea ecx, [r[src] + imm] ; and ecx, mask ; add rcx, rsi
/// (mirrors the reference genAddressReg: 32-bit lea + 32-bit and).
fn scratch_addr_raw(c: &mut JitCode, src: u8, imm: u64, mask: u64) {
    // lea ecx, [r[src] + imm] ; and ecx, mask ; add rcx, rsi
    if imm != 0 {
        lea_disp32(c, RCX, rr(src), imm as i32);
    } else {
        mov32_rr(c, RCX, rr(src));
    }
    and32_ri(c, RCX, mask as i32);
    add_rr(c, RCX, RSI);
}

// ---- instruction emission --------------------------------------------------

struct Fixup {
    at: usize,
    /// Target instruction index (0..=ops.len()); ops.len() means the loop tail.
    target: usize,
}

fn emit_vm_op(c: &mut JitCode, op: &Op, v2: bool, fixups: &mut Vec<Fixup>) {
    use Op::*;
    match *op {
        IAddRS { dst, src, shift, imm } => {
            let d = rr(dst);
            // lea dst, [dst + src*(1<<shift) + disp]  (one instruction)
            if imm != 0 {
                lea_sib(c, d, d, rr(src), 1 << shift, imm as i32);
            } else {
                lea_sib(c, d, d, rr(src), 1 << shift, 0);
            }
        }
        IAddM { dst, src, imm, mask } => {
            scratch_addr(c, src, dst, imm as u64, mask_of(mask));
            add_rm(c, rr(dst), RCX, 0);
        }
        ISubR { dst, src, imm, imm_src } => {
            let d = rr(dst);
            if imm_src {
                if imm <= i32::MAX as u64 { sub_ri(c, d, imm as i32); }
                else { mov_ri(c, RCX, imm); sub_rr(c, d, RCX); }
            } else {
                sub_rr(c, d, rr(src));
            }
        }
        ISubM { dst, src, imm, mask } => {
            scratch_addr(c, src, dst, imm as u64, mask_of(mask));
            sub_rm(c, rr(dst), RCX, 0);
        }
        IMulR { dst, src, imm, imm_src } => {
            let d = rr(dst);
            if imm_src {
                if imm <= i32::MAX as u64 { imul_ri(c, d, imm as i32); }
                else { mov_ri(c, RCX, imm); imul_rr(c, d, RCX); }
            } else {
                imul_rr(c, d, rr(src));
            }
        }
        IMulM { dst, src, imm, mask } => {
            scratch_addr(c, src, dst, imm as u64, mask_of(mask));
            imul_rm(c, rr(dst), RCX, 0);
        }
        IMulHR { dst, src } => {
            mov_rr(c, RAX, rr(dst));
            mul_r(c, rr(src));
            mov_rr(c, rr(dst), RDX);
        }
        IMulHM { dst, src, imm, mask } => {
            scratch_addr(c, src, dst, imm as u64, mask_of(mask));
            mov_rr(c, RAX, rr(dst));
            mul_m(c, RCX, 0);
            mov_rr(c, rr(dst), RDX);
        }
        ISMulHR { dst, src } => {
            mov_rr(c, RAX, rr(dst));
            imul_m1_r(c, rr(src));
            mov_rr(c, rr(dst), RDX);
        }
        ISMulHM { dst, src, imm, mask } => {
            scratch_addr(c, src, dst, imm as u64, mask_of(mask));
            mov_rr(c, RAX, rr(dst));
            imul_m1_m(c, RCX, 0);
            mov_rr(c, rr(dst), RDX);
        }
        INegR { dst } => neg_r(c, rr(dst)),
        IXorR { dst, src, imm, imm_src } => {
            let d = rr(dst);
            if imm_src { xor_imm64(c, d, imm); } else { xor_rr(c, d, rr(src)); }
        }
        IXorM { dst, src, imm, mask } => {
            scratch_addr(c, src, dst, imm as u64, mask_of(mask));
            xor_rm(c, rr(dst), RCX, 0);
        }
        IRorR { dst, src, imm, imm_src } => {
            let d = rr(dst);
            if imm_src { ror_i(c, d, (imm & 63) as u8); }
            else { mov_rr(c, RCX, rr(src)); ror_cl(c, d); }
        }
        IrolR { dst, src, imm, imm_src } => {
            let d = rr(dst);
            if imm_src { rol_i(c, d, (imm & 63) as u8); }
            else { mov_rr(c, RCX, rr(src)); rol_cl(c, d); }
        }
        ISwapR { dst, src } => {
            let a = rr(dst);
            let b = rr(src);
            mov_rr(c, RCX, a);
            mov_rr(c, a, b);
            mov_rr(c, b, RCX);
        }
        FSwapR { dst } => shufpd_1(c, if dst < 4 { fx(dst) } else { ex(dst) }),
        FAddR { dst, src } => addpd(c, fx(dst), ax(src)),
        FAddM { dst, src, imm, mask } => {
            scratch_addr_raw(c, src, imm as u64, mask_of(mask));
            cvtdq2pd_m(c, XMM_TMP, RCX, 0);
            addpd(c, fx(dst), XMM_TMP);
        }
        FSubR { dst, src } => subpd(c, fx(dst), ax(src)),
        FSubM { dst, src, imm, mask } => {
            scratch_addr_raw(c, src, imm as u64, mask_of(mask));
            cvtdq2pd_m(c, XMM_TMP, RCX, 0);
            subpd(c, fx(dst), XMM_TMP);
        }
        FScalR { dst } => xorpd(c, fx(dst), XMM_SCALE),
        FMulR { dst, src } => mulpd(c, ex(dst), ax(src)),
        FDivM { dst, src, imm, mask } => {
            scratch_addr_raw(c, src, imm as u64, mask_of(mask));
            cvtdq2pd_m(c, XMM_TMP, RCX, 0);
            andpd(c, XMM_TMP, XMM_MANT);
            orpd(c, XMM_TMP, XMM_EMASK);
            divpd(c, ex(dst), XMM_TMP);
        }
        FSqrtR { dst } => sqrtpd(c, ex(dst)),
        CBranch { dst, target, imm, cond_mask } => {
            let d = rr(dst);
            add_imm64(c, d, imm);
            test_ri(c, d, cond_mask as u32);
            c.emit8(0x0f);
            c.emit8(0x84);
            let at = c.pos();
            c.emit32(0);
            let tgt = if target < 0 { 0 } else { (target + 1) as usize };
            fixups.push(Fixup { at, target: tgt });
        }
        CFround { src, imm } => {
            mov_rr(c, RAX, rr(src));
            let rot = (13 - (imm & 63)) & 63;
            if rot != 0 { rol_i(c, RAX, rot as u8); }
            if v2 {
                c.emit8(0xa9);
                c.emit32(491520);
                c.emit8(0x75);
                c.emit8(17);
            }
            c.emit8(0x25);
            c.emit32(24576);
            c.emit8(0x0d);
            c.emit32(40896);
            c.emit(&[0x89, 0x04, 0x24]);
            c.emit(&[0x0f, 0xae, 0x14, 0x24]);
        }
        IStore { dst, src, imm, mask } => {
            // lea ecx, [r[dst] + imm] ; and ecx, mask ; add rcx, rsi
            if imm != 0 {
                lea_disp32(c, RCX, rr(dst), imm as i32);
            } else {
                mov32_rr(c, RCX, rr(dst));
            }
            and32_ri(c, RCX, mask_of(mask) as i32);
            add_rr(c, RCX, RSI);
            mov_mr(c, RCX, 0, rr(src));
        }
        Nop => {}
    }
}

// ---- compiler --------------------------------------------------------------

const ITERATIONS: u32 = 2048;

/// Compile one decoded program to a native loop.
/// Signature: `extern "C" fn(ctx: *mut VmCtx)`; `v2` selects AES F/E mixing.
#[allow(dead_code)]
pub(crate) fn compile_vm(ops: &[Op], config: &ProgramConfig, v2: bool) -> Option<JitCode> {
    compile_vm_n(ops, config, v2, ITERATIONS)
}

/// Compile into an existing buffer (must be writable and large enough).
/// Returns false if it does not fit.
pub(crate) fn compile_vm_into(ops: &[Op], config: &ProgramConfig, v2: bool, light: bool, buf: &mut JitCode) -> bool {
    buf.reset();
    match compile_vm_body(ops, config, v2, ITERATIONS, light, buf) {
        Some(()) => true,
        None => false,
    }
}

#[allow(dead_code)]
pub(crate) fn compile_vm_n(ops: &[Op], config: &ProgramConfig, v2: bool, iterations: u32) -> Option<JitCode> {
    compile_vm_inner(ops, config, v2, iterations)
}

#[allow(dead_code)]
fn compile_vm_inner(ops: &[Op], config: &ProgramConfig, v2: bool, iterations: u32) -> Option<JitCode> {
    let mut c = JitCode::new(ops.len() * 120 + 32 * 1024)?;
    compile_vm_body(ops, config, v2, iterations, false, &mut c)?;
    Some(c)
}

/// Emit the loop into `c` (the buffer must be writable). Returns None if the
/// code does not fit or a fixup is out of range.
fn compile_vm_body(ops: &[Op], config: &ProgramConfig, v2: bool, iterations: u32, light: bool, c: &mut JitCode) -> Option<()> {
    let c = c;
    let mut fixups: Vec<Fixup> = Vec::new();

    // Prologue: save callee-saved regs, then allocate the 456-byte frame so
    // [rsp] is CFROUND scratch and rsp % 16 == 0 before calls.
    push_r(c, RBX);
    push_r(c, RBP);
    push_r(c, 12);
    push_r(c, 13);
    push_r(c, 14);
    push_r(c, 15);
    c.emit8(0x48); c.emit8(0x81); c.emit8(0xec); c.emit32(456);

    // Register assignment (matches the reference prologue):
    //   rbx = iteration counter (counts down)
    //   rbp = packed ma | (mx << 32)   (low 32 = ma, high 32 = mx)
    //   rdi = dataset base pointer
    //   rsi = scratchpad pointer
    //   [rsp+448] = VmCtx pointer
    //   [rsp+128] = sp_addr0, [rsp+136] = sp_addr1
    mov_mr(c, RSP, 448, RDI); // save ctx
    mov_rr(c, RAX, RDI);
    mov_rm(c, RSI, RAX, OFF_SCRATCHPAD);
    mov_rm(c, RDI, RAX, OFF_DATASET);
    mov32_rm(c, RBP, RAX, OFF_MA);
    mov32_rm(c, RCX, RAX, OFF_MX);
    shl_i(c, RCX, 32);
    or_rr(c, RBP, RCX);
    mov32_ri(c, RBX, iterations);

    // zero integer regs, zero xmm0..7, load xmm8..11 = a, masks
    for r in 8u8..16 { xor_rr(c, r, r); }
    for x in 0..8u8 { pxor(c, x, x); }
    for i in 0..4u8 {
        movapd_load(c, 8 + i, RAX, OFF_A + (i as i32) * 16);
    }
    mov_ri(c, RCX, DYNAMIC_MANTISSA_MASK);
    movq_gpr_xmm(c, XMM_MANT, RCX);
    punpcklqdq(c, XMM_MANT, XMM_MANT);
    movdqu_load(c, XMM_EMASK, RAX, OFF_EMASK);
    mov_ri(c, RCX, 0x80F0000000000000u64);
    movq_gpr_xmm(c, XMM_SCALE, RCX);
    punpcklqdq(c, XMM_SCALE, XMM_SCALE);

    // sp_addr0 = mx (high half of rbp), sp_addr1 = ma (low half)
    mov_rr(c, RCX, RBP);
    shr_i(c, RCX, 32);
    mov_mr(c, RSP, 128, RCX);
    mov_rr(c, RCX, RBP);
    mov32_rr(c, RCX, RCX);
    mov_mr(c, RSP, 136, RCX);

    // rdi: full mode -> dataset + dataset_offset; light mode -> cache memory.
    mov32_rm(c, RCX, RAX, OFF_IS_LIGHT);
    mov_mr(c, RSP, 168, RCX); // is_light
    mov_rm(c, RDX, RAX, OFF_DATASET_OFFSET);
    mov_mr(c, RSP, 144, RDX); // dataset_offset
    test_ri(c, RCX, 1);
    c.emit8(0x0f); c.emit8(0x85); // jnz -> light mode (keep rdi = cache memory)
    let jnz_light_setup = c.pos();
    c.emit32(0);
    add_rr(c, RDI, RDX); // full: rdi = dataset + dataset_offset
    let after_setup = c.pos();
    patch_rel32(c, jnz_light_setup, after_setup);
    mov_rm(c, RCX, RAX, OFF_ITEM_FN);
    mov_mr(c, RSP, 176, RCX); // item_fn for light mode

    let loop_start = c.pos();

    // ---- iteration preamble ------------------------------------------------
    let rd0 = config.read_reg[0] & 7;
    let rd1 = config.read_reg[1] & 7;
    let rd2 = config.read_reg[2] & 7;
    let rd3 = config.read_reg[3] & 7;
    // sp_mix = r[read0] ^ r[read1]
    mov_rr(c, RAX, rr(rd0 as u8));
    xor_rr(c, RAX, rr(rd1 as u8));
    // sp_addr1 ^= sp_mix >> 32 ; &= L3_MASK64  (do this first so RCX stays free)
    mov_rm(c, RDX, RSP, 136);
    mov_rr(c, RCX, RAX);
    shr_i(c, RCX, 32);
    xor_rr(c, RDX, RCX);
    and_imm64(c, RDX, SCRATCHPAD_L3_MASK64);
    mov_mr(c, RSP, 136, RDX);
    // sp_addr0 ^= sp_mix ; &= L3_MASK64
    mov_rm(c, RCX, RSP, 128);
    xor_rr(c, RCX, RAX);
    and_imm64(c, RCX, SCRATCHPAD_L3_MASK64);
    mov_mr(c, RSP, 128, RCX);
    // r ^= sp[sp_addr0 + 8*i]
    lea_sib(c, RCX, RSI, RCX, 1, 0);
    mov_mr(c, RSP, 128, RCX); // cache the address for the store phase (like [rsp+8] in the reference)
    for i in 0..8u8 {
        xor_rm(c, rr(i), RCX, (i as i32) * 8);
    }
    // f[i] = cvtdq2pd(sp[sp_addr1 + 8*i])
    lea_sib(c, RCX, RSI, RDX, 1, 0);
    mov_mr(c, RSP, 136, RCX); // cache for the store phase
    for i in 0..4u8 {
        cvtdq2pd_m(c, i, RCX, (i as i32) * 8);
    }
    // e[i] = and(cvtdq2pd(sp[sp_addr1 + 32 + 8*i]), mask) | emask
    for i in 0..4u8 {
        cvtdq2pd_m(c, 4 + i, RCX, 32 + (i as i32) * 8);
        andpd(c, 4 + i, XMM_MANT);
        orpd(c, 4 + i, XMM_EMASK);
    }

    // remember instruction offsets for CBRANCH targets
    let mut offsets: Vec<usize> = Vec::with_capacity(ops.len() + 1);
    for op in ops.iter() {
        offsets.push(c.pos());
        emit_vm_op(c, op, v2, &mut fixups);
    }
    let tail_pos = c.pos();
    offsets.push(tail_pos);

    // ---- end of iteration --------------------------------------------------
    // Mirrors the reference asm/program_read_dataset(.v2).inc:
    //   ecx = ma & CACHE_LINE_ALIGN_MASK ; r8..r15 ^= [rdi + rcx + 8*i]
    //   v1: ror rbp,32 ; xor rbp,rax        (swap ma<->mx, then mx ^= mix)
    //   v2: xor rbp,rax ; ror rbp,32        (ma ^= mix, then swap)
    //   edx = (low32 rbp) & MASK ; prefetchnta [rdi + rdx]
    // rbp = ma | (mx << 32), rdi = dataset(+offset) or cache memory, rsi = scratchpad.
    mov32_rr(c, RCX, RBP);
    and32_ri(c, RCX, CACHE_LINE_ALIGN_MASK as i32); // rcx = read offset (32-bit, like the reference)
    mov_rr(c, RAX, rr(rd2 as u8));
    xor32_rr(c, RAX, rr(rd3 as u8)); // rax = mix (32-bit, zero-extended)

    if v2 {
        xor_rr(c, RBP, RAX);
        c.emit8(0x48); c.emit8(0xc1); c.emit8(0xcd); c.emit8(32); // ror rbp, 32
    } else {
        c.emit8(0x48); c.emit8(0xc1); c.emit8(0xcd); c.emit8(32); // ror rbp, 32
        xor_rr(c, RBP, RAX);
    }
    mov32_rr(c, RDX, RBP);
    and32_ri(c, RDX, CACHE_LINE_ALIGN_MASK as i32);
    add_rr(c, RDX, RDI);
    c.emit(&[0x0f, 0x18, 0x02]); // prefetchnta [rdx]

    // dataset read: the light/full choice is made at compile time, so there
    // is no per-iteration branch (the reference compiles a separate program
    // for each mode too).
    if light {
        // call item_fn((dataset_offset + rcx) >> 6, &tmp, cache_mem)
        push_r(c, 8);
        push_r(c, 9);
        push_r(c, 10);
        push_r(c, 11);
        push_r(c, RSI);
        push_r(c, RBP); // 6 pushes = 48 bytes, keeps rsp 16-aligned for the call
        mov_rm(c, RAX, RSP, 144 + 48); // dataset_offset
        add_rr(c, RAX, RCX);
        mov_rr(c, RDI, RAX);
        shr_i(c, RDI, 6);
        lea_disp(c, RSI, RSP, TMP_ITEM + 48);
        mov_rm(c, RDX, RSP, 448 + 48); // ctx
        mov_rm(c, RDX, RDX, OFF_DATASET); // cache memory
        mov_rm(c, RAX, RSP, 176 + 48); // item_fn
        call_rax(c);
        pop_r(c, RBP);
        pop_r(c, RSI);
        pop_r(c, 11);
        pop_r(c, 10);
        pop_r(c, 9);
        pop_r(c, 8);
        for i in 0..8u8 {
            xor_rm(c, rr(i), RSP, TMP_ITEM + (i as i32) * 8);
        }
    } else {
        // full mode: r8..r15 ^= [rdi + rcx + 8*i]
        for i in 0..8u8 {
            xor_rm_idx(c, rr(i), RDI, RCX, (i as i32) * 8);
        }
    }

    // store r[0..7] at scratchpad + sp_addr1 (address cached during the load)
    mov_rm(c, RCX, RSP, 136);
    for i in 0..8u8 {
        mov_mr(c, RCX, (i as i32) * 8, rr(i));
    }

    // mix F with E
    if v2 {
        for i in 0..4u8 {
            aes_round(c, 0xdc, 0, 4 + i);
            aes_round(c, 0xde, 1, 4 + i);
            aes_round(c, 0xdc, 2, 4 + i);
            aes_round(c, 0xde, 3, 4 + i);
        }
    } else {
        for i in 0..4u8 {
            xorpd(c, i, 4 + i);
        }
    }
    // store f[0..3] at scratchpad + sp_addr0 (address cached during the load)
    mov_rm(c, RCX, RSP, 128);
    for i in 0..4u8 {
        movdqu_store(c, RCX, (i as i32) * 16, i);
    }

    // prefetch the scratchpad lines the next iteration will read
    // (reference randomx_prefetch_scratchpad, called from the epilogue)
    mov_rr(c, RAX, rr(rd0 as u8));
    xor_rr(c, RAX, rr(rd1 as u8));
    mov_rr(c, RDX, RAX);
    and_imm64(c, RDX, SCRATCHPAD_L3_MASK64);
    lea_sib(c, RCX, RSI, RDX, 1, 0);
    c.emit(&[0x0f, 0x18, 0x09]); // prefetcht0 [rcx]
    mov_rr(c, RDX, RAX);
    shr_i(c, RDX, 32);
    and_imm64(c, RDX, SCRATCHPAD_L3_MASK64);
    lea_sib(c, RCX, RSI, RDX, 1, 0);
    c.emit(&[0x0f, 0x18, 0x09]); // prefetcht0 [rcx]

    // sp_addr0 = sp_addr1 = 0 for the next iteration (XORed with fresh sp_mix)
    xor_rr(c, RAX, RAX);
    mov_mr(c, RSP, 128, RAX);
    mov_mr(c, RSP, 136, RAX);

    // sub ebx, 1 ; jnz loop_start
    c.emit8(0x83); c.emit8(0xeb); c.emit8(1); // sub ebx, 1
    c.emit8(0x0f); c.emit8(0x85);
    let back_at = c.pos();
    c.emit32(0);
    patch_rel32(c, back_at, loop_start);

    // save the final ma/mx and state back into ctx ([rsp+448])
    mov_rm(c, RBX, RSP, 448);
    mov_rr(c, RAX, RBP);
    mov32_mr(c, RBX, OFF_MA, RAX);
    mov_rr(c, RAX, RBP);
    shr_i(c, RAX, 32);
    mov32_mr(c, RBX, OFF_MX, RAX);
    for i in 0..8u8 {
        mov_mr(c, RBX, OFF_R + (i as i32) * 8, rr(i));
    }
    for i in 0..4u8 {
        movapd_store(c, RBX, OFF_F + (i as i32) * 16, i);
        movapd_store(c, RBX, OFF_E + (i as i32) * 16, 4 + i);
        movapd_store(c, RBX, OFF_A + (i as i32) * 16, 8 + i);
    }

    // epilogue
    c.emit8(0x48); c.emit8(0x81); c.emit8(0xc4); c.emit32(456); // add rsp, 456
    pop_r(c, 15);
    pop_r(c, 14);
    pop_r(c, 13);
    pop_r(c, 12);
    pop_r(c, RBP);
    pop_r(c, RBX);
    ret(c);

    // ---- patch fixups -----------------------------------------------------
    for f in &fixups {
        let target = offsets[f.target.min(offsets.len() - 1)];
        patch_rel32(c, f.at, target);
    }
    Some(())
}

fn aes_round(c: &mut JitCode, op: u8, dst: u8, src: u8) {
    // aesenc/aesdec xmm: 66 0F 38 DC/DE /r
    c.emit8(0x66);
    if let Some(r) = rex_opt(false, dst, 0, src) { c.emit8(r); }
    c.emit(&[0x0f, 0x38, op]);
    c.emit8(0xc0 | ((dst & 7) << 3) | (src & 7));
}

fn patch_rel32(c: &mut JitCode, at: usize, target: usize) {
    let rel = target as i32 - (at as i32 + 4);
    c.patch32(at, rel as u32);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctx_offsets() {
        assert_eq!(std::mem::offset_of!(VmCtx, r), 0);
        assert_eq!(std::mem::offset_of!(VmCtx, f), 64);
        assert_eq!(std::mem::offset_of!(VmCtx, e), 128);
        assert_eq!(std::mem::offset_of!(VmCtx, a), 192);
        assert_eq!(std::mem::offset_of!(VmCtx, e_mask), 256);
        assert_eq!(std::mem::offset_of!(VmCtx, ma), 272);
        assert_eq!(std::mem::offset_of!(VmCtx, mx), 276);
        assert_eq!(std::mem::offset_of!(VmCtx, dataset_offset), 280);
        assert_eq!(std::mem::offset_of!(VmCtx, scratchpad), 288);
        assert_eq!(std::mem::offset_of!(VmCtx, dataset), 296);
        assert_eq!(std::mem::offset_of!(VmCtx, item_fn), 304);
        assert_eq!(std::mem::offset_of!(VmCtx, is_light), 312);
        assert_eq!(std::mem::offset_of!(VmCtx, ic), 316);
        assert_eq!(std::mem::offset_of!(VmCtx, sp_addr0), 320);
        assert_eq!(std::mem::offset_of!(VmCtx, sp_addr1), 328);
        assert_eq!(std::mem::offset_of!(VmCtx, read_reg), 336);
        assert_eq!(std::mem::offset_of!(VmCtx, v2), 352);
    }

    #[test]
    fn jit_matches_interpreter_all_iterations() {
        use crate::dataset::{Cache, Memory};
        let cache = std::sync::Arc::new(Cache::new(b"test key 000"));
        let memory = Memory::Light(cache);
        let mut a = crate::vm::Vm::new(0);
        a.disable_jit = true;
        let ha = crate::vm::calculate_hash(&mut a, &memory, b"This is a test");
        let mut b = crate::vm::Vm::new(0);
        let hb = crate::vm::calculate_hash(&mut b, &memory, b"This is a test");
        assert_eq!(ha, hb);
        assert_eq!(crate::hex(&hb), "639183aae1bf4c9a35884cb46b09cad9175f04efd7684e7262a0ac1c2f0b4e3f");
    }

    #[test]
    fn jit_buffer_is_reusable_across_runs() {
        use crate::dataset::{Cache, Memory};
        let cache = std::sync::Arc::new(Cache::new(b"test key 000"));
        let memory = Memory::Light(cache);
        let mut vm = crate::vm::Vm::new(0);
        // three hashes in a row on the same VM: exercises the reused mapping
        for i in 0..3u64 {
            let h = crate::vm::calculate_hash(&mut vm, &memory, format!("input {}", i).as_bytes());
            assert_eq!(h, crate::vm::calculate_hash(&mut crate::vm::Vm::new(0), &memory, format!("input {}", i).as_bytes()));
        }
    }

    #[test]
    fn jit_matches_interpreter_v2() {
        use crate::dataset::{Cache, Memory};
        let cache = std::sync::Arc::new(Cache::new(b"test key 000"));
        let memory = Memory::Light(cache);
        let mut a = crate::vm::Vm::new(crate::vm::FLAG_V2);
        a.disable_jit = true;
        let ha = crate::vm::calculate_hash(&mut a, &memory, b"This is a test");
        let mut b = crate::vm::Vm::new(crate::vm::FLAG_V2);
        let hb = crate::vm::calculate_hash(&mut b, &memory, b"This is a test");
        assert_eq!(ha, hb);
        assert_eq!(crate::hex(&hb), "22ec6b861b3eb23686b2efbad69513c967ecfce80983df66c9c5b4fbfb4cdb6f");
    }
}
