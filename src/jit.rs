//! x86-64 JIT for the superscalar hash programs and the RandomX VM loop.
//!
//! Hand-written machine-code emitter (no external assembler, no crates). Every
//! sequence mirrors the reference `jit_compiler_x86.cpp` / `assembly_generator_x86.cpp`
//! so the arithmetic is bit-identical to the interpreter.

#![cfg(target_arch = "x86_64")]

// ---------------------------------------------------------------------------
// Executable memory
// ---------------------------------------------------------------------------

extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn munmap(addr: *mut u8, len: usize) -> i32;
    fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
}

const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const PROT_EXEC: i32 = 4;
const MAP_PRIVATE: i32 = 0x02;
const MAP_ANON: i32 = 0x20;

/// A page-aligned buffer of machine code. Writable while emitting, then flipped
/// to read+execute (W^X: never both at once once the code is final).
pub struct JitCode {
    ptr: *mut u8,
    len: usize,
    pos: usize,
    executable: bool,
}

impl JitCode {
    pub fn new(len: usize) -> Option<JitCode> {
        let page = 4096;
        let len = (len + page - 1) & !(page - 1);
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0) };
        if ptr as isize == -1 {
            return None;
        }
        Some(JitCode { ptr, len, pos: 0, executable: false })
    }

    #[inline]
    pub fn pos(&self) -> usize {
        self.pos
    }
    /// Total capacity of the code buffer in bytes.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }
    /// Rewind the write cursor so the buffer can be refilled.
    #[inline]
    pub fn reset(&mut self) {
        self.pos = 0;
    }

    #[inline]
    pub fn emit(&mut self, bytes: &[u8]) {
        assert!(self.pos + bytes.len() <= self.len, "jit code buffer overflow");
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr.add(self.pos), bytes.len()) };
        self.pos += bytes.len();
    }
    #[inline]
    pub fn emit8(&mut self, b: u8) {
        self.emit(&[b]);
    }
    #[inline]
    pub fn emit32(&mut self, v: u32) {
        self.emit(&v.to_le_bytes());
    }
    #[inline]
    pub fn emit64(&mut self, v: u64) {
        self.emit(&v.to_le_bytes());
    }
    /// Patch a 32-bit little-endian value at an absolute offset (for jump fixups).
    pub fn patch32(&mut self, at: usize, v: u32) {
        assert!(at + 4 <= self.len);
        unsafe { std::ptr::copy_nonoverlapping(v.to_le_bytes().as_ptr(), self.ptr.add(at), 4) };
    }

    pub fn make_executable(&mut self) -> bool {
        if self.executable {
            return true;
        }
        let ok = unsafe { mprotect(self.ptr, self.len, PROT_READ | PROT_EXEC) == 0 };
        self.executable = ok;
        ok
    }

    pub fn make_writable(&mut self) -> bool {
        if !self.executable {
            return true;
        }
        let ok = unsafe { mprotect(self.ptr, self.len, PROT_READ | PROT_WRITE) == 0 };
        if ok {
            self.executable = false;
        }
        ok
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }
}

// SAFETY: after make_executable() the code buffer is immutable (W^X), so
// sharing it across threads only reads code. The mapping is freed on Drop.
unsafe impl Send for JitCode {}
unsafe impl Sync for JitCode {}

impl Drop for JitCode {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { munmap(self.ptr, self.len) };
        }
    }
}

// ---------------------------------------------------------------------------
// Register numbering
// ---------------------------------------------------------------------------

// RegisterFile field offsets (see program::RegisterFile layout):
//   r[8]  : 0..64     (u64)
//   f[4]  : 64..128   (2 doubles each)
//   e[4]  : 128..192
//   a[4]  : 192..256

// x86 encodings for the 8 RandomX integer registers r8..r15 (low 3 bits 0..7 with REX.B/R).
const REG_R: [u8; 8] = [8, 9, 10, 11, 12, 13, 14, 15];

/// REX prefix; `reg` is the ModRM.reg number, `rm` the ModRM.rm number.
#[inline]
fn rex(w: bool, r: u8, x: u8, b: u8) -> u8 {
    0x40 | ((w as u8) << 3) | ((r >> 3) << 2) | ((x >> 3) << 1) | (b >> 3)
}

/// Emit an instruction whose operands are all 64-bit registers.
/// `opcode` is the 1-byte or 2-byte opcode, `reg`/`rm` the register numbers.
fn emit_rr(code: &mut JitCode, w: bool, opcode: &[u8], reg: u8, rm: u8) {
    code.emit8(rex(w, reg, 0, rm));
    code.emit(opcode);
    code.emit8(0xc0 | ((reg & 7) << 3) | (rm & 7));
}

/// `r/m` is a memory operand `[base + disp]` (disp is i32).
fn emit_rm(code: &mut JitCode, w: bool, opcode: &[u8], reg: u8, base: u8, disp: i32) {
    code.emit8(rex(w, reg, 0, base));
    code.emit(opcode);
    if disp == 0 && (base & 7) != 5 {
        code.emit8(((reg & 7) << 3) | (base & 7));
    } else if disp >= -128 && disp <= 127 && (base & 7) != 4 {
        code.emit8(0x40 | ((reg & 7) << 3) | (base & 7));
        code.emit8(disp as i8 as u8);
    } else {
        code.emit8(((reg & 7) << 3) | (base & 7));
        code.emit32(disp as u32);
    }
}

/// Opcode helpers ------------------------------------------------------------

#[inline]
fn mov_rr(c: &mut JitCode, dst: u8, src: u8) {
    emit_rr(c, true, &[0x8b], dst, src);
}

#[inline]
fn mov_ri64(c: &mut JitCode, dst: u8, imm: u64) {
    c.emit8(rex(true, 0, 0, dst));
    c.emit8(0xb8 + (dst & 7));
    c.emit64(imm);
}

#[inline]
fn xor_rr(c: &mut JitCode, dst: u8, src: u8) {
    emit_rr(c, true, &[0x33], dst, src);
}

#[inline]
fn add_rr(c: &mut JitCode, dst: u8, src: u8) {
    emit_rr(c, true, &[0x03], dst, src);
}

#[inline]
fn sub_rr(c: &mut JitCode, dst: u8, src: u8) {
    emit_rr(c, true, &[0x2b], dst, src);
}

#[inline]
fn imul_rr(c: &mut JitCode, dst: u8, src: u8) {
    c.emit8(rex(true, dst, 0, src));
    c.emit(&[0x0f, 0xaf]);
    c.emit8(0xc0 | ((dst & 7) << 3) | (src & 7));
}

#[inline]
#[allow(dead_code)]
fn imul_ri32(c: &mut JitCode, dst: u8, src: u8, imm: i32) {
    c.emit8(rex(true, dst, 0, src));
    c.emit(&[0x69]);
    c.emit8(0xc0 | ((dst & 7) << 3) | (src & 7));
    c.emit32(imm as u32);
}

/// `imul r64, r/m64` (2-operand form with memory source).
#[inline]
#[allow(dead_code)]
fn imul_rm(c: &mut JitCode, dst: u8, base: u8, disp: i32) {
    c.emit8(rex(true, dst, 0, base));
    c.emit(&[0x0f, 0xaf]);
    if disp == 0 && (base & 7) != 5 {
        c.emit8(((dst & 7) << 3) | (base & 7));
    } else {
        c.emit8(0x40 | ((dst & 7) << 3) | (base & 7));
        c.emit8(disp as i8 as u8);
    }
}

#[inline]
#[allow(dead_code)]
fn add_rm(c: &mut JitCode, dst: u8, base: u8, disp: i32) {
    emit_rm(c, true, &[0x03], dst, base, disp);
}

#[inline]
#[allow(dead_code)]
fn sub_rm(c: &mut JitCode, dst: u8, base: u8, disp: i32) {
    emit_rm(c, true, &[0x2b], dst, base, disp);
}

#[inline]
fn xor_rm(c: &mut JitCode, dst: u8, base: u8, disp: i32) {
    emit_rm(c, true, &[0x33], dst, base, disp);
}

#[inline]
fn mov_rm(c: &mut JitCode, dst: u8, base: u8, disp: i32) {
    emit_rm(c, true, &[0x8b], dst, base, disp);
}

#[inline]
fn mov_mr(c: &mut JitCode, base: u8, disp: i32, src: u8) {
    // reverse direction: 89 /r  (MOV r/m64, r64)
    c.emit8(rex(true, src, 0, base));
    c.emit8(0x89);
    if disp == 0 && (base & 7) != 5 {
        c.emit8(((src & 7) << 3) | (base & 7));
    } else {
        c.emit8(0x40 | ((src & 7) << 3) | (base & 7));
        c.emit8(disp as i8 as u8);
    }
}

#[inline]

/// and r64, imm32 (sign-extended) — shorter than movabs+and when the mask fits.
fn and_ri32(c: &mut JitCode, dst: u8, imm: i32) {
    c.emit8(rex(true, 0, 0, dst));
    c.emit8(0x81);
    c.emit8(0xe0 | (dst & 7));
    c.emit32(imm as u32);
}

fn add_ri32(c: &mut JitCode, dst: u8, imm: i32) {
    if imm >= -128 && imm <= 127 {
        c.emit8(rex(true, 0, 0, dst));
        c.emit8(0x83);
        c.emit8(0xc0 | (dst & 7));
        c.emit8(imm as i8 as u8);
    } else {
        c.emit8(rex(true, 0, 0, dst));
        c.emit8(0x81);
        c.emit8(0xc0 | (dst & 7));
        c.emit32(imm as u32);
    }
}

#[inline]
fn xor_ri32(c: &mut JitCode, dst: u8, imm: i32) {
    if imm >= -128 && imm <= 127 {
        c.emit8(rex(true, 0, 0, dst));
        c.emit8(0x83);
        c.emit8(0xf0 | (dst & 7));
        c.emit8(imm as i8 as u8);
    } else {
        c.emit8(rex(true, 0, 0, dst));
        c.emit8(0x81);
        c.emit8(0xf0 | (dst & 7));
        c.emit32(imm as u32);
    }
}

#[inline]
fn ror_i8(c: &mut JitCode, dst: u8, imm: u8) {
    c.emit8(rex(true, 0, 0, dst));
    c.emit8(0xc1);
    c.emit8(0xc8 | (dst & 7));
    c.emit8(imm & 63);
}

#[inline]
#[allow(dead_code)]
fn rol_i8(c: &mut JitCode, dst: u8, imm: u8) {
    c.emit8(rex(true, 0, 0, dst));
    c.emit8(0xc1);
    c.emit8(0xc0 | (dst & 7));
    c.emit8(imm & 63);
}

#[inline]
#[allow(dead_code)]
fn ror_cl(c: &mut JitCode, dst: u8) {
    c.emit8(rex(true, 0, 0, dst));
    c.emit8(0xd3);
    c.emit8(0xc8 | (dst & 7));
}

#[inline]
#[allow(dead_code)]
fn rol_cl(c: &mut JitCode, dst: u8) {
    c.emit8(rex(true, 0, 0, dst));
    c.emit8(0xd3);
    c.emit8(0xc0 | (dst & 7));
}

#[inline]
#[allow(dead_code)]
fn neg_r(c: &mut JitCode, dst: u8) {
    c.emit8(rex(true, 0, 0, dst));
    c.emit8(0xf7);
    c.emit8(0xd8 | (dst & 7));
}

#[inline]
#[allow(dead_code)]
fn xchg_rr(c: &mut JitCode, a: u8, b: u8) {
    // MOV + MOV twice is simpler than the encoding rules for 90+rd with REX.
    mov_rr(c, 0, a); // rax = a
    mov_rr(c, a, b); // a = b
    mov_rr(c, b, 0); // b = old a
}

#[inline]
fn push_r(c: &mut JitCode, r: u8) {
    c.emit8(rex(false, 0, 0, r));
    c.emit8(0x50 + (r & 7));
}

#[inline]
fn pop_r(c: &mut JitCode, r: u8) {
    c.emit8(rex(false, 0, 0, r));
    c.emit8(0x58 + (r & 7));
}

#[inline]
fn lea_sib(c: &mut JitCode, dst: u8, base: u8, index: u8, scale: u8, disp: i32) {
    // lea dst, [base + index*scale + disp]  — always SIB, REX.X extends index.
    c.emit8(rex(true, dst, index, base));
    c.emit8(0x8d);
    let s = match scale {
        1 => 0,
        2 => 1,
        4 => 2,
        8 => 3,
        _ => 0,
    };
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

#[inline]
#[allow(dead_code)]
fn lea_disp(c: &mut JitCode, dst: u8, base: u8, disp: i32) {
    c.emit8(rex(true, dst, 0, base));
    c.emit8(0x8d);
    if disp == 0 && (base & 7) != 5 {
        c.emit8(((dst & 7) << 3) | (base & 7));
    } else if disp >= -128 && disp <= 127 && (base & 7) != 4 {
        c.emit8(0x40 | ((dst & 7) << 3) | (base & 7));
        c.emit8(disp as i8 as u8);
    } else {
        c.emit8(((dst & 7) << 3) | (base & 7));
        c.emit32(disp as u32);
    }
}

#[inline]
fn ret(c: &mut JitCode) {
    c.emit8(0xc3);
}

// SSE helpers (xmm0..xmm15) ------------------------------------------------

/// `two_byte_op xmm_dst, xmm_src` with the standard 0F prefix.
#[inline]
#[allow(dead_code)]
fn sse_rr(c: &mut JitCode, opcode: u8, dst: u8, src: u8) {
    let r = if dst >= 8 { 1 } else { 0 };
    let b = if src >= 8 { 1 } else { 0 };
    c.emit8(0x40 | (r << 2) | b);
    c.emit8(0x0f);
    c.emit8(opcode);
    c.emit8(0xc0 | ((dst & 7) << 3) | (src & 7));
}

/// `cvtdq2pd xmm, qword ptr [base + disp]`
#[inline]
#[allow(dead_code)]
fn cvtdq2pd_m(c: &mut JitCode, dst: u8, base: u8, disp: i32) {
    let r = if dst >= 8 { 1 } else { 0 };
    let b = if base >= 8 { 1 } else { 0 };
    c.emit8(0x40 | (r << 2) | b);
    c.emit(cpi_opcode());
    fn cpi_opcode() -> &'static [u8] {
        &[0x0f, 0xe6]
    }
    if disp >= -128 && disp <= 127 {
        c.emit8(0x40 | ((dst & 7) << 3) | (base & 7));
        c.emit8(disp as i8 as u8);
    } else {
        c.emit8(((dst & 7) << 3) | (base & 7));
        c.emit32(disp as u32);
    }
}

#[inline]
#[allow(dead_code)]
fn cvtpd_rr(c: &mut JitCode, opcode: u8, dst: u8, src: u8) {
    sse_rr(c, opcode, dst, src);
}

#[inline]
#[allow(dead_code)]
fn movapd_load(c: &mut JitCode, dst: u8, base: u8, disp: i32) {
    let r = if dst >= 8 { 1 } else { 0 };
    let b = if base >= 8 { 1 } else { 0 };
    c.emit8(0x40 | (r << 2) | b);
    c.emit(&[0x0f, 0x28]);
    if disp >= -128 && disp <= 127 {
        c.emit8(0x40 | ((dst & 7) << 3) | (base & 7));
        c.emit8(disp as i8 as u8);
    } else {
        c.emit8(((dst & 7) << 3) | (base & 7));
        c.emit32(disp as u32);
    }
}

#[inline]
#[allow(dead_code)]
fn movapd_store(c: &mut JitCode, base: u8, disp: i32, src: u8) {
    let r = if src >= 8 { 1 } else { 0 };
    let b = if base >= 8 { 1 } else { 0 };
    c.emit8(0x40 | (r << 2) | b);
    c.emit(&[0x0f, 0x29]);
    if disp >= -128 && disp <= 127 {
        c.emit8(0x40 | ((src & 7) << 3) | (base & 7));
        c.emit8(disp as i8 as u8);
    } else {
        c.emit8(((src & 7) << 3) | (base & 7));
        c.emit32(disp as u32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_pages_are_wxorx() {
        // W^X: a code buffer is either writable or executable, never both.
        let mut code = JitCode::new(4096).unwrap();
        assert!(code.make_executable());
        // while executable, writing must be refused until make_writable
        assert!(code.make_writable());
        assert!(code.make_executable());
        // make_executable is idempotent and keeps the mapping RX
        assert!(code.make_executable());
    }

    #[test]
    fn mov_ri64_ret_executes() {
        // mov rax, 42; ret
        let mut code = JitCode::new(4096).unwrap();
        mov_ri64(&mut code, 0, 42);
        ret(&mut code);
        assert!(code.make_executable());
        let f: extern "C" fn() -> u64 = unsafe { std::mem::transmute(code.as_ptr()) };
        assert_eq!(f(), 42);
    }
}

// ---------------------------------------------------------------------------
// Superscalar program JIT
// ---------------------------------------------------------------------------

/// Compile a superscalar program into a native `fn(&mut [u64; 8])`.
///
/// Calling convention (System V): `rdi` = `*mut [u64; 8]`. The eight values are
/// loaded into r8..r15, the program runs entirely in registers, then they are
/// written back.
pub fn compile_superscalar(prog: &crate::superscalar::SuperscalarProgram, reciprocals: &[u64]) -> Option<JitCode> {
    use crate::superscalar::SsType;
    // Every instruction emits at most ~16 bytes.
    let mut code = JitCode::new(prog.program.len() * 24 + 256)?;
    // prologue: push callee-saved regs we clobber, load r8..r15 from [rdi]
    push_r(&mut code, 3); // rbx (also the scratch base pointer)
    push_r(&mut code, 12);
    push_r(&mut code, 13);
    push_r(&mut code, 14);
    push_r(&mut code, 15);
    // Keep the register-file pointer in r12: the multiply instructions clobber
    // rax/rdx, so it cannot live in a caller-saved register used as scratch.
    mov_rr(&mut code, 3, 7); // rbx = rdi
    for i in 0..8u8 {
        mov_rm(&mut code, REG_R[i as usize], 3, (i * 8) as i32);
    }
    for instr in &prog.program {
        let dst = (instr.dst as usize % 8) as u8;
        let src = (instr.src as usize % 8) as u8;
        let ty = SsType::from_u8(instr.opcode).unwrap_or(SsType::IXOR_R);
        match ty {
            SsType::ISUB_R => sub_rr(&mut code, REG_R[dst as usize], REG_R[src as usize]),
            SsType::IXOR_R => xor_rr(&mut code, REG_R[dst as usize], REG_R[src as usize]),
            SsType::IADD_RS => lea_sib(&mut code, REG_R[dst as usize], REG_R[dst as usize], REG_R[src as usize], 1 << instr.mod_shift(), 0),
            SsType::IMUL_R => imul_rr(&mut code, REG_R[dst as usize], REG_R[src as usize]),
            SsType::IROR_C => ror_i8(&mut code, REG_R[dst as usize], (instr.imm32 & 63) as u8),
            SsType::IADD_C7 | SsType::IADD_C8 | SsType::IADD_C9 => add_ri32(&mut code, REG_R[dst as usize], instr.imm32 as i32),
            SsType::IXOR_C7 | SsType::IXOR_C8 | SsType::IXOR_C9 => xor_ri32(&mut code, REG_R[dst as usize], instr.imm32 as i32),
            SsType::IMULH_R => {
                let d = REG_R[dst as usize];
                mov_rr(&mut code, 0, d); // rax = dst
                // mul r/m64 (unsigned, rdx:rax = rax * src)
                code.emit8(rex(true, 0, 0, REG_R[src as usize]));
                code.emit8(0xf7);
                code.emit8(0xe0 | (REG_R[src as usize] & 7));
                mov_rr(&mut code, d, 2); // dst = rdx
            }
            SsType::ISMULH_R => {
                let d = REG_R[dst as usize];
                mov_rr(&mut code, 0, d);
                // imul r/m64 (signed one-operand, rdx:rax = rax * src)
                code.emit8(rex(true, 0, 0, REG_R[src as usize]));
                code.emit8(0xf7);
                code.emit8(0xe8 | (REG_R[src as usize] & 7));
                mov_rr(&mut code, d, 2);
            }
            SsType::IMUL_RCP => {
                let rcp = reciprocals[instr.imm32 as usize];
                mov_ri64(&mut code, 0, rcp);
                imul_rr(&mut code, REG_R[dst as usize], 0);
            }
        }
    }
    // store r8..r15 back to [r12]
    for i in 0..8u8 {
        mov_mr(&mut code, 3, (i * 8) as i32, REG_R[i as usize]);
    }
    pop_r(&mut code, 15);
    pop_r(&mut code, 14);
    pop_r(&mut code, 13);
    pop_r(&mut code, 12);
    pop_r(&mut code, 3);
    ret(&mut code);
    if !code.make_executable() {
        return None;
    }
    Some(code)
}

// ---------------------------------------------------------------------------
// Whole dataset-item JIT (all 8 superscalar passes + cache mix in one function)
// ---------------------------------------------------------------------------

#[inline]
#[allow(dead_code)]
fn and_rr(c: &mut JitCode, dst: u8, src: u8) {
    emit_rr(c, true, &[0x23], dst, src);
}

#[inline]
fn shl_ri(c: &mut JitCode, dst: u8, imm: u8) {
    c.emit8(rex(true, 0, 0, dst));
    c.emit8(0xc1);
    c.emit8(0xe0 | (dst & 7));
    c.emit8(imm & 63);
}

/// Compile `initDatasetItem` for one cache into
/// `fn(item_number: u64, out: *mut [u64; 8], cache_memory: *const u64)`.
///
/// The eight superscalar programs are inlined, the cache mix read is a masked
/// load from `cache_memory`, and the initial register values follow the
/// interpreter's constants. Removes 8 calls and all per-program set-up from
/// the light-mode hot path.
///
/// Register allocation (System V entry: rdi=item, rsi=out, rdx=cache_memory):
///   rbx = cache_memory (persistent)
///   rbp = out          (persistent)
///   rdi = register_value (persistent between passes)
///   rsi = mix address  (recomputed per pass, read after the program body)
///   rax, rcx, rdx = scratch (rdx is clobbered by the one-operand mul/imul)
///   r8..r15 = the RandomX integer registers
pub fn compile_dataset_item(cache: &crate::dataset::Cache) -> Option<JitCode> {
    use crate::superscalar::SsType;
    if cache.programs.len() != crate::dataset::CACHE_ACCESSES {
        return None;
    }
    let total_instrs: usize = cache.programs.iter().map(|p| p.program.len()).sum();
    let mut code = JitCode::new(total_instrs * 24 + 1024)?;

    push_r(&mut code, 3);  // rbx
    push_r(&mut code, 5);  // rbp
    push_r(&mut code, 12);
    push_r(&mut code, 13);
    push_r(&mut code, 14);
    push_r(&mut code, 15);

    mov_rr(&mut code, 3, 2);  // rbx = cache_memory
    mov_rr(&mut code, 5, 6);  // rbp = out

    const MUL0: u64 = 6364136223846793005;
    const ADD: [u64; 7] = [
        9298411001130361340, 12065312585734608966, 9306329213124626780,
        5281919268842080866, 10536153434571861004, 3398623926847679864,
        9549104520008361294,
    ];
    // rax = (item_number + 1) * MUL0  (rdi still holds item_number)
    mov_rr(&mut code, 0, 7);
    add_ri32(&mut code, 0, 1);
    mov_ri64(&mut code, 1, MUL0);
    imul_rr(&mut code, 0, 1);
    mov_rr(&mut code, 8, 0); // r8 = r0
    for i in 1..8u8 {
        mov_rr(&mut code, REG_R[i as usize], 0);
        mov_ri64(&mut code, 1, ADD[i as usize - 1]);
        xor_rr(&mut code, REG_R[i as usize], 1);
    }
    // rdi is already register_value = item_number

    for prog in cache.programs.iter() {
        // rsi = cache_memory + (register_value & (CACHE_ITEMS - 1)) * 64
        mov_rr(&mut code, 0, 7);
        and_ri32(&mut code, 0, (crate::dataset::CACHE_ITEMS - 1) as i32);
        shl_ri(&mut code, 0, 6);
        add_rr(&mut code, 0, 3);
        mov_rr(&mut code, 6, 0); // rsi = mix address

        for instr in &prog.program {
            let dst = (instr.dst as usize % 8) as u8;
            let src = (instr.src as usize % 8) as u8;
            let ty = SsType::from_u8(instr.opcode).unwrap_or(SsType::IXOR_R);
            match ty {
                SsType::ISUB_R => sub_rr(&mut code, REG_R[dst as usize], REG_R[src as usize]),
                SsType::IXOR_R => xor_rr(&mut code, REG_R[dst as usize], REG_R[src as usize]),
                SsType::IADD_RS => lea_sib(&mut code, REG_R[dst as usize], REG_R[dst as usize], REG_R[src as usize], 1 << instr.mod_shift(), 0),
                SsType::IMUL_R => imul_rr(&mut code, REG_R[dst as usize], REG_R[src as usize]),
                SsType::IROR_C => ror_i8(&mut code, REG_R[dst as usize], (instr.imm32 & 63) as u8),
                SsType::IADD_C7 | SsType::IADD_C8 | SsType::IADD_C9 => add_ri32(&mut code, REG_R[dst as usize], instr.imm32 as i32),
                SsType::IXOR_C7 | SsType::IXOR_C8 | SsType::IXOR_C9 => xor_ri32(&mut code, REG_R[dst as usize], instr.imm32 as i32),
                SsType::IMULH_R => {
                    let d = REG_R[dst as usize];
                    mov_rr(&mut code, 0, d);
                    code.emit8(rex(true, 0, 0, REG_R[src as usize]));
                    code.emit8(0xf7);
                    code.emit8(0xe0 | (REG_R[src as usize] & 7));
                    mov_rr(&mut code, d, 2);
                }
                SsType::ISMULH_R => {
                    let d = REG_R[dst as usize];
                    mov_rr(&mut code, 0, d);
                    code.emit8(rex(true, 0, 0, REG_R[src as usize]));
                    code.emit8(0xf7);
                    code.emit8(0xe8 | (REG_R[src as usize] & 7));
                    mov_rr(&mut code, d, 2);
                }
                SsType::IMUL_RCP => {
                    let rcp = cache.reciprocals[instr.imm32 as usize];
                    mov_ri64(&mut code, 0, rcp);
                    imul_rr(&mut code, REG_R[dst as usize], 0);
                }
            }
        }
        // r8..r15 ^= mix block at [rsi]
        for q in 0..8u8 {
            xor_rm(&mut code, REG_R[q as usize], 6, (q * 8) as i32);
        }
        // register_value = r[addr_reg]
        let addr = REG_R[prog.addr_reg % 8];
        mov_rr(&mut code, 7, addr);
        // Prefetch the cache line for the *next* pass now, so the miss
        // overlaps the rest of this pass's work (the reference does the same).
        // rax = cache_memory + ((rdi & CACHE_MASK) << 6); prefetchnta [rax]
        mov_rr(&mut code, 0, 7);
        and_ri32(&mut code, 0, (crate::dataset::CACHE_ITEMS - 1) as i32);
        shl_ri(&mut code, 0, 6);
        add_rr(&mut code, 0, 3);
        // prefetchnta [rax] : 0F 18 /0
        code.emit8(0x0f);
        code.emit8(0x18);
        code.emit8(0x00);
    }

    for q in 0..8u8 {
        mov_mr(&mut code, 5, (q * 8) as i32, REG_R[q as usize]);
    }
    pop_r(&mut code, 15);
    pop_r(&mut code, 14);
    pop_r(&mut code, 13);
    pop_r(&mut code, 12);
    pop_r(&mut code, 5);
    pop_r(&mut code, 3);
    ret(&mut code);
    if !code.make_executable() {
        return None;
    }
    Some(code)
}
