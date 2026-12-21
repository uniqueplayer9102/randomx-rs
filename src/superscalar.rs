//! SuperscalarHash generator — a faithful port of RandomX's `superscalar.cpp`.
//!
//! The generator simulates a 3-port Ivy Bridge-like CPU and emits a random
//! instruction sequence which is later interpreted/JIT-ed to build the dataset.
//! The generated program is part of the *consensus* (the dataset is derived from
//! it), so the RNG consumption order and every rule must match the reference
//! exactly.


pub const SUPERSCALAR_LATENCY: usize = 170;
pub const SUPERSCALAR_MAX_SIZE: usize = 3 * SUPERSCALAR_LATENCY + 2;
pub const CYCLE_MAP_SIZE: usize = SUPERSCALAR_LATENCY + 4;
const LOOK_FORWARD_CYCLES: i32 = 4;
const MAX_THROWAWAY_COUNT: i32 = 256;

/// BlakeGenerator: a simple PRNG over a 64-byte state, rehashed with Blake2b-512.
pub struct Blake2Generator {
    data: [u8; 64],
    data_index: usize,
}

impl Blake2Generator {
    pub fn new(seed: &[u8], nonce: u32) -> Self {
        let mut data = [0u8; 64];
        let n = seed.len().min(60);
        data[..n].copy_from_slice(&seed[..n]);
        data[60..64].copy_from_slice(&nonce.to_le_bytes());
        Blake2Generator { data, data_index: 64 }
    }

    #[inline]
    fn check_data(&mut self, bytes_needed: usize) {
        if self.data_index + bytes_needed > 64 {
            self.data = crate::blake2b::blake2b_512(&self.data);
            self.data_index = 0;
        }
    }

    #[inline]
    pub fn get_byte(&mut self) -> u8 {
        self.check_data(1);
        let b = self.data[self.data_index];
        self.data_index += 1;
        b
    }

    #[inline]
    pub fn get_u32(&mut self) -> u32 {
        self.check_data(4);
        let v = u32::from_le_bytes(self.data[self.data_index..self.data_index + 4].try_into().unwrap());
        self.data_index += 4;
        v
    }
}

/// RandomX CSS instruction type (encoding numbers matter: they are written to
/// the program buffer and hashed by the reference tests).
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(non_camel_case_types)]
pub enum SsType {
    ISUB_R = 0,
    IXOR_R = 1,
    IADD_RS = 2,
    IMUL_R = 3,
    IROR_C = 4,
    IADD_C7 = 5,
    IXOR_C7 = 6,
    IADD_C8 = 7,
    IXOR_C8 = 8,
    IADD_C9 = 9,
    IXOR_C9 = 10,
    IMULH_R = 11,
    ISMULH_R = 12,
    IMUL_RCP = 13,
}

impl SsType {
    pub fn from_u8(v: u8) -> Option<SsType> {
        use SsType::*;
        Some(match v {
            0 => ISUB_R,
            1 => IXOR_R,
            2 => IADD_RS,
            3 => IMUL_R,
            4 => IROR_C,
            5 => IADD_C7,
            6 => IXOR_C7,
            7 => IADD_C8,
            8 => IXOR_C8,
            9 => IADD_C9,
            10 => IXOR_C9,
            11 => IMULH_R,
            12 => ISMULH_R,
            13 => IMUL_RCP,
            _ => return None,
        })
    }
}

fn is_mul(t: SsType) -> bool {
    matches!(t, SsType::IMUL_R | SsType::IMULH_R | SsType::ISMULH_R | SsType::IMUL_RCP)
}

/// The wire format of a superscalar instruction: 8 bytes, same layout as
/// `randomx::Instruction` (opcode, dst, src, mod, imm32).
#[derive(Clone, Copy, Default, Debug)]
pub struct SsInstr {
    pub opcode: u8,
    pub dst: u8,
    pub src: u8,
    pub mod_: u8,
    pub imm32: u32,
}

impl SsInstr {
    pub fn to_bytes(&self) -> [u8; 8] {
        let mut b = [0u8; 8];
        b[0] = self.opcode;
        b[1] = self.dst;
        b[2] = self.src;
        b[3] = self.mod_;
        b[4..8].copy_from_slice(&self.imm32.to_le_bytes());
        b
    }
    #[inline]
    pub fn mod_shift(&self) -> u32 {
        ((self.mod_ >> 2) & 3) as u32
    }
    #[inline]
    pub fn mod_mem(&self) -> u32 {
        (self.mod_ & 3) as u32
    }
}

pub struct SuperscalarProgram {
    pub program: Vec<SsInstr>,
    pub addr_reg: usize,
}

impl SuperscalarProgram {
    pub fn size(&self) -> usize {
        self.program.len()
    }
    /// Serialize the instruction buffer exactly as the reference does: 8 bytes per instruction.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.program.len() * 8);
        for i in &self.program {
            out.extend_from_slice(&i.to_bytes());
        }
        out
    }
}

// ---------------------------------------------------------------------------
// CPU model
// ---------------------------------------------------------------------------

const P0: u8 = 1;
const P1: u8 = 2;
const P5: u8 = 4;
const P01: u8 = P0 | P1;
const P05: u8 = P0 | P5;
const P015: u8 = P0 | P1 | P5;

#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MacroOp {
    size: i32,
    latency: i32,
    uop1: u8,
    uop2: u8,
    dependent: bool,
}

impl MacroOp {
    const fn new(size: i32, latency: i32, uop1: u8, uop2: u8) -> Self {
        MacroOp { size, latency, uop1, uop2, dependent: false }
    }
    const fn dep(mut self) -> Self {
        self.dependent = true;
        self
    }
    #[inline]
    fn is_simple(&self) -> bool {
        self.uop2 == 0
    }
    #[inline]
    fn is_eliminated(&self) -> bool {
        self.uop1 == 0
    }
}

#[allow(dead_code)]
const ADD_RR: MacroOp = MacroOp::new(3, 1, P015, 0);
const SUB_RR: MacroOp = MacroOp::new(3, 1, P015, 0);
const XOR_RR: MacroOp = MacroOp::new(3, 1, P015, 0);
const IMUL_R: MacroOp = MacroOp::new(3, 4, P1, P5);
const IMUL_RR: MacroOp = MacroOp::new(4, 3, P1, 0);
const LEA_SIB: MacroOp = MacroOp::new(4, 1, P01, 0);
const ROR_RI: MacroOp = MacroOp::new(4, 1, P05, 0);
const ADD_RI: MacroOp = MacroOp::new(7, 1, P015, 0);
const XOR_RI: MacroOp = MacroOp::new(7, 1, P015, 0);
const MOV_RR: MacroOp = MacroOp::new(3, 0, 0, 0);
const MOV_RI64: MacroOp = MacroOp::new(10, 1, P015, 0);

#[derive(Clone, Copy)]
struct InstrInfo {
    ty: SsType,
    ops: &'static [MacroOp],
    src_op: i32,
    dst_op: i32,
    result_op: i32,
}

const ISUB_R_INFO: InstrInfo = InstrInfo { ty: SsType::ISUB_R, ops: &[SUB_RR], src_op: 0, dst_op: 0, result_op: 0 };
const IXOR_R_INFO: InstrInfo = InstrInfo { ty: SsType::IXOR_R, ops: &[XOR_RR], src_op: 0, dst_op: 0, result_op: 0 };
const IADD_RS_INFO: InstrInfo = InstrInfo { ty: SsType::IADD_RS, ops: &[LEA_SIB], src_op: 0, dst_op: 0, result_op: 0 };
const IMUL_R_INFO: InstrInfo = InstrInfo { ty: SsType::IMUL_R, ops: &[IMUL_RR], src_op: 0, dst_op: 0, result_op: 0 };
const IROR_C_INFO: InstrInfo = InstrInfo { ty: SsType::IROR_C, ops: &[ROR_RI], src_op: -1, dst_op: 0, result_op: 0 };
const IADD_C7_INFO: InstrInfo = InstrInfo { ty: SsType::IADD_C7, ops: &[ADD_RI], src_op: -1, dst_op: 0, result_op: 0 };
const IXOR_C7_INFO: InstrInfo = InstrInfo { ty: SsType::IXOR_C7, ops: &[XOR_RI], src_op: -1, dst_op: 0, result_op: 0 };
const IADD_C8_INFO: InstrInfo = InstrInfo { ty: SsType::IADD_C8, ops: &[ADD_RI], src_op: -1, dst_op: 0, result_op: 0 };
const IXOR_C8_INFO: InstrInfo = InstrInfo { ty: SsType::IXOR_C8, ops: &[XOR_RI], src_op: -1, dst_op: 0, result_op: 0 };
const IADD_C9_INFO: InstrInfo = InstrInfo { ty: SsType::IADD_C9, ops: &[ADD_RI], src_op: -1, dst_op: 0, result_op: 0 };
const IXOR_C9_INFO: InstrInfo = InstrInfo { ty: SsType::IXOR_C9, ops: &[XOR_RI], src_op: -1, dst_op: 0, result_op: 0 };
const IMULH_R_INFO: InstrInfo = InstrInfo { ty: SsType::IMULH_R, ops: &[MOV_RR, IMUL_R, MOV_RR], src_op: 1, dst_op: 0, result_op: 1 };
const ISMULH_R_INFO: InstrInfo = InstrInfo { ty: SsType::ISMULH_R, ops: &[MOV_RR, IMUL_R, MOV_RR], src_op: 1, dst_op: 0, result_op: 1 };
const IMUL_RCP_INFO: InstrInfo = InstrInfo { ty: SsType::IMUL_RCP, ops: &[MOV_RI64, IMUL_RR_DEP], src_op: -1, dst_op: 1, result_op: 1 };
// A dependent macro-op: latency 4 (mov 1 + imul 3) is expressed at instruction level in the reference.
const IMUL_RR_DEP: MacroOp = MacroOp::new(4, 3, P1, 0).dep();

const DECODE_484: [i32; 3] = [4, 8, 4];
const DECODE_7333: [i32; 4] = [7, 3, 3, 3];
const DECODE_3733: [i32; 4] = [3, 7, 3, 3];
const DECODE_493: [i32; 3] = [4, 9, 3];
const DECODE_4444: [i32; 4] = [4, 4, 4, 4];
const DECODE_3310: [i32; 3] = [3, 3, 10];

#[allow(dead_code)]
const NORMAL_BUFFERS: [&[i32]; 4] = [&DECODE_484, &DECODE_7333, &DECODE_3733, &DECODE_493];

#[derive(Clone, Copy, PartialEq, Eq)]
enum BufferKind {
    Default,
    B484,
    B7333,
    B3733,
    B493,
    B4444,
    B3310,
}

impl BufferKind {
    fn counts(self) -> &'static [i32] {
        match self {
            BufferKind::Default => &[],
            BufferKind::B484 => &DECODE_484,
            BufferKind::B7333 => &DECODE_7333,
            BufferKind::B3733 => &DECODE_3733,
            BufferKind::B493 => &DECODE_493,
            BufferKind::B4444 => &DECODE_4444,
            BufferKind::B3310 => &DECODE_3310,
        }
    }
    fn index(self) -> i32 {
        match self {
            BufferKind::Default => -1,
            BufferKind::B484 => 0,
            BufferKind::B7333 => 1,
            BufferKind::B3733 => 2,
            BufferKind::B493 => 3,
            BufferKind::B4444 => 4,
            BufferKind::B3310 => 5,
        }
    }
    fn fetch_next(self, last: SsType, cycle: i32, mul_count: i32, gen: &mut Blake2Generator) -> BufferKind {
        // IMULH: next configuration must be 3-3-10
        if last == SsType::IMULH_R || last == SsType::ISMULH_R {
            return BufferKind::B3310;
        }
        // Saturate the multiplication port: 4-4-4-4 if multiplications <= cycles
        if mul_count < cycle + 1 {
            return BufferKind::B4444;
        }
        if last == SsType::IMUL_RCP {
            return if gen.get_byte() & 1 != 0 { BufferKind::B484 } else { BufferKind::B493 };
        }
        let idx = (gen.get_byte() & 3) as usize;
        match idx {
            0 => BufferKind::B484,
            1 => BufferKind::B7333,
            2 => BufferKind::B3733,
            _ => BufferKind::B493,
        }
    }
}

#[derive(Clone, Copy)]
struct RegInfo {
    latency: i32,
    last_op_group: i32,
    last_op_par: i32,
}

impl RegInfo {
    fn new() -> Self {
        RegInfo { latency: 0, last_op_group: -1, last_op_par: -1 }
    }
}

#[derive(Clone, Copy)]
struct CurrentInstr {
    info: &'static InstrInfo,
    src: i32,
    dst: i32,
    mod_: u8,
    imm32: u32,
    op_group: i32,
    op_group_par: i32,
    can_reuse: bool,
    group_par_is_source: bool,
}

const NOP_INFO: InstrInfo = InstrInfo { ty: SsType::ISUB_R, ops: &[], src_op: 0, dst_op: 0, result_op: 0 };

impl CurrentInstr {
    fn null() -> Self {
        CurrentInstr {
            info: &NOP_INFO,
            src: -1,
            dst: -1,
            mod_: 0,
            imm32: 0,
            op_group: -1,
            op_group_par: -1,
            can_reuse: false,
            group_par_is_source: false,
        }
    }
    fn size(&self) -> i32 {
        self.info.ops.len() as i32
    }
    fn reset(&mut self) {
        self.src = -1;
        self.dst = -1;
        self.can_reuse = false;
        self.group_par_is_source = false;
    }
}

fn info_for(ty: SsType) -> &'static InstrInfo {
    use SsType::*;
    match ty {
        ISUB_R => &ISUB_R_INFO,
        IXOR_R => &IXOR_R_INFO,
        IADD_RS => &IADD_RS_INFO,
        IMUL_R => &IMUL_R_INFO,
        IROR_C => &IROR_C_INFO,
        IADD_C7 => &IADD_C7_INFO,
        IXOR_C7 => &IXOR_C7_INFO,
        IADD_C8 => &IADD_C8_INFO,
        IXOR_C8 => &IXOR_C8_INFO,
        IADD_C9 => &IADD_C9_INFO,
        IXOR_C9 => &IXOR_C9_INFO,
        IMULH_R => &IMULH_R_INFO,
        ISMULH_R => &ISMULH_R_INFO,
        IMUL_RCP => &IMUL_RCP_INFO,
    }
}

fn create_instr(cur: &mut CurrentInstr, ty: SsType, gen: &mut Blake2Generator) {
    use SsType::*;
    cur.info = info_for(ty);
    cur.reset();
    cur.imm32 = 0;
    cur.mod_ = 0;
    cur.op_group = -1;
    cur.op_group_par = -1;
    match ty {
        ISUB_R => {
            cur.op_group = IADD_RS as i32;
            cur.group_par_is_source = true;
        }
        IXOR_R => {
            cur.op_group = IXOR_R as i32;
            cur.group_par_is_source = true;
        }
        IADD_RS => {
            cur.mod_ = gen.get_byte();
            cur.op_group = IADD_RS as i32;
            cur.group_par_is_source = true;
        }
        IMUL_R => {
            cur.op_group = IMUL_R as i32;
            cur.group_par_is_source = true;
        }
        IROR_C => {
            loop {
                cur.imm32 = (gen.get_byte() & 63) as u32;
                if cur.imm32 != 0 {
                    break;
                }
            }
            cur.op_group = IROR_C as i32;
        }
        IADD_C7 | IADD_C8 | IADD_C9 => {
            cur.imm32 = gen.get_u32();
            cur.op_group = IADD_C7 as i32;
        }
        IXOR_C7 | IXOR_C8 | IXOR_C9 => {
            cur.imm32 = gen.get_u32();
            cur.op_group = IXOR_C7 as i32;
        }
        IMULH_R | ISMULH_R => {
            // Reference order: canReuse_=true; mod_=0; imm32_=0; opGroup_=type; opGroupPar_=gen.getUInt32()
            cur.can_reuse = true;
            cur.op_group = ty as i32;
            cur.op_group_par = gen.get_u32() as i32;
        }
        IMUL_RCP => {
            loop {
                cur.imm32 = gen.get_u32();
                if !is_zero_or_power_of_2(cur.imm32 as u64) {
                    break;
                }
            }
            cur.op_group = IMUL_RCP as i32;
        }
    }
}

fn create_for_slot(cur: &mut CurrentInstr, gen: &mut Blake2Generator, slot_size: i32, fetch_type: i32, is_last: bool) {
    use SsType::*;
    // Selection mirrors the reference's `slot_*` arrays (order matters: it is
    // what the RNG index maps into).
    let ty = match slot_size {
        3 => {
            if is_last {
                // slot_3L = { ISUB_R, IXOR_R, IMULH_R, ISMULH_R }
                match gen.get_byte() & 3 {
                    0 => ISUB_R,
                    2 => IMULH_R,
                    3 => ISMULH_R,
                    _ => IXOR_R,
                }
            } else {
                // slot_3 = { ISUB_R, IXOR_R }
                if gen.get_byte() & 1 == 0 {
                    ISUB_R
                } else {
                    IXOR_R
                }
            }
        }
        4 => {
            if fetch_type == 4 && !is_last {
                IMUL_R
            } else {
                // slot_4 = { IROR_C, IADD_RS }
                if gen.get_byte() & 1 == 0 {
                    IROR_C
                } else {
                    IADD_RS
                }
            }
        }
        7 => {
            // slot_7 = { IXOR_C7, IADD_C7 }
            if gen.get_byte() & 1 == 0 {
                IXOR_C7
            } else {
                IADD_C7
            }
        }
        8 => {
            // slot_8 = { IXOR_C8, IADD_C8 }
            if gen.get_byte() & 1 == 0 {
                IXOR_C8
            } else {
                IADD_C8
            }
        }
        9 => {
            // slot_9 = { IXOR_C9, IADD_C9 }
            if gen.get_byte() & 1 == 0 {
                IXOR_C9
            } else {
                IADD_C9
            }
        }
        10 => IMUL_RCP,
        _ => unreachable!(),
    };
    create_instr(cur, ty, gen);
}

fn is_zero_or_power_of_2(x: u64) -> bool {
    x & (x.wrapping_sub(1)) == 0
}

fn select_from(avail: &[i32], gen: &mut Blake2Generator) -> i32 {
    if avail.len() == 1 {
        avail[0]
    } else {
        avail[(gen.get_u32() as usize) % avail.len()]
    }
}

fn select_source(cur: &mut CurrentInstr, cycle: i32, regs: &[RegInfo; 8], gen: &mut Blake2Generator) -> bool {
    let mut avail: [i32; 8] = [0; 8];
    let mut n = 0;
    for i in 0..8 {
        if regs[i].latency <= cycle {
            avail[n] = i as i32;
            n += 1;
        }
    }
    if n == 0 {
        return false;
    }
    if n == 2 && cur.info.ty == SsType::IADD_RS {
        if avail[0] == 5 || avail[1] == 5 {
            cur.src = 5;
            cur.op_group_par = 5;
            return true;
        }
    }
    let r = select_from(&avail[..n], gen);
    cur.src = r;
    if cur.group_par_is_source {
        cur.op_group_par = r;
    }
    true
}

fn select_destination(cur: &mut CurrentInstr, cycle: i32, allow_chained_mul: bool, regs: &[RegInfo; 8], gen: &mut Blake2Generator) -> bool {
    let mut avail: [i32; 8] = [0; 8];
    let mut n = 0;
    for i in 0..8 {
        let ri = &regs[i];
        if ri.latency <= cycle
            && (cur.can_reuse || i as i32 != cur.src)
            && (allow_chained_mul || cur.op_group != SsType::IMUL_R as i32 || ri.last_op_group != SsType::IMUL_R as i32)
            && (ri.last_op_group != cur.op_group || ri.last_op_par != cur.op_group_par)
            && (cur.info.ty != SsType::IADD_RS || i != 5)
        {
            avail[n] = i as i32;
            n += 1;
        }
    }
    if n == 0 {
        return false;
    }
    cur.dst = select_from(&avail[..n], gen);
    true
}

fn schedule_uop<const COMMIT: bool>(uop: u8, port_busy: &mut [[u8; 3]; CYCLE_MAP_SIZE], mut cycle: i32) -> i32 {
    while (cycle as usize) < CYCLE_MAP_SIZE {
        let c = cycle as usize;
        if (uop & P5) != 0 && port_busy[c][2] == 0 {
            if COMMIT {
                port_busy[c][2] = uop;
            }
            return cycle;
        }
        if (uop & P0) != 0 && port_busy[c][0] == 0 {
            if COMMIT {
                port_busy[c][0] = uop;
            }
            return cycle;
        }
        if (uop & P1) != 0 && port_busy[c][1] == 0 {
            if COMMIT {
                port_busy[c][1] = uop;
            }
            return cycle;
        }
        cycle += 1;
    }
    -1
}

fn schedule_mop<const COMMIT: bool>(mop: &MacroOp, port_busy: &mut [[u8; 3]; CYCLE_MAP_SIZE], mut cycle: i32, dep_cycle: i32) -> i32 {
    if mop.dependent {
        cycle = cycle.max(dep_cycle);
    }
    if mop.is_eliminated() {
        return cycle;
    } else if mop.is_simple() {
        schedule_uop::<COMMIT>(mop.uop1, port_busy, cycle)
    } else {
        while (cycle as usize) < CYCLE_MAP_SIZE {
            let c1 = schedule_uop::<false>(mop.uop1, port_busy, cycle);
            let c2 = schedule_uop::<false>(mop.uop2, port_busy, cycle);
            if c1 >= 0 && c1 == c2 {
                if COMMIT {
                    schedule_uop::<true>(mop.uop1, port_busy, c1);
                    schedule_uop::<true>(mop.uop2, port_busy, c2);
                }
                return c1;
            }
            cycle += 1;
        }
        -1
    }
}

pub fn generate_superscalar(gen: &mut Blake2Generator) -> SuperscalarProgram {
    let mut port_busy = [[0u8; 3]; CYCLE_MAP_SIZE];
    let mut registers = [RegInfo::new(); 8];
    let mut decode_buffer = BufferKind::Default;
    let mut current = CurrentInstr::null();
    let mut macro_op_index: i32 = 0;
    let mut cycle: i32 = 0;
    let mut dep_cycle: i32 = 0;
    let mut ports_saturated = false;
    let mut program_size: usize = 0;
    let mut mul_count: i32 = 0;
    let mut decode_cycle: i32 = 0;
    let mut throw_away_count: i32 = 0;
    let mut program: Vec<SsInstr> = Vec::with_capacity(SUPERSCALAR_MAX_SIZE);

    while decode_cycle < SUPERSCALAR_LATENCY as i32 && !ports_saturated && program_size < SUPERSCALAR_MAX_SIZE {
        let last_type = current.info.ty;
        decode_buffer = decode_buffer.fetch_next(last_type, decode_cycle, mul_count, gen);
        let counts = decode_buffer.counts();
        let fetch_index = decode_buffer.index();
        let buffer_size = counts.len() as i32;
        let mut buffer_index: i32 = 0;

        while buffer_index < buffer_size {
            let top_cycle = cycle;

            if macro_op_index >= current.size() {
                if ports_saturated || program_size >= SUPERSCALAR_MAX_SIZE {
                    break;
                }
                create_for_slot(
                    &mut current,
                    gen,
                    counts[buffer_index as usize],
                    fetch_index,
                    buffer_index == buffer_size - 1,
                );
                macro_op_index = 0;
            }

            let mop = current.info.ops[macro_op_index as usize];
            let mut schedule_cycle = schedule_mop::<false>(&mop, &mut port_busy, cycle, dep_cycle);
            if schedule_cycle < 0 {
                ports_saturated = true;
                break;
            }

            if macro_op_index == current.info.src_op {
                let mut forward = 0;
                while forward < LOOK_FORWARD_CYCLES && !select_source(&mut current, schedule_cycle, &registers, gen) {
                    forward += 1;
                    schedule_cycle += 1;
                    cycle += 1;
                }
                if forward == LOOK_FORWARD_CYCLES {
                    if throw_away_count < MAX_THROWAWAY_COUNT {
                        throw_away_count += 1;
                        macro_op_index = current.size();
                        continue;
                    }
                    current = CurrentInstr::null();
                    break;
                }
            }
            if macro_op_index == current.info.dst_op {
                let mut forward = 0;
                while forward < LOOK_FORWARD_CYCLES
                    && !select_destination(&mut current, schedule_cycle, throw_away_count > 0, &registers, gen)
                {
                    forward += 1;
                    schedule_cycle += 1;
                    cycle += 1;
                }
                if forward == LOOK_FORWARD_CYCLES {
                    if throw_away_count < MAX_THROWAWAY_COUNT {
                        throw_away_count += 1;
                        macro_op_index = current.size();
                        continue;
                    }
                    current = CurrentInstr::null();
                    break;
                }
            }
            throw_away_count = 0;

            schedule_cycle = schedule_mop::<true>(&mop, &mut port_busy, schedule_cycle, schedule_cycle);
            if schedule_cycle < 0 {
                ports_saturated = true;
                break;
            }

            dep_cycle = schedule_cycle + mop.latency;

            if macro_op_index == current.info.result_op {
                let dst = current.dst;
                let ri = &mut registers[dst as usize];
                ri.latency = dep_cycle;
                ri.last_op_group = current.op_group;
                ri.last_op_par = current.op_group_par;
            }
            buffer_index += 1;
            macro_op_index += 1;

            if schedule_cycle >= SUPERSCALAR_LATENCY as i32 {
                ports_saturated = true;
            }
            cycle = top_cycle;

            if macro_op_index >= current.size() {
                program.push(SsInstr {
                    opcode: current.info.ty as u8,
                    dst: current.dst as u8,
                    src: if current.src >= 0 { current.src as u8 } else { current.dst as u8 },
                    mod_: current.mod_,
                    imm32: current.imm32,
                });
                program_size += 1;
                if is_mul(current.info.ty) {
                    mul_count += 1;
                }
            }
        }
        cycle += 1;
        decode_cycle += 1;
    }

    // Address register: the register with the longest ASIC dependency chain.
    let mut asic = [0i32; 8];
    for instr in &program {
        let dst = instr.dst as usize;
        let src = instr.src as usize;
        let lat_dst = asic[dst] + 1;
        let lat_src = if dst != src { asic[src] + 1 } else { 0 };
        asic[dst] = lat_dst.max(lat_src);
    }
    let mut best = 0;
    let mut addr_reg = 0;
    for i in 0..8 {
        if asic[i] > best {
            best = asic[i];
            addr_reg = i;
        }
    }
    let _ = SsType::from_u8(0);
    SuperscalarProgram { program, addr_reg }
}

/// Execute a superscalar program on 8 integer registers.
/// `reciprocals[i]` is the reciprocal for IMUL_RCP whose imm32 was replaced by `i`.
pub fn execute_superscalar(r: &mut [u64; 8], prog: &SuperscalarProgram, reciprocals: &[u64]) {
    for instr in &prog.program {
        let dst = instr.dst as usize;
        let src = instr.src as usize;
        let ty = SsType::from_u8(instr.opcode).unwrap();
        match ty {
            SsType::ISUB_R => r[dst] = r[dst].wrapping_sub(r[src]),
            SsType::IXOR_R => r[dst] ^= r[src],
            SsType::IADD_RS => r[dst] = r[dst].wrapping_add(r[src] << instr.mod_shift()),
            SsType::IMUL_R => r[dst] = r[dst].wrapping_mul(r[src]),
            SsType::IROR_C => r[dst] = r[dst].rotate_right(instr.imm32 & 63),
            SsType::IADD_C7 | SsType::IADD_C8 | SsType::IADD_C9 => {
                r[dst] = r[dst].wrapping_add((instr.imm32 as i32 as i64) as u64)
            }
            SsType::IXOR_C7 | SsType::IXOR_C8 | SsType::IXOR_C9 => {
                r[dst] ^= (instr.imm32 as i32 as i64) as u64
            }
            SsType::IMULH_R => r[dst] = mulh(r[dst], r[src]),
            SsType::ISMULH_R => r[dst] = smulh(r[dst] as i64, r[src] as i64) as u64,
            SsType::IMUL_RCP => {
                if instr.imm32 == 0 {
                    // Should never happen for generated programs; reference would use a table lookup.
                }
                r[dst] = r[dst].wrapping_mul(reciprocals[instr.imm32 as usize]);
            }
        }
    }
}

#[inline]
pub fn mulh(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) >> 64) as u64
}

#[inline]
pub fn smulh(a: i64, b: i64) -> i64 {
    ((a as i128 * b as i128) >> 64) as i64
}
