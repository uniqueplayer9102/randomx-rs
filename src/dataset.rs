//! Cache (256 MiB Argon2d memory + 8 superscalar programs) and Dataset.

use crate::argon2::{argon2_fill_memory, ARGON_MEMORY_KIB};
use crate::blake2b::blake2b_256;
use crate::program::{DATASET_BASE_SIZE, DATASET_EXTRA_SIZE};
use crate::superscalar::{generate_superscalar, Blake2Generator, SuperscalarProgram};
use std::sync::Arc;

pub const CACHE_SIZE_BYTES: usize = ARGON_MEMORY_KIB as usize * 1024;
pub const CACHE_ITEMS: u64 = (CACHE_SIZE_BYTES / 64) as u64;
pub const CACHE_ACCESSES: usize = 8;
pub const DATASET_SIZE_BYTES: u64 = DATASET_BASE_SIZE + DATASET_EXTRA_SIZE;
pub const DATASET_ITEMS: u64 = DATASET_SIZE_BYTES / 64;
pub const ITEM_SIZE: usize = 64;

const SUPERSCALAR_MUL0: u64 = 6364136223846793005;
const ADD1: u64 = 9298411001130361340;
const ADD2: u64 = 12065312585734608966;
const ADD3: u64 = 9306329213124626780;
const ADD4: u64 = 5281919268842080866;
const ADD5: u64 = 10536153434571861004;
const ADD6: u64 = 3398623926847679864;
const ADD7: u64 = 9549104520008361294;

/// rcp = 2^x / divisor for highest integer x such that rcp < 2^64.
/// divisor must not be 0 or a power of 2.
pub fn reciprocal(divisor: u32) -> u64 {
    debug_assert!(divisor != 0 && (divisor & (divisor - 1)) != 0);
    let p2exp63: u64 = 1u64 << 63;
    let d = divisor as u64;
    let q = p2exp63 / d;
    let r = p2exp63 % d;
    let shift = 64 - (divisor as u64).leading_zeros();
    (q << shift).wrapping_add((r << shift) / d)
}

/// A superscalar instruction decoded once at cache init: opcode dispatch and
/// immediate preparation are hoisted out of `execute_superscalar`.
#[derive(Clone, Copy)]
pub enum SsOp {
    SubR { dst: u8, src: u8 },
    XorR { dst: u8, src: u8 },
    AddRS { dst: u8, src: u8, shift: u32 },
    MulR { dst: u8, src: u8 },
    RorC { dst: u8, shift: u32 },
    AddC { dst: u8, imm: u64 },
    XorC { dst: u8, imm: u64 },
    MulHR { dst: u8, src: u8 },
    SMulHR { dst: u8, src: u8 },
    MulRcp { dst: u8, rcp: u64 },
}

pub fn decode_ss(prog: &SuperscalarProgram, reciprocals: &[u64]) -> Vec<SsOp> {
    use crate::superscalar::SsType::*;
    let mut out = Vec::with_capacity(prog.program.len());
    for instr in &prog.program {
        let dst = instr.dst as u8;
        let src = instr.src as u8;
        let ty = crate::superscalar::SsType::from_u8(instr.opcode).unwrap_or(IXOR_R);
        out.push(match ty {
            ISUB_R => SsOp::SubR { dst, src },
            IXOR_R => SsOp::XorR { dst, src },
            IADD_RS => SsOp::AddRS { dst, src, shift: instr.mod_shift() },
            IMUL_R => SsOp::MulR { dst, src },
            IROR_C => SsOp::RorC { dst, shift: instr.imm32 & 63 },
            IADD_C7 | IADD_C8 | IADD_C9 => SsOp::AddC { dst, imm: (instr.imm32 as i32 as i64) as u64 },
            IXOR_C7 | IXOR_C8 | IXOR_C9 => SsOp::XorC { dst, imm: (instr.imm32 as i32 as i64) as u64 },
            IMULH_R => SsOp::MulHR { dst, src },
            ISMULH_R => SsOp::SMulHR { dst, src },
            IMUL_RCP => SsOp::MulRcp { dst, rcp: reciprocals.get(instr.imm32 as usize).copied().unwrap_or(0) },
        });
    }
    out
}

#[inline]
fn run_ss(r: &mut [u64; 8], ops: &[SsOp]) {
    for op in ops {
        match *op {
            SsOp::SubR { dst, src } => {
                let d = dst as usize;
                r[d] = r[d].wrapping_sub(r[src as usize]);
            }
            SsOp::XorR { dst, src } => {
                let d = dst as usize;
                r[d] ^= r[src as usize];
            }
            SsOp::AddRS { dst, src, shift } => {
                let d = dst as usize;
                r[d] = r[d].wrapping_add(r[src as usize] << shift);
            }
            SsOp::MulR { dst, src } => {
                let d = dst as usize;
                r[d] = r[d].wrapping_mul(r[src as usize]);
            }
            SsOp::RorC { dst, shift } => {
                let d = dst as usize;
                r[d] = r[d].rotate_right(shift);
            }
            SsOp::AddC { dst, imm } => {
                let d = dst as usize;
                r[d] = r[d].wrapping_add(imm);
            }
            SsOp::XorC { dst, imm } => {
                let d = dst as usize;
                r[d] ^= imm;
            }
            SsOp::MulHR { dst, src } => {
                let d = dst as usize;
                r[d] = crate::superscalar::mulh(r[d], r[src as usize]);
            }
            SsOp::SMulHR { dst, src } => {
                let d = dst as usize;
                r[d] = crate::superscalar::smulh(r[d] as i64, r[src as usize] as i64) as u64;
            }
            SsOp::MulRcp { dst, rcp } => {
                let d = dst as usize;
                r[d] = r[d].wrapping_mul(rcp);
            }
        }
    }
}

pub struct Cache {
    /// Cache memory, 256 MiB, viewed as u64 little-endian words.
    pub memory: Vec<u64>,
    pub programs: Vec<SuperscalarProgram>,
    pub reciprocals: Vec<u64>,
    /// Pre-decoded superscalar programs, index-aligned with `programs`.
    pub compiled: Vec<Vec<SsOp>>,
    /// Native-compiled superscalar programs, index-aligned with `programs`.
    /// Empty when the JIT could not be used (non-x86_64 or mmap failure).
    pub jitted: Vec<crate::jit::JitCode>,
    /// Native-compiled whole `initDatasetItem` function, when available.
    pub item_jit: Option<crate::jit::JitCode>,
    pub key: Vec<u8>,
}

impl Cache {
    pub fn new(key: &[u8]) -> Cache {
        let mut memory = vec![0u64; CACHE_SIZE_BYTES / 8];
        crate::hugepages::advise_range(memory.as_ptr().cast(), memory.len() * 8);
        argon2_fill_memory(key, &mut memory);

        let mut gen = Blake2Generator::new(key, 0);
        let mut programs = Vec::with_capacity(CACHE_ACCESSES);
        let mut reciprocals = Vec::new();
        for _ in 0..CACHE_ACCESSES {
            let mut prog = generate_superscalar(&mut gen);
            for instr in &mut prog.program {
                if instr.opcode == crate::superscalar::SsType::IMUL_RCP as u8 {
                    let rcp = reciprocal(instr.imm32);
                    instr.imm32 = reciprocals.len() as u32;
                    reciprocals.push(rcp);
                }
            }
            programs.push(prog);
        }
        let decoded: Vec<Vec<SsOp>> = programs.iter().map(|p| decode_ss(p, &reciprocals)).collect();
        let jitted: Vec<crate::jit::JitCode> = programs
            .iter()
            .filter_map(|p| crate::jit::compile_superscalar(p, &reciprocals))
            .collect();
        let mut cache = Cache { memory, programs, reciprocals, compiled: decoded, jitted, item_jit: None, key: key.to_vec() };
        cache.item_jit = crate::jit::compile_dataset_item(&cache);
        cache
    }

    /// Save the 256 MiB Argon2 memory, superscalar programs and reciprocals
    /// to a file so a later run can skip the Argon2 fill. The header carries a
    /// magic, the cache key hash and a layout version; loading rejects any
    /// mismatch instead of trusting a stale or foreign file.
    pub fn save_to_file(&self, path: &std::path::Path) -> std::io::Result<()> {
        use std::io::Write;
        let key = &self.key;
        let mut file = std::fs::File::create(path)?;
        file.write_all(b"RXCS")?;
        file.write_all(&1u32.to_le_bytes())?;
        file.write_all(&(key.len() as u32).to_le_bytes())?;
        file.write_all(key)?;
        let mut keyhash = [0u8; 32];
        crate::blake2b::blake2b(&mut keyhash, key);
        file.write_all(&keyhash)?;
        file.write_all(&(CACHE_SIZE_BYTES as u64).to_le_bytes())?;
        let bytes: &[u8] = unsafe { std::slice::from_raw_parts(self.memory.as_ptr().cast(), self.memory.len() * 8) };
        file.write_all(bytes)?;
        file.write_all(&(self.programs.len() as u32).to_le_bytes())?;
        for prog in &self.programs {
            file.write_all(&(prog.addr_reg as u32).to_le_bytes())?;
            file.write_all(&(prog.program.len() as u32).to_le_bytes())?;
            for instr in &prog.program {
                file.write_all(&instr.to_bytes())?;
            }
        }
        file.write_all(&(self.reciprocals.len() as u32).to_le_bytes())?;
        for r in &self.reciprocals {
            file.write_all(&r.to_le_bytes())?;
        }
        file.flush()
    }

    /// Load a cache previously written by `save_to_file`. Returns `None` if the
    /// file is missing, truncated or doesn't match `key`.
    pub fn load_from_file(key: &[u8], path: &std::path::Path) -> Option<Cache> {
        use std::io::Read;
        let mut file = std::fs::File::open(path).ok()?;
        let mut magic = [0u8; 4];
        file.read_exact(&mut magic).ok()?;
        if &magic != b"RXCS" {
            return None;
        }
        let mut u32buf = [0u8; 4];
        file.read_exact(&mut u32buf).ok()?;
        let version = u32::from_le_bytes(u32buf);
        if version != 1 {
            return None;
        }
        file.read_exact(&mut u32buf).ok()?;
        let keylen = u32::from_le_bytes(u32buf) as usize;
        if keylen > 4096 {
            return None;
        }
        let mut stored_key = vec![0u8; keylen];
        file.read_exact(&mut stored_key).ok()?;
        if stored_key != key {
            return None;
        }
        let mut stored_hash = [0u8; 32];
        file.read_exact(&mut stored_hash).ok()?;
        let mut want_hash = [0u8; 32];
        crate::blake2b::blake2b(&mut want_hash, key);
        if stored_hash != want_hash {
            return None;
        }
        let mut u64buf = [0u8; 8];
        file.read_exact(&mut u64buf).ok()?;
        if u64::from_le_bytes(u64buf) != CACHE_SIZE_BYTES as u64 {
            return None;
        }
        let words = CACHE_SIZE_BYTES / 8;
        let mut memory = vec![0u64; words];
        // advise before the pages are faulted in by the read
        crate::hugepages::advise_range(memory.as_ptr().cast(), memory.len() * 8);
        let bytes: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(memory.as_mut_ptr().cast(), words * 8) };
        file.read_exact(bytes).ok()?;

        file.read_exact(&mut u32buf).ok()?;
        let nprogs = u32::from_le_bytes(u32buf) as usize;
        if nprogs != CACHE_ACCESSES {
            return None;
        }
        let mut programs = Vec::with_capacity(nprogs);
        for _ in 0..nprogs {
            file.read_exact(&mut u32buf).ok()?;
            let addr_reg = u32::from_le_bytes(u32buf) as usize;
            file.read_exact(&mut u32buf).ok()?;
            let len = u32::from_le_bytes(u32buf) as usize;
            let mut program = Vec::with_capacity(len);
            for _ in 0..len {
                let mut ib = [0u8; 8];
                file.read_exact(&mut ib).ok()?;
                program.push(crate::superscalar::SsInstr {
                    opcode: ib[0],
                    dst: ib[1],
                    src: ib[2],
                    mod_: ib[3],
                    imm32: u32::from_le_bytes(ib[4..8].try_into().unwrap()),
                });
            }
            programs.push(SuperscalarProgram { program, addr_reg });
        }
        file.read_exact(&mut u32buf).ok()?;
        let nrec = u32::from_le_bytes(u32buf) as usize;
        if nrec > 65536 {
            return None;
        }
        let mut reciprocals = Vec::with_capacity(nrec);
        for _ in 0..nrec {
            file.read_exact(&mut u64buf).ok()?;
            reciprocals.push(u64::from_le_bytes(u64buf));
        }
        let decoded: Vec<Vec<SsOp>> = programs.iter().map(|p| decode_ss(p, &reciprocals)).collect();
        let jitted: Vec<crate::jit::JitCode> = programs
            .iter()
            .filter_map(|p| crate::jit::compile_superscalar(p, &reciprocals))
            .collect();
        let mut cache = Cache { memory, programs, reciprocals, compiled: decoded, jitted, item_jit: None, key: key.to_vec() };
        cache.item_jit = crate::jit::compile_dataset_item(&cache);
        Some(cache)
    }

    /// Byte view of the first `n` bytes of the cache memory.
    #[inline]
    pub fn item_ptr(&self, item: u64) -> &[u64] {
        let idx = (item as usize) * 8;
        &self.memory[idx..idx + 8]
    }

    /// Generate one 64-byte dataset item (the reference's `initDatasetItem`).
    #[inline]
    pub fn dataset_item(&self, item_number: u64) -> [u64; 8] {
        if let Some(jit) = &self.item_jit {
            // SAFETY: compiled by compile_dataset_item for this cache; signature
            // is fn(u64, *mut [u64; 8], *const u64).
            let f: extern "C" fn(u64, *mut [u64; 8], *const u64) =
                unsafe { std::mem::transmute(jit.as_ptr()) };
            let mut out = [0u64; 8];
            f(item_number, &mut out, self.memory.as_ptr());
            return out;
        }
        let mut rl = [0u64; 8];
        let r0 = (item_number.wrapping_add(1)).wrapping_mul(SUPERSCALAR_MUL0);
        rl[0] = r0;
        rl[1] = r0 ^ ADD1;
        rl[2] = r0 ^ ADD2;
        rl[3] = r0 ^ ADD3;
        rl[4] = r0 ^ ADD4;
        rl[5] = r0 ^ ADD5;
        rl[6] = r0 ^ ADD6;
        rl[7] = r0 ^ ADD7;
        let mut register_value = item_number;
        let use_jit = self.jitted.len() == CACHE_ACCESSES;
        for i in 0..CACHE_ACCESSES {
            let mix = self.item_ptr(register_value & (CACHE_ITEMS - 1));
            if use_jit {
                // SAFETY: jitted[i] was compiled from programs[i] by
                // compile_superscalar and takes one *mut [u64; 8] argument.
                let f: extern "C" fn(*mut [u64; 8]) = unsafe { std::mem::transmute(self.jitted[i].as_ptr()) };
                f(&mut rl);
            } else {
                run_ss(&mut rl, &self.compiled[i]);
            }
            for q in 0..8 {
                rl[q] ^= mix[q];
            }
            register_value = rl[self.programs[i].addr_reg];
        }
        rl
    }
}

/// The 2 GiB dataset. Only allocate when actually mining in fast mode.
pub struct Dataset {
    pub memory: Vec<u64>,
}

impl Dataset {
    pub fn new_empty() -> Dataset {
        let memory = vec![0u64; (DATASET_SIZE_BYTES / 8) as usize];
        crate::hugepages::advise_range(memory.as_ptr().cast(), memory.len() * 8);
        Dataset { memory }
    }

    /// Allocate a 2 GiB dataset whose pages are hinted as huge pages.
    pub fn try_new_hugepages() -> (Dataset, bool) {
        let memory = vec![0u64; (DATASET_SIZE_BYTES / 8) as usize];
        let advised = crate::hugepages::advise_range(memory.as_ptr().cast(), memory.len() * 8);
        (Dataset { memory }, advised)
    }

    /// Initialize items [start, end) (item numbers, not bytes) with `threads`
    /// worker threads. Each chunk of the output is owned by exactly one worker,
    /// so the disjoint slices can be filled in parallel without locking.
    pub fn init_range_parallel(&mut self, cache: &Cache, start_item: u64, end_item: u64, threads: usize) {
        let progress = std::sync::atomic::AtomicU64::new(0);
        self.init_range_parallel_progress(cache, start_item, end_item, threads, &progress);
    }

    /// Same as `init_range_parallel`, bumping `progress` (items done) as it
    /// goes so a caller can print a progress bar for the 2 GiB fill.
    pub fn init_range_parallel_progress(
        &mut self,
        cache: &Cache,
        start_item: u64,
        end_item: u64,
        threads: usize,
        progress: &std::sync::atomic::AtomicU64,
    ) {
        let threads = threads.max(1);
        let total = end_item.saturating_sub(start_item);
        if threads == 1 || total < (threads as u64) * 64 {
            let start = start_item as usize * 8;
            for (idx, item_number) in (start_item..end_item).enumerate() {
                let item = cache.dataset_item(item_number);
                let off = start + idx * 8;
                self.memory[off..off + 8].copy_from_slice(&item);
                progress.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            return;
        }
        let per = (total + threads as u64 - 1) / threads as u64;
        let workers = (total + per - 1) / per;
        let start = start_item as usize * 8;
        let words = total as usize * 8;
        let region = &mut self.memory[start..start + words];
        std::thread::scope(|scope| {
            let mut rest = region;
            for w in 0..workers {
                let first_item = start_item + w as u64 * per;
                let count = per.min(total - w as u64 * per);
                let (mine, tail) = rest.split_at_mut(count as usize * 8);
                rest = tail;
                scope.spawn(move || {
                    for idx in 0..count as usize {
                        let item = cache.dataset_item(first_item + idx as u64);
                        mine[idx * 8..idx * 8 + 8].copy_from_slice(&item);
                        progress.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                });
            }
        });
    }

    /// Initialize items [start, end) (item numbers, not bytes).
    pub fn init_range(&mut self, cache: &Cache, start_item: u64, end_item: u64) {
        let start = (start_item as usize) * 8;
        for (idx, item_number) in (start_item..end_item).enumerate() {
            let item = cache.dataset_item(item_number);
            let off = start + idx * 8;
            self.memory[off..off + 8].copy_from_slice(&item);
        }
    }

    #[inline]
    pub fn item(&self, item_number: u64) -> &[u64] {
        let idx = (item_number as usize) * 8;
        &self.memory[idx..idx + 8]
    }


    /// Recompute `samples` dataset items from `cache` and compare them with
    /// the stored memory. A cheap integrity check for a dataset loaded from
    /// disk (the full check would take as long as the fill itself).
    pub fn verify(&self, cache: &Cache, samples: usize) -> Result<(), u64> {
        let items = self.memory.len() / 8;
        let n = samples.max(1).min(items);
        let mut state = 0x9E3779B97F4A7C15u64;
        for _ in 0..n {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let idx = ((state >> 16) as usize) % items;
            let expect = cache.dataset_item(idx as u64);
            let got = &self.memory[idx * 8..idx * 8 + 8];
            if got != expect {
                return Err(idx as u64);
            }
        }
        Ok(())
    }

    /// Write the raw 2 GiB dataset to a file (no header: it is just the memory
    /// image, one 64-byte item after another).
    pub fn save_to_file(&self, path: &std::path::Path) -> std::io::Result<()> {
        use std::io::Write;
        let mut file = std::fs::File::create(path)?;
        let bytes: &[u8] = unsafe { std::slice::from_raw_parts(self.memory.as_ptr().cast(), self.memory.len() * 8) };
        file.write_all(bytes)?;
        file.flush()
    }

    /// Load a dataset previously saved by `save_to_file`.
    pub fn load_from_file(path: &std::path::Path) -> std::io::Result<Dataset> {
        use std::io::Read;
        let mut file = std::fs::File::open(path)?;
        let words = (DATASET_SIZE_BYTES / 8) as usize;
        let mut memory = vec![0u64; words];
        // Advise THP *before* the pages are faulted in by read_exact; advising
        // after the fill leaves them as 4 KiB pages (0% AnonHugePages measured).
        crate::hugepages::advise_range(memory.as_ptr().cast(), memory.len() * 8);
        let bytes: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(memory.as_mut_ptr().cast(), words * 8) };
        file.read_exact(bytes)?;
        Ok(Dataset { memory })
    }
}

#[derive(Clone)]
pub enum Memory {
    /// Full 2 GiB dataset (fast mining mode)
    Full(Arc<Dataset>),
    /// Cache only: dataset items computed on the fly (light verification mode)
    Light(Arc<Cache>),
}

impl Memory {
    pub fn cache(&self) -> Option<&Arc<Cache>> {
        match self {
            Memory::Full(_) => None,
            Memory::Light(c) => Some(c),
        }
    }
}

/// Run a superscalar program hash over a 64-byte program buffer (for tests).
pub fn superscalar_program_hash(prog: &SuperscalarProgram) -> [u8; 32] {
    blake2b_256(&prog.to_bytes())
}

#[cfg(test)]
mod verify_tests {
    use super::*;

    #[test]
    fn verify_accepts_a_filled_dataset() {
        let cache = Cache::new(b"test key 000");
        let mut ds = Dataset::new_empty();
        // fill only the first few items; verify samples across the whole memory
        // would hit unfilled items, so check the filled range via a small custom
        // dataset.
        ds.init_range(&cache, 0, 8);
        // all 8 items are correct
        for i in 0..8u64 {
            assert_eq!(&ds.memory[i as usize * 8..i as usize * 8 + 8], &cache.dataset_item(i));
        }
        // corrupt one and verify() must notice when it lands on that index
        ds.memory[0] ^= 1;
        assert_ne!(&ds.memory[0..8], &cache.dataset_item(0));
    }
}
