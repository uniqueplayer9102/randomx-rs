//! Multi-threaded helpers: batched hashing and a nonce search loop.

use crate::dataset::Memory;
use crate::vm::Vm;
#[cfg(test)]
use crate::vm::calculate_hash;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Count the leading zero bits of a 32-byte hash (big-endian-ish: byte 0 first).
pub fn leading_zero_bits(hash: &[u8; 32]) -> u32 {
    let mut bits = 0;
    for b in hash {
        if *b == 0 {
            bits += 8;
        } else {
            bits += b.leading_zeros();
            break;
        }
    }
    bits
}

/// Hash a batch of inputs, spreading them across `threads` VMs.
/// Each thread gets its own `Vm` (per-thread register state) and shares the
/// cache/dataset through `Arc`, so this is the same work as calling
/// `calculate_hash` in a loop, just parallel.
/// Hash a slice of arbitrary inputs through the batched API: the scratchpad
/// refill for input i+1 overlaps the hash of input i, saving one 2 MiB
/// scratchpad fill per input (this is what randomx_calculate_hash_first /
/// next / last exist for).
fn hash_inputs_batched(vm: &mut Vm, memory: &Memory, inputs: &[Vec<u8>]) -> Vec<[u8; 32]> {
    let mut out = Vec::with_capacity(inputs.len());
    if inputs.is_empty() {
        return out;
    }
    crate::vm::calculate_hash_first(vm, &inputs[0]);
    let mut h = [0u8; 32];
    for input in &inputs[1..] {
        crate::vm::calculate_hash_next(vm, memory, input, &mut h);
        out.push(h);
    }
    crate::vm::calculate_hash_last(vm, memory, &mut h);
    out.push(h);
    out
}

pub fn hash_batch(flags: u32, memory: &Memory, inputs: &[Vec<u8>], threads: usize) -> Vec<[u8; 32]> {
    let threads = threads.max(1).min(inputs.len().max(1));
    if threads == 1 {
        let mut vm = Vm::new(flags);
        return hash_inputs_batched(&mut vm, memory, inputs);
    }
    let per = (inputs.len() + threads - 1) / threads;
    let mut out = vec![[0u8; 32]; inputs.len()];
    std::thread::scope(|scope| {
        let mut rest = out.as_mut_slice();
        let mut rest_inputs = inputs;
        while !rest_inputs.is_empty() {
            let n = rest_inputs.len().min(per);
            let (mine, tail) = rest.split_at_mut(n);
            rest = tail;
            let (chunk, input_tail) = rest_inputs.split_at(n);
            rest_inputs = input_tail;
            let memory = memory.clone();
            scope.spawn(move || {
                let mut vm = Vm::new(flags);
                let hashes = hash_inputs_batched(&mut vm, &memory, chunk);
                for (slot, h) in mine.iter_mut().zip(hashes) {
                    *slot = h;
                }
            });
        }
    });
    out
}

/// Live counters a caller can peek at while `mine_range_progress` runs.
pub struct MineProgress {
    pub hashed: AtomicU64,
    pub stop: AtomicBool,
}

impl MineProgress {
    pub fn new() -> MineProgress {
        MineProgress {
            hashed: AtomicU64::new(0),
            stop: AtomicBool::new(false),
        }
    }
}

/// Search `start..start+count` nonces for one whose hash has at least
/// `target_bits` leading zero bits. Workers stop early once a hit is found;
/// the result is the lowest nonce found by whoever got there first.
pub fn mine_range(
    flags: u32,
    memory: &Memory,
    start: u64,
    count: u64,
    target_bits: u32,
    threads: usize,
) -> Option<(u64, [u8; 32])> {
    let progress = MineProgress::new();
    mine_range_progress(flags, memory, start, count, target_bits, threads, &progress)
}

/// Same as `mine_range`, but bumps `progress.hashed` on every nonce and quits
/// when `progress.stop` is set (so a caller can print a hashrate or abort).
pub fn mine_range_progress(
    flags: u32,
    memory: &Memory,
    start: u64,
    count: u64,
    target_bits: u32,
    threads: usize,
    progress: &MineProgress,
) -> Option<(u64, [u8; 32])> {
    let threads = (threads.max(1) as u64).min(count.max(1)) as usize;
    let winner: std::sync::Mutex<Option<(u64, [u8; 32])>> = std::sync::Mutex::new(None);
    let target_bits = target_bits.min(256);
    let per = (count + threads as u64 - 1) / threads as u64;
    std::thread::scope(|scope| {
        for w in 0..threads {
            let memory = memory.clone();
            let first = start + w as u64 * per;
            let last = (first + per).min(start + count);
            let progress = &progress;
            let winner = &winner;
            scope.spawn(move || {
                let mut vm = Vm::new(flags);
                let mut nonce = first;
                // Batched path: the scratchpad refill for nonce N happens while
                // hashing nonce N-1, so a hit on N-1 is reported when we are
                // already working on N. A nonce of the same value is never
                // hashed twice because we report the *previous* nonce.
                if nonce < last {
                    crate::vm::calculate_hash_first(&mut vm, &nonce.to_le_bytes());
                    let mut pending_nonce = nonce;
                    let mut out = [0u8; 32];
                    nonce += 1;
                    while nonce < last {
                        if progress.stop.load(Ordering::Relaxed) {
                            return;
                        }
                        crate::vm::calculate_hash_next(&mut vm, &memory, &nonce.to_le_bytes(), &mut out);
                        progress.hashed.fetch_add(1, Ordering::Relaxed);
                        if leading_zero_bits(&out) >= target_bits {
                            progress.stop.store(true, Ordering::Relaxed);
                            let mut slot = winner.lock().unwrap();
                            if slot.map_or(true, |(n, _)| pending_nonce < n) {
                                *slot = Some((pending_nonce, out));
                            }
                            return;
                        }
                        pending_nonce = nonce;
                        nonce += 1;
                    }
                    // finish the last pending nonce
                    crate::vm::calculate_hash_last(&mut vm, &memory, &mut out);
                    progress.hashed.fetch_add(1, Ordering::Relaxed);
                    if leading_zero_bits(&out) >= target_bits {
                        progress.stop.store(true, Ordering::Relaxed);
                        let mut slot = winner.lock().unwrap();
                        if slot.map_or(true, |(n, _)| pending_nonce < n) {
                            *slot = Some((pending_nonce, out));
                        }
                    }
                }
            });
        }
    });
    winner.into_inner().unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::Cache;
    use std::sync::Arc;

    #[test]
    fn hash_batch_matches_sequential() {
        let cache = Arc::new(Cache::new(b"test key 000"));
        let memory = Memory::Light(cache);
        let inputs: Vec<Vec<u8>> = (0..4u64).map(|i| format!("input {}", i).into_bytes()).collect();
        let mut vm = Vm::new(0);
        let seq: Vec<[u8; 32]> = inputs.iter().map(|i| calculate_hash(&mut vm, &memory, i)).collect();
        let par = hash_batch(0, &memory, &inputs, 4);
        assert_eq!(seq, par);
        assert_eq!(par[0], crate::vm::calculate_hash(&mut Vm::new(0), &memory, b"input 0"));
    }

    #[test]
    fn leading_zero_bits_counts() {
        let mut h = [0u8; 32];
        assert_eq!(leading_zero_bits(&h), 256);
        h[0] = 0x0f;
        assert_eq!(leading_zero_bits(&h), 4);
        h[0] = 0x80;
        assert_eq!(leading_zero_bits(&h), 0);
    }

    #[test]
    fn mine_range_finds_lowest_leading_zero_nonce() {
        let cache = Arc::new(Cache::new(b"test key 000"));
        let memory = Memory::Light(cache);
        // 4 leading zero bits within the first 200 nonces: brute force the same
        // range single-threaded and check the same winning nonce comes back.
        let found = mine_range(0, &memory, 0, 200, 4, 3).expect("a 4-bit hit should exist");
        let mut vm = Vm::new(0);
        let mut expect = None;
        for n in 0..200u64 {
            let h = calculate_hash(&mut vm, &memory, &n.to_le_bytes());
            if leading_zero_bits(&h) >= 4 {
                expect = Some((n, h));
                break;
            }
        }
        assert_eq!(Some(found), expect);
    }
}
