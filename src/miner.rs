//! Multi-threaded helpers: batched hashing and a nonce search loop.

use crate::dataset::Memory;
use crate::vm::{calculate_hash, Vm};
use std::sync::atomic::{AtomicBool, Ordering};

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
pub fn hash_batch(flags: u32, memory: &Memory, inputs: &[Vec<u8>], threads: usize) -> Vec<[u8; 32]> {
    let threads = threads.max(1).min(inputs.len().max(1));
    if threads == 1 {
        let mut vm = Vm::new(flags);
        return inputs.iter().map(|i| calculate_hash(&mut vm, memory, i)).collect();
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
                for (slot, input) in mine.iter_mut().zip(chunk) {
                    *slot = calculate_hash(&mut vm, &memory, input);
                }
            });
        }
    });
    out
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
    let threads = (threads.max(1) as u64).min(count.max(1)) as usize;
    let stop = AtomicBool::new(false);
    let winner: std::sync::Mutex<Option<(u64, [u8; 32])>> = std::sync::Mutex::new(None);
    let target_bits = target_bits.min(256);
    let per = (count + threads as u64 - 1) / threads as u64;
    std::thread::scope(|scope| {
        for w in 0..threads {
            let memory = memory.clone();
            let first = start + w as u64 * per;
            let last = (first + per).min(start + count);
            let stop = &stop;
            let winner = &winner;
            scope.spawn(move || {
                let mut vm = Vm::new(flags);
                for nonce in first..last {
                    if stop.load(Ordering::Relaxed) {
                        return;
                    }
                    let h = calculate_hash(&mut vm, &memory, &nonce.to_le_bytes());
                    if leading_zero_bits(&h) >= target_bits {
                        stop.store(true, Ordering::Relaxed);
                        let mut slot = winner.lock().unwrap();
                        if slot.map_or(true, |(n, _)| nonce < n) {
                            *slot = Some((nonce, h));
                        }
                        return;
                    }
                }
            });
        }
    });
    let res = winner.into_inner().unwrap();
    res
}
