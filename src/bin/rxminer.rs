//! rxminer: small RandomX CLI for this pure-Rust implementation.
//!
//! Subcommands:
//!   hash   <hex-or-text>       hash one input (light mode)
//!   verify <key> <hex-or-text> hash with an explicit cache key
//!   commit <hex-or-text>       print the hash and its commitment
//!   bench  [nonces]            measure light-mode hash rate
//!   mine   [bits] [max_nonce]  search for a nonce with N leading zero bits
//!
//! Options: --key <key> (cache key, default "RandomX example key"),
//!          --v2 (select the V2 program format), --threads N (bench workers).

use randomx_rs::{calculate_commitment, calculate_hash, Cache, Memory, Vm, FLAG_V2};
use std::sync::Arc;
use std::time::Instant;

const DEFAULT_KEY: &[u8] = b"RandomX example key";

fn parse_input(arg: &str) -> Vec<u8> {
    let stripped = arg.trim();
    if !stripped.is_empty()
        && stripped.len() % 2 == 0
        && stripped.bytes().all(|b| b.is_ascii_hexdigit())
    {
        randomx_rs::from_hex(stripped)
    } else {
        stripped.as_bytes().to_vec()
    }
}

fn usage() -> ! {
    eprintln!("usage: rxminer [--key KEY] [--v2] <hash|verify|commit|bench> [args]");
    std::process::exit(2);
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut key: Vec<u8> = DEFAULT_KEY.to_vec();
    let mut flags: u32 = 0;
    let mut threads: usize = 1;
    let mut rest: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--key" => {
                i += 1;
                if i >= args.len() {
                    usage();
                }
                key = args[i].clone().into_bytes();
            }
            "--v2" => flags |= FLAG_V2,
            "--threads" => {
                i += 1;
                if i >= args.len() {
                    usage();
                }
                threads = args[i].parse().unwrap_or(1).max(1);
            }
            "-h" | "--help" => usage(),
            other => rest.push(other.to_string()),
        }
        i += 1;
    }
    if rest.is_empty() {
        usage();
    }

    match rest[0].as_str() {
        "hash" => {
            if rest.len() < 2 {
                usage();
            }
            let input = parse_input(&rest[1]);
            let cache = Arc::new(Cache::new(&key));
            let memory = Memory::Light(cache);
            let mut vm = Vm::new(flags);
            let h = calculate_hash(&mut vm, &memory, &input);
            println!("{}", randomx_rs::hex(&h));
        }
        "verify" => {
            if rest.len() < 3 {
                usage();
            }
            let input = parse_input(&rest[2]);
            let cache = Arc::new(Cache::new(rest[1].as_bytes()));
            let memory = Memory::Light(cache);
            let mut vm = Vm::new(flags);
            let h = calculate_hash(&mut vm, &memory, &input);
            println!("{}", randomx_rs::hex(&h));
        }
        "commit" => {
            if rest.len() < 2 {
                usage();
            }
            let input = parse_input(&rest[1]);
            let cache = Arc::new(Cache::new(&key));
            let memory = Memory::Light(cache);
            let mut vm = Vm::new(flags);
            let h = calculate_hash(&mut vm, &memory, &input);
            let c = calculate_commitment(&input, &h);
            println!("hash       {}", randomx_rs::hex(&h));
            println!("commitment {}", randomx_rs::hex(&c));
        }
        "bench" => {
            let nonces: u64 = rest.get(1).and_then(|v| v.parse().ok()).unwrap_or(5);
            let cache = Arc::new(Cache::new(&key));
            let memory = Memory::Light(cache);
            let start = Instant::now();
            let hashes: Vec<[u8; 32]> = if threads <= 1 {
                let mut vm = Vm::new(flags);
                let _ = calculate_hash(&mut vm, &memory, b"warmup");
                (0..nonces)
                    .map(|n| calculate_hash(&mut vm, &memory, &n.to_le_bytes()))
                    .collect()
            } else {
                let per = (nonces + threads as u64 - 1) / threads as u64;
                std::thread::scope(|scope| {
                    let handles: Vec<_> = (0..threads)
                        .map(|w| {
                            let memory = memory.clone();
                            let first = w as u64 * per;
                            let count = per.min(nonces.saturating_sub(first));
                            scope.spawn(move || {
                                let mut vm = Vm::new(flags);
                                let _ = calculate_hash(&mut vm, &memory, b"warmup");
                                (first..first + count)
                                    .map(|n| calculate_hash(&mut vm, &memory, &n.to_le_bytes()))
                                    .collect::<Vec<[u8; 32]>>()
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .flat_map(|h| h.join().expect("bench worker panicked"))
                        .collect()
                })
            };
            let elapsed = start.elapsed();
            let secs = elapsed.as_secs_f64();
            println!(
                "{} nonces in {:.3} s = {:.2} H/s (last {})",
                nonces,
                secs,
                nonces as f64 / secs,
                randomx_rs::hex(hashes.last().unwrap())
            );
        }
        "mine" => {
            // Minimal proof-of-work loop: hash nonces per thread until a hash
            // starts with `--target` zero bits, print the winner and its hash.
            let target_bits: u32 = rest
                .get(1)
                .and_then(|v| v.parse().ok())
                .unwrap_or(16)
                .min(256);
            let limit: u64 = rest.get(2).and_then(|v| v.parse().ok()).unwrap_or(u64::MAX);
            let cache = Arc::new(Cache::new(&key));
            let memory = Memory::Light(cache);
            let start = Instant::now();
            let found = std::sync::atomic::AtomicU64::new(0);
            let result: std::sync::Mutex<Option<(u64, [u8; 32])>> = std::sync::Mutex::new(None);
            let per = if limit == u64::MAX {
                u64::MAX / threads as u64
            } else {
                (limit + threads as u64 - 1) / threads as u64
            };
            std::thread::scope(|scope| {
                for w in 0..threads {
                    let memory = memory.clone();
                    let start_nonce = w as u64 * per;
                    let end_nonce = start_nonce.saturating_add(per).min(limit);
                    let found = &found;
                    let result = &result;
                    scope.spawn(move || {
                        let mut vm = Vm::new(flags);
                        let mut nonce = start_nonce;
                        while nonce < end_nonce {
                            if found.load(std::sync::atomic::Ordering::Relaxed) != 0 {
                                return;
                            }
                            let h = calculate_hash(&mut vm, &memory, &nonce.to_le_bytes());
                            if leading_zero_bits(&h) >= target_bits {
                                found.store(1, std::sync::atomic::Ordering::Relaxed);
                                let mut slot = result.lock().unwrap();
                                if slot.is_none() {
                                    *slot = Some((nonce, h));
                                }
                                return;
                            }
                            nonce += 1;
                        }
                    });
                }
            });
            let winner = result.lock().unwrap().to_owned();
            if let Some((nonce, hash)) = winner {
                println!(
                    "found nonce {} -> {} ({} leading zero bits in {:.1}s)",
                    nonce,
                    randomx_rs::hex(&hash),
                    leading_zero_bits(&hash),
                    start.elapsed().as_secs_f64()
                );
            } else {
                println!("no match in {} nonces ({:.1}s)", limit, start.elapsed().as_secs_f64());
            }
        }
        _ => usage(),
    }
}

fn leading_zero_bits(h: &[u8; 32]) -> u32 {
    let mut bits = 0;
    for b in h {
        if *b == 0 {
            bits += 8;
        } else {
            bits += b.leading_zeros();
            break;
        }
    }
    bits
}
