//! rxminer: small RandomX CLI for this pure-Rust implementation.
//!
//! Subcommands:
//!   hash   <hex-or-text>       hash one input (light mode)
//!   verify <key> <hex-or-text> hash with an explicit cache key
//!   commit <hex-or-text>       print the hash and its commitment
//!   bench  [nonces]            measure light-mode hash rate
//!
//! Options: --key <key> (cache key, default "RandomX example key"),
//!          --v2 (select the V2 program format).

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
            let mut vm = Vm::new(flags);
            let _ = calculate_hash(&mut vm, &memory, b"warmup");
            let start = Instant::now();
            let mut last = [0u8; 32];
            for n in 0..nonces {
                last = calculate_hash(&mut vm, &memory, &n.to_le_bytes());
            }
            let elapsed = start.elapsed();
            let secs = elapsed.as_secs_f64();
            println!(
                "{} nonces in {:.3} s = {:.2} H/s (last {})",
                nonces,
                secs,
                nonces as f64 / secs,
                randomx_rs::hex(&last)
            );
        }
        _ => usage(),
    }
}
