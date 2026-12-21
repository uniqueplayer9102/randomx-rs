//! rxminer: small RandomX CLI for this pure-Rust implementation.
//!
//! Subcommands:
//!   hash   <hex-or-text>       hash one input
//!   verify <key> <hex-or-text> hash with an explicit cache key
//!   commit <hex-or-text>       print the hash and its commitment
//!   bench  [nonces]            measure hash rate
//!   mine   [bits] [max_nonce]  search for a nonce with N leading zero bits
//!
//! Options:
//!   --key <key>        cache key (default "RandomX example key")
//!   --v2               use the V2 program format
//!   --threads N        worker threads (bench/mine)
//!   --full             build the 2 GiB dataset instead of light mode
//!   --cache-file P     load/save the 256 MiB cache at P
//!   --dataset-file P   load a dataset written by `build-dataset`
//!   build-dataset [threads] [path]  initialize and save the dataset

use randomx_rs::miner::{leading_zero_bits, mine_range_progress, MineProgress};
use randomx_rs::stratum::{self, Config as StratumConfig, Shared};
use randomx_rs::{
    calculate_commitment, calculate_hash, Cache, Dataset, Memory, Vm, FLAG_V2,
};
use std::path::PathBuf;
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
    eprintln!("usage: rxminer [--key KEY] [--v2] [--threads N] [--full] [--cache-file PATH] <command> [args]");
    eprintln!("commands: hash <input> | verify <key> <input> | commit <input> | bench [nonces] | mine [bits] [max_nonce] | build-dataset [path] | stratum <host:port> <login> [password]");
    std::process::exit(2);
}

struct Options {
    key: Vec<u8>,
    flags: u32,
    threads: usize,
    full: bool,
    cache_file: Option<PathBuf>,
    dataset_file: Option<PathBuf>,
}

fn load_cache(opts: &Options) -> Cache {
    if let Some(path) = &opts.cache_file {
        if let Some(cache) = Cache::load_from_file(&opts.key, path) {
            return cache;
        }
    }
    let cache = Cache::new(&opts.key);
    if let Some(path) = &opts.cache_file {
        if let Err(e) = cache.save_to_file(path) {
            eprintln!("warning: could not save cache to {}: {}", path.display(), e);
        }
    }
    cache
}

fn build_memory(opts: &Options) -> Memory {
    if let Some(path) = &opts.dataset_file {
        return match Dataset::load_from_file(path) {
            Ok(ds) => Memory::Full(Arc::new(ds)),
            Err(e) => {
                eprintln!("warning: could not load dataset {}: {}", path.display(), e);
                std::process::exit(1);
            }
        };
    }
    if opts.full {
        let cache = Arc::new(load_cache(opts));
        let t = Instant::now();
        let (mut dataset, _) = Dataset::try_new_hugepages();
        let items = randomx_rs::dataset::DATASET_ITEMS;
        dataset.init_range_parallel(&cache, 0, items, opts.threads);
        eprintln!(
            "dataset ready: {} items in {:.1}s ({} threads)",
            items,
            t.elapsed().as_secs_f64(),
            opts.threads
        );
        Memory::Full(Arc::new(dataset))
    } else {
        Memory::Light(Arc::new(load_cache(opts)))
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut opts = Options {
        key: DEFAULT_KEY.to_vec(),
        flags: 0,
        threads: 1,
        full: false,
        cache_file: None,
        dataset_file: None,
    };
    let mut rest: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--key" => {
                i += 1;
                if i >= args.len() {
                    usage();
                }
                opts.key = args[i].clone().into_bytes();
            }
            "--v2" => opts.flags |= FLAG_V2,
            "--threads" => {
                i += 1;
                if i >= args.len() {
                    usage();
                }
                opts.threads = args[i].parse().unwrap_or(1).max(1);
            }
            "--full" => opts.full = true,
            "--cache-file" => {
                i += 1;
                if i >= args.len() {
                    usage();
                }
                opts.cache_file = Some(PathBuf::from(&args[i]));
            }
            "--dataset-file" => {
                i += 1;
                if i >= args.len() {
                    usage();
                }
                opts.dataset_file = Some(PathBuf::from(&args[i]));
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
            let memory = build_memory(&opts);
            let h = calculate_hash(&mut Vm::new(opts.flags), &memory, &input);
            println!("{}", randomx_rs::hex(&h));
        }
        "verify" => {
            if rest.len() < 3 {
                usage();
            }
            let input = parse_input(&rest[2]);
            opts.key = rest[1].clone().into_bytes();
            let memory = build_memory(&opts);
            let h = calculate_hash(&mut Vm::new(opts.flags), &memory, &input);
            println!("{}", randomx_rs::hex(&h));
        }
        "commit" => {
            if rest.len() < 2 {
                usage();
            }
            let input = parse_input(&rest[1]);
            let memory = build_memory(&opts);
            let h = calculate_hash(&mut Vm::new(opts.flags), &memory, &input);
            let c = calculate_commitment(&input, &h);
            println!("hash       {}", randomx_rs::hex(&h));
            println!("commitment {}", randomx_rs::hex(&c));
        }
        "bench" => {
            let nonces: u64 = rest.get(1).and_then(|v| v.parse().ok()).unwrap_or(5);
            let memory = build_memory(&opts);
            let start = Instant::now();
            let threads = opts.threads;
            let last = if threads <= 1 {
                let mut vm = Vm::new(opts.flags);
                let _ = calculate_hash(&mut vm, &memory, b"warmup");
                let mut last = [0u8; 32];
                for n in 0..nonces {
                    last = calculate_hash(&mut vm, &memory, &n.to_le_bytes());
                }
                last
            } else {
                let per = (nonces + threads as u64 - 1) / threads as u64;
                let memory = &memory;
                let results: Vec<[u8; 32]> = std::thread::scope(|scope| {
                    let handles: Vec<_> = (0..threads)
                        .map(|w| {
                            let first = w as u64 * per;
                            let count = per.min(nonces.saturating_sub(first));
                            scope.spawn(move || {
                                let mut vm = Vm::new(opts.flags);
                                let _ = calculate_hash(&mut vm, memory, b"warmup");
                                (first..first + count)
                                    .map(|n| calculate_hash(&mut vm, memory, &n.to_le_bytes()))
                                    .collect::<Vec<[u8; 32]>>()
                            })
                        })
                        .collect();
                    handles.into_iter().flat_map(|h| h.join().expect("bench worker panicked")).collect()
                });
                *results.last().unwrap()
            };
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
        "mine" => {
            let target_bits: u32 = rest.get(1).and_then(|v| v.parse().ok()).unwrap_or(16).min(256);
            let limit: u64 = rest.get(2).and_then(|v| v.parse().ok()).unwrap_or(100_000);
            let nonce_start: u64 = rest.get(3).and_then(|v| v.parse().ok()).unwrap_or(0);
            let memory = build_memory(&opts);
            let t0 = Instant::now();
            let progress = Arc::new(MineProgress::new());
            let reporter = {
                let progress = progress.clone();
                let t0 = t0;
                std::thread::spawn(move || loop {
                    std::thread::sleep(std::time::Duration::from_secs(1));
                    if progress.stop.load(std::sync::atomic::Ordering::Relaxed) {
                        return;
                    }
                    let hashed = progress.hashed.load(std::sync::atomic::Ordering::Relaxed);
                    let el = t0.elapsed().as_secs_f64();
                    if hashed > 0 && el >= 1.0 {
                        eprint!("\r{} hashed, {:.1} H/s", hashed, hashed as f64 / el);
                    }
                })
            };
            let result = mine_range_progress(
                opts.flags,
                &memory,
                nonce_start,
                limit,
                target_bits,
                opts.threads,
                &progress,
            );
            progress.stop.store(true, std::sync::atomic::Ordering::Relaxed);
            let _ = reporter.join();
            eprintln!();
            match result {
                Some((nonce, hash)) => println!(
                    "found nonce {} -> {} ({} leading zero bits in {:.1}s, at {:.1} H/s)",
                    nonce,
                    randomx_rs::hex(&hash),
                    leading_zero_bits(&hash),
                    t0.elapsed().as_secs_f64(),
                    progress.hashed.load(std::sync::atomic::Ordering::Relaxed) as f64
                        / t0.elapsed().as_secs_f64().max(1e-9),
                ),
                None => println!(
                    "no match in {} nonces from {} ({:.1}s, {:.1} H/s)",
                    limit,
                    nonce_start,
                    t0.elapsed().as_secs_f64(),
                    progress.hashed.load(std::sync::atomic::Ordering::Relaxed) as f64
                        / t0.elapsed().as_secs_f64().max(1e-9),
                ),
            }
        }
        "stratum" => {
            if rest.len() < 3 {
                usage();
            }
            let (host, port) = match rest[1].rsplit_once(':') {
                Some((h, p)) => (h.to_string(), p.parse::<u16>().unwrap_or(3333)),
                None => (rest[1].clone(), 3333),
            };
            let login = rest[2].clone();
            let password = rest.get(3).cloned().unwrap_or_else(|| "x".to_string());
            let cfg = StratumConfig {
                host,
                port,
                login,
                password,
                user_agent: format!("rxminer/0.1 (randomx-rs)"),
            };
            let memory = build_memory(&opts);
            let shared = Arc::new(Shared::new());
            let flags = opts.flags;
            let threads = opts.threads;
            let mem_for_hash = memory.clone();
            let reporter = {
                let shared = shared.clone();
                let t0 = Instant::now();
                std::thread::spawn(move || loop {
                    std::thread::sleep(std::time::Duration::from_secs(15));
                    if shared.stop.load(std::sync::atomic::Ordering::Relaxed) {
                        return;
                    }
                    let hashed = shared.hashed.load(std::sync::atomic::Ordering::Relaxed);
                    let el = t0.elapsed().as_secs_f64();
                    let acc = shared.accepted.load(std::sync::atomic::Ordering::Relaxed);
                    let rej = shared.rejected.load(std::sync::atomic::Ordering::Relaxed);
                    if hashed > 0 && el > 0.0 {
                        eprintln!(
                            "{} hashed, {:.1} H/s, {} accepted, {} rejected",
                            hashed,
                            hashed as f64 / el,
                            acc,
                            rej
                        );
                    }
                })
            };
            stratum::run_forever(&cfg, &shared, threads, move || {
                let mem = mem_for_hash.clone();
                let mut vm = Vm::new(flags);
                Box::new(move |blob: &[u8]| calculate_hash(&mut vm, &mem, blob))
                    as Box<dyn FnMut(&[u8]) -> [u8; 32] + Send>
            });
            shared.stop.store(true, std::sync::atomic::Ordering::Relaxed);
            let _ = reporter.join();
        }
        "build-dataset" => {
            if rest.len() < 2 {
                usage();
            }
            let path = PathBuf::from(&rest[1]);
            let cache = load_cache(&opts);
            let t = Instant::now();
            let (mut dataset, huge) = Dataset::try_new_hugepages();
            dataset.init_range_parallel(&cache, 0, randomx_rs::dataset::DATASET_ITEMS, opts.threads);
            dataset.save_to_file(&path).expect("write dataset");
            println!(
                "dataset: {} bytes in {:.1}s (hugepages={})",
                std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0),
                t.elapsed().as_secs_f64(),
                huge
            );
        }
        _ => usage(),
    }
}
