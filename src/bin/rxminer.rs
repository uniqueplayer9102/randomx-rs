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
    calculate_commitment, calculate_hash, calculate_hash_first, calculate_hash_last,
    calculate_hash_next, Cache, Dataset, Memory, Vm, FLAG_V2,
};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

const DEFAULT_KEY: &[u8] = b"RandomX example key";

/// Pin the current thread to the first CPU selected by `mask` (bit i => CPU i).
/// A mask of 0 leaves the thread unpinned (the OS schedules it).

/// Hash nonces [first, first+count) on one thread, batched unless disabled.
fn hash_nonce_range(flags: u32, memory: &Memory, first: u64, count: u64, no_batch: bool) -> Vec<[u8; 32]> {
    let mut vm = Vm::new(flags);
    if no_batch || count == 0 {
        let mut out = Vec::with_capacity(count as usize);
        for n in first..first + count {
            out.push(calculate_hash(&mut vm, memory, &n.to_le_bytes()));
        }
        return out;
    }
    let mut out = Vec::with_capacity(count as usize);
    calculate_hash_first(&mut vm, &first.to_le_bytes());
    let mut h = [0u8; 32];
    for n in first + 1..first + count {
        calculate_hash_next(&mut vm, memory, &n.to_le_bytes(), &mut h);
        out.push(h);
    }
    calculate_hash_last(&mut vm, memory, &mut h);
    out.push(h);
    out
}


/// Run a long dataset fill with a once-per-second progress line on stderr.
fn fill_dataset_with_progress(
    dataset: &mut Dataset,
    cache: &Cache,
    threads: usize,
) {
    let total = randomx_rs::dataset::DATASET_ITEMS;
    let progress = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let done = progress.clone();
    let t0 = Instant::now();
    let reporter = std::thread::spawn(move || loop {
        std::thread::sleep(std::time::Duration::from_secs(2));
        let n = done.load(std::sync::atomic::Ordering::Relaxed);
        if n >= total {
            return;
        }
        let el = t0.elapsed().as_secs_f64().max(1e-9);
        let pct = 100.0 * n as f64 / total as f64;
        eprint!("\r  {:.1}% ({} / {}, {:.0} items/s)", pct, n, total, n as f64 / el);
    });
    dataset.init_range_parallel_progress(cache, 0, total, threads, &progress);
    progress.store(total, std::sync::atomic::Ordering::Relaxed);
    let _ = reporter.join();
    eprintln!();
}

fn pin_thread(mask: u64) {
    #[cfg(target_os = "linux")]
    {
        if mask == 0 {
            return;
        }
        let mut cpu = 0u64;
        let mut m = mask;
        while m & 1 == 0 && m != 0 {
            m >>= 1;
            cpu += 1;
        }
        let mut set = [0u64; 16];
        let word = (cpu / 64) as usize;
        if word < set.len() {
            set[word] |= 1u64 << (cpu % 64);
            extern "C" {
                fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
            }
            unsafe {
                sched_setaffinity(0, std::mem::size_of::<[u64; 16]>(), set.as_ptr());
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = mask;
    }
}

/// Rotate `mask` so worker `w` gets a different CPU when several are set.
fn affinity_for_worker(mask: u64, w: usize) -> u64 {
    if mask == 0 {
        return 0;
    }
    let bits: Vec<u32> = (0..64).filter(|b| mask & (1u64 << b) != 0).collect();
    if bits.is_empty() {
        return 0;
    }
    1u64 << bits[w % bits.len()]
}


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
    eprintln!("usage: rxminer [--key KEY] [--v2] [--soft-aes] [--threads N] [--affinity MASK] [--init-threads N] [--full] [--cache-file PATH] [--dataset-file PATH] <command> [args]");
    eprintln!("commands: info | selftest | hash <input> | batch < lines | verify <key> <input> | commit <input> | bench [nonces] | mine [bits] [max_nonce] [start] | build-dataset [path] | verify-dataset <path> [samples] | stratum <host:port> <login> [password]");
    std::process::exit(2);
}

struct Options {
    key: Vec<u8>,
    flags: u32,
    threads: usize,
    full: bool,
    cache_file: Option<PathBuf>,
    dataset_file: Option<PathBuf>,
    /// Bitmask of CPUs to pin worker `w` to (0 = no pinning, like the reference).
    affinity: u64,
    /// Threads used to fill the dataset (default: same as `--threads`).
    init_threads: usize,
    /// Hash one input at a time instead of the batched first/next/last path.
    no_batch: bool,
    /// bench: print commitments instead of hashes (reference --commit).
    commit: bool,
    /// bench: 4-byte cache key seed (reference --seed), or use --key.
    seed: Option<u32>,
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
        let init_threads = if opts.init_threads == 0 { opts.threads } else { opts.init_threads };
        let _ = items;
        fill_dataset_with_progress(&mut dataset, &cache, init_threads);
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
        affinity: 0,
        init_threads: 0,
        no_batch: false,
        commit: false,
        seed: None,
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
            "--no-batch" => opts.no_batch = true,
            "--commit" => opts.commit = true,
            "--seed" => {
                i += 1;
                if i >= args.len() {
                    usage();
                }
                opts.seed = Some(args[i].parse().unwrap_or(0));
            }
            "--soft-aes" => {
                std::env::set_var("RANDOMX_RS_SOFT_AES", "1");
            }
            "--affinity" => {
                i += 1;
                if i >= args.len() {
                    usage();
                }
                opts.affinity = args[i].parse().unwrap_or(0);
            }
            "--init-threads" => {
                i += 1;
                if i >= args.len() {
                    usage();
                }
                opts.init_threads = args[i].parse().unwrap_or(1).max(1);
            }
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
    if let Some(seed) = opts.seed {
        opts.key = seed.to_le_bytes().to_vec();
    }

    match rest[0].as_str() {
        "info" => {
            let flags = randomx_rs::c_api::randomx_get_flags();
            let name = |bit: u32, n: &'static str| -> &'static str { if flags & bit != 0 { n } else { "-" } };
            println!("rxminer (randomx-rs {})", env!("CARGO_PKG_VERSION"));
            println!("flags      {}", flags);
            println!("  jit        {}", name(8, "yes"));
            println!("  hard_aes   {}", name(2, "yes"));
            println!("  argon2_avx2 {}", name(64, "yes"));
            println!("  argon2_ssse3 {}", name(32, "yes"));
            println!("  large_pages {}", name(1, "yes"));
            println!("dataset items {}", randomx_rs::dataset::DATASET_ITEMS);
            println!("scratchpad    2 MiB");
            println!("hugepages free {}", randomx_rs::hugepages::hugepages_free());
            println!("soft aes      {}", randomx_rs::cpu::soft_aes_enabled());
        }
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
                pin_thread(opts.affinity);
                let out = hash_nonce_range(opts.flags, &memory, 0, nonces, opts.no_batch);
                out[out.len() - 1]
            } else {
                let per = (nonces + threads as u64 - 1) / threads as u64;
                let memory = &memory;
                let results: Vec<[u8; 32]> = std::thread::scope(|scope| {
                    let handles: Vec<_> = (0..threads)
                        .map(|w| {
                            let first = w as u64 * per;
                            let count = per.min(nonces.saturating_sub(first));
                            let pin = affinity_for_worker(opts.affinity, w);
                            let flags = opts.flags;
                            let no_batch = opts.no_batch;
                            scope.spawn(move || {
                                pin_thread(pin);
                                hash_nonce_range(flags, memory, first, count, no_batch)
                            })
                        })
                        .collect();
                    handles.into_iter().flat_map(|h| h.join().expect("bench worker panicked")).collect()
                });
                *results.last().unwrap()
            };
            let elapsed = start.elapsed();
            let secs = elapsed.as_secs_f64();
            let last = if opts.commit {
                // The reference benchmark folds the commitment of the last
                // block template into the result; here print its commitment.
                randomx_rs::calculate_commitment(&(nonces - 1).to_le_bytes(), &last)
            } else {
                last
            };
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
        "selftest" => {
            // Run the official RandomX vectors in-process, with the current
            // build and CPU feature set.
            let cache = Arc::new(Cache::new(b"test key 000"));
            let light = Memory::Light(cache);
            let cases: [(&str, u32, &str); 2] = [
                ("v1", 0, "639183aae1bf4c9a35884cb46b09cad9175f04efd7684e7262a0ac1c2f0b4e3f"),
                ("v2", FLAG_V2, "22ec6b861b3eb23686b2efbad69513c967ecfce80983df66c9c5b4fbfb4cdb6f"),
            ];
            let mut failed = 0;
            for (name, flags, want) in cases {
                let h = calculate_hash(&mut Vm::new(flags), &light, b"This is a test");
                let got = randomx_rs::hex(&h);
                let ok = got == want;
                println!("{} {} {}", if ok { "ok  " } else { "FAIL" }, name, got);
                if !ok {
                    failed += 1;
                }
            }
            // a second vector per version, plus the binary-key case
            let more: [(&str, u32, &[u8], &str); 2] = [
                ("v1", 0, b"Lorem ipsum dolor sit amet", "300a0adb47603dedb42228ccb2b211104f4da45af709cd7547cd049e9489c969"),
                ("v2", FLAG_V2, b"Lorem ipsum dolor sit amet", "9e2c772c12fd48f93c14c97fdc89d556264d9100597023f44d9163e279012ecf"),
            ];
            for (name, flags, input, want) in more {
                let h = calculate_hash(&mut Vm::new(flags), &light, input);
                let got = randomx_rs::hex(&h);
                let ok = got == want;
                println!("{} {} {}", if ok { "ok  " } else { "FAIL" }, name, got);
                if !ok {
                    failed += 1;
                }
            }
            if failed > 0 {
                eprintln!("{} vector(s) failed", failed);
                std::process::exit(1);
            }
            println!("all vectors passed");
        }
        "batch" => {
            // Hash every line of stdin (one input per line, text unless the
            // line is even-length hex) and print the hex hash per line.
            use std::io::BufRead;
            let memory = build_memory(&opts);
            let inputs: Vec<Vec<u8>> = std::io::stdin()
                .lock()
                .lines()
                .map_while(Result::ok)
                .filter(|l| !l.is_empty())
                .map(|l| parse_input(&l))
                .collect();
            let threads = opts.threads;
            let hashes = randomx_rs::miner::hash_batch(opts.flags, &memory, &inputs, threads);
            for h in hashes {
                println!("{}", randomx_rs::hex(&h));
            }
        }
        "verify-dataset" => {
            if rest.len() < 2 {
                usage();
            }
            let path = PathBuf::from(&rest[1]);
            let cache = load_cache(&opts);
            let t = Instant::now();
            match Dataset::load_from_file(&path) {
                Ok(ds) => {
                    let samples: usize = rest.get(2).and_then(|v| v.parse().ok()).unwrap_or(1024);
                    match ds.verify(&cache, samples) {
                        Ok(()) => println!("dataset ok: {} random samples matched ({:.1}s)", samples, t.elapsed().as_secs_f64()),
                        Err(idx) => {
                            eprintln!("dataset mismatch at item {}", idx);
                            std::process::exit(1);
                        }
                    }
                }
                Err(e) => {
                    eprintln!("could not load dataset {}: {}", path.display(), e);
                    std::process::exit(1);
                }
            }
        }
        "build-dataset" => {
            if rest.len() < 2 {
                usage();
            }
            let path = PathBuf::from(&rest[1]);
            let cache = load_cache(&opts);
            let t = Instant::now();
            let (mut dataset, huge) = Dataset::try_new_hugepages();
            let init_threads = if opts.init_threads == 0 { opts.threads } else { opts.init_threads };
            fill_dataset_with_progress(&mut dataset, &cache, init_threads);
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
