use randomx_rs::dataset::{Cache, Dataset, Memory};
use randomx_rs::vm::{calculate_hash, Vm};
use std::sync::Arc;
use std::time::Instant;

fn main() {
    let threads: usize = std::env::args().nth(1).and_then(|v| v.parse().ok()).unwrap_or(8);
    let cache = Arc::new(Cache::new(b"test key 000"));
    let mut dataset = Dataset::new_empty();
    let items = (randomx_rs::dataset::DATASET_SIZE_BYTES / 64) as u64;
    let t = Instant::now();
    dataset.init_range_parallel(&cache, 0, items, threads);
    println!("dataset init ({} items, {} threads): {:?}", items, threads, t.elapsed());
    let full = Memory::Full(Arc::new(dataset));
    let light = Memory::Light(cache.clone());
    for input in [b"This is a test".as_slice(), b"Lorem ipsum dolor sit amet".as_slice()] {
        let hf = calculate_hash(&mut Vm::new(0), &full, input);
        let hl = calculate_hash(&mut Vm::new(0), &light, input);
        println!("full  {}", randomx_rs::hex(&hf));
        println!("light {}", randomx_rs::hex(&hl));
        assert_eq!(hf, hl, "full and light hash mismatch");
    }
    let t = Instant::now();
    for i in 0..3 {
        let _ = calculate_hash(&mut Vm::new(0), &full, format!("m{}", i).as_bytes());
    }
    println!("full-mode: {:?}/hash", t.elapsed() / 3);
}
