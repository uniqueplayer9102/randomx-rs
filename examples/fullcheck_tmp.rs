use randomx_rs::dataset::{Cache, Dataset, Memory};
use randomx_rs::vm::Vm;
use randomx_rs::blake2b::blake2b_512;
use std::sync::Arc;
use std::time::Instant;
fn main() {
    let cache = Arc::new(Cache::new(b"test key 000"));
    let light = Memory::Light(cache.clone());
    let (mut ds, _) = Dataset::try_new_hugepages();
    let t = Instant::now();
    ds.init_range_parallel(&cache, 0, randomx_rs::dataset::DATASET_ITEMS, 8);
    eprintln!("dataset init: {:.1}s", t.elapsed().as_secs_f64());
    let full = Memory::Full(Arc::new(ds));
    // hash both modes with JIT
    let hi = b"This is a test";
    let hl = randomx_rs::calculate_hash(&mut Vm::new(0), &light, hi);
    let hf = randomx_rs::calculate_hash(&mut Vm::new(0), &full, hi);
    println!("light {}", randomx_rs::hex(&hl));
    println!("full  {}", randomx_rs::hex(&hf));
    assert_eq!(hl, hf);
    let t = Instant::now();
    for i in 0..5 { let _ = randomx_rs::calculate_hash(&mut Vm::new(0), &full, format!("m{}", i).as_bytes()); }
    println!("full mode: {:?}/hash", t.elapsed() / 5);
    let _ = blake2b_512;
}
