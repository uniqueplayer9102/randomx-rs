use randomx_rs::dataset::{Cache, Dataset, Memory};
use randomx_rs::vm::{calculate_hash, Vm};
use std::sync::Arc;
use std::time::Instant;
fn main() {
    let cache = Arc::new(Cache::new(b"test key 000"));
    let t = Instant::now();
    let (mut ds, _) = Dataset::try_new_hugepages();
    ds.init_range_parallel(&cache, 0, randomx_rs::dataset::DATASET_ITEMS, 16);
    println!("dataset init: {:.1}s", t.elapsed().as_secs_f64());
    let full = Memory::Full(Arc::new(ds));
    let mut vm = Vm::new(0);
    let _ = calculate_hash(&mut vm, &full, b"warm");
    let t = Instant::now();
    let n = 40u64;
    let mut last = [0u8; 32];
    for i in 0..n { last = calculate_hash(&mut vm, &full, &i.to_le_bytes()); }
    let el = t.elapsed().as_secs_f64();
    println!("full: {:.2} H/s ({:.2}ms/hash) last={}", n as f64/el, el*1000.0/n as f64, randomx_rs::hex(&last));
}
