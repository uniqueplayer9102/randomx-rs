use randomx_rs::dataset::{Cache, Dataset};
use std::sync::Arc;
fn smaps(addr: usize, end: usize) -> (u64, u64) {
    let maps = std::fs::read_to_string("/proc/self/smaps").unwrap();
    let mut in_range = false;
    let (mut huge, mut total) = (0u64, 0u64);
    for line in maps.lines() {
        if let Some((a, b)) = line.split_once('-') {
            let start = usize::from_str_radix(a, 16).unwrap_or(0);
            let stop = usize::from_str_radix(b.split_whitespace().next().unwrap_or("0"), 16).unwrap_or(0);
            in_range = stop > addr && start < end;
        }
        if in_range {
            if let Some(v) = line.strip_prefix("AnonHugePages:") { huge += v.split_whitespace().next().unwrap_or("0").parse::<u64>().unwrap_or(0); }
            if let Some(v) = line.strip_prefix("Rss:") { total += v.split_whitespace().next().unwrap_or("0").parse::<u64>().unwrap_or(0); }
        }
    }
    (total, huge)
}
fn main() {
    let cache = Arc::new(Cache::new(b"test key 000"));
    let (mut ds, advised) = Dataset::try_new_hugepages();
    println!("advised={}", advised);
    let t = std::time::Instant::now();
    ds.init_range_parallel(&cache, 0, randomx_rs::dataset::DATASET_ITEMS, 16);
    println!("init {:.1}s", t.elapsed().as_secs_f64());
    let addr = ds.memory.as_ptr() as usize;
    let end = addr + ds.memory.len() * 8;
    let (rss, huge) = smaps(addr, end);
    println!("dataset Rss {} kB, AnonHugePages {} kB ({:.1}%)", rss, huge, 100.0 * huge as f64 / rss as f64);
}
