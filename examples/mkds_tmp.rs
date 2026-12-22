use randomx_rs::dataset::{Cache, Dataset};
fn main() {
    let cache = Cache::new(b"test key 000");
    let t = std::time::Instant::now();
    let (mut ds, _) = Dataset::try_new_hugepages();
    ds.init_range_parallel(&cache, 0, randomx_rs::dataset::DATASET_ITEMS, 16);
    println!("init {:.1}s", t.elapsed().as_secs_f64());
    ds.save_to_file(std::path::Path::new("/tmp/rx-dataset.bin")).unwrap();
    println!("saved");
}
