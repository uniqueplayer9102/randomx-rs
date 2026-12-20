use randomx_rs::blake2b::blake2b_512;
use randomx_rs::dataset::{Cache, Memory};
use randomx_rs::vm::{calculate_hash, Vm, FLAG_V2};
use randomx_rs::hex;
use std::sync::Arc;

fn main() {
    let cache = Arc::new(Cache::new(b"test key 000"));
    let memory = Memory::Light(cache);
    let input = b"This is a test";
    let v2 = std::env::args().any(|a| a == "v2");
    let mut vm = Vm::new(if v2 { FLAG_V2 } else { 0 });
    let mut h = blake2b_512(input);
    println!("H0 {}", hex(&h));
    vm.init_scratchpad(&mut h);
    println!("H0_after {}", hex(&h));
    println!("SP0 {}", hex(&vm.scratchpad[..64]));
    // Do the loop manually to print intermediate register files
    // (same steps as calculate_hash)
    for chain in 0..7 {
        vm.run(&memory, &h);
        let mut out = [0u8; 32];
        let mut rf = Vec::new();
        unsafe {
            let p = vm.reg.as_bytes();
            rf.extend_from_slice(p);
        }
        let _ = &mut out;
        println!("RF{} {}", chain, hex(&rf[..256]));
        h = blake2b_512(vm.reg.as_bytes());
        println!("H{} {}", chain + 1, hex(&h));
    }
    let _ = calculate_hash(&mut vm, &memory, input);
}
