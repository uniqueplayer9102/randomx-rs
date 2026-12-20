use randomx_rs::blake2b::blake2b_512;
use randomx_rs::dataset::{Cache, Memory};
use randomx_rs::vm::{Vm, FLAG_V2};
use std::sync::Arc;

fn main() {
    let cache = Arc::new(Cache::new(b"test key 000"));
    let memory = Memory::Light(cache);
    let input = b"This is a test";
    let v2 = std::env::args().any(|a| a == "v2");
    let mut vm = Vm::new(if v2 { FLAG_V2 } else { 0 });
    let mut h = blake2b_512(input);
    vm.init_scratchpad(&mut h);
    vm.run(&memory, &h);
    let prog = vm.program.as_ref().unwrap();
    print!("entropy:");
    for i in 0..16 {
        print!(" {:016x}", prog.entropy[i]);
    }
    println!();
    for i in 0..prog.size.min(384) {
        let in_ = prog.instructions[i];
        println!("{:3}: op={:3} dst={:3} src={:3} mod={:3} imm={:08x}", i, in_.opcode, in_.dst, in_.src, in_.mod_, in_.imm32);
    }
    print!("RF:");
    for b in vm.reg.as_bytes() {
        print!("{:02x}", b);
    }
    println!();
}
