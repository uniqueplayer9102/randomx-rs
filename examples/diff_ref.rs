//! Dump intermediate RandomX state for comparison against the C++ reference.
//!
//! Usage:
//!   diff_ref program [v2]   program entropy + decoded instructions + register file
//!   diff_ref ss             first superscalar program's instruction list
//!   diff_ref rng            Blake2Generator stream (proves the generator matches)
//!   diff_ref state [v2]     scratchpad + per-chain register files and hashes

use randomx_rs::blake2b::blake2b_512;
use randomx_rs::dataset::{Cache, Memory};
use randomx_rs::vm::{Vm, FLAG_V2};
use std::sync::Arc;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("state");
    let v2 = args.iter().any(|a| a == "v2");
    match cmd {
        "program" => dump_program(v2),
        "ss" => dump_ss(),
        "rng" => dump_rng(),
        "state" => dump_state(v2),
        _ => eprintln!("usage: diff_ref <program|ss|rng|state> [v2]"),
    }
}

fn dump_program(v2: bool) {
    let cache = Arc::new(Cache::new(b"test key 000"));
    let memory = Memory::Light(cache);
    let mut vm = Vm::new(if v2 { FLAG_V2 } else { 0 });
    let mut h = blake2b_512(b"This is a test");
    vm.init_scratchpad(&mut h);
    vm.run(&memory, &h);
    let prog = vm.program.as_ref().unwrap();
    print!("entropy:");
    for e in prog.entropy.iter().take(16) {
        print!(" {:016x}", e);
    }
    println!();
    for i in 0..prog.size.min(384) {
        let ins = prog.instructions[i];
        println!(
            "{:3}: op={:3} dst={:3} src={:3} mod={:3} imm={:08x}",
            i, ins.opcode, ins.dst, ins.src, ins.mod_, ins.imm32
        );
    }
    print!("RF:");
    for b in vm.reg.as_bytes() {
        print!("{:02x}", b);
    }
    println!();
}

fn dump_ss() {
    use randomx_rs::superscalar::{generate_superscalar, Blake2Generator};
    let mut gen = Blake2Generator::new(b"test key 000", 0);
    let prog = generate_superscalar(&mut gen);
    println!("size {} addr_reg {}", prog.program.len(), prog.addr_reg);
    for (i, ins) in prog.program.iter().enumerate() {
        println!(
            "{:3}: op={:2} dst={} src={} mod={:3} imm={:08x}",
            i, ins.opcode, ins.dst, ins.src, ins.mod_, ins.imm32
        );
    }
}

fn dump_rng() {
    use randomx_rs::superscalar::Blake2Generator;
    let mut g = Blake2Generator::new(b"test key 000", 0);
    println!("u32: {} {} {}", g.get_u32(), g.get_u32(), g.get_u32());
    let mut g = Blake2Generator::new(b"test key 000", 0);
    println!("byte {} then u32 {}", g.get_byte(), g.get_u32());
    let mut g = Blake2Generator::new(b"test key 000", 0);
    let mut bytes = Vec::new();
    for _ in 0..40 {
        bytes.push(g.get_byte());
    }
    println!("first bytes: {:?}", bytes);
}

fn dump_state(v2: bool) {
    let cache = Arc::new(Cache::new(b"test key 000"));
    let memory = Memory::Light(cache);
    let mut vm = Vm::new(if v2 { FLAG_V2 } else { 0 });
    let mut h = blake2b_512(b"This is a test");
    println!("H0 {}", randomx_rs::hex(&h));
    vm.init_scratchpad(&mut h);
    println!("H0_after {}", randomx_rs::hex(&h));
    println!("SP0 {}", randomx_rs::hex(&vm.scratchpad[..64]));
    for chain in 0..7 {
        vm.run(&memory, &h);
        println!("RF{} {}", chain, randomx_rs::hex(vm.reg.as_bytes()));
        h = blake2b_512(vm.reg.as_bytes());
        println!("H{} {}", chain + 1, randomx_rs::hex(&h));
    }
}
