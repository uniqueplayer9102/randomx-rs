use randomx_rs::superscalar::{generate_superscalar, Blake2Generator};

fn main() {
    let key = b"test key 000";
    let mut gen = Blake2Generator::new(key, 0);
    let mut bytes = Vec::new();
    for _ in 0..40 {
        bytes.push(gen.get_byte());
    }
    println!("first bytes: {:?}", bytes);
    let mut gen = Blake2Generator::new(key, 0);
    let prog = generate_superscalar(&mut gen);
    println!("size {} addr_reg {}", prog.program.len(), prog.addr_reg);
    for (i, instr) in prog.program.iter().enumerate() {
        println!("{:3}: op={:2} dst={} src={} mod={:3} imm={:08x}", i, instr.opcode, instr.dst, instr.src, instr.mod_, instr.imm32);
    }
}
