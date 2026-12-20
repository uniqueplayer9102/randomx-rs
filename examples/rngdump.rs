use randomx_rs::superscalar::Blake2Generator;

fn main() {
    let mut g = Blake2Generator::new(b"test key 000", 0);
    println!("u32: {} {} {}", g.get_u32(), g.get_u32(), g.get_u32());
    let mut g = Blake2Generator::new(b"test key 000", 0);
    println!("byte {} then u32 {}", g.get_byte(), g.get_u32());
}
