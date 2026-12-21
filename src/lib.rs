pub mod aes;
pub mod argon2;
pub mod blake2b;
pub mod c_api;
pub mod cpu;
pub mod dataset;
pub mod hugepages;
pub mod jit;
pub mod jit_vm;
pub mod miner;
pub mod program;
pub mod stratum;
pub mod superscalar;
pub mod vm;

pub use dataset::{reciprocal, Cache, Dataset, Memory};
pub use vm::{
    calculate_commitment, calculate_hash, calculate_hash_first, calculate_hash_last, calculate_hash_next, Vm,
    FLAG_V2,
};

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{:02x}", x)).collect()
}

pub fn from_hex(s: &str) -> Vec<u8> {
    let bytes = s.as_bytes();
    assert!(bytes.len() % 2 == 0);
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for i in (0..bytes.len()).step_by(2) {
        let hi = (bytes[i] as char).to_digit(16).unwrap() as u8;
        let lo = (bytes[i + 1] as char).to_digit(16).unwrap() as u8;
        out.push((hi << 4) | lo);
    }
    out
}
