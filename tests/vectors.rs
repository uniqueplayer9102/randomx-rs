//! Reference known-answer tests taken from RandomX's `src/tests/tests.cpp`.
//! Every test here must produce bit-identical results to the C++ reference.

use randomx_rs::aes::Block;
use randomx_rs::blake2b::blake2b_256;
use randomx_rs::dataset::{reciprocal, Cache, Memory};
use randomx_rs::program::{fill_aes_1r_x4, fill_aes_4r_x4, hash_aes_1r_x4};
use randomx_rs::superscalar::{generate_superscalar, Blake2Generator};
use randomx_rs::vm::{calculate_hash, Vm, FLAG_V2};
use randomx_rs::{from_hex, hex};
use std::sync::{Arc, OnceLock};

const SUPERSCALAR_REFS: [&str; 10] = [
    "d3a4a6623738756f77e6104469102f082eff2a3e60be7ad696285ef7dfc72a61",
    "f5e7e0bbc7e93c609003d6359208688070afb4a77165a552ff7be63b38dfbc86",
    "85ed8b11734de5b3e9836641413a8f36e99e89694f419c8cd25c3f3f16c40c5a",
    "5dd956292cf5d5704ad99e362d70098b2777b2a1730520be52f772ca48cd3bc0",
    "6f14018ca7d519e9b48d91af094c0f2d7e12e93af0228782671a8640092af9e5",
    "134be097c92e2c45a92f23208cacd89e4ce51f1009a0b900dbe83b38de11d791",
    "268f9392c20c6e31371a5131f82bd7713d3910075f2f0468baafaa1abd2f3187",
    "c668a05fd909714ed4a91e8d96d67b17e44329e88bc71e0672b529a3fc16be47",
    "99739351315840963011e4c5d8e90ad0bfed3facdcb713fe8f7138fbf01c4c94",
    "14ab53d61880471f66e80183968d97effd5492b406876060e595fcf9682f9295",
];

fn key_cache() -> &'static Arc<Cache> {
    static C: OnceLock<Arc<Cache>> = OnceLock::new();
    C.get_or_init(|| Arc::new(Cache::new(b"test key 000")))
}

fn key001_cache() -> &'static Arc<Cache> {
    static C: OnceLock<Arc<Cache>> = OnceLock::new();
    C.get_or_init(|| Arc::new(Cache::new(b"test key 001")))
}

fn light(cache: &Arc<Cache>) -> Memory {
    Memory::Light(cache.clone())
}

fn hash(memory: &Memory, input: &[u8], v2: bool) -> String {
    let mut vm = Vm::new(if v2 { FLAG_V2 } else { 0 });
    hex(&calculate_hash(&mut vm, memory, input))
}

#[test]
fn aes_generator_1r_vector() {
    let mut raw = [0u8; 64];
    raw[..32].copy_from_slice(&from_hex("6c19536eb2de31b6c0065f7f116e86f960d8af0c57210a6584c3237b9d064dc7"));
    let mut state: [Block; 4] = [
        Block(raw[0..16].try_into().unwrap()),
        Block(raw[16..32].try_into().unwrap()),
        Block(raw[32..48].try_into().unwrap()),
        Block(raw[48..64].try_into().unwrap()),
    ];
    let mut out = [0u8; 64];
    fill_aes_1r_x4(&mut state, &mut out);
    // The reference test fills in place into the 64-byte state buffer and
    // compares the first 32 bytes.
    assert_eq!(hex(&out[..32]), "fa89397dd6ca422513aeadba3f124b5540324c4ad4b6db434394307a17c833ab");
}

#[test]
fn aes_generator_4r_smoke() {
    let seed = [0x42u8; 64];
    let state: [Block; 4] = [
        Block(seed[0..16].try_into().unwrap()),
        Block(seed[16..32].try_into().unwrap()),
        Block(seed[32..48].try_into().unwrap()),
        Block(seed[48..64].try_into().unwrap()),
    ];
    let mut out = [0u8; 64];
    fill_aes_4r_x4(&state, &mut out);
    assert_ne!(out, seed);
}

#[test]
fn aes_hash_1r_smoke() {
    let data = vec![0xABu8; 64 * 1024];
    let mut out = [0u8; 64];
    hash_aes_1r_x4(&data, &mut out);
    assert_ne!(out, [0u8; 64]);
}

#[test]
fn reciprocals() {
    assert_eq!(reciprocal(3), 12297829382473034410);
    assert_eq!(reciprocal(13), 11351842506898185609);
    assert_eq!(reciprocal(33), 17887751829051686415);
    assert_eq!(reciprocal(65537), 18446462603027742720);
    assert_eq!(reciprocal(15000001), 10316166306300415204);
    assert_eq!(reciprocal(3845182035), 10302264209224146340);
    assert_eq!(reciprocal(0xffffffff), 9223372039002259456);
}

#[test]
fn superscalar_generator_vectors() {
    let key = b"test key 000";
    let mut gen = Blake2Generator::new(key, 0);
    for (i, expected) in SUPERSCALAR_REFS.iter().enumerate() {
        let prog = generate_superscalar(&mut gen);
        let h = blake2b_256(&prog.to_bytes());
        assert_eq!(&hex(&h), expected, "superscalar program {}", i);
    }
}

#[test]
fn cache_initialization() {
    let c = key_cache();
    let words: [u64; 3] = [c.memory[0], c.memory[1568413], c.memory[33554431]];
    assert_eq!(words, [0x191e0e1d23c02186, 0xf1b62fe6210bf8b1, 0x1f47f056d05cd99b]);
}

#[test]
fn dataset_items() {
    let c = key_cache();
    assert_eq!(c.dataset_item(0)[0], 0x680588a85ae222db);
    assert_eq!(c.dataset_item(10000000)[0], 0x7943a1f6186ffb72);
    assert_eq!(c.dataset_item(20000000)[0], 0x9035244d718095e1);
    assert_eq!(c.dataset_item(30000000)[0], 0x145a5091f7853099);
}

#[test]
fn hash_vectors_v1() {
    let m = light(key_cache());
    assert_eq!(hash(&m, b"This is a test", false), "639183aae1bf4c9a35884cb46b09cad9175f04efd7684e7262a0ac1c2f0b4e3f");
    assert_eq!(hash(&m, b"Lorem ipsum dolor sit amet", false), "300a0adb47603dedb42228ccb2b211104f4da45af709cd7547cd049e9489c969");
    assert_eq!(
        hash(&m, b"sed do eiusmod tempor incididunt ut labore et dolore magna aliqua", false),
        "c36d4ed4191e617309867ed66a443be4075014e2b061bcdaf9ce7b721d2b77a8"
    );
    let m1 = light(key001_cache());
    assert_eq!(
        hash(&m1, b"sed do eiusmod tempor incididunt ut labore et dolore magna aliqua", false),
        "e9ff4503201c0c2cca26d285c93ae883f9b1d30c9eb240b820756f2d5a7905fc"
    );
    let e_input = from_hex("0b0b98bea7e805e0010a2126d287a2a0cc833d312cb786385a7c2f9de69d25537f584a9bc9977b00000000666fd8753bf61a8631f12984e3fd44f4014eca629276817b56f32e9b68bd82f416");
    assert_eq!(hash(&m1, &e_input, false), "c56414121acda1713c2f2a819d8ae38aed7c80c35c2a769298d34f03833cd5f1");
}

#[test]
fn hash_vectors_v2() {
    let m = light(key_cache());
    assert_eq!(hash(&m, b"This is a test", true), "22ec6b861b3eb23686b2efbad69513c967ecfce80983df66c9c5b4fbfb4cdb6f");
    assert_eq!(hash(&m, b"Lorem ipsum dolor sit amet", true), "9e2c772c12fd48f93c14c97fdc89d556264d9100597023f44d9163e279012ecf");
    assert_eq!(
        hash(&m, b"sed do eiusmod tempor incididunt ut labore et dolore magna aliqua", true),
        "4d6b063a1a603751d525f18a171336a4002f2f06df6c17e4b25fe17e17796e42"
    );
    let m1 = light(key001_cache());
    assert_eq!(
        hash(&m1, b"sed do eiusmod tempor incididunt ut labore et dolore magna aliqua", true),
        "97024134686ce27d362ea8d86d8ef16483ac272abdabd46ef13359400777fe5e"
    );
    let e_input = from_hex("0b0b98bea7e805e0010a2126d287a2a0cc833d312cb786385a7c2f9de69d25537f584a9bc9977b00000000666fd8753bf61a8631f12984e3fd44f4014eca629276817b56f32e9b68bd82f416");
    assert_eq!(hash(&m1, &e_input, true), "c8e92c5f7c1946fecf06bc382b92e3111da38ee3e6a5ad90704e1a9d8aaf6e76");
}

#[test]
fn hash_vector_binary_key() {
    // tests.cpp test_f: a 32-byte (non-ASCII) cache key.
    static C: OnceLock<Arc<Cache>> = OnceLock::new();
    let cache = C.get_or_init(|| {
        // initCache passes N-1 bytes of the 32-byte array, i.e. the first 31.
        let key = from_hex("7797373ea4633194640bf8d8c3b66724d6aa7bd2dc20e009df2f8f1710abe8");
        Arc::new(Cache::new(&key))
    });
    let m = light(cache);
    let input = from_hex("1010e1eaf8cf067b37b5f0ee031ab23ed1755e090a3af4415830145853e2be3e1f6821fed84dae58d00e00da5214d6c1f2d0622e0abd51f9373d04e0b0f8e6d6514d90689721c4aac5a9bb0d");
    assert_eq!(hash(&m, &input, false), "78af2a1864c42abce36d2e8983e13df99b2af0ce1362999af09fab004d4435a8");
}

#[test]
fn batched_hash_matches_individual() {
    use randomx_rs::{calculate_hash_first, calculate_hash_last, calculate_hash_next};
    let m = light(key_cache());
    let mut a = [0u8; 32];
    let mut b = [0u8; 32];
    let mut vm = Vm::new(0);
    calculate_hash_first(&mut vm, b"input one");
    calculate_hash_next(&mut vm, &m, b"input two", &mut a);
    calculate_hash_last(&mut vm, &m, &mut b);
    assert_eq!(hex(&a), "8d527ffef28f94dc50dcfdc8df96b27b22ca0ac4d657250174019309d7ab2c2f");
    assert_eq!(hex(&b), "42c733f61ff8ef7839d8cee0c5bbf82f72d21707c2de6aadbf5b2620b40cdb02");
    assert_eq!(hex(&calculate_hash(&mut Vm::new(0), &m, b"input one")), hex(&a));
    assert_eq!(hex(&calculate_hash(&mut Vm::new(0), &m, b"input two")), hex(&b));
}

#[test]
fn commitment_vector_v2() {
    // tests.cpp: commitment under the V2 VM.
    use randomx_rs::calculate_commitment;
    let m = light(key_cache());
    let h = calculate_hash(&mut Vm::new(FLAG_V2), &m, b"This is a test");
    assert_eq!(hex(&calculate_commitment(b"This is a test", &h)), "133be717399046b03ae82ce8ddd9d1ee4d3ea7fca03a50dec09b6848cbb98e18");
}

#[test]
fn vm_flag_switch_v1_v2() {
    // tests.cpp test_switch: the same Vm can flip V2 on and off between hashes.
    let m = light(key_cache());
    let mut vm = Vm::new(0);
    assert_eq!(hex(&calculate_hash(&mut vm, &m, b"This is a test")), "639183aae1bf4c9a35884cb46b09cad9175f04efd7684e7262a0ac1c2f0b4e3f");
    vm.set_v2(true);
    assert_eq!(hex(&calculate_hash(&mut vm, &m, b"This is a test")), "22ec6b861b3eb23686b2efbad69513c967ecfce80983df66c9c5b4fbfb4cdb6f");
    vm.set_v2(false);
    assert_eq!(hex(&calculate_hash(&mut vm, &m, b"This is a test")), "639183aae1bf4c9a35884cb46b09cad9175f04efd7684e7262a0ac1c2f0b4e3f");
}
