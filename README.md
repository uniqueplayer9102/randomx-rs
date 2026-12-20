# randomx-rs

Pure-Rust, dependency-free implementation of [RandomX](https://github.com/tevador/RandomX) (v1 and v2), matching the C++ reference bit for bit.

## Status

All official RandomX test vectors pass:

- Blake2b / Blake2b-long
- AES round primitives (AES-NI + software fallback, identical results)
- AesGenerator1R, AesGenerator4R, AesHash1R
- Reciprocals (`randomx_reciprocal`)
- SuperscalarHash program generator (matches reference instruction-for-instruction)
- Argon2d cache initialization (256 MiB, matches reference checkpoints)
- Dataset item generation (matches reference item hashes)
- End-to-end hash vectors for both v1 and v2 (`hash_vectors_v1`, `hash_vectors_v2`)

The interpreter VM is verified instruction-by-instruction against the reference for all 2048 program iterations.

## Layout

- `src/blake2b.rs` — Blake2b, Blake2b-long
- `src/aes.rs` — AES single-round encrypt/decrypt (AES-NI via inline asm, soft fallback)
- `src/argon2.rs` — Argon2d memory fill
- `src/superscalar.rs` — SuperscalarHash generator + executor
- `src/program.rs` — program generation (AesGenerator4R), register file, FP conversions
- `src/dataset.rs` — Cache and Dataset (with pre-decoded superscalar programs)
- `src/vm.rs` — bytecode interpreter VM (`calculate_hash`, `Vm`, `FLAG_V2`)
- `src/bin/rxminer.rs` — CLI: `hash`, `verify`, `commit`, `bench`
- `tests/vectors.rs` — reference known-answer tests
- `examples/` — debugging helpers used to diff intermediate state against the C++ reference

## CLI

```sh
cargo run --release --bin rxminer -- --key "test key 000" hash "This is a test"
cargo run --release --bin rxminer -- verify "test key 000" 5468697320697320612074657374
cargo run --release --bin rxminer -- --key "test key 000" --v2 hash "This is a test"
cargo run --release --bin rxminer -- --key "test key 000" bench 5
```

Inputs that are even-length hex are decoded as bytes; anything else is used as UTF-8 text. `--key` sets the cache key, `--v2` selects the V2 program format.

## Known limitations

1. **Performance**: the VM is a plain interpreter (no JIT), and light mode recomputes dataset items on the fly — about 2 H/s on a single core. Correctness work came first; a JIT is the obvious next step.
2. **Miner**: `rxminer` is a hashing/benchmark CLI. There is no stratum client, thread pool, or huge-pages mode; `Dataset` still allocates the full 2 GiB only when asked.

## Running tests

```sh
cargo test --release --test vectors
```
