# randomx-rs

Pure-Rust, dependency-free implementation of [RandomX](https://github.com/tevador/RandomX) (v1 and v2), targeting bit-identical results with the C++ reference.

## Status (work in progress)

**Verified against the official RandomX test vectors:**

- Blake2b / Blake2b-long
- AES round primitives (AES-NI + software fallback, identical results)
- AesGenerator1R, AesGenerator4R, AesHash1R
- Reciprocals (`randomx_reciprocal`)
- SuperscalarHash program generator (matches reference instruction-for-instruction, all 10 test hashes pass)
- Argon2d cache initialization (256 MiB, matches reference checkpoints)
- Dataset item generation (matches reference item hashes)

**Not yet passing:**

- End-to-end hash vectors (`hash_vectors_v1`, `hash_vectors_v2`) — the interpreter VM matches the reference through the first half of the first program iteration, then diverges during instruction execution. See "Known issues" below.

## Layout

- `src/blake2b.rs` — Blake2b, Blake2b-long
- `src/aes.rs` — AES single-round encrypt/decrypt (AES-NI via inline asm, soft fallback)
- `src/argon2.rs` — Argon2d memory fill
- `src/superscalar.rs` — SuperscalarHash generator + executor
- `src/program.rs` — program generation (AesGenerator4R), register file, FP conversions
- `src/dataset.rs` — Cache and Dataset
- `src/vm.rs` — bytecode interpreter VM (`calculate_hash`, `Vm`, `FLAG_V2`)
- `src/bin/rxminer.rs` — miner CLI (placeholder)
- `tests/vectors.rs` — reference known-answer tests
- `examples/` — debugging helpers used to diff intermediate state against the C++ reference

## Known issues

1. **VM instruction execution diverges from the reference** for some instructions. The pre-iteration state (scratchpad, converted F/E registers) matches exactly; the register file after executing one 256-instruction program does not. Suspected areas: soft-float rounding-mode handling for `f64` ops when `fprc` changes (SSE2 MXCSR vs. Rust codegen), `FSWAP_R` / F/E register indexing, `CBRANCH`/`CFROUND` decode semantics, `IADD_RS` displacement handling, and sign-extension of immediates.
2. **Performance**: the VM is a naive interpreter. No JIT yet. Light-mode hashing recomputes dataset items on the fly (slow). The miner binary is a placeholder; no stratum client, no threads, no huge pages.
3. Warnings/unused code cleanup pending.

## Running tests

```sh
cargo test --release --test vectors
```
