# randomx-rs

Pure-Rust, dependency-free implementation of [RandomX](https://github.com/tevador/RandomX) (v1 and v2), matching the C++ reference bit for bit.

## Status

All official RandomX test vectors pass, and the x86-64 JIT produces the same hashes as the interpreter for every program iteration.

- Blake2b / Blake2b-long
- AES round primitives (AES-NI + software fallback, identical results)
- AesGenerator1R, AesGenerator4R, AesHash1R
- Reciprocals (`randomx_reciprocal`)
- SuperscalarHash program generator (matches reference instruction-for-instruction)
- Argon2d cache initialization (256 MiB, matches reference checkpoints)
- Dataset item generation (matches reference item hashes)
- End-to-end hash vectors for both v1 and v2 (`hash_vectors_v1`, `hash_vectors_v2`)
- AVX2 and SSSE3 Argon2 fills (the reference `RANDOMX_FLAG_ARGON2_AVX2` /
  `RANDOMX_FLAG_ARGON2_SSSE3` paths), with a scalar fallback
- A C ABI matching `randomx.h` (`randomx_get_flags`, `randomx_alloc_cache`,
  `randomx_init_cache`, `randomx_alloc_dataset`, `randomx_init_dataset`,
  `randomx_create_vm`, `randomx_vm_set_cache`/`set_dataset`,
  `randomx_calculate_hash*`, `randomx_calculate_commitment`), built as a
  `cdylib` so a C program can link `-lrandomx_rs` (`include/randomx.h` is the
  header, compiles clean under `-Wall -Wextra`)

## Performance

A small hand-written x86-64 JIT (`src/jit.rs`, `src/jit_vm.rs`) compiles the hot
paths to native code with no external crates:

- the 8 superscalar hash programs (`compile_superscalar`),
- the whole dataset-item function (`compile_dataset_item`), and
- the 2048-iteration VM program loop (`compile_vm`).

Light-mode hashing (recomputing dataset items on the fly) runs at about
**40-42 H/s** on one core (~24 ms per hash), up from ~1.9 H/s for the plain
interpreter and slightly ahead of the C++ reference's JIT (~25-26 ms per hash
on the same box). Full-dataset mode (2 GiB precomputed) does about
**270-280 H/s** (~3.6 ms per hash), a bit ahead of the reference's 258-270 H/s.
The VM loop is
registerised like the reference: rbx counts iterations, rbp holds packed
ma|mx, rdi the dataset base, rsi the scratchpad; full and light loops are
compiled separately, and the next iteration's scratchpad lines are prefetched.
`Vm::disable_jit` / `Vm::execute` force the interpreter, and the unit tests
check that both paths agree bit for bit on the official vectors (v1 and v2).
One JIT code mapping is reused per VM across `run()` calls.

Huge pages are requested for the dataset and cache (`madvise(MADV_HUGEPAGE)`);
when the kernel has a hugetlbfs pool, `hugepages::alloc_large_pages` maps
`MAP_HUGETLB` instead. A cache or dataset can be saved to disk and loaded back
to skip the Argon2 fill / 2 GiB init (`Cache::save_to_file`,
`Dataset::save_to_file`).

Cache init uses the AVX2 blamka kernel when the CPU has AVX2 (~0.38 s vs
~0.87 s scalar), else the SSSE3 kernel. Set `RANDOMX_RS_NO_AVX2=1` /
`RANDOMX_RS_NO_SSSE3=1` to step down a tier, and `RANDOMX_RS_SOFT_AES=1` (or
`--soft-aes`) to force software AES.

## Layout

- `src/blake2b.rs` — Blake2b, Blake2b-long
- `src/aes.rs` — AES single-round encrypt/decrypt (AES-NI via inline asm, soft fallback)
- `src/argon2.rs` — Argon2d memory fill
- `src/superscalar.rs` — SuperscalarHash generator + executor
- `src/program.rs` — program generation (AesGenerator4R), register file, FP conversions
- `src/dataset.rs` — Cache and Dataset (pre-decoded + JIT programs, huge pages, save/load)
- `src/vm.rs` — interpreter VM and `calculate_hash` / `calculate_hash_first/next/last`
- `src/jit.rs` — x86-64 emitter + superscalar and dataset-item JIT
- `src/jit_vm.rs` — x86-64 JIT for the VM program loop
- `src/miner.rs` — threaded `hash_batch` and `mine_range`
- `src/c_api.rs` — C ABI matching `randomx.h` (header in `include/randomx.h`)
- `src/stratum.rs` — Stratum client (login/job/keepalive/submit)
- `src/hugepages.rs` — Linux MADV_HUGEPAGE / MAP_HUGETLB helpers
- `src/bin/rxminer.rs` — CLI
- `tests/vectors.rs` — reference known-answer tests
- `tests/cli.rs` — end-to-end rxminer CLI checks
- `tests/c_abi_check.sh` — builds include/randomx.h against the cdylib
- `examples/diff_ref.rs` — dump program/ss/rng/state to diff against the C++ reference
- `examples/capi_hash.c` — minimal C program using the C ABI

## CLI

```sh
rxminer info                       # flags, JIT/AES/AVX2 support, dataset size
rxminer selftest                   # run the official v1/v2 vectors in-process
printf 'input one\ninput two\n' | rxminer batch   # hash stdin lines
rxminer --key "test key 000" hash "This is a test"
rxminer verify "test key 000" 5468697320697320612074657374
rxminer --key "test key 000" --v2 hash "This is a test"
rxminer --key "test key 000" commit "hello"
rxminer --key "test key 000" bench 5 --threads 4
rxminer --key "test key 000" --commit bench 5   # commitments instead of hashes
rxminer --seed 0 bench 5                        # 4-byte seed key (reference default)
rxminer --key "test key 000" mine 16 100000 --threads 4
rxminer --key "test key 000" --cache-file cache.bin --full bench 2
rxminer --key "test key 000" build-dataset dataset.bin 8
rxminer --key "test key 000" verify-dataset dataset.bin 1024
rxminer --key "test key 000" --dataset-file dataset.bin bench 2
rxminer --threads 4 stratum pool.example.org:3333 <wallet-or-worker> x
```

Inputs that are even-length hex are decoded as bytes; anything else is UTF-8
text. `--key` sets the cache key, `--v2` selects the V2 program format,
`--threads N` spreads bench/mine across workers, `--full` builds the 2 GiB
dataset in memory, `--cache-file` loads/saves the 256 MiB cache.

## Known limitations

1. **JIT coverage**: x86-64 only (other targets fall back to the interpreter),
   and the JIT is recompiled per `run()` (~160 µs for ~256 instructions).
2. **Miner**: `rxminer stratum` speaks a small subset of the Stratum protocol
   (login, job, keepalive, submit) over plaintext TCP, with automatic reconnect
   and exponential backoff; there is no TLS, no NiceHash-style extranonce, and
   no GPU hasher. The nonce is written at byte 39 of the blob (CryptoNight
   layout). `mine [bits] [max_nonce] [start_nonce]` prints a live hashrate.
3. **V2 soft-AES**: the F/E mix in the JIT uses hardware AES (`aesenc`/`aesdec`),
   like the interpreter's AES-NI path.

## Running tests

```sh
cargo test --release
cargo test --release --test vectors
```
