#!/bin/sh
# Build the C ABI header test against the cdylib and check the official v1
# vector. Run from the repo root after `cargo build --release`:
#   sh tests/c_abi_check.sh
set -e
CC=${CC:-cc}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/t.c" <<'C'
#include <stdio.h>
#include <string.h>
#include "randomx.h"
int main(void) {
    randomx_flags f = randomx_get_flags();
    randomx_cache *c = randomx_alloc_cache(f);
    randomx_init_cache(c, "test key 000", 12);
    randomx_vm *vm = randomx_create_vm(f, c, NULL);
    unsigned char out[RANDOMX_HASH_SIZE];
    randomx_calculate_hash(vm, "This is a test", 14, out);
    for (int i = 0; i < RANDOMX_HASH_SIZE; i++) printf("%02x", out[i]);
    printf("\n");
    randomx_destroy_vm(vm);
    randomx_release_cache(c);
    return 0;
}
C
$CC -O2 -Wall -Wextra -Iinclude "$tmp/t.c" -Ltarget/release -lrandomx_rs -o "$tmp/t"
got=$(LD_LIBRARY_PATH=target/release "$tmp/t")
want=639183aae1bf4c9a35884cb46b09cad9175f04efd7684e7262a0ac1c2f0b4e3f
if [ "$got" != "$want" ]; then
    echo "FAIL: got $got want $want" >&2
    exit 1
fi
echo "ok: $got"
