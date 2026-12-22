/* Minimal C program using the randomx-rs C ABI (see include/randomx.h).
 *
 *   cc -O2 -Iinclude examples/capi_hash.c -Ltarget/release -lrandomx_rs -o capi_hash
 *   LD_LIBRARY_PATH=target/release ./capi_hash
 */
#include <stdio.h>
#include "randomx.h"

int main(void) {
    const char key[] = "test key 000";
    const char input[] = "This is a test";
    unsigned char hash[RANDOMX_HASH_SIZE];

    randomx_flags flags = randomx_get_flags();
    randomx_cache *cache = randomx_alloc_cache(flags);
    randomx_init_cache(cache, key, sizeof key - 1);
    randomx_vm *vm = randomx_create_vm(flags, cache, NULL);
    randomx_calculate_hash(vm, input, sizeof input - 1, hash);
    randomx_destroy_vm(vm);
    randomx_release_cache(cache);

    for (unsigned i = 0; i < RANDOMX_HASH_SIZE; i++)
        printf("%02x", hash[i]);
    printf("\n");
    return 0;
}
