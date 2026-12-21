/*
 * randomx.h — C header for the randomx-rs C ABI (src/c_api.rs).
 *
 * Same function names, flag bits and semantics as the reference RandomX
 * header (tevador/RandomX). Link against librandomx_rs.so:
 *
 *     cc your.c -Iinclude -Ltarget/release -lrandomx_rs -o your
 *     LD_LIBRARY_PATH=target/release ./your
 */

#ifndef RANDOMX_H
#define RANDOMX_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RANDOMX_HASH_SIZE 32
#define RANDOMX_DATASET_ITEM_SIZE 64

typedef uint32_t randomx_flags;

#define RANDOMX_FLAG_DEFAULT 0
#define RANDOMX_FLAG_LARGE_PAGES 1
#define RANDOMX_FLAG_HARD_AES 2
#define RANDOMX_FLAG_FULL_MEM 4
#define RANDOMX_FLAG_JIT 8
#define RANDOMX_FLAG_SECURE 16
#define RANDOMX_FLAG_ARGON2_SSSE3 32
#define RANDOMX_FLAG_ARGON2_AVX2 64
#define RANDOMX_FLAG_ARGON2 96
#define RANDOMX_FLAG_V2 128

typedef struct RandomxCache randomx_cache;
typedef struct RandomxDataset randomx_dataset;
typedef struct RandomxVm randomx_vm;

randomx_flags randomx_get_flags(void);
uint64_t randomx_dataset_item_count(void);

randomx_cache *randomx_alloc_cache(randomx_flags flags);
void randomx_init_cache(randomx_cache *cache, const void *key, size_t key_size);
void *randomx_get_cache_memory(randomx_cache *cache);
void randomx_release_cache(randomx_cache *cache);

randomx_dataset *randomx_alloc_dataset(randomx_flags flags);
void randomx_init_dataset(randomx_dataset *dataset, randomx_cache *cache,
                          uint64_t start_item, uint64_t item_count);
void *randomx_get_dataset_memory(randomx_dataset *dataset);
void randomx_release_dataset(randomx_dataset *dataset);

randomx_vm *randomx_create_vm(randomx_flags flags, randomx_cache *cache,
                              randomx_dataset *dataset);
void randomx_vm_set_cache(randomx_vm *machine, randomx_cache *cache);
void randomx_vm_set_dataset(randomx_vm *machine, randomx_dataset *dataset);
void randomx_destroy_vm(randomx_vm *machine);

void randomx_calculate_hash(randomx_vm *machine, const void *input,
                            size_t input_size, void *output);
void randomx_calculate_hash_first(randomx_vm *machine, const void *input,
                                  size_t input_size);
void randomx_calculate_hash_next(randomx_vm *machine, const void *next_input,
                                 size_t next_input_size, void *output);
void randomx_calculate_hash_last(randomx_vm *machine, void *output);
void randomx_calculate_commitment(const void *input, size_t input_size,
                                  const void *hash_in, void *com_out);

#ifdef __cplusplus
}
#endif

#endif /* RANDOMX_H */
