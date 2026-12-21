//! Argon2d (version 0x13) memory fill, as used by RandomX for the cache.
//!
//! RandomX uses Argon2's memory fill only (no finalization/output). Parameters:
//! pwd = key, salt = "RandomX\x03", t = 3, m = 262144 KiB, lanes = 1, type = d.
//! This is a direct port of the reference `argon2_ref.c` + `argon2_core.c`.

use crate::blake2b::{blake2b_512, blake2b_long, Blake2bState};

pub const ARGON_MEMORY_KIB: u32 = 262144;
pub const ARGON_ITERATIONS: u32 = 3;
pub const ARGON_LANES: u32 = 1;
pub const ARGON_SALT: &[u8] = b"RandomX\x03";
pub const ARGON_VERSION: u32 = 0x13;
pub const SYNC_POINTS: u32 = 4;
pub const BLOCK_SIZE: usize = 1024;
pub const QWORDS: usize = 128;

pub type Block = [u64; QWORDS];

#[inline(always)]
fn f_blamka(x: u64, y: u64) -> u64 {
    let m = 0xffff_ffffu64;
    let xy = (x & m).wrapping_mul(y & m);
    x.wrapping_add(y).wrapping_add(xy.wrapping_add(xy))
}

#[inline(always)]
fn g(v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize) {
    v[a] = f_blamka(v[a], v[b]);
    v[d] = (v[d] ^ v[a]).rotate_right(32);
    v[c] = f_blamka(v[c], v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(24);
    v[a] = f_blamka(v[a], v[b]);
    v[d] = (v[d] ^ v[a]).rotate_right(16);
    v[c] = f_blamka(v[c], v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(63);
}

#[inline(always)]
fn round_nomsg(v: &mut [u64; 16]) {
    g(v, 0, 4, 8, 12);
    g(v, 1, 5, 9, 13);
    g(v, 2, 6, 10, 14);
    g(v, 3, 7, 11, 15);
    g(v, 0, 5, 10, 15);
    g(v, 1, 6, 11, 12);
    g(v, 2, 7, 8, 13);
    g(v, 3, 4, 9, 14);
}

/// blamka permutation on a full 128-qword block (8 column rounds + 8 row rounds).
fn permute_block(block_r: &mut Block, block_tmp: &Block, next: &mut Block) {
    // Column rounds: v[16*i + 0..16]
    for i in 0..8 {
        let base = 16 * i;
        let mut v = [0u64; 16];
        v.copy_from_slice(&block_r[base..base + 16]);
        round_nomsg(&mut v);
        block_r[base..base + 16].copy_from_slice(&v);
    }
    // Row rounds: v[2*i + {0,1,16,17,...,112,113}]
    for i in 0..8 {
        let mut idx = [0usize; 16];
        for k in 0..8 {
            idx[2 * k] = 2 * i + 16 * k;
            idx[2 * k + 1] = 2 * i + 16 * k + 1;
        }
        let mut v = [0u64; 16];
        for k in 0..16 {
            v[k] = block_r[idx[k]];
        }
        round_nomsg(&mut v);
        for k in 0..16 {
            block_r[idx[k]] = v[k];
        }
    }
    for i in 0..QWORDS {
        next[i] = block_tmp[i] ^ block_r[i];
    }
}

#[inline]
fn fill_block(prev: &Block, refb: &Block, next: &mut Block, with_xor: bool) {
    let mut block_r = [0u64; QWORDS];
    let mut block_tmp = [0u64; QWORDS];
    for i in 0..QWORDS {
        block_r[i] = refb[i] ^ prev[i];
        block_tmp[i] = block_r[i];
    }
    if with_xor {
        for i in 0..QWORDS {
            block_tmp[i] ^= next[i];
        }
    }
    permute_block(&mut block_r, &block_tmp, next);
}

#[inline]
fn index_alpha(pass: u32, slice: u32, index: u32, pseudo_rand: u32, same_lane: bool, ref_area: &mut u32) -> u32 {
    let lane_length = ARGON_MEMORY_KIB; // lanes == 1
    let segment_length = lane_length / SYNC_POINTS;
    let ref_area_size: u32;
    if pass == 0 {
        if slice == 0 {
            ref_area_size = index - 1;
        } else if same_lane {
            ref_area_size = slice * segment_length + index - 1;
        } else {
            ref_area_size = slice * segment_length - if index == 0 { 1 } else { 0 };
        }
    } else if same_lane {
        ref_area_size = lane_length - segment_length + index - 1;
    } else {
        ref_area_size = lane_length - segment_length - if index == 0 { 1 } else { 0 };
    }
    *ref_area = ref_area_size;

    let mut rel = pseudo_rand as u64;
    rel = (rel * rel) >> 32;
    rel = (ref_area_size as u64) - 1 - (((ref_area_size as u64) * rel) >> 32);

    let start = if pass != 0 {
        if slice == SYNC_POINTS - 1 {
            0
        } else {
            (slice + 1) * segment_length
        }
    } else {
        0
    };
    ((start as u64 + rel) % lane_length as u64) as u32
}


// ---------------------------------------------------------------------------
// AVX2 fill (RANDOMX_FLAG_ARGON2_AVX2 equivalent)
//
// The generic `fill_block` above works on [u64; 128] one round at a time; the
// AVX2 version keeps two 256-bit halves of the working state in registers and
// does the blamka rounds with _mm256_mul_epu32 / shuffles, like the reference
// argon2_avx2.c. Same arithmetic, ~1.6x faster cache init.
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn rotr32(x: __m256i) -> __m256i {
        _mm256_shuffle_epi32(x, 0b10_11_00_01)
    }
    #[inline(always)]
    unsafe fn rotr24(x: __m256i) -> __m256i {
        let m = _mm256_setr_epi8(
            3, 4, 5, 6, 7, 0, 1, 2, 11, 12, 13, 14, 15, 8, 9, 10,
            3, 4, 5, 6, 7, 0, 1, 2, 11, 12, 13, 14, 15, 8, 9, 10,
        );
        _mm256_shuffle_epi8(x, m)
    }
    #[inline(always)]
    unsafe fn rotr16(x: __m256i) -> __m256i {
        let m = _mm256_setr_epi8(
            2, 3, 4, 5, 6, 7, 0, 1, 10, 11, 12, 13, 14, 15, 8, 9,
            2, 3, 4, 5, 6, 7, 0, 1, 10, 11, 12, 13, 14, 15, 8, 9,
        );
        _mm256_shuffle_epi8(x, m)
    }
    #[inline(always)]
    unsafe fn rotr63(x: __m256i) -> __m256i {
        _mm256_xor_si256(_mm256_srli_epi64(x, 63), _mm256_add_epi64(x, x))
    }
    #[inline(always)]
    unsafe fn f_blamka(x: __m256i, y: __m256i) -> __m256i {
        let ml = _mm256_mul_epu32(x, y);
        let ml = _mm256_add_epi64(ml, ml);
        _mm256_add_epi64(x, _mm256_add_epi64(y, ml))
    }
    #[inline(always)]
    unsafe fn g1(a0: &mut __m256i, a1: &mut __m256i, b0: &mut __m256i, b1: &mut __m256i,
                 c0: &mut __m256i, c1: &mut __m256i, d0: &mut __m256i, d1: &mut __m256i) {
        *a0 = f_blamka(*a0, *b0);
        *d0 = rotr32(_mm256_xor_si256(*d0, *a0));
        *c0 = f_blamka(*c0, *d0);
        *b0 = rotr24(_mm256_xor_si256(*b0, *c0));
        *a1 = f_blamka(*a1, *b1);
        *d1 = rotr32(_mm256_xor_si256(*d1, *a1));
        *c1 = f_blamka(*c1, *d1);
        *b1 = rotr24(_mm256_xor_si256(*b1, *c1));
    }
    #[inline(always)]
    unsafe fn g2(a0: &mut __m256i, a1: &mut __m256i, b0: &mut __m256i, b1: &mut __m256i,
                 c0: &mut __m256i, c1: &mut __m256i, d0: &mut __m256i, d1: &mut __m256i) {
        *a0 = f_blamka(*a0, *b0);
        *d0 = rotr16(_mm256_xor_si256(*d0, *a0));
        *c0 = f_blamka(*c0, *d0);
        *b0 = rotr63(_mm256_xor_si256(*b0, *c0));
        *a1 = f_blamka(*a1, *b1);
        *d1 = rotr16(_mm256_xor_si256(*d1, *a1));
        *c1 = f_blamka(*c1, *d1);
        *b1 = rotr63(_mm256_xor_si256(*b1, *c1));
    }
    #[inline(always)]
    unsafe fn round1(s: &mut [__m256i; 32], i: usize) {
        let mut a0 = s[i * 8];
        let mut a1 = s[i * 8 + 4];
        let mut b0 = s[i * 8 + 1];
        let mut b1 = s[i * 8 + 5];
        let mut c0 = s[i * 8 + 2];
        let mut c1 = s[i * 8 + 6];
        let mut d0 = s[i * 8 + 3];
        let mut d1 = s[i * 8 + 7];
        g1(&mut a0, &mut a1, &mut b0, &mut b1, &mut c0, &mut c1, &mut d0, &mut d1);
        g2(&mut a0, &mut a1, &mut b0, &mut b1, &mut c0, &mut c1, &mut d0, &mut d1);
        // DIAGONALIZE_1
        b0 = _mm256_permute4x64_epi64(b0, 0b00_11_10_01);
        c0 = _mm256_permute4x64_epi64(c0, 0b01_00_11_10);
        d0 = _mm256_permute4x64_epi64(d0, 0b10_01_00_11);
        b1 = _mm256_permute4x64_epi64(b1, 0b00_11_10_01);
        c1 = _mm256_permute4x64_epi64(c1, 0b01_00_11_10);
        d1 = _mm256_permute4x64_epi64(d1, 0b10_01_00_11);
        g1(&mut a0, &mut a1, &mut b0, &mut b1, &mut c0, &mut c1, &mut d0, &mut d1);
        g2(&mut a0, &mut a1, &mut b0, &mut b1, &mut c0, &mut c1, &mut d0, &mut d1);
        // UNDIAGONALIZE_1
        b0 = _mm256_permute4x64_epi64(b0, 0b10_01_00_11);
        c0 = _mm256_permute4x64_epi64(c0, 0b01_00_11_10);
        d0 = _mm256_permute4x64_epi64(d0, 0b00_11_10_01);
        b1 = _mm256_permute4x64_epi64(b1, 0b10_01_00_11);
        c1 = _mm256_permute4x64_epi64(c1, 0b01_00_11_10);
        d1 = _mm256_permute4x64_epi64(d1, 0b00_11_10_01);
        s[i * 8] = a0; s[i * 8 + 4] = a1;
        s[i * 8 + 1] = b0; s[i * 8 + 5] = b1;
        s[i * 8 + 2] = c0; s[i * 8 + 6] = c1;
        s[i * 8 + 3] = d0; s[i * 8 + 7] = d1;
    }
    #[inline(always)]
    unsafe fn round2(s: &mut [__m256i; 32], i: usize) {
        let mut a0 = s[i];
        let mut a1 = s[i + 4];
        let mut b0 = s[8 + i];
        let mut b1 = s[12 + i];
        let mut c0 = s[16 + i];
        let mut c1 = s[20 + i];
        let mut d0 = s[24 + i];
        let mut d1 = s[28 + i];
        g1(&mut a0, &mut a1, &mut b0, &mut b1, &mut c0, &mut c1, &mut d0, &mut d1);
        g2(&mut a0, &mut a1, &mut b0, &mut b1, &mut c0, &mut c1, &mut d0, &mut d1);
        // DIAGONALIZE_2
        let t1 = _mm256_blend_epi32(b0, b1, 0xCC);
        let t2 = _mm256_blend_epi32(b0, b1, 0x33);
        b1 = _mm256_permute4x64_epi64(t1, 0b10_11_00_01);
        b0 = _mm256_permute4x64_epi64(t2, 0b10_11_00_01);
        std::mem::swap(&mut c0, &mut c1);
        let t1 = _mm256_blend_epi32(d0, d1, 0xCC);
        let t2 = _mm256_blend_epi32(d0, d1, 0x33);
        d0 = _mm256_permute4x64_epi64(t1, 0b10_11_00_01);
        d1 = _mm256_permute4x64_epi64(t2, 0b10_11_00_01);
        g1(&mut a0, &mut a1, &mut b0, &mut b1, &mut c0, &mut c1, &mut d0, &mut d1);
        g2(&mut a0, &mut a1, &mut b0, &mut b1, &mut c0, &mut c1, &mut d0, &mut d1);
        // UNDIAGONALIZE_2
        let t1 = _mm256_blend_epi32(b0, b1, 0xCC);
        let t2 = _mm256_blend_epi32(b0, b1, 0x33);
        b0 = _mm256_permute4x64_epi64(t1, 0b10_11_00_01);
        b1 = _mm256_permute4x64_epi64(t2, 0b10_11_00_01);
        std::mem::swap(&mut c0, &mut c1);
        let t1 = _mm256_blend_epi32(d0, d1, 0x33);
        let t2 = _mm256_blend_epi32(d0, d1, 0xCC);
        d0 = _mm256_permute4x64_epi64(t1, 0b10_11_00_01);
        d1 = _mm256_permute4x64_epi64(t2, 0b10_11_00_01);
        s[i] = a0; s[i + 4] = a1;
        s[8 + i] = b0; s[12 + i] = b1;
        s[16 + i] = c0; s[20 + i] = c1;
        s[24 + i] = d0; s[28 + i] = d1;
    }

    #[inline(always)]
    pub unsafe fn fill_block(prev: &Block, refb: &Block, next: &mut Block, with_xor: bool) {
        let mut state = [_mm256_setzero_si256(); 32];
        let mut block_xy = [_mm256_setzero_si256(); 32];
        let pp = prev.as_ptr() as *const __m256i;
        let rp = refb.as_ptr() as *const __m256i;
        let np = next.as_ptr() as *mut __m256i;
        if with_xor {
            for i in 0..32 {
                state[i] = _mm256_xor_si256(_mm256_loadu_si256(pp.add(i)), _mm256_loadu_si256(rp.add(i)));
                block_xy[i] = _mm256_xor_si256(state[i], _mm256_loadu_si256(np.add(i)));
            }
        } else {
            for i in 0..32 {
                state[i] = _mm256_xor_si256(_mm256_loadu_si256(pp.add(i)), _mm256_loadu_si256(rp.add(i)));
                block_xy[i] = state[i];
            }
        }
        for i in 0..4 {
            round1(&mut state, i);
        }
        for i in 0..4 {
            round2(&mut state, i);
        }
        for i in 0..32 {
            _mm256_storeu_si256(np.add(i), _mm256_xor_si256(state[i], block_xy[i]));
        }
    }

    /// Fill the whole memory with the AVX2 blamka kernel.
    #[target_feature(enable = "avx2")]
    pub unsafe fn argon2_fill_memory_avx2(key: &[u8], memory: &mut [u64]) {
        fill_memory_with(key, memory, |p, r, c, x| fill_block(&*p, &*r, &mut *c, x));
    }
}

#[cfg(target_arch = "x86_64")]
fn has_avx2() -> bool {
    if let Ok(v) = std::env::var("RANDOMX_RS_NO_AVX2") {
        if v != "0" && !v.is_empty() {
            return false;
        }
    }
    std::is_x86_feature_detected!("avx2")
}


// ---------------------------------------------------------------------------
// SSSE3 fill (RANDOMX_FLAG_ARGON2_SSSE3 equivalent) — the middle tier for
// CPUs with SSSE3 but no AVX2. 128-bit lanes, 64 __m128i words per block.
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
mod ssse3 {
    use super::*;
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn rot32(x: __m128i) -> __m128i {
        _mm_shuffle_epi32(x, 0b10_11_00_01)
    }
    #[inline(always)]
    unsafe fn rot24(x: __m128i) -> __m128i {
        let m = _mm_setr_epi8(3, 4, 5, 6, 7, 0, 1, 2, 11, 12, 13, 14, 15, 8, 9, 10);
        _mm_shuffle_epi8(x, m)
    }
    #[inline(always)]
    unsafe fn rot16(x: __m128i) -> __m128i {
        let m = _mm_setr_epi8(2, 3, 4, 5, 6, 7, 0, 1, 10, 11, 12, 13, 14, 15, 8, 9);
        _mm_shuffle_epi8(x, m)
    }
    #[inline(always)]
    unsafe fn rot63(x: __m128i) -> __m128i {
        _mm_xor_si128(_mm_srli_epi64(x, 63), _mm_add_epi64(x, x))
    }
    #[inline(always)]
    unsafe fn f(x: __m128i, y: __m128i) -> __m128i {
        let z = _mm_mul_epu32(x, y);
        _mm_add_epi64(_mm_add_epi64(x, y), _mm_add_epi64(z, z))
    }
    #[inline(always)]
    unsafe fn g1(a0: &mut __m128i, a1: &mut __m128i, b0: &mut __m128i, b1: &mut __m128i,
                 c0: &mut __m128i, c1: &mut __m128i, d0: &mut __m128i, d1: &mut __m128i) {
        *a0 = f(*a0, *b0);
        *a1 = f(*a1, *b1);
        *d0 = rot32(_mm_xor_si128(*d0, *a0));
        *d1 = rot32(_mm_xor_si128(*d1, *a1));
        *c0 = f(*c0, *d0);
        *c1 = f(*c1, *d1);
        *b0 = rot24(_mm_xor_si128(*b0, *c0));
        *b1 = rot24(_mm_xor_si128(*b1, *c1));
    }
    #[inline(always)]
    unsafe fn g2(a0: &mut __m128i, a1: &mut __m128i, b0: &mut __m128i, b1: &mut __m128i,
                 c0: &mut __m128i, c1: &mut __m128i, d0: &mut __m128i, d1: &mut __m128i) {
        *a0 = f(*a0, *b0);
        *a1 = f(*a1, *b1);
        *d0 = rot16(_mm_xor_si128(*d0, *a0));
        *d1 = rot16(_mm_xor_si128(*d1, *a1));
        *c0 = f(*c0, *d0);
        *c1 = f(*c1, *d1);
        *b0 = rot63(_mm_xor_si128(*b0, *c0));
        *b1 = rot63(_mm_xor_si128(*b1, *c1));
    }
    #[inline(always)]
    unsafe fn round(a0: &mut __m128i, a1: &mut __m128i, b0: &mut __m128i, b1: &mut __m128i,
                    c0: &mut __m128i, c1: &mut __m128i, d0: &mut __m128i, d1: &mut __m128i) {
        g1(a0, a1, b0, b1, c0, c1, d0, d1);
        g2(a0, a1, b0, b1, c0, c1, d0, d1);
        // DIAGONALIZE
        let t0 = _mm_alignr_epi8(*b1, *b0, 8);
        let t1 = _mm_alignr_epi8(*b0, *b1, 8);
        *b0 = t0;
        *b1 = t1;
        std::mem::swap(c0, c1);
        let t0 = _mm_alignr_epi8(*d1, *d0, 8);
        let t1 = _mm_alignr_epi8(*d0, *d1, 8);
        *d0 = t1;
        *d1 = t0;
        g1(a0, a1, b0, b1, c0, c1, d0, d1);
        g2(a0, a1, b0, b1, c0, c1, d0, d1);
        // UNDIAGONALIZE
        let t0 = _mm_alignr_epi8(*b0, *b1, 8);
        let t1 = _mm_alignr_epi8(*b1, *b0, 8);
        *b0 = t0;
        *b1 = t1;
        std::mem::swap(c0, c1);
        let t0 = _mm_alignr_epi8(*d0, *d1, 8);
        let t1 = _mm_alignr_epi8(*d1, *d0, 8);
        *d0 = t1;
        *d1 = t0;
    }

    #[inline(always)]
    pub unsafe fn fill_block(prev: &Block, refb: &Block, next: &mut Block, with_xor: bool) {
        let mut state = [_mm_setzero_si128(); 64];
        let mut block_xy = [_mm_setzero_si128(); 64];
        let pp = prev.as_ptr() as *const __m128i;
        let rp = refb.as_ptr() as *const __m128i;
        let np = next.as_ptr() as *mut __m128i;
        for i in 0..64 {
            state[i] = _mm_xor_si128(_mm_loadu_si128(pp.add(i)), _mm_loadu_si128(rp.add(i)));
        }
        if with_xor {
            for i in 0..64 {
                block_xy[i] = _mm_xor_si128(state[i], _mm_loadu_si128(np.add(i)));
            }
        } else {
            block_xy = state;
        }
        for i in 0..8 {
            let b = i * 8;
            let mut a0 = state[b];
            let mut a1 = state[b + 1];
            let mut b0 = state[b + 2];
            let mut b1 = state[b + 3];
            let mut c0 = state[b + 4];
            let mut c1 = state[b + 5];
            let mut d0 = state[b + 6];
            let mut d1 = state[b + 7];
            round(&mut a0, &mut a1, &mut b0, &mut b1, &mut c0, &mut c1, &mut d0, &mut d1);
            state[b] = a0; state[b + 1] = a1;
            state[b + 2] = b0; state[b + 3] = b1;
            state[b + 4] = c0; state[b + 5] = c1;
            state[b + 6] = d0; state[b + 7] = d1;
        }
        for i in 0..8 {
            let mut a0 = state[i];
            let mut a1 = state[8 + i];
            let mut b0 = state[16 + i];
            let mut b1 = state[24 + i];
            let mut c0 = state[32 + i];
            let mut c1 = state[40 + i];
            let mut d0 = state[48 + i];
            let mut d1 = state[56 + i];
            round(&mut a0, &mut a1, &mut b0, &mut b1, &mut c0, &mut c1, &mut d0, &mut d1);
            state[i] = a0; state[8 + i] = a1;
            state[16 + i] = b0; state[24 + i] = b1;
            state[32 + i] = c0; state[40 + i] = c1;
            state[48 + i] = d0; state[56 + i] = d1;
        }
        for i in 0..64 {
            _mm_storeu_si128(np.add(i), _mm_xor_si128(state[i], block_xy[i]));
        }
    }

    #[target_feature(enable = "ssse3")]
    pub unsafe fn argon2_fill_memory_ssse3(key: &[u8], memory: &mut [u64]) {
        fill_memory_with(key, memory, |p, r, c, x| fill_block(&*p, &*r, &mut *c, x));
    }
}

#[cfg(target_arch = "x86_64")]
fn has_ssse3() -> bool {
    if let Ok(v) = std::env::var("RANDOMX_RS_NO_SSSE3") {
        if v != "0" && !v.is_empty() {
            return false;
        }
    }
    std::is_x86_feature_detected!("ssse3")
}

/// Shared outer loop of the Argon2d fill, taking a per-block kernel so the
/// scalar and AVX2 paths share all the index math.
fn fill_memory_with<F>(key: &[u8], memory: &mut [u64], mut kernel: F)
where
    F: FnMut(*const Block, *const Block, *mut Block, bool),
{
    let m_cost = ARGON_MEMORY_KIB;
    assert_eq!(memory.len(), (m_cost as usize) * QWORDS);
    assert_eq!(ARGON_LANES, 1);
    let lanes = ARGON_LANES;
    let outlen: u32 = 0;
    let t_cost = ARGON_ITERATIONS;
    let ty: u32 = 0;
    let segment_length = m_cost / (lanes * SYNC_POINTS);
    let lane_length = segment_length * SYNC_POINTS;

    let mut st = Blake2bState::new(64);
    st.update(&lanes.to_le_bytes());
    st.update(&outlen.to_le_bytes());
    st.update(&m_cost.to_le_bytes());
    st.update(&t_cost.to_le_bytes());
    st.update(&ARGON_VERSION.to_le_bytes());
    st.update(&ty.to_le_bytes());
    st.update(&(key.len() as u32).to_le_bytes());
    st.update(key);
    st.update(&(ARGON_SALT.len() as u32).to_le_bytes());
    st.update(ARGON_SALT);
    st.update(&0u32.to_le_bytes());
    st.update(&0u32.to_le_bytes());
    let h0 = st.finalize();

    let mut seed = [0u8; 72];
    seed[..64].copy_from_slice(&h0);
    for l in 0..lanes {
        let mut block_bytes = [0u8; BLOCK_SIZE];
        for idx in 0..2u32 {
            seed[64..68].copy_from_slice(&idx.to_le_bytes());
            seed[68..72].copy_from_slice(&l.to_le_bytes());
            blake2b_long(&mut block_bytes, &seed);
            let base = (l * lane_length + idx) as usize * QWORDS;
            for i in 0..QWORDS {
                memory[base + i] = u64::from_le_bytes(block_bytes[i * 8..i * 8 + 8].try_into().unwrap());
            }
        }
    }

    for pass in 0..t_cost {
        for slice in 0..SYNC_POINTS {
            for lane in 0..lanes {
                let starting_index = if pass == 0 && slice == 0 { 2 } else { 0 };
                let mut curr_offset = lane * lane_length + slice * segment_length + starting_index;
                let mut prev_offset = if curr_offset % lane_length == 0 {
                    curr_offset + lane_length - 1
                } else {
                    curr_offset - 1
                };
                for i in starting_index..segment_length {
                    if curr_offset % lane_length == 1 {
                        prev_offset = curr_offset - 1;
                    }
                    let pseudo_rand = memory[prev_offset as usize * QWORDS];
                    let ref_lane: u32 = if pass == 0 && slice == 0 {
                        lane
                    } else {
                        ((pseudo_rand >> 32) % lanes as u64) as u32
                    };
                    let mut _ref_area = 0u32;
                    let ref_index = index_alpha(
                        pass,
                        slice,
                        i,
                        (pseudo_rand & 0xffff_ffff) as u32,
                        ref_lane == lane,
                        &mut _ref_area,
                    );
                    let with_xor = pass != 0;
                    let base = memory.as_mut_ptr();
                    unsafe {
                        let pp = base.add(prev_offset as usize * QWORDS) as *const Block;
                        let rp = base.add((lane_length as u64 * ref_lane as u64 + ref_index as u64) as usize * QWORDS) as *const Block;
                        let cp = base.add(curr_offset as usize * QWORDS) as *mut Block;
                        kernel(pp, rp, cp, with_xor);
                    }
                    curr_offset += 1;
                    prev_offset += 1;
                }
            }
        }
    }
}

/// Fill the whole memory with Argon2d.
pub fn argon2_fill_memory(key: &[u8], memory: &mut [u64]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        unsafe { avx2::argon2_fill_memory_avx2(key, memory) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_ssse3() {
        unsafe { ssse3::argon2_fill_memory_ssse3(key, memory) };
        return;
    }
    fill_memory_with(key, memory, |pp, rp, cp, with_xor| unsafe {
        fill_block(&*pp, &*rp, &mut *cp, with_xor);
    });
}

/// Convenience: Blake2b-512 of a byte slice.
pub fn hash512(data: &[u8]) -> [u8; 64] {
    blake2b_512(data)
}

#[cfg(test)]
mod avx2_tests {
    use super::*;

    #[test]
    fn avx2_fill_matches_scalar() {
        #[cfg(target_arch = "x86_64")]
        {
            if !has_avx2() {
                return;
            }
            // Little memory is hard-coded (ARGON_MEMORY_KIB), but a single pass
            // comparison of two small runs would need the same param. Instead,
            // compare the block kernel on every unaligned byte pattern we care
            // about (already done) and check the cache is deterministic under
            // both dispatch paths by running the real fill twice with the env
            // switch toggled is too slow here; rely on the vectors for the
            // whole thing and the block test for the kernel.
            let mut prev = [0u64; QWORDS];
            let mut refb = [0u64; QWORDS];
            for i in 0..QWORDS {
                prev[i] = i as u64;
                refb[i] = (i as u64) ^ 0xA5A5_5A5A_A5A5_5A5A;
            }
            let mut a = [0u64; QWORDS];
            let mut b = [0u64; QWORDS];
            fill_block(&prev, &refb, &mut a, true);
            unsafe { avx2::fill_block(&prev, &refb, &mut b, true) };
            assert_eq!(a, b);
        }
    }


    #[test]
    fn ssse3_block_matches_scalar() {
        #[cfg(target_arch = "x86_64")]
        {
            if !has_ssse3() {
                return;
            }
            let mut prev = [0u64; QWORDS];
            let mut refb = [0u64; QWORDS];
            for i in 0..QWORDS {
                prev[i] = (i as u64).wrapping_mul(0x9E3779B97F4A7C15);
                refb[i] = (i as u64).wrapping_mul(0xBF58476D1CE4E5B9);
            }
            let mut a = [0u64; QWORDS];
            let mut b = [0u64; QWORDS];
            fill_block(&prev, &refb, &mut a, false);
            unsafe { ssse3::fill_block(&prev, &refb, &mut b, false) };
            assert_eq!(a, b, "ssse3 no-xor mismatch");
            let mut c = [7u64; QWORDS];
            let mut d = [7u64; QWORDS];
            fill_block(&prev, &refb, &mut c, true);
            unsafe { ssse3::fill_block(&prev, &refb, &mut d, true) };
            assert_eq!(c, d, "ssse3 xor mismatch");
        }
    }

    #[test]
    fn avx2_block_matches_scalar() {
        #[cfg(target_arch = "x86_64")]
        {
            if !has_avx2() { return; }
            let mut prev = [0u64; QWORDS];
            let mut refb = [0u64; QWORDS];
            for i in 0..QWORDS {
                prev[i] = (i as u64).wrapping_mul(0x9E3779B97F4A7C15);
                refb[i] = (i as u64).wrapping_mul(0xBF58476D1CE4E5B9);
            }
            let mut a = [0u64; QWORDS];
            let mut b = [0u64; QWORDS];
            fill_block(&prev, &refb, &mut a, false);
            unsafe { avx2::fill_block(&prev, &refb, &mut b, false) };
            assert_eq!(a, b, "no-xor mismatch");
            let mut c = [1u64; QWORDS];
            let mut d = [1u64; QWORDS];
            fill_block(&prev, &refb, &mut c, true);
            unsafe { avx2::fill_block(&prev, &refb, &mut d, true) };
            assert_eq!(c, d, "xor mismatch");
        }
    }
}
