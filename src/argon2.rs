//! Argon2d (version 0x13) memory fill, as used by RandomX for the cache.
//!
//! RandomX uses Argon2's memory fill only (no finalization/output). Parameters:
//! pwd = key, salt = "RandomX\x03", t = 3, m = 262144 KiB, lanes = 1, type = d.
//! This is a direct port of the reference `argon2_ref.c` + `argon2_core.c`.

use crate::blake2b::{blake2b, blake2b_512, blake2b_long, Blake2bState};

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

/// Fill the whole memory with Argon2d.
pub fn argon2_fill_memory(key: &[u8], memory: &mut [u64]) {
    let m_cost = ARGON_MEMORY_KIB;
    assert_eq!(memory.len(), (m_cost as usize) * QWORDS);
    assert_eq!(ARGON_LANES, 1);
    let lanes = ARGON_LANES;
    let outlen: u32 = 0;
    let t_cost = ARGON_ITERATIONS;
    let ty: u32 = 0; // Argon2_d
    let segment_length = m_cost / (lanes * SYNC_POINTS);
    let lane_length = segment_length * SYNC_POINTS;

    // --- H0 ---------------------------------------------------------------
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
    st.update(&0u32.to_le_bytes()); // secretlen
    st.update(&0u32.to_le_bytes()); // adlen
    let h0 = st.finalize();

    // --- first two blocks of each lane: H'(H0 || LE32(0/1) || LE32(lane)) ---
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

    // --- fill passes --------------------------------------------------------
    let _ = blake2b;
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
                    // Blocks are fixed-size arrays in a flat Vec<u64>. prev, ref and curr
                    // are distinct blocks for Argon2d (ref is in the already-completed area),
                    // so raw pointers with a single base are sound here.
                    let base = memory.as_mut_ptr();
                    unsafe {
                        let pp = base.add(prev_offset as usize * QWORDS) as *const Block;
                        let rp = base.add((lane_length as u64 * ref_lane as u64 + ref_index as u64) as usize * QWORDS) as *const Block;
                        let cp = base.add(curr_offset as usize * QWORDS) as *mut Block;
                        fill_block(&*pp, &*rp, &mut *cp, with_xor);
                    }
                    curr_offset += 1;
                    prev_offset += 1;
                }
            }
        }
    }
}

/// Convenience: Blake2b-512 of a byte slice.
pub fn hash512(data: &[u8]) -> [u8; 64] {
    blake2b_512(data)
}
