//! AES single-round primitives used by RandomX, with a hardware (AES-NI) path
//! and a portable software fallback producing identical results.
//!
//! Note: RandomX uses raw AES round instructions with the key used directly
//! (no key schedule / InvMixColumns on the key), which is what both paths do.

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Block(pub [u8; 16]);

impl Block {
    #[inline]
    pub fn from_u64s(lo: u64, hi: u64) -> Self {
        let mut b = [0u8; 16];
        b[..8].copy_from_slice(&lo.to_le_bytes());
        b[8..].copy_from_slice(&hi.to_le_bytes());
        Block(b)
    }
    #[inline]
    pub fn to_u64s(self) -> (u64, u64) {
        (
            u64::from_le_bytes(self.0[..8].try_into().unwrap()),
            u64::from_le_bytes(self.0[8..].try_into().unwrap()),
        )
    }
    #[inline]
    pub fn as_u128(self) -> u128 {
        u128::from_le_bytes(self.0)
    }
    #[inline]
    pub fn from_u128(v: u128) -> Self {
        Block(v.to_le_bytes())
    }
    #[inline]
    pub fn xor(self, o: Block) -> Block {
        Block::from_u128(self.as_u128() ^ o.as_u128())
    }
}

// ---------------------------------------------------------------------------
// Hardware path
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hw_aesenc(a: [u8; 16], k: [u8; 16]) -> [u8; 16] {
    let mut out = [0u8; 16];
    std::arch::asm!(
        "movdqu xmm0, [{a}]",
        "movdqu xmm1, [{k}]",
        "aesenc xmm0, xmm1",
        "movdqu [{o}], xmm0",
        a = in(reg) a.as_ptr(),
        k = in(reg) k.as_ptr(),
        o = in(reg) out.as_mut_ptr(),
        out("xmm0") _,
        out("xmm1") _,
        options(nostack),
    );
    out
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hw_aesdec(a: [u8; 16], k: [u8; 16]) -> [u8; 16] {
    let mut out = [0u8; 16];
    std::arch::asm!(
        "movdqu xmm0, [{a}]",
        "movdqu xmm1, [{k}]",
        "aesdec xmm0, xmm1",
        "movdqu [{o}], xmm0",
        a = in(reg) a.as_ptr(),
        k = in(reg) k.as_ptr(),
        o = in(reg) out.as_mut_ptr(),
        out("xmm0") _,
        out("xmm1") _,
        options(nostack),
    );
    out
}

// ---------------------------------------------------------------------------
// Software tables (computed at compile time)
// ---------------------------------------------------------------------------

const fn gf_mul(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0u8;
    let mut i = 0;
    while i < 8 {
        if b & 1 != 0 {
            p ^= a;
        }
        let hi = a & 0x80;
        a <<= 1;
        if hi != 0 {
            a ^= 0x1b;
        }
        b >>= 1;
        i += 1;
    }
    p
}

const fn gen_sbox() -> [u8; 256] {
    let mut sbox = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        // multiplicative inverse in GF(2^8) (0 maps to 0)
        let mut inv = 0u8;
        if i != 0 {
            let mut j = 1;
            while j < 256 {
                if gf_mul(i as u8, j as u8) == 1 {
                    inv = j as u8;
                    break;
                }
                j += 1;
            }
        }
        // affine transform
        let mut s = inv;
        let mut r = inv;
        let mut k = 0;
        while k < 4 {
            r = r.rotate_left(1);
            s ^= r;
            k += 1;
        }
        s ^= 0x63;
        sbox[i] = s;
        i += 1;
    }
    sbox
}

const fn gen_inv_sbox(sbox: &[u8; 256]) -> [u8; 256] {
    let mut inv = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        inv[sbox[i] as usize] = i as u8;
        i += 1;
    }
    inv
}

const SBOX: [u8; 256] = gen_sbox();
const INV_SBOX: [u8; 256] = gen_inv_sbox(&SBOX);

#[inline(always)]
fn soft_enc(state: [u8; 16], key: [u8; 16]) -> [u8; 16] {
    // SubBytes + ShiftRows (column-major state: byte index = row + 4*col)
    let sr = [
        SBOX[state[0] as usize], SBOX[state[5] as usize], SBOX[state[10] as usize], SBOX[state[15] as usize],
        SBOX[state[4] as usize], SBOX[state[9] as usize], SBOX[state[14] as usize], SBOX[state[3] as usize],
        SBOX[state[8] as usize], SBOX[state[13] as usize], SBOX[state[2] as usize], SBOX[state[7] as usize],
        SBOX[state[12] as usize], SBOX[state[1] as usize], SBOX[state[6] as usize], SBOX[state[11] as usize],
    ];
    let mut out = [0u8; 16];
    for c in 0..4 {
        let a0 = sr[4 * c];
        let a1 = sr[4 * c + 1];
        let a2 = sr[4 * c + 2];
        let a3 = sr[4 * c + 3];
        out[4 * c] = gf_mul(a0, 2) ^ gf_mul(a1, 3) ^ a2 ^ a3 ^ key[4 * c];
        out[4 * c + 1] = a0 ^ gf_mul(a1, 2) ^ gf_mul(a2, 3) ^ a3 ^ key[4 * c + 1];
        out[4 * c + 2] = a0 ^ a1 ^ gf_mul(a2, 2) ^ gf_mul(a3, 3) ^ key[4 * c + 2];
        out[4 * c + 3] = gf_mul(a0, 3) ^ a1 ^ a2 ^ gf_mul(a3, 2) ^ key[4 * c + 3];
    }
    out
}

#[inline(always)]
fn soft_dec(state: [u8; 16], key: [u8; 16]) -> [u8; 16] {
    // InvShiftRows then InvSubBytes
    let isr = [
        INV_SBOX[state[0] as usize], INV_SBOX[state[13] as usize], INV_SBOX[state[10] as usize], INV_SBOX[state[7] as usize],
        INV_SBOX[state[4] as usize], INV_SBOX[state[1] as usize], INV_SBOX[state[14] as usize], INV_SBOX[state[11] as usize],
        INV_SBOX[state[8] as usize], INV_SBOX[state[5] as usize], INV_SBOX[state[2] as usize], INV_SBOX[state[15] as usize],
        INV_SBOX[state[12] as usize], INV_SBOX[state[9] as usize], INV_SBOX[state[6] as usize], INV_SBOX[state[3] as usize],
    ];
    let mut out = [0u8; 16];
    for c in 0..4 {
        let a0 = isr[4 * c];
        let a1 = isr[4 * c + 1];
        let a2 = isr[4 * c + 2];
        let a3 = isr[4 * c + 3];
        out[4 * c] = gf_mul(a0, 14) ^ gf_mul(a1, 11) ^ gf_mul(a2, 13) ^ gf_mul(a3, 9) ^ key[4 * c];
        out[4 * c + 1] = gf_mul(a0, 9) ^ gf_mul(a1, 14) ^ gf_mul(a2, 11) ^ gf_mul(a3, 13) ^ key[4 * c + 1];
        out[4 * c + 2] = gf_mul(a0, 13) ^ gf_mul(a1, 9) ^ gf_mul(a2, 14) ^ gf_mul(a3, 11) ^ key[4 * c + 2];
        out[4 * c + 3] = gf_mul(a0, 11) ^ gf_mul(a1, 13) ^ gf_mul(a2, 9) ^ gf_mul(a3, 14) ^ key[4 * c + 3];
    }
    out
}

#[inline]
pub fn aesenc(a: Block, k: Block) -> Block {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::cpu::has_aes() {
            return Block(unsafe { hw_aesenc(a.0, k.0) });
        }
    }
    Block(soft_enc(a.0, k.0))
}

#[inline]
pub fn aesdec(a: Block, k: Block) -> Block {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::cpu::has_aes() {
            return Block(unsafe { hw_aesdec(a.0, k.0) });
        }
    }
    Block(soft_dec(a.0, k.0))
}

/// Soft-only variants, useful for testing the fallback on AES-capable CPUs.
#[inline]
pub fn aesenc_soft(a: Block, k: Block) -> Block {
    Block(soft_enc(a.0, k.0))
}

#[inline]
pub fn aesdec_soft(a: Block, k: Block) -> Block {
    Block(soft_dec(a.0, k.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sbox_known_values() {
        assert_eq!(SBOX[0x00], 0x63);
        assert_eq!(SBOX[0x01], 0x7c);
        assert_eq!(SBOX[0x53], 0xed);
        assert_eq!(SBOX[0xff], 0x16);
    }

    #[test]
    fn aesenc_matches_soft() {
        let a = Block::from_u128(0x00112233445566778899aabbccddeeff);
        let k = Block::from_u128(0x000102030405060708090a0b0c0d0e0f);
        assert_eq!(aesenc(a, k), aesenc_soft(a, k));
        assert_eq!(aesdec(a, k), aesdec_soft(a, k));
    }
}
