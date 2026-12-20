//! Blake2b (RFC 7693) and helpers needed by Argon2 / RandomX.
//!
//! No external crates on purpose: the whole RandomX stack is self-contained.

pub const BLOCKBYTES: usize = 128;
pub const OUTBYTES: usize = 64;

const IV: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

const SIGMA: [[usize; 16]; 12] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
];

#[derive(Clone, Debug)]
pub struct Blake2bState {
    h: [u64; 8],
    t: [u64; 2],
    f: [u64; 2],
    buf: [u8; BLOCKBYTES],
    buflen: usize,
    _outlen: usize,
}

#[inline(always)]
fn g(v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize, x: u64, y: u64) {
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
    v[d] = (v[d] ^ v[a]).rotate_right(32);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(24);
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
    v[d] = (v[d] ^ v[a]).rotate_right(16);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(63);
}

fn compress(h: &mut [u64; 8], t: [u64; 2], f: [u64; 2], block: &[u8; BLOCKBYTES]) {
    let mut m = [0u64; 16];
    for i in 0..16 {
        m[i] = u64::from_le_bytes(block[i * 8..i * 8 + 8].try_into().unwrap());
    }
    let mut v = [0u64; 16];
    v[..8].copy_from_slice(h);
    v[8..16].copy_from_slice(&IV);
    v[12] ^= t[0];
    v[13] ^= t[1];
    v[14] ^= f[0];
    v[15] ^= f[1];

    for r in 0..12 {
        let s = &SIGMA[r];
        g(&mut v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
        g(&mut v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
        g(&mut v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
        g(&mut v, 3, 7, 11, 15, m[s[6]], m[s[7]]);
        g(&mut v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
        g(&mut v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
        g(&mut v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
        g(&mut v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
    }
    for i in 0..8 {
        h[i] ^= v[i] ^ v[i + 8];
    }
}

impl Blake2bState {
    pub fn new(outlen: usize) -> Self {
        assert!(outlen > 0 && outlen <= OUTBYTES);
        let mut h = IV;
        // Parameter block: digest_length | key_length<<8 | fanout<<16 | depth<<24
        h[0] ^= 0x0101_0000 ^ (outlen as u64);
        Blake2bState {
            h,
            t: [0, 0],
            f: [0, 0],
            buf: [0; BLOCKBYTES],
            buflen: 0,
            _outlen: outlen,
        }
    }

    #[inline]
    fn increment(&mut self, inc: u64) {
        self.t[0] = self.t[0].wrapping_add(inc);
        if self.t[0] < inc {
            self.t[1] = self.t[1].wrapping_add(1);
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        if data.is_empty() {
            return;
        }
        if self.buflen + data.len() > BLOCKBYTES {
            let fill = BLOCKBYTES - self.buflen;
            self.buf[self.buflen..].copy_from_slice(&data[..fill]);
            self.increment(BLOCKBYTES as u64);
            compress(&mut self.h, self.t, self.f, &self.buf);
            self.buflen = 0;
            data = &data[fill..];
            while data.len() > BLOCKBYTES {
                let block: &[u8; BLOCKBYTES] = data[..BLOCKBYTES].try_into().unwrap();
                self.increment(BLOCKBYTES as u64);
                compress(&mut self.h, self.t, self.f, block);
                data = &data[BLOCKBYTES..];
            }
        }
        self.buf[self.buflen..self.buflen + data.len()].copy_from_slice(data);
        self.buflen += data.len();
    }

    pub fn finalize(mut self) -> [u8; OUTBYTES] {
        self.increment(self.buflen as u64);
        self.f[0] = !0;
        for b in &mut self.buf[self.buflen..] {
            *b = 0;
        }
        compress(&mut self.h, self.t, self.f, &self.buf);
        let mut out = [0u8; OUTBYTES];
        for i in 0..8 {
            out[i * 8..i * 8 + 8].copy_from_slice(&self.h[i].to_le_bytes());
        }
        out
    }

    pub fn finalize_into(self, out: &mut [u8]) {
        let full = self.finalize();
        out.copy_from_slice(&full[..out.len()]);
    }
}

/// Blake2b with arbitrary output length (outlen <= 64).
pub fn blake2b(out: &mut [u8], input: &[u8]) {
    let mut st = Blake2bState::new(out.len());
    st.update(input);
    st.finalize_into(out);
}

pub fn blake2b_256(input: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    blake2b(&mut out, input);
    out
}

pub fn blake2b_512(input: &[u8]) -> [u8; 64] {
    let mut out = [0u8; 64];
    blake2b(&mut out, input);
    out
}

/// Argon2's variable-length hash `H'` (blake2b_long).
pub fn blake2b_long(out: &mut [u8], input: &[u8]) {
    let outlen = out.len();
    let outlen_bytes = (outlen as u32).to_le_bytes();
    if outlen <= OUTBYTES {
        let mut st = Blake2bState::new(outlen);
        st.update(&outlen_bytes);
        st.update(input);
        st.finalize_into(out);
        return;
    }
    let mut st = Blake2bState::new(OUTBYTES);
    st.update(&outlen_bytes);
    st.update(input);
    let mut out_buffer = st.finalize();
    out[..32].copy_from_slice(&out_buffer[..32]);
    let mut pos = 32;
    let mut toproduce = outlen - 32;
    while toproduce > OUTBYTES {
        let in_buffer = out_buffer;
        out_buffer = blake2b_512(&in_buffer);
        out[pos..pos + 32].copy_from_slice(&out_buffer[..32]);
        pos += 32;
        toproduce -= 32;
    }
    let mut tail = vec![0u8; toproduce];
    blake2b(&mut tail, &out_buffer);
    out[pos..].copy_from_slice(&tail);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{:02x}", x)).collect()
    }

    #[test]
    fn blake2b_empty() {
        // RFC 7693 / official test vector for BLAKE2b-512("")
        assert_eq!(
            hex(&blake2b_512(b"")),
            "786a02f742015903c6c6fd852552d272912f4740e15847618a86e217f71f5419d25e1031afee585313896444934eb04b903a685b1448b755d56f701afe9be2ce"
        );
    }

    #[test]
    fn blake2b_abc() {
        assert_eq!(
            hex(&blake2b_512(b"abc")),
            "ba80a53f981c4d0d6a2797b69f12f6e94c212f14685ac4b74b12bb6fdbffa2d17d87c5392aab792dc252d5de4533cc9518d38aa8dbf1925ab92386edd4009923"
        );
    }

    #[test]
    fn blake2b_long_1024() {
        let out = blake2b_long_vec(1024, b"x");
        assert_eq!(out.len(), 1024);
    }

    fn blake2b_long_vec(n: usize, input: &[u8]) -> Vec<u8> {
        let mut v = vec![0u8; n];
        blake2b_long(&mut v, input);
        v
    }
}
