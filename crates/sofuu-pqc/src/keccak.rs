//! Keccak-f[1600] and the four sponge modes ML-KEM needs.
//!
//! Written from FIPS 202 so the crate has no external dependency. Every
//! function is checked against OpenSSL-generated digests in the tests below;
//! the permutation itself is the standard 24-round Keccak-f[1600].

const ROUNDS: usize = 24;

const RC: [u64; ROUNDS] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808a,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808b,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008a,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000a,
    0x0000_0000_8000_808b,
    0x8000_0000_0000_008b,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800a,
    0x8000_0000_8000_000a,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

/// Rotation offsets indexed `x + 5*y`.
const RHO: [u32; 25] = [
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
];

fn keccak_f1600(a: &mut [u64; 25]) {
    for rc in RC {
        // theta
        let mut c = [0u64; 5];
        for x in 0..5 {
            c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
        }
        for x in 0..5 {
            let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
            for y in 0..5 {
                a[x + 5 * y] ^= d;
            }
        }
        // rho + pi
        let mut b = [0u64; 25];
        for x in 0..5 {
            for y in 0..5 {
                b[y + 5 * ((2 * x + 3 * y) % 5)] = a[x + 5 * y].rotate_left(RHO[x + 5 * y]);
            }
        }
        // chi
        for x in 0..5 {
            for y in 0..5 {
                a[x + 5 * y] = b[x + 5 * y] ^ ((!b[(x + 1) % 5 + 5 * y]) & b[(x + 2) % 5 + 5 * y]);
            }
        }
        // iota
        a[0] ^= rc;
    }
}

/// A Keccak sponge with a configurable rate and domain separation byte.
pub struct Sponge {
    state: [u64; 25],
    rate: usize,
    pos: usize,
    domain: u8,
}

impl Sponge {
    fn new(rate: usize, domain: u8) -> Self {
        Self {
            state: [0; 25],
            rate,
            pos: 0,
            domain,
        }
    }

    /// Absorb input bytes.
    pub fn update(&mut self, data: &[u8]) {
        for &byte in data {
            self.state[self.pos / 8] ^= (byte as u64) << (8 * (self.pos % 8));
            self.pos += 1;
            if self.pos == self.rate {
                keccak_f1600(&mut self.state);
                self.pos = 0;
            }
        }
    }

    /// Pad with `domain` and the final bit, then switch to squeezing.
    fn finish(&mut self) {
        self.state[self.pos / 8] ^= (self.domain as u64) << (8 * (self.pos % 8));
        let last = self.rate - 1;
        self.state[last / 8] ^= 0x80u64 << (8 * (last % 8));
        keccak_f1600(&mut self.state);
        self.pos = 0;
    }

    fn squeeze(&mut self, out: &mut [u8]) {
        for byte in out.iter_mut() {
            if self.pos == self.rate {
                keccak_f1600(&mut self.state);
                self.pos = 0;
            }
            *byte = (self.state[self.pos / 8] >> (8 * (self.pos % 8))) as u8;
            self.pos += 1;
        }
    }
}

/// SHA3-256.
pub fn sha3_256(data: &[u8]) -> [u8; 32] {
    let mut s = Sponge::new(136, 0x06);
    s.update(data);
    s.finish();
    let mut out = [0u8; 32];
    s.squeeze(&mut out);
    out
}

/// SHA3-512.
pub fn sha3_512(data: &[u8]) -> [u8; 64] {
    let mut s = Sponge::new(72, 0x06);
    s.update(data);
    s.finish();
    let mut out = [0u8; 64];
    s.squeeze(&mut out);
    out
}

/// SHAKE128 XOF: absorb once, squeeze many times.
pub struct Shake128 {
    sponge: Sponge,
}

impl Shake128 {
    /// Start an XOF over `data`.
    pub fn new(data: &[u8]) -> Self {
        let mut sponge = Sponge::new(168, 0x1f);
        sponge.update(data);
        sponge.finish();
        Self { sponge }
    }

    /// Squeeze output bytes.
    pub fn read(&mut self, out: &mut [u8]) {
        self.sponge.squeeze(out);
    }
}

/// SHAKE256, incremental: absorb, then squeeze.
pub struct Shake256 {
    sponge: Sponge,
    finished: bool,
}

impl Shake256 {
    /// Start an XOF over `data`.
    pub fn new(data: &[u8]) -> Self {
        let mut sponge = Sponge::new(136, 0x1f);
        sponge.update(data);
        Self {
            sponge,
            finished: false,
        }
    }

    /// Absorb more bytes (before the first squeeze).
    pub fn update(&mut self, data: &[u8]) {
        assert!(!self.finished, "absorb after squeeze");
        self.sponge.update(data);
    }

    /// Squeeze output bytes.
    pub fn read(&mut self, out: &mut [u8]) {
        if !self.finished {
            self.sponge.finish();
            self.finished = true;
        }
        self.sponge.squeeze(out);
    }
}

/// One-shot SHAKE256.
pub fn shake256(data: &[u8], out: &mut [u8]) {
    Shake256::new(data).read(out);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len() / 2)
            .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
            .collect()
    }

    // Generated with OpenSSL 4.1.0:
    //   printf '' | openssl dgst -sha3-256 / -sha3-512
    //   printf 'abc' | openssl dgst -sha3-256
    //   printf '' | openssl dgst -shake128 -xoflen 32 / -shake256 -xoflen 64
    #[test]
    fn matches_openssl() {
        assert_eq!(
            sha3_256(b"").to_vec(),
            hex("a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a")
        );
        assert_eq!(
            sha3_256(b"abc").to_vec(),
            hex("3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532")
        );
        assert_eq!(
            sha3_512(b"").to_vec(),
            hex(
                "a69f73cca23a9ac5c8b567dc185a756e97c982164fe25859e0d1dcc1475c80a6\
                 15b2123af1f5f94c11e3e9402c3ac558f500199d95b6d3e301758586281dcd26"
            )
        );
        let mut x = [0u8; 32];
        Shake128::new(b"").read(&mut x);
        assert_eq!(
            x.to_vec(),
            hex("7f9c2ba4e88f827d616045507605853ed73b8093f6efbc88eb1a6eacfa66ef26")
        );
        let mut y = [0u8; 64];
        shake256(b"", &mut y);
        assert_eq!(
            y.to_vec(),
            hex(
                "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762f\
                 d75dc4ddd8c0f200cb05019d67b592f6fc821c49479ab48640292eacb3b7c4be"
            )
        );
    }

    #[test]
    fn long_absorb_crosses_blocks() {
        // 400 bytes spans several SHAKE128 blocks; compare against OpenSSL.
        let data = vec![0x61u8; 400];
        let mut out = [0u8; 32];
        Shake128::new(&data).read(&mut out);
        assert_eq!(
            out.to_vec(),
            hex("e643b68157346f8e91c29f0eff58a46ec4cc33f4aa7b659481ca84a948334c2c")
        );
    }
}
