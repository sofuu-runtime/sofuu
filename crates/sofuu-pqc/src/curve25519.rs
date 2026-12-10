//! X25519 (RFC 7748) over GF(2²⁵⁵ − 19), in pure Rust.
//!
//! Field elements are five 51-bit limbs in `u64`. The ladder is the RFC 7748
//! Montgomery ladder with constant-time conditional swaps; there are no
//! secret-dependent branches or memory indices.

// The field API deliberately uses named methods instead of operator traits:
// `add`/`sub`/`mul` are modular, not wrapping, and the call sites read as
// arithmetic rather than as overloads.
#![allow(clippy::should_implement_trait)]
// Index loops mirror the limb layout and keep the data flow explicit.
#![allow(clippy::needless_range_loop)]

/// A field element modulo 2²⁵⁵ − 19.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Field([u64; 5]);

const MASK: u64 = (1 << 51) - 1;

impl Field {
    /// The additive identity.
    pub const ZERO: Field = Field([0; 5]);
    /// The multiplicative identity.
    pub const ONE: Field = Field([1, 0, 0, 0, 0]);

    fn carry(mut h: [u64; 5]) -> [u64; 5] {
        let mut c;
        c = h[0] >> 51;
        h[0] &= MASK;
        h[1] += c;
        c = h[1] >> 51;
        h[1] &= MASK;
        h[2] += c;
        c = h[2] >> 51;
        h[2] &= MASK;
        h[3] += c;
        c = h[3] >> 51;
        h[3] &= MASK;
        h[4] += c;
        c = h[4] >> 51;
        h[4] &= MASK;
        h[0] += c * 19;
        c = h[0] >> 51;
        h[0] &= MASK;
        h[1] += c;
        h
    }

    /// Decode 32 little-endian bytes; the top bit is ignored (RFC 7748).
    pub fn from_bytes(b: &[u8; 32]) -> Field {
        let load = |i: usize| -> u64 {
            let mut v = [0u8; 8];
            v.copy_from_slice(&b[i..i + 8]);
            u64::from_le_bytes(v)
        };
        Field(Field::carry([
            load(0) & MASK,
            (load(6) >> 3) & MASK,
            (load(12) >> 6) & MASK,
            (load(19) >> 1) & MASK,
            (load(24) >> 12) & MASK,
        ]))
    }

    /// Encode canonically (fully reduced, little-endian).
    pub fn to_bytes(self) -> [u8; 32] {
        let mut h = self.0;
        // Fully carry twice so every limb is < 2^51. The overflow out of the
        // top limb is dropped: this is arithmetic modulo 2^255 - 19, not
        // modulo 2^256, so bit 255 is folded back in as 19.
        for _ in 0..2 {
            let mut c = h[0] >> 51;
            h[0] &= MASK;
            h[1] += c;
            c = h[1] >> 51;
            h[1] &= MASK;
            h[2] += c;
            c = h[2] >> 51;
            h[2] &= MASK;
            h[3] += c;
            c = h[3] >> 51;
            h[3] &= MASK;
            h[4] += c;
            c = h[4] >> 51;
            h[4] &= MASK;
            h[0] += c * 19;
        }
        // Conditionally subtract p (h may be in [p, 2p)).
        let mut q = (h[0] + 19) >> 51;
        q = (h[1] + q) >> 51;
        q = (h[2] + q) >> 51;
        q = (h[3] + q) >> 51;
        q = (h[4] + q) >> 51;
        h[0] += 19 * q;
        // Carry, dropping the final 2^255 bit.
        let mut c = h[0] >> 51;
        h[0] &= MASK;
        h[1] += c;
        c = h[1] >> 51;
        h[1] &= MASK;
        h[2] += c;
        c = h[2] >> 51;
        h[2] &= MASK;
        h[3] += c;
        c = h[3] >> 51;
        h[3] &= MASK;
        h[4] = (h[4] + c) & MASK;

        let mut out = [0u8; 32];
        let mut acc: u128 = 0;
        let mut bits = 0;
        let mut o = 0usize;
        for limb in h {
            acc |= (limb as u128) << bits;
            bits += 51;
            while bits >= 8 && o < 32 {
                out[o] = acc as u8;
                acc >>= 8;
                bits -= 8;
                o += 1;
            }
        }
        // 5 × 51 = 255 bits: the final byte carries 7 bits.
        if o < 32 {
            out[o] = acc as u8;
        }
        out
    }

    /// Modular addition.
    pub fn add(self, other: Field) -> Field {
        let mut h = [0u64; 5];
        for i in 0..5 {
            h[i] = self.0[i] + other.0[i];
        }
        Field(Field::carry(h))
    }

    /// Modular subtraction.
    pub fn sub(self, other: Field) -> Field {
        // Add 4p before subtracting so limbs stay positive: 4p limbs are
        // (2^53 - 76, 2^53 - 4, ...), comfortably above any reduced input.
        let mut h = [0u64; 5];
        for i in 0..5 {
            h[i] = self.0[i] + 4 * [MASK - 18, MASK, MASK, MASK, MASK][i] - other.0[i];
        }
        Field(Field::carry(h))
    }

    /// Modular multiplication.
    pub fn mul(self, other: Field) -> Field {
        let (a, b) = (self.0, other.0);
        let m = |x: u64, y: u64| x as u128 * y as u128;
        let mut t = [0u128; 5];
        t[0] = m(a[0], b[0]) + 19 * (m(a[1], b[4]) + m(a[2], b[3]) + m(a[3], b[2]) + m(a[4], b[1]));
        t[1] = m(a[0], b[1]) + m(a[1], b[0]) + 19 * (m(a[2], b[4]) + m(a[3], b[3]) + m(a[4], b[2]));
        t[2] = m(a[0], b[2]) + m(a[1], b[1]) + m(a[2], b[0]) + 19 * (m(a[3], b[4]) + m(a[4], b[3]));
        t[3] = m(a[0], b[3]) + m(a[1], b[2]) + m(a[2], b[1]) + m(a[3], b[0]) + 19 * m(a[4], b[4]);
        t[4] = m(a[0], b[4]) + m(a[1], b[3]) + m(a[2], b[2]) + m(a[3], b[1]) + m(a[4], b[0]);

        let mut h = [0u64; 5];
        let mut c: u128;
        c = t[0] >> 51;
        h[0] = (t[0] as u64) & MASK;
        t[1] += c;
        c = t[1] >> 51;
        h[1] = (t[1] as u64) & MASK;
        t[2] += c;
        c = t[2] >> 51;
        h[2] = (t[2] as u64) & MASK;
        t[3] += c;
        c = t[3] >> 51;
        h[3] = (t[3] as u64) & MASK;
        t[4] += c;
        c = t[4] >> 51;
        h[4] = (t[4] as u64) & MASK;
        h[0] += (c * 19) as u64;
        c = (h[0] >> 51) as u128;
        h[0] &= MASK;
        h[1] += c as u64;
        Field(Field::carry(h))
    }

    /// Squaring.
    pub fn square(self) -> Field {
        self.mul(self)
    }

    fn pow2k(self, k: u32) -> Field {
        let mut r = self;
        for _ in 0..k {
            r = r.square();
        }
        r
    }

    /// Negation.
    pub fn neg(self) -> Field {
        Field::ZERO.sub(self)
    }

    /// Constant-time conditional move: `self = other` when `choice == 1`.
    pub fn cmov(&mut self, other: &Field, choice: u64) {
        let mask = 0u64.wrapping_sub(choice & 1);
        for i in 0..5 {
            self.0[i] ^= mask & (self.0[i] ^ other.0[i]);
        }
    }

    /// Whether this is the canonical zero.
    pub fn is_zero(self) -> bool {
        self.to_bytes() == [0u8; 32]
    }

    /// A small constant (< 2⁵¹).
    pub const fn from_u64(v: u64) -> Field {
        Field([v, 0, 0, 0, 0])
    }

    /// Exponentiation with a public little-endian exponent (variable time;
    /// only for constants such as `sqrt(-1)`).
    pub fn pow_vartime(self, exp: &[u8; 32]) -> Field {
        let mut r = Field::ONE;
        for i in (0..256).rev() {
            r = r.square();
            if (exp[i / 8] >> (i % 8)) & 1 == 1 {
                r = r.mul(self);
            }
        }
        r
    }

    /// `self^(2¹²⁵ − 1)` … shared exponent chain up to `2²⁵⁰ − 1`.
    fn pow_250_0(self) -> Field {
        let z = self;
        let z2 = z.square();
        let z4 = z2.square();
        let z8 = z4.square();
        let z9 = z8.mul(z);
        let z11 = z9.mul(z2);
        let z22 = z11.square();
        let z_5_0 = z9.mul(z22);
        let z_10_0 = z_5_0.pow2k(5).mul(z_5_0);
        let z_20_0 = z_10_0.pow2k(10).mul(z_10_0);
        let z_40_0 = z_20_0.pow2k(20).mul(z_20_0);
        let z_50_0 = z_40_0.pow2k(10).mul(z_10_0);
        let z_100_0 = z_50_0.pow2k(50).mul(z_50_0);
        let z_200_0 = z_100_0.pow2k(100).mul(z_100_0);
        z_200_0.pow2k(50).mul(z_50_0)
    }

    /// `self^((p − 5) / 8) = self^(2²⁵² − 3)`, the square-root exponent.
    pub fn pow_p58(self) -> Field {
        self.pow_250_0().pow2k(2).mul(self)
    }

    /// Multiplicative inverse: `self^(p − 2)`. For zero, returns zero.
    pub fn invert(self) -> Field {
        self.pow_250_0().pow2k(5).mul(self.pow_11())
    }

    fn pow_11(self) -> Field {
        let z2 = self.square();
        let z4 = z2.square();
        let z8 = z4.square();
        z8.mul(self).mul(z2)
    }
}

fn cswap(swap: u64, a: &mut Field, b: &mut Field) {
    let mask = 0u64.wrapping_sub(swap);
    for i in 0..5 {
        let t = mask & (a.0[i] ^ b.0[i]);
        a.0[i] ^= t;
        b.0[i] ^= t;
    }
}

/// RFC 7748 `X25519(k, u)`.
pub fn x25519(scalar: &[u8; 32], u: &[u8; 32]) -> [u8; 32] {
    let mut k = *scalar;
    k[0] &= 248;
    k[31] &= 127;
    k[31] |= 64;

    let x1 = Field::from_bytes(u);
    let mut x2 = Field::ONE;
    let mut z2 = Field::ZERO;
    let mut x3 = x1;
    let mut z3 = Field::ONE;
    let mut swap = 0u64;

    for t in (0..255).rev() {
        let kt = ((k[t / 8] >> (t % 8)) & 1) as u64;
        swap ^= kt;
        cswap(swap, &mut x2, &mut x3);
        cswap(swap, &mut z2, &mut z3);
        swap = kt;

        let a = x2.add(z2);
        let aa = a.square();
        let b = x2.sub(z2);
        let bb = b.square();
        let e = aa.sub(bb);
        let c = x3.add(z3);
        let d = x3.sub(z3);
        let da = d.mul(a);
        let cb = c.mul(b);
        x3 = da.add(cb).square();
        z3 = x1.mul(da.sub(cb).square());
        x2 = aa.mul(bb);
        z2 = e.mul(aa.add(e.mul(Field([121665, 0, 0, 0, 0]))));
    }
    cswap(swap, &mut x2, &mut x3);
    cswap(swap, &mut z2, &mut z3);

    x2.mul(z2.invert()).to_bytes()
}

/// The X25519 base point (`u = 9`).
pub const BASE_POINT: [u8; 32] = {
    let mut b = [0u8; 32];
    b[0] = 9;
    b
};

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len() / 2)
            .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
            .collect()
    }

    // Generated with OpenSSL 4.1.0 on 2026-12-08:
    //   openssl genpkey -algorithm X25519   (x2)
    //   openssl pkeyutl -derive -inkey a.pem -peerkey b_pub.pem
    #[test]
    fn matches_openssl() {
        let a_priv: [u8; 32] =
            hex("38443babec018eafbfb7791e6e7e1e6198cfe108ccd93665e9718674f1b77565")
                .try_into()
                .unwrap();
        let a_pub: [u8; 32] =
            hex("448c4efa5fedacb9ed57a3440df019cb10644cecde028222c17b7f6a7ef0f91b")
                .try_into()
                .unwrap();
        let b_priv: [u8; 32] =
            hex("b0c27a65d18b20adc7ba708a1b2436736f3bbc6ac473fcf1058d38187e28375f")
                .try_into()
                .unwrap();
        let b_pub: [u8; 32] =
            hex("fde5633ec15fd3be1502e14ea3c70e82bc28b2146a759e9e292a561327673718")
                .try_into()
                .unwrap();
        let shared: [u8; 32] =
            hex("9b28d06f5037c06a3f79c3123fa792c2ad2ddf3bad6ce91516d9d8d9150e7a58")
                .try_into()
                .unwrap();

        assert_eq!(x25519(&a_priv, &BASE_POINT), a_pub);
        assert_eq!(x25519(&b_priv, &BASE_POINT), b_pub);
        assert_eq!(x25519(&a_priv, &b_pub), shared);
        assert_eq!(x25519(&b_priv, &a_pub), shared);
    }

    #[test]
    fn iterated_rfc7748_roundtrip() {
        // One million iterations is the RFC's slow check; 1k is enough to
        // catch ladder/field drift after a change.
        let k = [0x09u8; 32];
        let base = [9u8; 32];
        let mut k = k;
        let mut u = base;
        for _ in 0..1000 {
            let out = x25519(&k, &u);
            u = k;
            k = out;
        }
        // Recorded with Python `cryptography` 50.0.1 running the same loop.
        let want: [u8; 32] =
            hex("66a9c7fef8c407af8ef168093b538f24ecfc5f8dc28ff50801837dd0a5efd20a")
                .try_into()
                .unwrap();
        assert_eq!(k, want);
    }

    #[test]
    fn field_small_values() {
        let f = |v: u64| Field([v, 0, 0, 0, 0]);
        assert_eq!(f(2).mul(f(3)).to_bytes()[0], 6);
        assert_eq!(f(2).add(f(3)).to_bytes()[0], 5);
        assert_eq!(
            f(2).sub(f(3)),
            Field([MASK - 19, MASK, MASK, MASK, MASK]),
            "2 - 3 = p - 1"
        );
        assert_eq!(f(2).invert().mul(f(2)).to_bytes(), Field::ONE.to_bytes());
        let mut top = [0xffu8; 32];
        top[0] = 0xec; // p = 2^255 - 19, so p - 1 = 2^255 - 20
        top[31] = 0x7f;
        assert_eq!(f(0).sub(Field::ONE).to_bytes(), top, "0 - 1 = p - 1");
    }

    #[test]
    fn field_roundtrip_and_inverse() {
        for seed in 0u8..32 {
            let mut b = [0u8; 32];
            for (i, x) in b.iter_mut().enumerate() {
                *x = seed.wrapping_mul(7).wrapping_add(i as u8);
            }
            b[31] &= 0x7f; // canonical input (< 2^255)
            let f = Field::from_bytes(&b);
            assert_eq!(f.to_bytes(), b, "roundtrip {seed}");
            assert_eq!(
                f.mul(f.invert()).to_bytes(),
                Field::ONE.to_bytes(),
                "inverse {seed}"
            );
        }
    }

    #[test]
    fn all_zero_shared_secret_is_zero() {
        let k = [7u8; 32];
        assert_eq!(x25519(&k, &[0u8; 32]), [0u8; 32]);
    }
}
