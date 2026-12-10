//! Ed25519 (RFC 8032) signatures in pure Rust.
//!
//! Built on the verified GF(2²⁵⁵ − 19) arithmetic in [`crate::curve25519`] and
//! [`crate::sha512`]. Points are extended twisted-Edwards coordinates;
//! scalar multiplication is a fixed-window-free double-and-add with
//! constant-time conditional moves. Scalars are reduced modulo the group order
//! `L` with a fixed-iteration (constant-time) bitwise reduction.
//!
//! Tested against an OpenSSL-generated key/signature vector and the canonical
//! base-point encoding. Not independently audited.

use crate::curve25519::Field;
use crate::sha512::sha512;
use std::sync::OnceLock;

/// Group order `L = 2²⁵² + 27742317777372353535851937790883648493`.
const L: [u64; 4] = [
    0x5812631a5cf5d3ed,
    0x14def9dea2f79cd6,
    0x0000000000000000,
    0x1000000000000000,
];

/// Public key length.
pub const PUBLIC_KEY_LEN: usize = 32;
/// Secret seed length.
pub const SEED_LEN: usize = 32;
/// Signature length.
pub const SIGNATURE_LEN: usize = 64;

/// An Ed25519 signature.
#[derive(Clone, Copy)]
pub struct Signature([u8; SIGNATURE_LEN]);

impl Signature {
    /// Raw bytes `R ‖ S`.
    pub fn to_bytes(self) -> [u8; SIGNATURE_LEN] {
        self.0
    }
    /// Parse `R ‖ S`.
    pub fn from_bytes(b: [u8; SIGNATURE_LEN]) -> Self {
        Self(b)
    }
}

impl core::fmt::Debug for Signature {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Signature({})", hex(&self.0))
    }
}

fn hex(b: &[u8]) -> String {
    let mut s = String::with_capacity(b.len() * 2);
    for x in b {
        s.push_str(&format!("{x:02x}"));
    }
    s
}

// ── Points ────────────────────────────────────────────────────────────────

#[derive(Clone, Copy)]
struct Point {
    x: Field,
    y: Field,
    z: Field,
    t: Field,
}

impl Point {
    fn identity() -> Self {
        Self {
            x: Field::ZERO,
            y: Field::ONE,
            z: Field::ONE,
            t: Field::ZERO,
        }
    }

    fn add(&self, o: &Point) -> Point {
        let a = self.y.sub(self.x).mul(o.y.sub(o.x));
        let b = self.y.add(self.x).mul(o.y.add(o.x));
        let c = self.t.mul(o.t).mul(d2());
        let dd = self.z.mul(o.z).mul(Field::from_u64(2));
        let e = b.sub(a);
        let f = dd.sub(c);
        let g = dd.add(c);
        let h = b.add(a);
        Point {
            x: e.mul(f),
            y: g.mul(h),
            t: e.mul(h),
            z: f.mul(g),
        }
    }

    fn double(&self) -> Point {
        let a = self.x.square();
        let b = self.y.square();
        let c = self.z.square().mul(Field::from_u64(2));
        let d = a.neg(); // curve coefficient a = -1
        let e = self.x.add(self.y).square().sub(a).sub(b);
        let g = d.add(b);
        let f = g.sub(c);
        let h = d.sub(b);
        Point {
            x: e.mul(f),
            y: g.mul(h),
            t: e.mul(h),
            z: f.mul(g),
        }
    }

    fn cmov(&mut self, o: &Point, choice: u64) {
        self.x.cmov(&o.x, choice);
        self.y.cmov(&o.y, choice);
        self.z.cmov(&o.z, choice);
        self.t.cmov(&o.t, choice);
    }

    /// Constant-time scalar multiplication by a 256-bit little-endian scalar.
    fn mul(&self, s: &[u8; 32]) -> Point {
        let mut r = Point::identity();
        let id = Point::identity();
        for i in (0..256).rev() {
            r = r.double();
            let bit = ((s[i / 8] >> (i % 8)) & 1) as u64;
            let mut q = id;
            q.cmov(self, bit);
            r = r.add(&q);
        }
        r
    }

    fn compress(&self) -> [u8; 32] {
        let zi = self.z.invert();
        let x = self.x.mul(zi);
        let y = self.y.mul(zi);
        let mut out = y.to_bytes();
        out[31] |= (x.to_bytes()[0] & 1) << 7;
        out
    }

    fn decompress(bytes: &[u8; 32]) -> Option<Point> {
        let mut b = *bytes;
        let sign = b[31] >> 7;
        b[31] &= 0x7f;
        let y = Field::from_bytes(&b);
        if y.to_bytes() != b {
            return None; // non-canonical y >= p
        }
        let y2 = y.square();
        let u = y2.sub(Field::ONE);
        let v = d().mul(y2).add(Field::ONE);
        let x = sqrt_ratio(u, v)?;
        if x.is_zero() && sign == 1 {
            return None;
        }
        let x = if (x.to_bytes()[0] & 1) != sign {
            x.neg()
        } else {
            x
        };
        Some(Point {
            x,
            y,
            z: Field::ONE,
            t: x.mul(y),
        })
    }
}

fn d() -> Field {
    static D: OnceLock<Field> = OnceLock::new();
    *D.get_or_init(|| {
        Field::from_u64(121665)
            .neg()
            .mul(Field::from_u64(121666).invert())
    })
}

fn d2() -> Field {
    static D2: OnceLock<Field> = OnceLock::new();
    *D2.get_or_init(|| d().mul(Field::from_u64(2)))
}

fn sqrt_m1() -> Field {
    static S: OnceLock<Field> = OnceLock::new();
    *S.get_or_init(|| {
        // 2^((p − 1) / 4) = sqrt(-1) mod p; exponent (p − 1)/4 = 2²⁵³ − 5.
        let mut exp = [0xffu8; 32];
        exp[0] = 0xfb;
        exp[31] = 0x1f;
        Field::from_u64(2).pow_vartime(&exp)
    })
}

fn sqrt_ratio(u: Field, v: Field) -> Option<Field> {
    let v3 = v.square().mul(v);
    let v7 = v3.square().mul(v);
    let x = u.mul(v3).mul(u.mul(v7).pow_p58());
    let vx2 = v.mul(x.square());
    if vx2.to_bytes() == u.to_bytes() {
        Some(x)
    } else if vx2.to_bytes() == u.neg().to_bytes() {
        Some(x.mul(sqrt_m1()))
    } else {
        None
    }
}

fn base() -> Point {
    static B: OnceLock<Point> = OnceLock::new();
    *B.get_or_init(|| {
        // y = 4/5, x even.
        let y = Field::from_u64(4).mul(Field::from_u64(5).invert());
        let mut b = y.to_bytes();
        b[31] &= 0x7f;
        Point::decompress(&b).expect("canonical base point")
    })
}

// ── Scalars mod L ────────────────────────────────────────────────────────

fn scalar_from_bytes(b: &[u8; 32]) -> [u64; 4] {
    let mut out = [0u64; 4];
    for (i, limb) in out.iter_mut().enumerate() {
        let mut v = [0u8; 8];
        v.copy_from_slice(&b[8 * i..8 * i + 8]);
        *limb = u64::from_le_bytes(v);
    }
    out
}

fn scalar_to_bytes(s: [u64; 4]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, limb) in s.iter().enumerate() {
        out[8 * i..8 * i + 8].copy_from_slice(&limb.to_le_bytes());
    }
    out
}

fn scalar_is_canonical(b: &[u8; 32]) -> bool {
    let s = scalar_from_bytes(b);
    for i in (0..4).rev() {
        if s[i] < L[i] {
            return true;
        }
        if s[i] > L[i] {
            return false;
        }
    }
    false // equal to L is not canonical
}

/// Wide reduction of 64 bytes mod L, constant time (fixed 512 iterations).
fn scalar_reduce_wide(x: &[u8; 64]) -> [u64; 4] {
    let mut limbs = [0u64; 8];
    for i in 0..8 {
        let mut v = [0u8; 8];
        v.copy_from_slice(&x[8 * i..8 * i + 8]);
        limbs[i] = u64::from_le_bytes(v);
    }
    let mut r = [0u64; 4];
    for i in (0..512).rev() {
        let bit = (limbs[i / 64] >> (i % 64)) & 1;
        let mut carry = bit;
        for limb in r.iter_mut() {
            let next = *limb >> 63;
            *limb = (*limb << 1) | carry;
            carry = next;
        }
        debug_assert_eq!(carry, 0, "remainder stays below 2L");
        let mut t = r;
        let mut borrow = 0u64;
        for j in 0..4 {
            let (v, b1) = t[j].overflowing_sub(L[j]);
            let (v2, b2) = v.overflowing_sub(borrow);
            t[j] = v2;
            borrow = (b1 as u64) | (b2 as u64);
        }
        let mask = 0u64.wrapping_sub(1 ^ borrow);
        for j in 0..4 {
            r[j] ^= mask & (r[j] ^ t[j]);
        }
    }
    r
}

fn scalar_mul(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let mut prod = [0u64; 8];
    for i in 0..4 {
        let mut carry: u128 = 0;
        for j in 0..4 {
            let cur = prod[i + j] as u128 + (a[i] as u128) * (b[j] as u128) + carry;
            prod[i + j] = cur as u64;
            carry = cur >> 64;
        }
        let mut k = i + 4;
        while carry > 0 {
            let cur = prod[k] as u128 + carry;
            prod[k] = cur as u64;
            carry = cur >> 64;
            k += 1;
        }
    }
    let mut bytes = [0u8; 64];
    for i in 0..8 {
        bytes[8 * i..8 * i + 8].copy_from_slice(&prod[i].to_le_bytes());
    }
    scalar_reduce_wide(&bytes)
}

fn scalar_add(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let mut r = [0u64; 4];
    let mut carry = 0u64;
    for i in 0..4 {
        let (v, c1) = a[i].overflowing_add(b[i]);
        let (v2, c2) = v.overflowing_add(carry);
        r[i] = v2;
        carry = (c1 as u64) | (c2 as u64);
    }
    // a, b < L so a + b < 2L < 2^254: no overflow.
    debug_assert_eq!(carry, 0);
    let mut t = r;
    let mut borrow = 0u64;
    for j in 0..4 {
        let (v, b1) = t[j].overflowing_sub(L[j]);
        let (v2, b2) = v.overflowing_sub(borrow);
        t[j] = v2;
        borrow = (b1 as u64) | (b2 as u64);
    }
    let mask = 0u64.wrapping_sub(1 ^ borrow);
    for j in 0..4 {
        r[j] ^= mask & (r[j] ^ t[j]);
    }
    r
}

// ── Public API ───────────────────────────────────────────────────────────

fn clamp(h: &[u8]) -> [u8; 32] {
    let mut a = [0u8; 32];
    a.copy_from_slice(&h[..32]);
    a[0] &= 248;
    a[31] &= 127;
    a[31] |= 64;
    a
}

/// Derive the public key from a 32-byte seed.
pub fn public_key(seed: &[u8; SEED_LEN]) -> [u8; PUBLIC_KEY_LEN] {
    let h = sha512(seed);
    let a = clamp(&h);
    base().mul(&a).compress()
}

/// Sign `message` with the 32-byte `seed`. Deterministic per RFC 8032.
pub fn sign(seed: &[u8; SEED_LEN], message: &[u8]) -> Signature {
    let h = sha512(seed);
    let a = clamp(&h);
    let prefix = &h[32..];
    let a_pub = base().mul(&a).compress();

    let mut r_input = Vec::with_capacity(32 + message.len());
    r_input.extend_from_slice(prefix);
    r_input.extend_from_slice(message);
    let r = scalar_reduce_wide(&sha512(&r_input));
    let r_point = base().mul(&scalar_to_bytes(r)).compress();

    let mut k_input = Vec::with_capacity(64 + message.len());
    k_input.extend_from_slice(&r_point);
    k_input.extend_from_slice(&a_pub);
    k_input.extend_from_slice(message);
    let k = scalar_reduce_wide(&sha512(&k_input));

    let s = scalar_add(r, scalar_mul(k, scalar_from_bytes(&a)));
    let mut out = [0u8; SIGNATURE_LEN];
    out[..32].copy_from_slice(&r_point);
    out[32..].copy_from_slice(&scalar_to_bytes(s));
    Signature(out)
}

/// Verify a signature. Strict: rejects non-canonical `S`, undecodable points.
pub fn verify(public: &[u8; PUBLIC_KEY_LEN], message: &[u8], sig: &Signature) -> bool {
    let a = match Point::decompress(public) {
        Some(p) => p,
        None => return false,
    };
    let r_bytes: [u8; 32] = sig.0[..32].try_into().expect("32-byte R");
    let r = match Point::decompress(&r_bytes) {
        Some(p) => p,
        None => return false,
    };
    let s_bytes: [u8; 32] = sig.0[32..].try_into().expect("32-byte S");
    if !scalar_is_canonical(&s_bytes) {
        return false;
    }

    let mut k_input = Vec::with_capacity(64 + message.len());
    k_input.extend_from_slice(&r_bytes);
    k_input.extend_from_slice(public);
    k_input.extend_from_slice(message);
    let k = scalar_reduce_wide(&sha512(&k_input));

    let sb = base().mul(&s_bytes);
    let ka = a.mul(&scalar_to_bytes(k));
    sb.compress() == r.add(&ka).compress()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len() / 2)
            .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn base_point_is_canonical() {
        let b = base().compress();
        assert_eq!(b[0], 0x58);
        assert!(b[1..].iter().all(|&x| x == 0x66));
    }

    #[test]
    fn sqrt_m1_squares_to_minus_one() {
        assert_eq!(sqrt_m1().square().to_bytes(), Field::ONE.neg().to_bytes());
    }

    #[test]
    fn d_satisfies_curve_equation_for_base() {
        let b = base();
        // -x² + y² = 1 + d x² y²
        let x2 = b.x.square();
        let y2 = b.y.square();
        let lhs = y2.sub(x2);
        let rhs = Field::ONE.add(d().mul(x2).mul(y2));
        assert_eq!(lhs.to_bytes(), rhs.to_bytes());
    }

    #[test]
    fn identity_is_neutral() {
        let b = base();
        let s = b.add(&Point::identity());
        assert_eq!(s.compress(), b.compress());
        assert_eq!(Point::identity().compress()[0], 1);
    }

    #[test]
    fn scalar_reduction_matches_modular_arithmetic() {
        // L itself reduces to zero.
        let mut l_bytes = [0u8; 64];
        l_bytes[..32].copy_from_slice(&scalar_to_bytes(L));
        assert_eq!(scalar_reduce_wide(&l_bytes), [0; 4]);
        // A random-looking wide value, checked against Python's % L.
        let v: [u8; 64] = hex(
            "a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5\
             a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5",
        )
        .try_into()
        .unwrap();
        assert_eq!(
            scalar_to_bytes(scalar_reduce_wide(&v)).to_vec(),
            hex("0055bf860b849ae2b5c8b0526c998168c911ae3cd32cc6679127d4c8111b5402")
        );
    }

    #[test]
    fn matches_openssl() {
        // openssl genpkey -algorithm ED25519 + pkeyutl -sign -rawin
        let seed: [u8; 32] =
            hex("ccf102da6d3c750f3e579721310ad8274346e717c8416b3cb8cafc9d60fef7e2")
                .try_into()
                .unwrap();
        let pk: [u8; 32] = hex("d58906e30ae7f76a87d7810092d90412e1947e03bb3200e404253e0bbe7a3ac7")
            .try_into()
            .unwrap();
        let msg = b"sofuu pqc hybrid signature";
        let sig = hex(
            "dfeb181b91ce81de39e11d3f0e23c8a845dd84bb61901f7ad8d220893b861d4f\
             d7c058ceb74479eff363a76c84c2ed69c577c47ece1f67db981d9031cfabd302",
        );

        assert_eq!(public_key(&seed), pk);
        let got = sign(&seed, msg);
        assert_eq!(got.to_bytes().to_vec(), sig);
        assert!(verify(&pk, msg, &got));
    }

    #[test]
    fn rejects_tampering() {
        let seed = [7u8; 32];
        let pk = public_key(&seed);
        let sig = sign(&seed, b"hello");
        assert!(verify(&pk, b"hello", &sig));
        assert!(!verify(&pk, b"hell0", &sig));

        let mut bad = sig.to_bytes();
        bad[0] ^= 1;
        assert!(!verify(&pk, b"hello", &Signature::from_bytes(bad)));

        let mut bad_s = sig.to_bytes();
        bad_s[32] ^= 1;
        assert!(!verify(&pk, b"hello", &Signature::from_bytes(bad_s)));
    }
}
