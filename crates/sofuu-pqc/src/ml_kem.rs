//! ML-KEM (FIPS 203) in pure Rust, parameterized for ML-KEM-768 and
//! ML-KEM-1024.
//!
//! Common core: NTT over `Z_q[X]/(X²⁵⁶ + 1)` with `q = 3329`, Montgomery
//! multiplication with `R = 2¹⁶`, and Barrett reduction. Parameter sets differ
//! in module rank `k`, compression widths `(d_u, d_v)`:
//!
//! | Set | k | η₁ | d_u | d_v | ek | dk | ct |
//! |---|---:|---:|---:|---:|---:|---:|---:|
//! | ML-KEM-768 | 3 | 2 | 10 | 4 | 1184 | 2400 | 1088 |
//! | ML-KEM-1024 | 4 | 2 | 11 | 5 | 1568 | 3168 | 1568 |
//!
//! Design notes:
//!
//! * Keccak comes from the in-tree FIPS 202 sponge ([`crate::keccak`]),
//!   itself KAT-checked against OpenSSL; nothing here invents a permutation.
//! * Secret material is wiped on drop and never compared with `==`.
//! * Both parameter sets are checked against OpenSSL-generated known-answer
//!   vectors (`tests/vectors/mlkem*.vec`, see `tests/kat.rs`). The code is not
//!   independently audited; treat the KATs as the release bar, not as a
//!   substitute for an audit.
//!
//! The arithmetic mirrors FIPS 203's index-based pseudocode, which is easier to
//! check line-by-line against the spec than iterator chains would be.
#![allow(clippy::needless_range_loop)]

use crate::keccak::{sha3_256, sha3_512, shake256, Shake128};
use crate::{os_random, Wipe};

/// Ring dimension.
pub const N: usize = 256;
/// Modulus.
pub const Q: i16 = 3329;
/// Shared secret length in bytes.
pub const SS_LEN: usize = 32;

const QINV: i16 = -3327;

/// A supported ML-KEM parameter set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Params(Kind);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    K768,
    K1024,
}

/// ML-KEM-768 (NIST category 3).
pub const ML_KEM_768: Params = Params(Kind::K768);
/// ML-KEM-1024 (NIST category 5).
pub const ML_KEM_1024: Params = Params(Kind::K1024);

impl Params {
    /// Module rank `k`.
    pub const fn k(self) -> usize {
        match self.0 {
            Kind::K768 => 3,
            Kind::K1024 => 4,
        }
    }
    /// Compression width for the `u` vector.
    pub const fn du(self) -> usize {
        match self.0 {
            Kind::K768 => 10,
            Kind::K1024 => 11,
        }
    }
    /// Compression width for `v`.
    pub const fn dv(self) -> usize {
        match self.0 {
            Kind::K768 => 4,
            Kind::K1024 => 5,
        }
    }
    /// Noise parameter for the key-generation vectors.
    pub const fn eta1(self) -> usize {
        2
    }
    /// Noise parameter for the encryption vectors.
    pub const fn eta2(self) -> usize {
        2
    }
    /// Encapsulation key length.
    pub const fn ek_len(self) -> usize {
        384 * self.k() + 32
    }
    /// Decapsulation key length.
    pub const fn dk_len(self) -> usize {
        768 * self.k() + 96
    }
    /// Ciphertext length.
    pub const fn ct_len(self) -> usize {
        32 * (self.du() * self.k() + self.dv())
    }
    /// Registry name.
    pub const fn name(self) -> &'static str {
        match self.0 {
            Kind::K768 => "ML-KEM-768",
            Kind::K1024 => "ML-KEM-1024",
        }
    }
}

/// Errors from key parsing or randomness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// Public key bytes are not a canonical encoding (coefficient ≥ q).
    InvalidPublicKey,
    /// Secret key bytes are internally inconsistent (`H(ek)` mismatch).
    InvalidSecretKey,
    /// Ciphertext length does not match the parameter set.
    InvalidCiphertext,
    /// The system random source failed.
    RandomnessUnavailable,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Error::InvalidPublicKey => "invalid ML-KEM public key encoding",
            Error::InvalidSecretKey => "invalid ML-KEM secret key encoding",
            Error::InvalidCiphertext => "invalid ML-KEM ciphertext",
            Error::RandomnessUnavailable => "system randomness unavailable",
        })
    }
}

impl std::error::Error for Error {}

type Poly = [i16; N];
type PolyVec<const K: usize> = [Poly; K];

/// A 32-byte shared secret. Constant-time equality, wiped on drop.
#[derive(Clone)]
pub struct SharedSecret([u8; SS_LEN]);

impl Drop for SharedSecret {
    fn drop(&mut self) {
        self.0.wipe();
    }
}

impl SharedSecret {
    /// Raw bytes.
    pub fn as_bytes(&self) -> &[u8; SS_LEN] {
        &self.0
    }
}

impl PartialEq for SharedSecret {
    fn eq(&self, other: &Self) -> bool {
        ct_eq(&self.0, &other.0) == 1
    }
}
impl Eq for SharedSecret {}

impl core::fmt::Debug for SharedSecret {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("SharedSecret(<redacted>)")
    }
}

/// An ML-KEM ciphertext.
#[derive(Clone)]
pub struct Ciphertext(Vec<u8>);

impl Ciphertext {
    /// Wrap raw ciphertext bytes (length is validated on decapsulation).
    pub fn from_bytes(bytes: &[u8]) -> Self {
        Self(bytes.to_vec())
    }
    /// Raw bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }
    /// Length in bytes.
    pub fn len(&self) -> usize {
        self.0.len()
    }
    /// Whether the ciphertext is empty.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// An ML-KEM encapsulation (public) key.
#[derive(Clone)]
pub struct EncapsulationKey {
    params: Params,
    bytes: Vec<u8>,
}

impl EncapsulationKey {
    /// Parse and validate a public key (coefficients must be canonical).
    pub fn from_bytes(params: Params, bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() != params.ek_len() {
            return Err(Error::InvalidPublicKey);
        }
        let mut v: PolyVec<4> = [[0; N]; 4];
        for i in 0..params.k() {
            poly_frombytes(&mut v[i], &bytes[384 * i..384 * (i + 1)]);
        }
        if v[..params.k()]
            .iter()
            .flatten()
            .any(|&c| !(0..Q).contains(&c))
        {
            return Err(Error::InvalidPublicKey);
        }
        Ok(Self {
            params,
            bytes: bytes.to_vec(),
        })
    }

    /// The parameter set.
    pub fn params(&self) -> Params {
        self.params
    }

    /// Raw bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Encapsulate with caller-supplied 32-byte randomness `m` (deterministic;
    /// `m` must come from a CSPRNG in production).
    pub fn encapsulate(&self, m: &[u8; 32]) -> (Ciphertext, SharedSecret) {
        let mut buf = [0u8; 64];
        buf[..32].copy_from_slice(m);
        buf[32..].copy_from_slice(&hash_h(&self.bytes));
        let mut kr = hash_g(&buf);
        buf.wipe();

        let mut ct = vec![0u8; self.params.ct_len()];
        enc_dispatch(self.params, &mut ct, m, &self.bytes, &kr[32..]);
        let mut ss = [0u8; SS_LEN];
        ss.copy_from_slice(&kr[..32]);
        kr.wipe();
        (Ciphertext(ct), SharedSecret(ss))
    }

    /// Encapsulate with system randomness.
    pub fn encapsulate_random(&self) -> Result<(Ciphertext, SharedSecret), Error> {
        let mut m = [0u8; 32];
        os_random(&mut m)?;
        let out = self.encapsulate(&m);
        m.wipe();
        Ok(out)
    }
}

/// An ML-KEM decapsulation (secret) key. Wiped on drop.
pub struct DecapsulationKey {
    params: Params,
    bytes: Vec<u8>,
}

impl Drop for DecapsulationKey {
    fn drop(&mut self) {
        self.bytes.wipe();
    }
}

impl DecapsulationKey {
    /// Derive a key pair from the FIPS 203 64-byte seed `d || z`.
    pub fn from_seed(params: Params, seed: &[u8; 64]) -> Self {
        let (_, dk) = keypair_from_seed(params, seed);
        dk
    }

    /// Parse a serialized decapsulation key, checking its embedded `H(ek)`.
    pub fn from_bytes(params: Params, bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() != params.dk_len() {
            return Err(Error::InvalidSecretKey);
        }
        let sk = 384 * params.k();
        let pk_end = sk + params.ek_len();
        let h = hash_h(&bytes[sk..pk_end]);
        if ct_eq(&h, &bytes[pk_end..pk_end + 32]) != 1 {
            return Err(Error::InvalidSecretKey);
        }
        Ok(Self {
            params,
            bytes: bytes.to_vec(),
        })
    }

    /// The parameter set.
    pub fn params(&self) -> Params {
        self.params
    }

    /// The matching encapsulation key.
    pub fn encapsulation_key(&self) -> EncapsulationKey {
        let sk = 384 * self.params.k();
        EncapsulationKey {
            params: self.params,
            bytes: self.bytes[sk..sk + self.params.ek_len()].to_vec(),
        }
    }

    /// Raw bytes. Handle with care; the copy is not wiped by the caller.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Decapsulate. On any ciphertext mismatch this returns the implicit
    /// rejection value `J(z || c)` rather than an error (FIPS 203 §7.3).
    pub fn decapsulate(&self, ct: &Ciphertext) -> Result<SharedSecret, Error> {
        if ct.0.len() != self.params.ct_len() {
            return Err(Error::InvalidCiphertext);
        }
        let p = self.params;
        let sk = 384 * p.k();
        let pk = &self.bytes[sk..sk + p.ek_len()];

        let mut buf = [0u8; 64];
        dec_dispatch(p, &mut buf[..32], &ct.0, &self.bytes);

        buf[32..].copy_from_slice(&self.bytes[sk + p.ek_len()..sk + p.ek_len() + 32]);
        let mut kr = hash_g(&buf);

        let mut cmp = vec![0u8; p.ct_len()];
        enc_dispatch(p, &mut cmp, &buf[..32], pk, &kr[32..]);
        let fail = 1 - ct_eq(&ct.0, &cmp);

        let mut rk = [0u8; SS_LEN];
        {
            let z = &self.bytes[self.bytes.len() - 32..];
            let mut input = vec![0u8; 32 + ct.0.len()];
            input[..32].copy_from_slice(z);
            input[32..].copy_from_slice(&ct.0);
            shake256(&input, &mut rk);
            input.wipe();
        }

        let mut ss = [0u8; SS_LEN];
        let mask = 0u8.wrapping_sub(fail);
        for i in 0..SS_LEN {
            ss[i] = (kr[i] & !mask) | (rk[i] & mask);
        }
        kr.wipe();
        buf.wipe();
        rk.wipe();
        cmp.wipe();
        Ok(SharedSecret(ss))
    }
}

/// Generate a key pair from the system random source.
pub fn keypair(params: Params) -> Result<(EncapsulationKey, DecapsulationKey), Error> {
    let mut seed = [0u8; 64];
    os_random(&mut seed)?;
    let out = keypair_from_seed(params, &seed);
    seed.wipe();
    Ok(out)
}

/// Generate a key pair deterministically from a 64-byte seed.
pub fn keypair_from_seed(params: Params, seed: &[u8; 64]) -> (EncapsulationKey, DecapsulationKey) {
    let mut ek = vec![0u8; params.ek_len()];
    let mut dk = vec![0u8; params.dk_len()];
    let sk = 384 * params.k();
    keygen_dispatch(params, &mut ek, &mut dk[..sk], seed);
    dk[sk..sk + params.ek_len()].copy_from_slice(&ek);
    let h = hash_h(&ek);
    dk[sk + params.ek_len()..sk + params.ek_len() + 32].copy_from_slice(&h);
    dk[sk + params.ek_len() + 32..].copy_from_slice(&seed[32..]);
    (
        EncapsulationKey { params, bytes: ek },
        DecapsulationKey { params, bytes: dk },
    )
}

// Parameter dispatch: `k` is a const generic so the polynomial vectors stay
// fixed-size arrays; the two supported ranks are matched once at the boundary.
fn keygen_dispatch(p: Params, pk: &mut [u8], sk: &mut [u8], seed: &[u8; 64]) {
    match p.k() {
        3 => indcpa_keypair_derand::<3>(p, pk, sk, seed),
        4 => indcpa_keypair_derand::<4>(p, pk, sk, seed),
        _ => unreachable!("unsupported ML-KEM rank"),
    }
}

fn enc_dispatch(p: Params, ct: &mut [u8], m: &[u8], pk: &[u8], coins: &[u8]) {
    match p.k() {
        3 => indcpa_enc::<3>(p, ct, m, pk, coins),
        4 => indcpa_enc::<4>(p, ct, m, pk, coins),
        _ => unreachable!("unsupported ML-KEM rank"),
    }
}

fn dec_dispatch(p: Params, m: &mut [u8], ct: &[u8], sk: &[u8]) {
    match p.k() {
        3 => indcpa_dec::<3>(p, m, ct, sk),
        4 => indcpa_dec::<4>(p, m, ct, sk),
        _ => unreachable!("unsupported ML-KEM rank"),
    }
}

// ── Arithmetic ─────────────────────────────────────────────────────────────

const fn zetas() -> [i16; 128] {
    // zeta^BitRev7(i) * R mod q, centered. Computed rather than transcribed so
    // a typo cannot silently change the transform.
    let mut out = [0i16; 128];
    let mut i = 0;
    while i < 128 {
        let mut rev = 0usize;
        let mut b = 0;
        while b < 7 {
            rev |= ((i >> b) & 1) << (6 - b);
            b += 1;
        }
        let mut acc: i32 = 1;
        let mut e = rev;
        let mut base: i32 = 17;
        while e > 0 {
            if e & 1 == 1 {
                acc = acc * base % Q as i32;
            }
            base = base * base % Q as i32;
            e >>= 1;
        }
        acc = acc * 2285 % Q as i32; // to Montgomery domain: × 2^16
        if acc > Q as i32 / 2 {
            acc -= Q as i32;
        }
        out[i] = acc as i16;
        i += 1;
    }
    out
}

const ZETAS: [i16; 128] = zetas();

#[inline]
fn montgomery_reduce(a: i32) -> i16 {
    let t = (a as i16).wrapping_mul(QINV);
    ((a - (t as i32) * Q as i32) >> 16) as i16
}

#[inline]
fn barrett_reduce(a: i16) -> i16 {
    const V: i16 = (((1i32 << 26) + Q as i32 / 2) / Q as i32) as i16;
    let t = (((V as i32) * (a as i32) + (1i32 << 25)) >> 26) as i16;
    a - t.wrapping_mul(Q)
}

#[inline]
fn fqmul(a: i16, b: i16) -> i16 {
    montgomery_reduce(a as i32 * b as i32)
}

fn ntt(r: &mut Poly) {
    let mut k = 1usize;
    let mut len = 128usize;
    while len >= 2 {
        let mut start = 0usize;
        while start < N {
            let zeta = ZETAS[k];
            k += 1;
            let mut j = start;
            while j < start + len {
                let t = fqmul(zeta, r[j + len]);
                r[j + len] = r[j].wrapping_sub(t);
                r[j] = r[j].wrapping_add(t);
                j += 1;
            }
            start = j + len;
        }
        len >>= 1;
    }
}

fn invntt(r: &mut Poly) {
    let mut k = 127usize;
    let mut len = 2usize;
    while len <= 128 {
        let mut start = 0usize;
        while start < N {
            let zeta = ZETAS[k];
            k = k.wrapping_sub(1);
            let mut j = start;
            while j < start + len {
                let t = r[j];
                r[j] = barrett_reduce(t.wrapping_add(r[j + len]));
                r[j + len] = r[j + len].wrapping_sub(t);
                r[j + len] = fqmul(zeta, r[j + len]);
                j += 1;
            }
            start = j + len;
        }
        len <<= 1;
    }
    for c in r.iter_mut() {
        *c = fqmul(*c, 1441);
    }
}

fn basemul(r: &mut [i16; 2], a: &[i16; 2], b: &[i16; 2], zeta: i16) {
    r[0] = fqmul(fqmul(a[1], b[1]), zeta).wrapping_add(fqmul(a[0], b[0]));
    r[1] = fqmul(a[0], b[1]).wrapping_add(fqmul(a[1], b[0]));
}

fn poly_basemul_montgomery(r: &mut Poly, a: &Poly, b: &Poly) {
    for i in 0..N / 4 {
        let z = ZETAS[64 + i];
        let a0 = [a[4 * i], a[4 * i + 1]];
        let b0 = [b[4 * i], b[4 * i + 1]];
        let a1 = [a[4 * i + 2], a[4 * i + 3]];
        let b1 = [b[4 * i + 2], b[4 * i + 3]];
        let mut o0 = [0i16; 2];
        let mut o1 = [0i16; 2];
        basemul(&mut o0, &a0, &b0, z);
        basemul(&mut o1, &a1, &b1, -z);
        r[4 * i..4 * i + 2].copy_from_slice(&o0);
        r[4 * i + 2..4 * i + 4].copy_from_slice(&o1);
    }
}

fn polyvec_basemul_acc<const K: usize>(r: &mut Poly, a: &PolyVec<K>, b: &PolyVec<K>) {
    let mut t = [0i16; N];
    poly_basemul_montgomery(r, &a[0], &b[0]);
    for i in 1..K {
        poly_basemul_montgomery(&mut t, &a[i], &b[i]);
        for (x, y) in r.iter_mut().zip(t.iter()) {
            *x = x.wrapping_add(*y);
        }
    }
    poly_reduce(r);
}

fn poly_reduce(r: &mut Poly) {
    for c in r.iter_mut() {
        *c = barrett_reduce(*c);
    }
}

fn poly_tomont(r: &mut Poly) {
    const F: i16 = ((1u64 << 32) % Q as u64) as i16;
    for c in r.iter_mut() {
        *c = montgomery_reduce(*c as i32 * F as i32);
    }
}

fn poly_add(r: &mut Poly, b: &Poly) {
    for (x, y) in r.iter_mut().zip(b.iter()) {
        *x = x.wrapping_add(*y);
    }
}

fn poly_sub(r: &mut Poly, b: &Poly) {
    for (x, y) in r.iter_mut().zip(b.iter()) {
        *x = x.wrapping_sub(*y);
    }
}

// ── Compression / serialization ───────────────────────────────────────────

/// `Compress_d(x)`: map a centered representative to `d` bits.
#[inline]
fn compress(c: i16, d: usize) -> u16 {
    let u = (c as i32 + (((c as i32) >> 15) & Q as i32)) as u32;
    let t = (((u << d) + (Q as u32).div_ceil(2)) / Q as u32) & ((1 << d) - 1);
    t as u16
}

/// `Decompress_d(y)`.
#[inline]
fn decompress(t: u16, d: usize) -> i16 {
    (((t as u32) * Q as u32 + (1 << (d - 1))) >> d) as i16
}

fn pack_bits(out: &mut [u8], vals: &[u16], d: usize) {
    let mut acc = 0u64;
    let mut bits = 0usize;
    let mut o = 0usize;
    for &v in vals {
        acc |= (v as u64) << bits;
        bits += d;
        while bits >= 8 {
            out[o] = acc as u8;
            o += 1;
            acc >>= 8;
            bits -= 8;
        }
    }
    debug_assert_eq!(bits, 0, "bit packing must fill whole bytes");
}

fn unpack_bits(input: &[u8], vals: &mut [u16], d: usize) {
    let mut acc = 0u64;
    let mut bits = 0usize;
    let mut o = 0usize;
    for v in vals.iter_mut() {
        while bits < d {
            acc |= (input[o] as u64) << bits;
            o += 1;
            bits += 8;
        }
        *v = (acc as u16) & ((1 << d) - 1) as u16;
        acc >>= d;
        bits -= d;
    }
}

fn poly_compress(out: &mut [u8], a: &Poly, dv: usize) {
    let mut t = [0u16; N];
    for i in 0..N {
        t[i] = compress(a[i], dv);
    }
    pack_bits(out, &t, dv);
}

fn poly_decompress(r: &mut Poly, a: &[u8], dv: usize) {
    let mut t = [0u16; N];
    unpack_bits(a, &mut t, dv);
    for i in 0..N {
        r[i] = decompress(t[i], dv);
    }
}

// `[u16; K * N]` is a generic const expression, which stable Rust rejects, so
// the buffer is sized for the largest shipped rank and sliced.
const MAX_K: usize = 4;

fn polyvec_compress<const K: usize>(out: &mut [u8], a: &PolyVec<K>, du: usize) {
    let mut t = [0u16; MAX_K * N];
    for i in 0..K {
        for j in 0..N {
            t[i * N + j] = compress(a[i][j], du);
        }
    }
    pack_bits(out, &t[..K * N], du);
}

fn polyvec_decompress<const K: usize>(r: &mut PolyVec<K>, a: &[u8], du: usize) {
    let mut t = [0u16; MAX_K * N];
    unpack_bits(a, &mut t[..K * N], du);
    for i in 0..K {
        for j in 0..N {
            r[i][j] = decompress(t[i * N + j], du);
        }
    }
}

fn poly_tobytes(out: &mut [u8], a: &Poly) {
    for i in 0..N / 2 {
        let mut t0 = a[2 * i] as u16;
        t0 = t0.wrapping_add(((a[2 * i] >> 15) & Q) as u16);
        let mut t1 = a[2 * i + 1] as u16;
        t1 = t1.wrapping_add(((a[2 * i + 1] >> 15) & Q) as u16);
        out[3 * i] = t0 as u8;
        out[3 * i + 1] = ((t0 >> 8) | (t1 << 4)) as u8;
        out[3 * i + 2] = (t1 >> 4) as u8;
    }
}

fn poly_frombytes(r: &mut Poly, a: &[u8]) {
    for i in 0..N / 2 {
        r[2 * i] = ((a[3 * i] as u16 | ((a[3 * i + 1] as u16) << 8)) & 0xfff) as i16;
        r[2 * i + 1] = (((a[3 * i + 1] as u16) >> 4 | ((a[3 * i + 2] as u16) << 4)) & 0xfff) as i16;
    }
}

fn poly_frommsg(r: &mut Poly, msg: &[u8]) {
    for i in 0..N / 8 {
        for j in 0..8 {
            let bit = ((msg[i] >> j) & 1) as i16;
            r[8 * i + j] = bit * ((Q + 1) / 2);
        }
    }
}

fn poly_tomsg(msg: &mut [u8], a: &Poly) {
    for i in 0..N / 8 {
        msg[i] = 0;
        for j in 0..8 {
            msg[i] |= (compress(a[8 * i + j], 1) as u8) << j;
        }
    }
}

fn poly_cbd2(r: &mut Poly, buf: &[u8]) {
    for i in 0..N / 8 {
        let t = u32::from_le_bytes([buf[4 * i], buf[4 * i + 1], buf[4 * i + 2], buf[4 * i + 3]]);
        let mut d = t & 0x5555_5555;
        d += (t >> 1) & 0x5555_5555;
        for j in 0..8 {
            let a = ((d >> (4 * j)) & 0x3) as i16;
            let b = ((d >> (4 * j + 2)) & 0x3) as i16;
            r[8 * i + j] = a - b;
        }
    }
}

// ── Hashing ───────────────────────────────────────────────────────────────

fn hash_h(data: &[u8]) -> [u8; 32] {
    sha3_256(data)
}

fn hash_g(data: &[u8]) -> [u8; 64] {
    sha3_512(data)
}

fn xof(seed: &[u8; 32], x: u8, y: u8) -> Shake128 {
    let mut input = [0u8; 34];
    input[..32].copy_from_slice(seed);
    input[32] = x;
    input[33] = y;
    Shake128::new(&input)
}

fn prf(out: &mut [u8], key: &[u8; 32], nonce: u8) {
    let mut input = [0u8; 33];
    input[..32].copy_from_slice(key);
    input[32] = nonce;
    shake256(&input, out);
}

// ── Matrix / sampling ─────────────────────────────────────────────────────

fn gen_matrix<const K: usize>(rho: &[u8; 32], transposed: bool) -> [PolyVec<K>; K] {
    let mut a: [PolyVec<K>; K] = [[[0; N]; K]; K];
    for i in 0..K {
        for j in 0..K {
            let (x, y) = if transposed {
                (i as u8, j as u8)
            } else {
                (j as u8, i as u8)
            };
            let mut reader = xof(rho, x, y);
            let mut buf = [0u8; 168];
            let mut ctr = 0usize;
            let mut pos = 0usize;
            let mut have = 0usize;
            while ctr < N {
                if pos + 3 > have {
                    reader.read(&mut buf);
                    have = buf.len();
                    pos = 0;
                }
                let val0 = ((buf[pos] as u16) | ((buf[pos + 1] as u16) << 8)) & 0xfff;
                let val1 = (((buf[pos + 1] as u16) >> 4) | ((buf[pos + 2] as u16) << 4)) & 0xfff;
                pos += 3;
                if val0 < Q as u16 {
                    a[i][j][ctr] = val0 as i16;
                    ctr += 1;
                }
                if ctr < N && val1 < Q as u16 {
                    a[i][j][ctr] = val1 as i16;
                    ctr += 1;
                }
            }
        }
    }
    a
}

fn noise_poly(seed: &[u8; 32], nonce: u8, eta: usize) -> Poly {
    let mut buf = [0u8; 2 * N / 4];
    debug_assert_eq!(eta, 2, "only η = 2 is supported by the R1/R2 sets");
    let len = eta * N / 4;
    prf(&mut buf[..len], seed, nonce);
    let mut p = [0i16; N];
    poly_cbd2(&mut p, &buf[..len]);
    buf.wipe();
    p
}

// ── K-PKE ─────────────────────────────────────────────────────────────────

fn indcpa_keypair_derand<const K: usize>(p: Params, pk: &mut [u8], sk: &mut [u8], seed: &[u8; 64]) {
    let mut buf = [0u8; 33];
    buf[..32].copy_from_slice(&seed[..32]);
    buf[32] = K as u8;
    let g = hash_g(&buf);
    buf.wipe();
    let rho: [u8; 32] = g[..32].try_into().unwrap();
    let sigma: [u8; 32] = g[32..].try_into().unwrap();

    let a = gen_matrix::<K>(&rho, false);
    let mut s: PolyVec<K> = [[0; N]; K];
    let mut e: PolyVec<K> = [[0; N]; K];
    let mut nonce = 0u8;
    for poly in s.iter_mut() {
        *poly = noise_poly(&sigma, nonce, p.eta1());
        nonce += 1;
    }
    for poly in e.iter_mut() {
        *poly = noise_poly(&sigma, nonce, p.eta1());
        nonce += 1;
    }
    for poly in s.iter_mut() {
        ntt(poly);
        poly_reduce(poly);
    }
    for poly in e.iter_mut() {
        ntt(poly);
        poly_reduce(poly);
    }

    let mut t: PolyVec<K> = [[0; N]; K];
    for i in 0..K {
        polyvec_basemul_acc(&mut t[i], &a[i], &s);
        poly_tomont(&mut t[i]);
    }
    for i in 0..K {
        poly_add(&mut t[i], &e[i]);
        poly_reduce(&mut t[i]);
    }

    for i in 0..K {
        poly_tobytes(&mut sk[384 * i..384 * (i + 1)], &s[i]);
        poly_tobytes(&mut pk[384 * i..384 * (i + 1)], &t[i]);
    }
    pk[384 * K..].copy_from_slice(&rho);
}

fn indcpa_enc<const K: usize>(p: Params, ct: &mut [u8], m: &[u8], pk: &[u8], coins: &[u8]) {
    let coins: &[u8; 32] = coins.try_into().expect("32-byte encryption coins");
    let mut t: PolyVec<K> = [[0; N]; K];
    for i in 0..K {
        poly_frombytes(&mut t[i], &pk[384 * i..384 * (i + 1)]);
    }
    let mut rho = [0u8; 32];
    rho.copy_from_slice(&pk[384 * K..]);

    let at = gen_matrix::<K>(&rho, true);
    let mut k = [0i16; N];
    poly_frommsg(&mut k, m);

    let mut sp: PolyVec<K> = [[0; N]; K];
    let mut ep: PolyVec<K> = [[0; N]; K];
    let mut nonce = 0u8;
    for poly in sp.iter_mut() {
        *poly = noise_poly(coins, nonce, p.eta1());
        nonce += 1;
    }
    for poly in ep.iter_mut() {
        *poly = noise_poly(coins, nonce, p.eta2());
        nonce += 1;
    }
    let epp = noise_poly(coins, nonce, p.eta2());

    for poly in sp.iter_mut() {
        ntt(poly);
        poly_reduce(poly);
    }

    let mut b: PolyVec<K> = [[0; N]; K];
    for i in 0..K {
        polyvec_basemul_acc(&mut b[i], &at[i], &sp);
    }
    let mut v = [0i16; N];
    polyvec_basemul_acc(&mut v, &t, &sp);

    for poly in b.iter_mut() {
        invntt(poly);
    }
    invntt(&mut v);

    for i in 0..K {
        poly_add(&mut b[i], &ep[i]);
        poly_reduce(&mut b[i]);
    }
    poly_add(&mut v, &epp);
    poly_add(&mut v, &k);
    poly_reduce(&mut v);

    polyvec_compress(&mut ct[..32 * p.du() * K], &b, p.du());
    poly_compress(&mut ct[32 * p.du() * K..], &v, p.dv());
}

fn indcpa_dec<const K: usize>(p: Params, m: &mut [u8], ct: &[u8], sk: &[u8]) {
    let mut b: PolyVec<K> = [[0; N]; K];
    polyvec_decompress(&mut b, &ct[..32 * p.du() * K], p.du());
    let mut v = [0i16; N];
    poly_decompress(&mut v, &ct[32 * p.du() * K..], p.dv());

    let mut skpv: PolyVec<K> = [[0; N]; K];
    for i in 0..K {
        poly_frombytes(&mut skpv[i], &sk[384 * i..384 * (i + 1)]);
    }

    for poly in b.iter_mut() {
        ntt(poly);
        poly_reduce(poly);
    }
    let mut mp = [0i16; N];
    polyvec_basemul_acc(&mut mp, &skpv, &b);
    invntt(&mut mp);
    poly_sub(&mut mp, &v);
    poly_reduce(&mut mp);
    poly_tomsg(m, &mp);
}

pub(crate) fn ct_eq(a: &[u8], b: &[u8]) -> u8 {
    debug_assert_eq!(a.len(), b.len());
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    // 1 when equal, 0 otherwise, without branching: diff == 0 wraps to the
    // top bit, any non-zero diff does not.
    ((diff as u32).wrapping_sub(1) >> 31) as u8
}
