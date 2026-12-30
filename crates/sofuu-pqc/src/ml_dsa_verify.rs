//! Shared ML-DSA-65 / ML-DSA-87 verification (FIPS 204 Algorithms 3 and 8).
//!
//! The two parameter sets differ only in sizes and loop bounds. Keeping one
//! runtime-parameterised verifier avoids emitting two copies of the NTT,
//! rejection sampling, hint decoding and SHAKE pipeline into the CLI
//! (which links both schemes for JWT verification). Signing and key
//! generation still live in `ml_dsa_impl.rs`, included per parameter set.

#![allow(clippy::needless_range_loop)]

use crate::keccak::{shake256, Shake128, Shake256};

const N: usize = 256;
type Poly = [i32; N];

const Q: i32 = 8_380_417;
const QINV: i32 = 58_728_449;
const D: u32 = 13;
const GAMMA1: i32 = 1 << 19;
const GAMMA2: i32 = (Q - 1) / 32;

const MAX_K: usize = 8;
const MAX_L: usize = 7;

/// Runtime size parameters for one ML-DSA parameter set.
pub(crate) struct Params {
    pub(crate) k: usize,
    pub(crate) l: usize,
    pub(crate) omega: usize,
    pub(crate) ctilde_bytes: usize,
    pub(crate) tau: usize,
    pub(crate) beta: i32,
}

#[inline]
fn reduce32(a: i32) -> i32 {
    let t = (a + (1 << 22)) >> 23;
    a - t * Q
}

#[inline]
fn caddq(a: i32) -> i32 {
    a + ((a >> 31) & Q)
}

#[inline]
fn freeze(a: i32) -> i32 {
    caddq(reduce32(a))
}

#[inline]
fn montgomery_reduce(a: i64) -> i32 {
    let t = (a as i32).wrapping_mul(QINV);
    ((a - (t as i64) * Q as i64) >> 32) as i32
}

const fn zetas() -> [i32; 256] {
    let mut out = [0i32; 256];
    let mut i = 1;
    while i < 256 {
        let mut rev = 0usize;
        let mut b = 0;
        while b < 8 {
            rev |= ((i >> b) & 1) << (7 - b);
            b += 1;
        }
        let mut acc: i64 = 1;
        let mut e = rev;
        let mut base: i64 = 1753;
        while e > 0 {
            if e & 1 == 1 {
                acc = acc * base % Q as i64;
            }
            base = base * base % Q as i64;
            e >>= 1;
        }
        acc = acc * 4193792 % Q as i64;
        if acc > Q as i64 / 2 {
            acc -= Q as i64;
        }
        out[i] = acc as i32;
        i += 1;
    }
    out
}

const ZETAS: [i32; 256] = zetas();

fn ntt(a: &mut Poly) {
    let mut k = 0usize;
    let mut len = 128usize;
    while len > 0 {
        let mut start = 0usize;
        while start < N {
            k += 1;
            let zeta = ZETAS[k];
            let mut j = start;
            while j < start + len {
                let t = montgomery_reduce(zeta as i64 * a[j + len] as i64);
                a[j + len] = a[j] - t;
                a[j] += t;
                j += 1;
            }
            start = j + len;
        }
        len >>= 1;
    }
}

fn invntt(a: &mut Poly) {
    const F: i64 = 41978;
    let mut k = 256usize;
    let mut len = 1usize;
    while len < N {
        let mut start = 0usize;
        while start < N {
            k -= 1;
            let zeta = -ZETAS[k];
            let mut j = start;
            while j < start + len {
                let t = a[j];
                a[j] = t + a[j + len];
                a[j + len] = montgomery_reduce(zeta as i64 * (t - a[j + len]) as i64);
                j += 1;
            }
            start = j + len;
        }
        len <<= 1;
    }
    for c in a.iter_mut() {
        *c = montgomery_reduce(F * (*c as i64));
    }
}

fn poly_reduce(a: &mut Poly) {
    for c in a.iter_mut() {
        *c = reduce32(*c);
    }
}

fn poly_add(a: &mut Poly, b: &Poly) {
    for (x, y) in a.iter_mut().zip(b.iter()) {
        *x += *y;
    }
}

fn poly_sub(a: &mut Poly, b: &Poly) {
    for (x, y) in a.iter_mut().zip(b.iter()) {
        *x -= *y;
    }
}

fn poly_ntt(a: &mut Poly) {
    ntt(a);
    poly_reduce(a);
}

fn poly_invntt(a: &mut Poly) {
    invntt(a);
}

fn poly_pointwise(a: &mut Poly, b: &Poly) {
    for i in 0..N {
        a[i] = montgomery_reduce(a[i] as i64 * b[i] as i64);
    }
}

fn decompose(a: i32) -> (i32, i32) {
    let a = freeze(a);
    let mut a1 = (a + 127) >> 7;
    a1 = (a1 * 1025 + (1 << 21)) >> 22;
    a1 &= 15;
    let mut a0 = a - a1 * 2 * GAMMA2;
    a0 -= (((Q - 1) / 2 - a0) >> 31) & Q;
    (a1, a0)
}

fn use_hint(hint: i32, a: i32) -> i32 {
    let (a1, a0) = decompose(a);
    let m = (Q - 1) / (2 * GAMMA2);
    let hinted = if a0 > 0 { (a1 + 1) % m } else { (a1 - 1).rem_euclid(m) };
    if hint == 0 {
        a1
    } else {
        hinted
    }
}

fn rej_ntt_poly(rho: &[u8; 32], j: u8, i: u8) -> Poly {
    let mut input = [0u8; 34];
    input[..32].copy_from_slice(rho);
    input[32] = j;
    input[33] = i;
    let mut reader = Shake128::new(&input);
    let mut a = [0i32; N];
    let mut buf = [0u8; 168];
    let mut ctr = 0usize;
    let mut pos = buf.len();
    while ctr < N {
        if pos + 3 > buf.len() {
            reader.read(&mut buf);
            pos = 0;
        }
        let t = (buf[pos] as u32
            | ((buf[pos + 1] as u32) << 8)
            | ((buf[pos + 2] as u32) << 16))
            & 0x7f_ffff;
        pos += 3;
        if t < Q as u32 {
            a[ctr] = t as i32;
            ctr += 1;
        }
    }
    a
}

fn sample_in_ball(c_tilde: &[u8], tau: usize) -> Poly {
    let mut reader = Shake256::new(c_tilde);
    let mut buf = [0u8; 136];
    reader.read(&mut buf);
    let mut signs = 0u64;
    for i in 0..8 {
        signs |= (buf[i] as u64) << (8 * i);
    }
    let mut pos = 8usize;
    let mut c = [0i32; N];
    for i in (N - tau)..N {
        let j = loop {
            if pos >= buf.len() {
                reader.read(&mut buf);
                pos = 0;
            }
            let b = buf[pos] as usize;
            pos += 1;
            if b <= i {
                break b;
            }
        };
        c[i] = c[j];
        c[j] = if signs & 1 == 1 { -1 } else { 1 };
        signs >>= 1;
    }
    c
}

fn unpack_bits(input: &[u8], vals: &mut [u32; N], w: usize) {
    let mut acc = 0u64;
    let mut bits = 0usize;
    let mut o = 0usize;
    for v in vals.iter_mut() {
        while bits < w {
            acc |= (input[o] as u64) << bits;
            o += 1;
            bits += 8;
        }
        *v = (acc as u32) & ((1 << w) - 1);
        acc >>= w;
        bits -= w;
    }
}

fn unpack_poly(a: &mut Poly, input: &[u8], w: usize, centered: bool) {
    let mut vals = [0u32; N];
    unpack_bits(input, &mut vals, w);
    for i in 0..N {
        let v = vals[i] as i32;
        a[i] = if centered { GAMMA1 - v } else { v };
    }
}

fn pack_w1(out: &mut [u8], a: &Poly) {
    for (j, byte) in out.iter_mut().enumerate().take(N / 2) {
        let lo = a[2 * j] as u8 & 0x0f;
        let hi = a[2 * j + 1] as u8 & 0x0f;
        *byte = lo | (hi << 4);
    }
}

/// Validate the hint tail of a signature and decode each row's end offset.
fn parse_hint(h: &[u8], k: usize, omega: usize, ends: &mut [u8; MAX_K]) -> bool {
    if h.len() != omega + k {
        return false;
    }
    let mut prev = 0usize;
    for i in 0..k {
        let end = h[omega + i] as usize;
        if end < prev || end > omega {
            return false;
        }
        for j in prev..end {
            if j > prev && h[j] <= h[j - 1] {
                return false;
            }
        }
        ends[i] = end as u8;
        prev = end;
    }
    for &b in &h[prev..omega] {
        if b != 0 {
            return false;
        }
    }
    true
}

/// Structural hint validation for `Signature::from_bytes`.
#[inline(never)]
pub(crate) fn validate_hint(h: &[u8], k: usize, omega: usize) -> bool {
    let mut ends = [0u8; MAX_K];
    parse_hint(h, k, omega, &mut ends)
}

fn poly_chknorm(a: &Poly, bound: i32) -> bool {
    if bound > (Q - 1) / 8 {
        return false;
    }
    a.iter().all(|&c| c.abs() < bound)
}

/// Verify one ML-DSA signature. `#[inline(never)]` keeps the single shared
/// body out of both callers' inlining sites (the CLI calls 65 and 87).
#[inline(never)]
pub(crate) fn verify(p: &Params, pk: &[u8], msg: &[u8], sig: &[u8], ctx: &[u8]) -> bool {
    if ctx.len() > 255
        || pk.len() != 32 + p.k * 320
        || sig.len() != p.ctilde_bytes + p.l * 640 + p.omega + p.k
    {
        return false;
    }
    let h_off = sig.len() - (p.omega + p.k);
    let mut ends = [0u8; MAX_K];
    if !parse_hint(&sig[h_off..], p.k, p.omega, &mut ends) {
        return false;
    }

    let mut z_hat = [[0i32; N]; MAX_L];
    for i in 0..p.l {
        let mut z = [0i32; N];
        unpack_poly(&mut z, &sig[p.ctilde_bytes + i * 640..], 20, true);
        if !poly_chknorm(&z, GAMMA1 - p.beta) {
            return false;
        }
        poly_ntt(&mut z);
        z_hat[i] = z;
    }

    let mut rho = [0u8; 32];
    rho.copy_from_slice(&pk[..32]);

    let mut w = [[0i32; N]; MAX_K];
    for i in 0..p.k {
        for j in 0..p.l {
            let mut tmp = rej_ntt_poly(&rho, j as u8, i as u8);
            poly_pointwise(&mut tmp, &z_hat[j]);
            poly_add(&mut w[i], &tmp);
        }
        poly_reduce(&mut w[i]);
        poly_invntt(&mut w[i]);
    }

    let mut tr = [0u8; 64];
    shake256(pk, &mut tr);
    let mut hasher = Shake256::new(&[]);
    hasher.update(&tr);
    hasher.update(&[0u8, ctx.len() as u8]);
    hasher.update(ctx);
    hasher.update(msg);
    let mut mu = [0u8; 64];
    hasher.read(&mut mu);

    let c_tilde = &sig[..p.ctilde_bytes];
    let c = sample_in_ball(c_tilde, p.tau);
    let mut c_hat = c;
    poly_ntt(&mut c_hat);

    for i in 0..p.k {
        let mut t1 = [0i32; N];
        unpack_poly(&mut t1, &pk[32 + i * 320..], 10, false);
        for c in t1.iter_mut() {
            *c <<= D;
        }
        poly_ntt(&mut t1);
        let mut tmp = c_hat;
        poly_pointwise(&mut tmp, &t1);
        poly_invntt(&mut tmp);
        poly_sub(&mut w[i], &tmp);
        poly_reduce(&mut w[i]);
    }

    let mut w1_bytes = [0u8; MAX_K * N / 2];
    let mut hk = 0usize;
    for i in 0..p.k {
        let end = ends[i] as usize;
        let mut hpos = hk;
        let mut w1 = [0i32; N];
        for j in 0..N {
            let hinted = if hpos < end && sig[h_off + hpos] as usize == j {
                hpos += 1;
                1
            } else {
                0
            };
            w1[j] = use_hint(hinted, w[i][j]);
        }
        hk = end;
        pack_w1(&mut w1_bytes[i * (N / 2)..(i + 1) * (N / 2)], &w1);
    }

    let mut expected = [0u8; 64];
    let mut digest = Shake256::new(&mu);
    digest.update(&w1_bytes[..p.k * (N / 2)]);
    digest.read(&mut expected[..p.ctilde_bytes]);
    expected[..p.ctilde_bytes] == *c_tilde
}
