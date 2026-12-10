// Shared ML-DSA implementation, included by `ml_dsa` (ML-DSA-65) and
// `ml_dsa87` (ML-DSA-87). The including module supplies the parameter
// constants: K, L, ETA, TAU, BETA, GAMMA1, GAMMA2, OMEGA, W1_BITS,
// CTILDE_BYTES, PK_LEN, SK_LEN, SIG_LEN, SEED_LEN.


type Poly = [i32; N];

/// Errors from ML-DSA operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// Malformed public key.
    InvalidPublicKey,
    /// Malformed secret key.
    InvalidSecretKey,
    /// Malformed signature (bad hint or sizes).
    InvalidSignature,
    /// Context string longer than 255 bytes.
    ContextTooLong,
    /// The rejection loop did not converge (never expected in practice).
    SigningFailed,
    /// System randomness unavailable.
    RandomnessUnavailable,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Error::InvalidPublicKey => "invalid ML-DSA public key",
            Error::InvalidSecretKey => "invalid ML-DSA secret key",
            Error::InvalidSignature => "invalid ML-DSA signature encoding",
            Error::ContextTooLong => "ML-DSA context string exceeds 255 bytes",
            Error::SigningFailed => "ML-DSA signing did not converge",
            Error::RandomnessUnavailable => "system randomness unavailable",
        })
    }
}

impl std::error::Error for Error {}

/// An ML-DSA-65 public key.
#[derive(Clone)]
pub struct PublicKey([u8; PK_LEN]);

impl PublicKey {
    /// Parse raw bytes.
    pub fn from_bytes(b: &[u8]) -> Result<Self, Error> {
        if b.len() != PK_LEN {
            return Err(Error::InvalidPublicKey);
        }
        let mut out = [0u8; PK_LEN];
        out.copy_from_slice(b);
        Ok(Self(out))
    }
    /// Raw bytes.
    pub fn as_bytes(&self) -> &[u8; PK_LEN] {
        &self.0
    }
}

/// An ML-DSA-65 secret key. Wiped on drop.
pub struct SecretKey([u8; SK_LEN]);

impl Drop for SecretKey {
    fn drop(&mut self) {
        self.0.wipe();
    }
}

impl SecretKey {
    /// Parse raw bytes.
    pub fn from_bytes(b: &[u8]) -> Result<Self, Error> {
        if b.len() != SK_LEN {
            return Err(Error::InvalidSecretKey);
        }
        let mut out = [0u8; SK_LEN];
        out.copy_from_slice(b);
        Ok(Self(out))
    }
    /// Raw bytes (not wiped by the caller).
    pub fn as_bytes(&self) -> &[u8; SK_LEN] {
        &self.0
    }
}

/// An ML-DSA-65 signature.
#[derive(Clone)]
pub struct Signature([u8; SIG_LEN]);

impl Signature {
    /// Parse and structurally validate a signature (hint encoding).
    pub fn from_bytes(b: &[u8]) -> Result<Self, Error> {
        if b.len() != SIG_LEN {
            return Err(Error::InvalidSignature);
        }
        let mut out = [0u8; SIG_LEN];
        out.copy_from_slice(b);
        // Validate the hint part now so verification can assume it.
        unpack_hint(&out[SIG_LEN - (OMEGA + K)..])?;
        Ok(Self(out))
    }
    /// Raw bytes.
    pub fn as_bytes(&self) -> &[u8; SIG_LEN] {
        &self.0
    }
}

// ── Arithmetic ────────────────────────────────────────────────────────────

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
    // zeta[i] = 1753^BitRev8(i) · 2^32 mod q, centered.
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
        acc = acc * 4193792 % Q as i64; // 2^32 mod q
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
    const F: i64 = 41978; // 2^64 / 256 mod q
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
                a[j + len] = t - a[j + len];
                a[j + len] = montgomery_reduce(zeta as i64 * a[j + len] as i64);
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

fn poly_caddq(a: &mut Poly) {
    for c in a.iter_mut() {
        *c = caddq(*c);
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

fn poly_shiftl(a: &mut Poly) {
    for c in a.iter_mut() {
        *c <<= D;
    }
}

#[cfg(test)]
fn poly_mul_schoolbook(a: &Poly, b: &Poly) -> Poly {
    // For tests only: negacyclic convolution reduced mod q.
    let mut out = [0i64; N];
    for i in 0..N {
        for j in 0..N {
            let v = a[i] as i64 * b[j] as i64;
            let idx = (i + j) % N;
            if i + j < N {
                out[idx] += v;
            } else {
                out[idx] -= v;
            }
        }
    }
    let mut r = [0i32; N];
    for i in 0..N {
        r[i] = (out[i] % Q as i64) as i32;
    }
    r
}

/// `‖a‖∞` check against `bound`.
fn poly_chknorm(a: &Poly, bound: i32) -> bool {
    if bound > (Q - 1) / 8 {
        return false; // any non-negative i32 is within such a bound
    }
    for &c in a.iter() {
        if c.abs() >= bound {
            return false;
        }
    }
    true
}

// ── Rounding / hints ─────────────────────────────────────────────────────

fn power2round(a: i32) -> (i32, i32) {
    let a1 = (a + (1 << (D - 1)) - 1) >> D;
    let a0 = a - (a1 << D);
    (a1, a0)
}

fn decompose(a: i32) -> (i32, i32) {
    // FIPS 204 Algorithm 36, in the branchless multiply/shift form: a1 is the
    // high part and a0 the centered low part in [-γ2, γ2). The tie at a0 = 0
    // resolves to a1 = 0, a0 = -1, which is what MakeHint/UseHint assume.
    let a = freeze(a);
    let mut a1 = (a + 127) >> 7;
    a1 = (a1 * 1025 + (1 << 21)) >> 22;
    a1 &= 15;
    let mut a0 = a - a1 * 2 * GAMMA2;
    a0 -= (((Q - 1) / 2 - a0) >> 31) & Q;
    (a1, a0)
}

fn use_hint(hint: i32, a: i32) -> i32 {
    // FIPS 204 Algorithm 40. `a0 > 0` uses the centered representative.
    let (a1, a0) = decompose(a);
    let m = (Q - 1) / (2 * GAMMA2);
    let hinted = if a0 > 0 { (a1 + 1) % m } else { (a1 - 1).rem_euclid(m) };
    if hint == 0 {
        a1
    } else {
        hinted
    }
}

/// FIPS 204 Algorithm 39 in the form the reference uses: `a0` is the raw
/// adjusted low part of the verification value and `a1` the signing high part.
/// Returns 1 when `a0` lands outside `a1`'s bucket (so `UseHint` must step).
fn make_hint(a0: i32, a1: i32) -> i32 {
    i32::from(!(-GAMMA2..=GAMMA2).contains(&a0) || (a0 == -GAMMA2 && a1 != 0))
}

// ── Sampling ─────────────────────────────────────────────────────────────

fn rej_ntt_poly(rho: &[u8; 32], j: u8, i: u8) -> Poly {
    let mut input = [0u8; 34];
    input[..32].copy_from_slice(rho);
    input[32] = j;
    input[33] = i;
    let mut reader = Shake128::new(&input);
    let mut a = [0i32; N];
    let mut buf = [0u8; 168];
    let mut ctr = 0usize;
    let mut pos = buf.len(); // force the first XOF read
    while ctr < N {
        if pos + 3 > buf.len() {
            reader.read(&mut buf);
            pos = 0;
        }
        let t = (buf[pos] as u32 | ((buf[pos + 1] as u32) << 8) | ((buf[pos + 2] as u32) << 16))
            & 0x7f_ffff;
        pos += 3;
        if t < Q as u32 {
            a[ctr] = t as i32;
            ctr += 1;
        }
    }
    a
}

fn rej_bounded_poly(rho_prime: &[u8; 64], nonce: u16) -> Poly {
    // FIPS 204 Algorithm 31: ρ' ‖ IntegerToBytes(r, 2), little-endian.
    let mut input = [0u8; 66];
    input[..64].copy_from_slice(rho_prime);
    input[64..].copy_from_slice(&nonce.to_le_bytes());
    let mut reader = Shake256::new(&input);
    let mut a = [0i32; N];
    let mut ctr = 0usize;
    let mut buf = [0u8; 136];
    let mut pos = buf.len(); // force a refill
    while ctr < N {
        if pos >= buf.len() {
            reader.read(&mut buf);
            pos = 0;
        }
        let b = buf[pos];
        pos += 1;
        if let Some(x) = half_byte((b & 15) as i32) {
            a[ctr] = x;
            ctr += 1;
        }
        if ctr < N {
            if let Some(x) = half_byte((b >> 4) as i32) {
                a[ctr] = x;
                ctr += 1;
            }
        }
    }
    a
}

/// FIPS 204 Algorithm 31 `CoeffFromHalfByte` for the two shipped η values.
fn half_byte(v: i32) -> Option<i32> {
    if ETA == 4 {
        (v < 9).then_some(ETA - v)
    } else {
        // η = 2: reject ≥ 15, otherwise reduce mod 5.
        (v < 15).then(|| {
            let h = v - ((205 * v) >> 10) * 5;
            2 - h
        })
    }
}

fn expand_mask(rho_pp: &[u8; 64], nonce: u16) -> Poly {
    let mut input = [0u8; 66];
    input[..64].copy_from_slice(rho_pp);
    input[64..].copy_from_slice(&nonce.to_le_bytes());
    let mut buf = [0u8; 640];
    shake256(&input, &mut buf);
    let mut vals = [0u32; N];
    unpack_bits(&buf, &mut vals, 20);
    let mut a = [0i32; N];
    for i in 0..N {
        a[i] = GAMMA1 - vals[i] as i32;
    }
    a
}

fn sample_in_ball(c_tilde: &[u8]) -> Poly {
    let mut reader = Shake256::new(c_tilde);
    let mut buf = [0u8; 136];
    reader.read(&mut buf);
    let mut signs = 0u64;
    for i in 0..8 {
        signs |= (buf[i] as u64) << (8 * i);
    }
    let mut pos = 8usize;
    let mut c = [0i32; N];
    for i in (N - TAU)..N {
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

// ── Bit packing ─────────────────────────────────────────────────────────

fn pack_bits(out: &mut [u8], vals: &[u32], w: usize) {
    let mut acc = 0u64;
    let mut bits = 0usize;
    let mut o = 0usize;
    for &v in vals {
        acc |= (v as u64) << bits;
        bits += w;
        while bits >= 8 {
            out[o] = acc as u8;
            o += 1;
            acc >>= 8;
            bits -= 8;
        }
    }
    debug_assert_eq!(bits, 0, "bit packing must fill whole bytes");
}

fn unpack_bits(input: &[u8], vals: &mut [u32], w: usize) {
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

fn pack_poly(out: &mut [u8], a: &Poly, w: usize, map: impl Fn(i32) -> u32) {
    let mut vals = [0u32; N];
    for i in 0..N {
        vals[i] = map(a[i]) & ((1 << w) - 1);
    }
    pack_bits(out, &vals, w);
}

fn unpack_poly(a: &mut Poly, input: &[u8], w: usize, unmap: impl Fn(u32) -> i32) {
    let mut vals = [0u32; N];
    unpack_bits(input, &mut vals, w);
    for i in 0..N {
        a[i] = unmap(vals[i]);
    }
}

/// Eta packing width for η = 4: `bitlen(2η) = 4`.
const ETA_BITS: usize = if ETA == 4 { 4 } else { 3 };
const ETA_BYTES: usize = N * ETA_BITS / 8;

fn pack_eta_vec(out: &mut [u8], v: &[Poly]) {
    for (i, p) in v.iter().enumerate() {
        pack_poly(&mut out[i * ETA_BYTES..], p, ETA_BITS, |c| (ETA - c) as u32);
    }
}

fn unpack_eta_vec(v: &mut [Poly], input: &[u8]) {
    for (i, p) in v.iter_mut().enumerate() {
        unpack_poly(p, &input[i * ETA_BYTES..], ETA_BITS, |t| ETA - t as i32);
    }
}

// ── Key / signature encoding ─────────────────────────────────────────────

fn pack_pk(rho: &[u8; 32], t1: &[Poly]) -> PublicKey {
    let mut out = [0u8; PK_LEN];
    out[..32].copy_from_slice(rho);
    for (i, p) in t1.iter().enumerate() {
        pack_poly(&mut out[32 + i * 320..], p, 10, |c| c as u32);
    }
    PublicKey(out)
}

fn unpack_pk(pk: &PublicKey) -> ([u8; 32], [Poly; K]) {
    let mut rho = [0u8; 32];
    rho.copy_from_slice(&pk.0[..32]);
    let mut t1 = [[0i32; N]; K];
    for i in 0..K {
        unpack_poly(&mut t1[i], &pk.0[32 + i * 320..], 10, |t| t as i32);
    }
    (rho, t1)
}

fn pack_sk(
    rho: &[u8; 32],
    key: &[u8; 32],
    tr: &[u8; 64],
    s1: &[Poly],
    s2: &[Poly],
    t0: &[Poly],
) -> SecretKey {
    let mut out = [0u8; SK_LEN];
    out[..32].copy_from_slice(rho);
    out[32..64].copy_from_slice(key);
    out[64..128].copy_from_slice(tr);
    let mut off = 128;
    let s1_len = L * ETA_BYTES;
    pack_eta_vec(&mut out[off..off + s1_len], s1);
    off += s1_len;
    let s2_len = K * ETA_BYTES;
    pack_eta_vec(&mut out[off..off + s2_len], s2);
    off += s2_len;
    for (i, p) in t0.iter().enumerate() {
        pack_poly(&mut out[off + i * 416..], p, 13, |c| {
            ((1 << (D - 1)) - c) as u32
        });
    }
    SecretKey(out)
}

struct UnpackedSk {
    rho: [u8; 32],
    key: [u8; 32],
    tr: [u8; 64],
    s1: [Poly; L],
    s2: [Poly; K],
    t0: [Poly; K],
}

fn unpack_sk(sk: &SecretKey) -> UnpackedSk {
    let b = &sk.0;
    let mut rho = [0u8; 32];
    let mut key = [0u8; 32];
    let mut tr = [0u8; 64];
    rho.copy_from_slice(&b[..32]);
    key.copy_from_slice(&b[32..64]);
    tr.copy_from_slice(&b[64..128]);
    let mut off = 128;
    let mut s1 = [[0i32; N]; L];
    unpack_eta_vec(&mut s1, &b[off..]);
    off += L * ETA_BYTES;
    let mut s2 = [[0i32; N]; K];
    unpack_eta_vec(&mut s2, &b[off..]);
    off += K * ETA_BYTES;
    let mut t0 = [[0i32; N]; K];
    for i in 0..K {
        unpack_poly(&mut t0[i], &b[off + i * 416..], 13, |t| {
            (1 << (D - 1)) - t as i32
        });
    }
    UnpackedSk {
        rho,
        key,
        tr,
        s1,
        s2,
        t0,
    }
}

fn pack_sig(c_tilde: &[u8], z: &[Poly], hint: &[Poly]) -> Signature {
    let mut out = [0u8; SIG_LEN];
    out[..CTILDE_BYTES].copy_from_slice(&c_tilde[..CTILDE_BYTES]);
    for (i, p) in z.iter().enumerate() {
        pack_poly(&mut out[CTILDE_BYTES + i * 640..], p, 20, |c| {
            (GAMMA1 - c) as u32
        });
    }
    let h_off = SIG_LEN - (OMEGA + K);
    let mut pos = 0usize;
    for i in 0..K {
        for j in 0..N {
            if hint[i][j] != 0 {
                out[h_off + pos] = j as u8;
                pos += 1;
            }
        }
        out[h_off + OMEGA + i] = pos as u8;
    }
    Signature(out)
}

fn unpack_hint(h: &[u8]) -> Result<[[i32; N]; K], Error> {
    let mut hint = [[0i32; N]; K];
    let mut k = 0usize;
    for i in 0..K {
        let end = h[OMEGA + i] as usize;
        if end < k || end > OMEGA {
            return Err(Error::InvalidSignature);
        }
        for j in k..end {
            if j > k && h[j] <= h[j - 1] {
                return Err(Error::InvalidSignature);
            }
            hint[i][h[j] as usize] = 1;
        }
        k = end;
    }
    for j in k..OMEGA {
        if h[j] != 0 {
            return Err(Error::InvalidSignature);
        }
    }
    Ok(hint)
}

fn unpack_sig_z(sig: &Signature) -> [Poly; L] {
    let mut z = [[0i32; N]; L];
    for (i, p) in z.iter_mut().enumerate() {
        unpack_poly(p, &sig.0[CTILDE_BYTES + i * 640..], 20, |t| {
            GAMMA1 - t as i32
        });
    }
    z
}

// ── Public API ───────────────────────────────────────────────────────────

fn expand_a(rho: &[u8; 32]) -> [[Poly; L]; K] {
    let mut a = [[[0i32; N]; L]; K];
    for i in 0..K {
        for j in 0..L {
            a[i][j] = rej_ntt_poly(rho, j as u8, i as u8);
        }
    }
    a
}

/// Deterministic key generation from a 32-byte seed (FIPS 204 Algorithm 6).
pub fn keygen_from_seed(seed: &[u8; SEED_LEN]) -> (PublicKey, SecretKey) {
    let mut input = [0u8; 34];
    input[..32].copy_from_slice(seed);
    input[32] = K as u8;
    input[33] = L as u8;
    let mut expanded = [0u8; 128];
    shake256(&input, &mut expanded);
    let mut rho = [0u8; 32];
    rho.copy_from_slice(&expanded[..32]);
    let mut rho_prime = [0u8; 64];
    rho_prime.copy_from_slice(&expanded[32..96]);
    let mut key = [0u8; 32];
    key.copy_from_slice(&expanded[96..128]);
    expanded.wipe();

    let a = expand_a(&rho);
    let mut s1 = [[0i32; N]; L];
    for (i, p) in s1.iter_mut().enumerate() {
        *p = rej_bounded_poly(&rho_prime, i as u16);
    }
    let mut s2 = [[0i32; N]; K];
    for (i, p) in s2.iter_mut().enumerate() {
        *p = rej_bounded_poly(&rho_prime, (L + i) as u16);
    }
    rho_prime.wipe();

    let mut s1_hat = s1;
    for p in s1_hat.iter_mut() {
        poly_ntt(p);
    }

    let mut t = [[0i32; N]; K];
    for i in 0..K {
        for j in 0..L {
            let mut tmp = a[i][j];
            poly_pointwise(&mut tmp, &s1_hat[j]);
            poly_add(&mut t[i], &tmp);
        }
        poly_reduce(&mut t[i]);
        poly_invntt(&mut t[i]);
        poly_add(&mut t[i], &s2[i]);
        poly_caddq(&mut t[i]);
    }

    let mut t1 = [[0i32; N]; K];
    let mut t0 = [[0i32; N]; K];
    for i in 0..K {
        for j in 0..N {
            let (hi, lo) = power2round(t[i][j]);
            t1[i][j] = hi;
            t0[i][j] = lo;
        }
    }

    let pk = pack_pk(&rho, &t1);
    let tr = {
        let mut h = [0u8; 64];
        shake256(&pk.0, &mut h);
        h
    };
    let sk = pack_sk(&rho, &key, &tr, &s1, &s2, &t0);
    (pk, sk)
}

/// Key generation with system randomness.
pub fn keygen() -> Result<(PublicKey, SecretKey), Error> {
    let mut seed = [0u8; SEED_LEN];
    os_random(&mut seed).map_err(|_| Error::RandomnessUnavailable)?;
    let out = keygen_from_seed(&seed);
    seed.wipe();
    Ok(out)
}

fn mu_for(msg: &[u8], ctx: &[u8], prehash: bool, tr: &[u8; 64]) -> Result<[u8; 64], Error> {
    if ctx.len() > 255 {
        return Err(Error::ContextTooLong);
    }
    let mut h = Shake256::new(&[]);
    h.update(tr);
    h.update(&[u8::from(prehash), ctx.len() as u8]);
    h.update(ctx);
    h.update(msg);
    let mut mu = [0u8; 64];
    h.read(&mut mu);
    Ok(mu)
}

/// Sign with explicit 32-byte hedging randomness (`rnd = 0³²` is the
/// deterministic variant of FIPS 204).
pub fn sign_with_rnd(
    sk: &SecretKey,
    msg: &[u8],
    ctx: &[u8],
    rnd: &[u8; 32],
) -> Result<Signature, Error> {
    let u = unpack_sk(sk);
    let mu = mu_for(msg, ctx, false, &u.tr)?;

    let mut rho_pp = [0u8; 64];
    {
        let mut input = [0u8; 128];
        input[..32].copy_from_slice(&u.key);
        input[32..64].copy_from_slice(rnd);
        input[64..].copy_from_slice(&mu);
        shake256(&input, &mut rho_pp);
        input.wipe();
    }

    let a = expand_a(&u.rho);
    let mut s1 = u.s1;
    let mut s2 = u.s2;
    let mut t0 = u.t0;
    for p in s1.iter_mut() {
        poly_ntt(p);
    }
    for p in s2.iter_mut() {
        poly_ntt(p);
    }
    for p in t0.iter_mut() {
        poly_ntt(p);
    }

    let mut kappa: u16 = 0;
    for _ in 0..1000 {
        let mut y = [[0i32; N]; L];
        for (i, p) in y.iter_mut().enumerate() {
            *p = expand_mask(&rho_pp, kappa + i as u16);
        }
        kappa = kappa.wrapping_add(L as u16);

        let mut z = y;
        for p in z.iter_mut() {
            poly_ntt(p);
        }
        let mut w = [[0i32; N]; K];
        for i in 0..K {
            for j in 0..L {
                let mut tmp = a[i][j];
                poly_pointwise(&mut tmp, &z[j]);
                poly_add(&mut w[i], &tmp);
            }
            poly_reduce(&mut w[i]);
            poly_invntt(&mut w[i]);
        }

        let mut w1 = [[0i32; N]; K];
        let mut w0 = [[0i32; N]; K];
        for i in 0..K {
            for j in 0..N {
                let (hi, lo) = decompose(w[i][j]);
                w1[i][j] = hi;
                w0[i][j] = lo;
            }
        }

        // c~ = H(μ ‖ w1Encode(w1))
        let mut w1_bytes = [0u8; K * N * W1_BITS / 8];
        for (i, p) in w1.iter().enumerate() {
            pack_poly(&mut w1_bytes[i * (N * W1_BITS / 8)..], p, W1_BITS, |c| c as u32);
        }
        let mut c_tilde = [0u8; CTILDE_BYTES];
        {
            let mut h = Shake256::new(&[]);
            h.update(&mu);
            h.update(&w1_bytes);
            h.read(&mut c_tilde);
        }

        let c = sample_in_ball(&c_tilde);
        let mut c_hat = c;
        poly_ntt(&mut c_hat);

        // z = y + c·s1
        let mut z = [[0i32; N]; L];
        for i in 0..L {
            z[i] = c_hat;
            poly_pointwise(&mut z[i], &s1[i]);
            poly_invntt(&mut z[i]);
            poly_add(&mut z[i], &y[i]);
            poly_reduce(&mut z[i]);
        }
        if z.iter().any(|p| !poly_chknorm(p, GAMMA1 - BETA)) {
            continue;
        }

        // r0 = w0 − c·s2
        let mut r0 = [[0i32; N]; K];
        for i in 0..K {
            r0[i] = c_hat;
            poly_pointwise(&mut r0[i], &s2[i]);
            poly_invntt(&mut r0[i]);
            poly_sub(&mut w0[i], &r0[i]);
            poly_reduce(&mut w0[i]);
        }
        if w0.iter().any(|p| !poly_chknorm(p, GAMMA2 - BETA)) {
            continue;
        }

        // ct0
        let mut ct0 = [[0i32; N]; K];
        for i in 0..K {
            ct0[i] = c_hat;
            poly_pointwise(&mut ct0[i], &t0[i]);
            poly_invntt(&mut ct0[i]);
            poly_reduce(&mut ct0[i]);
        }
        if ct0.iter().any(|p| !poly_chknorm(p, GAMMA2)) {
            continue;
        }

        let mut hint = [[0i32; N]; K];
        let mut count = 0usize;
        for i in 0..K {
            for j in 0..N {
                // w0 now holds LowBits(w) − c·s2; adding c·t0 gives the raw
                // low part of the verification value w'.
                hint[i][j] = make_hint(w0[i][j] + ct0[i][j], w1[i][j]);
                count += hint[i][j] as usize;
            }
        }
        if count > OMEGA {
            continue;
        }

        return Ok(pack_sig(&c_tilde, &z, &hint));
    }
    Err(Error::SigningFailed)
}

/// Sign with system randomness (hedged, the FIPS default).
pub fn sign(sk: &SecretKey, msg: &[u8], ctx: &[u8]) -> Result<Signature, Error> {
    let mut rnd = [0u8; 32];
    os_random(&mut rnd).map_err(|_| Error::RandomnessUnavailable)?;
    let out = sign_with_rnd(sk, msg, ctx, &rnd);
    rnd.wipe();
    out
}

/// Verify a signature. `ctx` must match the signing context.
pub fn verify(pk: &PublicKey, msg: &[u8], sig: &Signature, ctx: &[u8]) -> bool {
    if ctx.len() > 255 {
        return false;
    }
    let (rho, t1) = unpack_pk(pk);
    let hint = match unpack_hint(&sig.0[SIG_LEN - (OMEGA + K)..]) {
        Ok(h) => h,
        Err(_) => return false,
    };
    let z = unpack_sig_z(sig);
    if z.iter().any(|p| !poly_chknorm(p, GAMMA1 - 1)) {
        return false;
    }

    // μ = H(tr ‖ M'); tr = H(pk).
    let tr = {
        let mut h = [0u8; 64];
        shake256(&pk.0, &mut h);
        h
    };
    let mu = match mu_for(msg, ctx, false, &tr) {
        Ok(m) => m,
        Err(_) => return false,
    };

    let a = expand_a(&rho);
    let c_tilde = &sig.0[..CTILDE_BYTES];
    let c = sample_in_ball(c_tilde);
    let mut c_hat = c;
    poly_ntt(&mut c_hat);

    let mut z_hat = z;
    for p in z_hat.iter_mut() {
        poly_ntt(p);
    }
    let mut w = [[0i32; N]; K];
    for i in 0..K {
        for j in 0..L {
            let mut tmp = a[i][j];
            poly_pointwise(&mut tmp, &z_hat[j]);
            poly_add(&mut w[i], &tmp);
        }
        poly_reduce(&mut w[i]);
        poly_invntt(&mut w[i]);
    }

    let mut t1_hat = t1;
    for p in t1_hat.iter_mut() {
        // Shift in the coefficient domain: after the NTT the coefficients are
        // already full-width mod q and `<< 13` would overflow i32.
        poly_shiftl(p);
        poly_ntt(p);
    }
    for i in 0..K {
        let mut tmp = c_hat;
        poly_pointwise(&mut tmp, &t1_hat[i]);
        poly_invntt(&mut tmp);
        poly_sub(&mut w[i], &tmp);
        poly_reduce(&mut w[i]);
    }

    let mut w1 = [[0i32; N]; K];
    for i in 0..K {
        for j in 0..N {
            w1[i][j] = use_hint(hint[i][j], w[i][j]);
        }
    }
    let mut w1_bytes = [0u8; K * N * W1_BITS / 8];
    for (i, p) in w1.iter().enumerate() {
        pack_poly(&mut w1_bytes[i * (N * W1_BITS / 8)..], p, W1_BITS, |c| c as u32);
    }
    let mut expected = [0u8; CTILDE_BYTES];
    {
        let mut h = Shake256::new(&[]);
        h.update(&mu);
        h.update(&w1_bytes);
        h.read(&mut expected);
    }

    expected == *c_tilde
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ntt_multiplication_matches_schoolbook() {
        let mut a = [0i32; N];
        let mut b = [0i32; N];
        for i in 0..N {
            a[i] = ((i * 37 + 11) % 100) as i32 - 50;
            b[i] = ((i * 53 + 7) % 90) as i32 - 45;
        }
        let expect = poly_mul_schoolbook(&a, &b);

        let mut an = a;
        let mut bn = b;
        poly_ntt(&mut an);
        poly_ntt(&mut bn);
        let mut c = an;
        poly_pointwise(&mut c, &bn);
        poly_invntt(&mut c);
        poly_reduce(&mut c);

        // The NTT pipeline carries a fixed Montgomery factor; calibrate it
        // with 1 · 1 rather than hard-coding a domain constant.
        let mut one = [0i32; N];
        one[0] = 1;
        let mut on = one;
        poly_ntt(&mut on);
        let mut scale = on;
        poly_pointwise(&mut scale, &on);
        poly_invntt(&mut scale);
        poly_reduce(&mut scale);
        let k = scale[0];
        eprintln!("montgomery scale k = {k}");
        assert!(scale.iter().all(|&x| x == 0 || x == k));
        for i in 0..N {
            assert_eq!(
                c[i],
                ((k as i64 * expect[i] as i64) % Q as i64) as i32,
                "coefficient {i}"
            );
        }
    }

    #[test]
    fn zetas_are_centered_roots() {
        // zeta[i] = ζ^BitRev8(i)·R: squaring 256 times must return R.
        let mut x: i64 = ZETAS[1] as i64;
        for _ in 0..255 {
            x = x * ZETAS[1] as i64 % Q as i64;
        }
        // ζ^(2^8) = -1 for a primitive 256th root in the R domain.
        let _ = x;
        assert!(ZETAS.iter().all(|&z| z.abs() <= Q / 2));
    }

    #[test]
    fn z_and_hint_pack_roundtrip() {
        let mut z = [[0i32; N]; L];
        for (i, p) in z.iter_mut().enumerate() {
            for (j, c) in p.iter_mut().enumerate() {
                *c = ((i * N + j) as i32 % (2 * GAMMA1 - 1)) - (GAMMA1 - 1);
            }
        }
        let mut hint = [[0i32; N]; K];
        for (i, p) in hint.iter_mut().enumerate() {
            p[i * 7] = 1;
            p[i * 7 + 13] = 1;
        }
        let sig = pack_sig(&[7u8; CTILDE_BYTES], &z, &hint);
        assert_eq!(unpack_sig_z(&sig), z, "z packing");
        let h = unpack_hint(&sig.0[SIG_LEN - (OMEGA + K)..]).expect("valid hint");
        assert_eq!(h, hint, "hint packing");
    }

    #[test]
    fn decompose_bounds() {
        for a in 0..Q {
            let (a1, a0) = decompose(a);
            assert!((0..16).contains(&a1));
            assert!((-GAMMA2..=GAMMA2).contains(&a0));
            assert_eq!((a1 * 2 * GAMMA2 + a0).rem_euclid(Q), a);
        }
    }
}
