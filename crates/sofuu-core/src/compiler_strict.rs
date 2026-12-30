// compiler_strict.rs — C5 build manifest + the shared SHA-256 for `sofuu compile`.
//
// The static gate itself (C2/C3) is NOT re-implemented here: `lint_cmd` already
// owns the one capability scanner and the one budget/secret rule set, and
// `rt::policy::evaluate` is the one policy decision engine (the same one
// `sofuu policy check` uses). `sofuu compile --strict` calls
// `lint_cmd::audit_source`, so the compiler and `sofuu lint` can never drift.
//
// This module only owns what the compiler adds on top of that: the deterministic
// `CompileManifest` embedded in the payload, its budget block, and a
// dependency-free SHA-256 (the release binary must not grow a hashing crate).

use serde_json::{json, Value};

/// A capability requirement discovered in the bundle, in policy-op form.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Capability {
    pub op: String,
    pub target: String,
}

/// One static-gate finding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Issue {
    /// Stable code, e.g. `LINT_FETCH_TIMEOUT` / `E_STRICT_SECRET`.
    pub code: String,
    /// 1-based line in the bundled source (1 when the finding is file-wide).
    pub line: usize,
    pub message: String,
    /// `true` blocks a strict build; `false` is recorded in the manifest and
    /// printed, but does not stop the compile.
    pub fatal: bool,
}

/// The whole result of the static gate over one bundle.
#[derive(Clone, Debug, Default)]
pub struct Audit {
    pub caps: Vec<Capability>,
    pub issues: Vec<Issue>,
}

impl Audit {
    pub fn fatal(&self) -> impl Iterator<Item = &Issue> {
        self.issues.iter().filter(|i| i.fatal)
    }

    pub fn blocking(&self) -> Option<&Issue> {
        self.fatal().next()
    }

    /// Capability set as manifest JSON: `[{"op": "...", "target": "..."}]`.
    pub fn caps_json(&self) -> Value {
        Value::Array(
            self.caps
                .iter()
                .map(|c| json!({ "op": c.op, "target": c.target }))
                .collect(),
        )
    }

    /// Findings as manifest JSON, so `inspect-binary` shows what the gate saw
    /// without re-scanning (and without executing anything).
    pub fn issues_json(&self) -> Value {
        Value::Array(
            self.issues
                .iter()
                .map(|i| {
                    json!({
                        "code": i.code,
                        "line": i.line,
                        "fatal": i.fatal,
                        "message": i.message,
                    })
                })
                .collect(),
        )
    }

    /// Recover the findings a previous manifest recorded (recompiles).
    pub fn issues_from_json(value: &Value) -> Vec<Issue> {
        value
            .as_array()
            .map(|items| {
                items
                    .iter()
                    .filter_map(|i| {
                        Some(Issue {
                            code: i.get("code")?.as_str()?.to_string(),
                            line: i.get("line").and_then(|v| v.as_u64()).unwrap_or(1) as usize,
                            message: i.get("message")?.as_str()?.to_string(),
                            fatal: i.get("fatal").and_then(|v| v.as_bool()).unwrap_or(false),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default()
    }
}

/// Ceilings a policy document may declare under `"budget"`. Absent fields mean
/// "the runtime's own governor decides", which is recorded as `null` — never
/// invented here, because a fabricated number in a manifest is worse than an
/// honest absence.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Budget {
    pub max_steps: Option<u64>,
    pub max_wall_ms: Option<u64>,
    pub heap_limit_mb: Option<u64>,
    pub max_workers: Option<u64>,
}

impl Budget {
    pub fn from_policy(doc: &Value) -> Result<Self, String> {
        let Some(b) = doc.get("budget") else {
            return Ok(Self::default());
        };
        let obj = b
            .as_object()
            .ok_or_else(|| "policy.budget must be an object".to_string())?;
        let num = |key: &str| -> Result<Option<u64>, String> {
            match obj.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(v) => match v.as_u64() {
                    Some(n) if n > 0 => Ok(Some(n)),
                    _ => Err(format!("policy.budget.{key} must be a positive integer")),
                },
            }
        };
        Ok(Self {
            max_steps: num("maxSteps")?,
            max_wall_ms: num("maxWallMs")?,
            heap_limit_mb: num("heapLimitMb")?,
            max_workers: num("maxWorkers")?,
        })
    }

    pub fn to_json(&self) -> Value {
        json!({
            "maxSteps": self.max_steps,
            "maxWallMs": self.max_wall_ms,
            "heapLimitMb": self.heap_limit_mb,
            "maxWorkers": self.max_workers,
        })
    }
}

/// What the compiler knows when it writes the manifest.
pub struct ManifestSpec<'a> {
    pub profile: &'a str,
    /// `strict`, `relaxed`, or `dev-unverified`.
    pub mode: &'a str,
    pub entry: &'a str,
    pub transpiler: Option<&'a Value>,
    /// SHA-256 of the bundled source the bytecode was compiled from. `None`
    /// when the artifact was recompiled from an earlier payload and the
    /// source is no longer on hand.
    pub source_sha256: Option<&'a str>,
    /// SHA-256 of the bytecode bytes as stored in the payload.
    pub bytecode_sha256: &'a str,
    pub bytecode_raw: u64,
    pub bytecode_stored: u64,
    pub gzipped: bool,
    /// SHA-256 of the policy document that permitted the surface.
    pub policy_sha256: Option<&'a str>,
    /// `(sha256, dimension, embedding space)` of an embedded brain.
    pub brain: Option<(&'a str, u64, &'a str)>,
    pub budget: &'a Budget,
    pub audit: &'a Audit,
    /// The gate required the emitted artifact's boot probe (C6). Recorded
    /// because an offline inspector cannot re-run it, and "the build required
    /// a probe" is the honest, checkable half of that contract.
    pub boot_probe_required: bool,
}

pub const MANIFEST_SCHEMA: &str = "sofuu.build/1";

/// The canonical manifest bytes. Key order is stable because `serde_json`
/// without `preserve_order` sorts object keys; no timestamp is recorded, so
/// recompiling the same inputs produces the same bytes and the same artifact
/// hash.
pub fn build_manifest(spec: &ManifestSpec<'_>) -> Vec<u8> {
    let brain = match spec.brain {
        Some((sha, dim, space)) => json!({ "sha256": sha, "dim": dim, "space": space }),
        None => Value::Null,
    };
    let doc = json!({
        "schema": MANIFEST_SCHEMA,
        "compiler": {
            "version": env!("CARGO_PKG_VERSION"),
            "target": format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS),
        },
        "profile": spec.profile,
        "mode": spec.mode,
        "entry": spec.entry,
        "transpiler": spec.transpiler.cloned().unwrap_or_else(|| json!({"provider": "builtin"})),
        "sourceSha256": spec.source_sha256,
        "bytecode": {
            "sha256": spec.bytecode_sha256,
            "rawBytes": spec.bytecode_raw,
            "storedBytes": spec.bytecode_stored,
            "gzipped": spec.gzipped,
        },
        "policySha256": spec.policy_sha256,
        "brain": brain,
        "capabilities": spec.audit.caps_json(),
        "budget": spec.budget.to_json(),
        "bootProbeRequired": spec.boot_probe_required,
        "issues": spec.audit.issues_json(),
    });
    serde_json::to_vec(&doc).unwrap_or_else(|_| b"{}".to_vec())
}

/// Parse a manifest back out of a payload. `None` when it is not ours.
pub fn parse_manifest(bytes: &[u8]) -> Option<Value> {
    let doc: Value = serde_json::from_slice(bytes).ok()?;
    if doc.get("schema")?.as_str()? == MANIFEST_SCHEMA {
        Some(doc)
    } else {
        None
    }
}

// ── SHA-256 (FIPS 180-4), dependency-free ───────────────────────────

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub fn sha256_hex(input: &[u8]) -> String {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (input.len() as u64) * 8;
    let mut msg = Vec::with_capacity(input.len() + 72);
    msg.extend_from_slice(input);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for block in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = String::with_capacity(64);
    for word in h {
        out.push_str(&format!("{word:08x}"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_known_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn a_manifest_is_byte_stable_and_parses_back() {
        let audit = Audit {
            caps: vec![Capability {
                op: "net.fetch".into(),
                target: "api.example.com".into(),
            }],
            issues: vec![Issue {
                code: "LINT_SYNC_IO_HOT_PATH".into(),
                line: 1,
                message: "line 1".into(),
                fatal: false,
            }],
        };
        let budget = Budget {
            max_wall_ms: Some(5_000),
            ..Default::default()
        };
        let spec = || ManifestSpec {
            transpiler: None,
            profile: "lean",
            mode: "strict",
            entry: "agent.js",
            source_sha256: Some("aa"),
            bytecode_sha256: "bb",
            bytecode_raw: 100,
            bytecode_stored: 60,
            gzipped: true,
            policy_sha256: Some("cc"),
            brain: Some(("dd", 1024, "hash-v1")),
            budget: &budget,
            audit: &audit,
            boot_probe_required: true,
        };
        let one = build_manifest(&spec());
        let two = build_manifest(&spec());
        assert_eq!(one, two, "no timestamp: same inputs, same bytes");

        let doc = parse_manifest(&one).expect("roundtrip");
        assert_eq!(doc["schema"], MANIFEST_SCHEMA);
        assert_eq!(doc["capabilities"][0]["op"], "net.fetch");
        assert_eq!(doc["budget"]["maxWallMs"], 5_000);
        assert_eq!(doc["bytecode"]["gzipped"], true);
        assert!(doc["budget"]["heapLimitMb"].is_null());
        assert_eq!(doc["issues"][0]["message"], "line 1");
    }

    #[test]
    fn findings_roundtrip_through_a_manifest() {
        let audit = Audit {
            caps: Vec::new(),
            issues: vec![Issue {
                code: "LINT_FETCH_TIMEOUT".into(),
                line: 3,
                message: "fetch() has no timeout".into(),
                fatal: true,
            }],
        };
        assert_eq!(Audit::issues_from_json(&audit.issues_json()), audit.issues);
    }

    #[test]
    fn a_foreign_blob_is_not_a_manifest() {
        assert!(parse_manifest(br#"{"schema":"other/1"}"#).is_none());
        assert!(parse_manifest(b"not json").is_none());
    }

    #[test]
    fn budget_defaults_are_absent_not_invented() {
        let b = Budget::from_policy(&json!({"net": []})).unwrap();
        assert_eq!(b, Budget::default());
    }

    #[test]
    fn a_non_positive_budget_ceiling_is_an_error() {
        let e = Budget::from_policy(&json!({"budget": {"maxSteps": 0}})).unwrap_err();
        assert!(e.contains("maxSteps"), "{e}");
    }

    #[test]
    fn a_declared_budget_roundtrips() {
        let b = Budget::from_policy(&json!({
            "budget": {"maxSteps": 8, "maxWallMs": 900, "heapLimitMb": 64, "maxWorkers": 2}
        }))
        .unwrap();
        assert_eq!(b.max_steps, Some(8));
        assert_eq!(b.max_workers, Some(2));
    }
}
