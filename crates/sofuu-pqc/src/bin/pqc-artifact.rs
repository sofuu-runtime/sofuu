//! Sign and verify the release envelope with ring and AWS-LC.
//! Deterministic fixture signing requires the experimental Rust feature.

use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::ExitCode;

use aws_lc_rs::signature::{
    KeyPair as _, PqdsaKeyPair, PqdsaSigningAlgorithm, PqdsaVerificationAlgorithm,
    UnparsedPublicKey as PqdsaPublicKey, ML_DSA_65, ML_DSA_65_SIGNING, ML_DSA_87,
    ML_DSA_87_SIGNING,
};
use ring::signature::{Ed25519KeyPair, KeyPair, UnparsedPublicKey, ED25519};

struct Format {
    signing: &'static PqdsaSigningAlgorithm,
    verification: &'static PqdsaVerificationAlgorithm,
    manifest_domain: &'static [u8],
    signature_domain: &'static [u8],
}

impl Format {
    fn parse(params: &str) -> Result<Self, String> {
        match params {
            "65" => Ok(Self {
                signing: &ML_DSA_65_SIGNING,
                verification: &ML_DSA_65,
                manifest_domain: b"sofuu-artifact-manifest-v1",
                signature_domain: b"sofuu-dual-sig-v1",
            }),
            "87" => Ok(Self {
                signing: &ML_DSA_87_SIGNING,
                verification: &ML_DSA_87,
                manifest_domain: b"sofuu-artifact-manifest87-v1",
                signature_domain: b"sofuu-dual-sig-v1-ml87",
            }),
            _ => Err("--params must be 65 or 87".into()),
        }
    }

    fn keys(&self, seed: &[u8; 64]) -> Result<(Ed25519KeyPair, PqdsaKeyPair), String> {
        let ed = Ed25519KeyPair::from_seed_unchecked(&seed[..32]).map_err(|e| e.to_string())?;
        let ml = PqdsaKeyPair::from_seed(self.signing, &seed[32..]).map_err(|e| e.to_string())?;
        Ok((ed, ml))
    }

    fn messages(&self, digest: &[u8]) -> (Vec<u8>, Vec<u8>) {
        let ml = [self.manifest_domain, digest].concat();
        let ed = [self.signature_domain, ml.as_slice()].concat();
        (ed, ml)
    }
}

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    artifact: String,
    ed25519: String,
    ml_dsa: String,
    sha256: String,
    version: u32,
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(value: &str, len: usize) -> Result<Vec<u8>, String> {
    if value.len() != len * 2
        || !value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(format!("expected {len} bytes of lowercase hex"));
    }
    (0..len)
        .map(|i| u8::from_str_radix(&value[2 * i..2 * i + 2], 16).map_err(|e| e.to_string()))
        .collect()
}

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 255
        && name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-' | b'+'))
}

fn sign(format: &Format, seed: &[u8; 64], artifact: &[u8], name: &str) -> Result<Manifest, String> {
    if !valid_name(name) {
        return Err("invalid artifact name".into());
    }
    let (ed, ml) = format.keys(seed)?;
    let digest = ring::digest::digest(&ring::digest::SHA256, artifact);
    let (ed_message, ml_message) = format.messages(digest.as_ref());
    let mut ml_signature = vec![0; format.signing.signature_len()];
    ml.sign(&ml_message, &mut ml_signature)
        .map_err(|e| e.to_string())?;
    Ok(Manifest {
        artifact: name.to_owned(),
        ed25519: hex(ed.sign(&ed_message).as_ref()),
        ml_dsa: hex(&ml_signature),
        sha256: hex(digest.as_ref()),
        version: 1,
    })
}

fn verify(format: &Format, artifact: &[u8], json: &str, pubkey: &str) -> Result<Manifest, String> {
    let manifest: Manifest = serde_json::from_str(json).map_err(|e| e.to_string())?;
    if manifest.version != 1
        || !valid_name(&manifest.artifact)
        || serde_json::to_string(&manifest).map_err(|e| e.to_string())? != json
    {
        return Err("noncanonical artifact manifest".into());
    }
    let digest = ring::digest::digest(&ring::digest::SHA256, artifact);
    if hex(digest.as_ref()) != manifest.sha256 {
        return Err("artifact digest does not match the manifest".into());
    }
    let keys = unhex(pubkey, 32 + format.signing.public_key_len())?;
    let ed_signature = unhex(&manifest.ed25519, 64)?;
    let ml_signature = unhex(&manifest.ml_dsa, format.signing.signature_len())?;
    let (ed_message, ml_message) = format.messages(digest.as_ref());
    let ed_ok = UnparsedPublicKey::new(&ED25519, &keys[..32])
        .verify(&ed_message, &ed_signature)
        .is_ok();
    let ml_ok = PqdsaPublicKey::new(format.verification, &keys[32..])
        .verify(&ml_message, &ml_signature)
        .is_ok();
    if ed_ok & ml_ok {
        Ok(manifest)
    } else {
        Err("artifact signature did not verify".into())
    }
}

fn keygen(format: &Format, dir: &Path) -> Result<(), String> {
    use ring::rand::{SecureRandom, SystemRandom};
    let mut seed = [0; 64];
    SystemRandom::new()
        .fill(&mut seed)
        .map_err(|e| e.to_string())?;
    let (ed, ml) = format.keys(&seed)?;
    fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let seed_path = dir.join("pqc-seed.hex");
    let pub_path = dir.join("pqc-pub.hex");
    let mut private = fs::OpenOptions::new();
    private.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        private.mode(0o600);
    }
    let mut file = private.open(&seed_path).map_err(|e| e.to_string())?;
    writeln!(file, "{}", hex(&seed)).map_err(|e| e.to_string())?;
    let mut file = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&pub_path)
        .map_err(|e| e.to_string())?;
    writeln!(
        file,
        "{}{}",
        hex(ed.public_key().as_ref()),
        hex(ml.public_key().as_ref())
    )
    .map_err(|e| e.to_string())?;
    println!("wrote {} and {}", seed_path.display(), pub_path.display());
    Ok(())
}

fn deterministic_sign(
    params: &str,
    seed: &[u8; 64],
    artifact: &[u8],
    name: &str,
) -> Result<String, String> {
    #[cfg(feature = "experimental-pqc-rust")]
    {
        if params == "87" {
            let key = sofuu_pqc::envelope87::Dual87SecretKey::from_seed(seed);
            return sofuu_pqc::manifest87::ArtifactManifest87::sign_deterministic(
                &key, artifact, name,
            )
            .map(|m| m.to_json())
            .map_err(|e| e.to_string());
        }
        let key = sofuu_pqc::envelope::DualSecretKey::from_seed(seed);
        sofuu_pqc::manifest::ArtifactManifest::sign_deterministic(&key, artifact, name)
            .map(|m| m.to_json())
            .map_err(|e| e.to_string())
    }
    #[cfg(not(feature = "experimental-pqc-rust"))]
    {
        let _ = (params, seed, artifact, name);
        Err("--deterministic requires experimental-pqc-rust for fixture generation".into())
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: pqc-artifact keygen --out DIR | sign --artifact FILE (--seed-file FILE | --seed HEX) --out FILE | verify --artifact FILE --manifest FILE --pubkey HEX [--params 65|87]";
    let command = args.first().map(String::as_str).ok_or(usage)?;
    if command == "provider" && args.len() == 1 {
        println!("ring+aws-lc");
        return Ok(());
    }
    let mut options = std::collections::HashMap::new();
    let mut deterministic = false;
    let mut next = args.iter().skip(1);
    while let Some(option) = next.next() {
        if option == "--deterministic" && command == "sign" {
            deterministic = true;
            continue;
        }
        let name = option.strip_prefix("--").ok_or(usage)?;
        let value = next
            .next()
            .filter(|value| !value.starts_with("--"))
            .ok_or(usage)?;
        if options.insert(name, value.as_str()).is_some() {
            return Err(format!("duplicate option --{name}"));
        }
    }
    let required = |name| {
        options
            .get(name)
            .copied()
            .ok_or_else(|| format!("--{name} is required"))
    };
    let params = options.get("params").copied().unwrap_or("65");
    let format = Format::parse(params)?;
    match command {
        "keygen" => keygen(&format, Path::new(required("out")?)),
        "sign" => {
            let path = Path::new(required("artifact")?);
            let artifact = fs::read(path).map_err(|e| e.to_string())?;
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .ok_or("invalid artifact name")?;
            let seed_hex = match (options.get("seed-file"), options.get("seed")) {
                (Some(path), None) => fs::read_to_string(path).map_err(|e| e.to_string())?,
                (None, Some(seed)) => (*seed).to_owned(),
                _ => return Err("specify one of --seed-file or --seed".into()),
            };
            let seed_hex = seed_hex.split_ascii_whitespace().collect::<String>();
            let seed: [u8; 64] = unhex(&seed_hex.to_ascii_lowercase(), 64)?
                .try_into()
                .map_err(|_| "invalid seed length")?;
            let json = if deterministic {
                deterministic_sign(params, &seed, &artifact, name)?
            } else {
                let manifest = sign(&format, &seed, &artifact, name)?;
                serde_json::to_string(&manifest).map_err(|e| e.to_string())?
            };
            let out = required("out")?;
            fs::write(out, json + "\n").map_err(|e| e.to_string())?;
            println!("wrote {out}");
            Ok(())
        }
        "verify" => {
            let artifact = fs::read(required("artifact")?).map_err(|e| e.to_string())?;
            let manifest_path = required("manifest")?;
            let json = fs::read_to_string(manifest_path).map_err(|e| e.to_string())?;
            let manifest = verify(&format, &artifact, json.trim(), required("pubkey")?.trim())
                .map_err(|error| format!("E_UI_SIG_INVALID: {error}"))?;
            println!(
                "{manifest_path} verifies for {} (sha256 {})",
                manifest.artifact, manifest.sha256
            );
            Ok(())
        }
        _ => Err(usage.into()),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(all(test, feature = "experimental-pqc-rust"))]
#[test]
fn interoperates_with_both_existing_manifest_formats() {
    let seed = [42; 64];
    let bytes = b"release fixture";
    let name = "SHA256SUMS";
    for params in ["65", "87"] {
        let format = Format::parse(params).unwrap();
        let (ed, ml) = format.keys(&seed).unwrap();
        let public_key = format!(
            "{}{}",
            hex(ed.public_key().as_ref()),
            hex(ml.public_key().as_ref())
        );
        let legacy = deterministic_sign(params, &seed, bytes, name).unwrap();
        assert!(verify(&format, bytes, &legacy, &public_key).is_ok());
        let mature = serde_json::to_string(&sign(&format, &seed, bytes, name).unwrap()).unwrap();
        if params == "65" {
            use sofuu_pqc::manifest::{ArtifactManifest, PinnedKeys};
            let keys = PinnedKeys::from_hex(&public_key).unwrap();
            ArtifactManifest::from_json(&mature)
                .unwrap()
                .verify(bytes, &keys)
                .unwrap();
        } else {
            use sofuu_pqc::manifest87::{ArtifactManifest87, PinnedKeys87};
            let keys = PinnedKeys87::from_hex(&public_key).unwrap();
            ArtifactManifest87::from_json(&mature)
                .unwrap()
                .verify(bytes, &keys)
                .unwrap();
        }
    }
}
