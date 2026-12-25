// sofuu-web — sofuu.web.json + tsconfig paths + alias/proxy configuration.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct WebConfig {
    pub app_dir: Option<String>,
    pub pages_dir: Option<String>,
    pub public_dir: Option<String>,
    pub out_dir: Option<String>,
    pub port: Option<u16>,
    pub host: Option<String>,
    pub ssr: Option<bool>,
    pub hmr: Option<bool>,
    #[serde(default)]
    pub aliases: HashMap<String, String>,
    #[serde(default)]
    pub proxy: HashMap<String, ProxyTarget>,
    /// Optional policy file (json) evaluated with sofuu_core::rt::policy for
    /// API-route file reads. Off unless present.
    pub policy_file: Option<String>,
    /// Fail-closed opt-in: when false (default), /api/chat and /api/completion
    /// return 503 E_DEV_NO_MODEL unless a real model/provider is configured.
    pub ai: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ProxyTarget {
    Url(String),
    Object { target: String },
}

#[derive(Debug, Clone)]
pub struct LoadedConfig {
    pub root: PathBuf,
    pub app_dir: PathBuf,
    pub pages_dir: PathBuf,
    pub public_dir: PathBuf,
    pub out_dir: PathBuf,
    pub cfg: WebConfig,
    /// alias prefix → absolute URL path prefix (e.g. "@/" → "/src/")
    pub aliases: Vec<(String, String)>,
    pub title: String,
}

pub fn strip_json_comments(src: &str) -> String {
    // Small tolerant JSONC reader for tsconfig.json (string-aware, no regex).
    let b = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    let mut in_str = false;
    while i < b.len() {
        if in_str {
            out.push(b[i] as char);
            if b[i] == b'\\' && i + 1 < b.len() {
                out.push(b[i + 1] as char);
                i += 2;
                continue;
            }
            if b[i] == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b[i] == b'"' {
            in_str = true;
            out.push('"');
            i += 1;
        } else if b[i] == b'/' && i + 1 < b.len() && b[i + 1] == b'/' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
        } else if b[i] == b'/' && i + 1 < b.len() && b[i + 1] == b'*' {
            i += 2;
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(b.len());
        } else if b[i] == b',' {
            // look ahead for stray trailing comma before } or ]
            let mut j = i + 1;
            while j < b.len() && b[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < b.len() && (b[j] == b'}' || b[j] == b']') {
                i += 1;
            } else {
                out.push(',');
                i += 1;
            }
        } else {
            out.push(b[i] as char);
            i += 1;
        }
    }
    out
}

fn package_title(root: &Path) -> Option<String> {
    let s = fs::read_to_string(root.join("package.json")).ok()?;
    let v: serde_json::Value = serde_json::from_str(&s).ok()?;
    v.get("title")
        .and_then(|x| x.as_str())
        .map(|s| s.to_string())
        .or_else(|| {
            v.get("name").and_then(|x| x.as_str()).map(|n| {
                n.split(['-', '_', '.'])
                    .filter(|p| !p.is_empty())
                    .map(|p| {
                        let mut c = p.chars();
                        match c.next() {
                            Some(f) => f.to_uppercase().to_string() + c.as_str(),
                            None => String::new(),
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
            })
        })
}

fn tsconfig_aliases(root: &Path) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let raw = fs::read_to_string(root.join("tsconfig.json")).unwrap_or_default();
    if raw.trim().is_empty() {
        return out;
    }
    let cleaned = strip_json_comments(&raw);
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&cleaned) else {
        return out;
    };
    let co = v.get("compilerOptions");
    let base = co
        .and_then(|c| c.get("baseUrl"))
        .and_then(|b| b.as_str())
        .unwrap_or(".");
    let base_norm = normalize_rel(base);
    if let Some(paths) = co.and_then(|c| c.get("paths")).and_then(|p| p.as_object()) {
        for (pattern, targets) in paths {
            let Some(first) = targets
                .as_array()
                .and_then(|a| a.first())
                .and_then(|t| t.as_str())
            else {
                continue;
            };
            let target = normalize_rel(&format!("{base_norm}/{}", target_trim(first)));
            let prefix_url = if target.is_empty() {
                String::from("/")
            } else {
                format!("/{}/", target)
            };
            if let Some(p) = pattern.strip_suffix('*') {
                out.push((p.to_string(), prefix_url));
            } else if let Some(p) = pattern.strip_suffix("/*") {
                out.push((format!("{p}/"), prefix_url));
            }
        }
    }
    out
}

fn target_trim(t: &str) -> String {
    t.trim_start_matches("./")
        .trim_end_matches('*')
        .trim_end_matches('/')
        .to_string()
}

fn normalize_rel(s: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for seg in s.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            o => parts.push(o),
        }
    }
    parts.join("/")
}

fn detect_dir(
    root: &Path,
    configured: Option<&String>,
    candidates: &[&str],
    fallback: &str,
) -> PathBuf {
    if let Some(c) = configured {
        if !c.trim().is_empty() {
            return root.join(c);
        }
    }
    for c in candidates {
        let p = root.join(c);
        if p.is_dir() {
            return p;
        }
    }
    root.join(fallback)
}

impl LoadedConfig {
    pub fn load(root: &Path) -> LoadedConfig {
        let root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
        let mut cfg: WebConfig = fs::read_to_string(root.join("sofuu.web.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&strip_json_comments(&s)).ok())
            .unwrap_or_default();

        let app_dir = detect_dir(&root, cfg.app_dir.as_ref(), &["app", "src/app"], "app");
        let pages_dir = detect_dir(
            &root,
            cfg.pages_dir.as_ref(),
            &["pages", "src/pages"],
            "pages",
        );
        let public_dir = detect_dir(&root, cfg.public_dir.as_ref(), &["public"], "public");
        let out_dir = cfg
            .out_dir
            .clone()
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("dist"));

        let mut aliases: Vec<(String, String)> = Vec::new();
        // Config aliases are URL-path targets, relative to the project root.
        for (k, v) in &cfg.aliases {
            let target = v.trim_start_matches("./").trim_start_matches('/');
            let url = if target.is_empty() {
                "/".to_string()
            } else {
                format!("/{target}")
            };
            aliases.push((k.clone(), url));
        }
        for (k, v) in tsconfig_aliases(&root) {
            if !aliases.iter().any(|(existing, _)| existing == &k) {
                aliases.push((k, v));
            }
        }
        // Common convention: "@" maps to src.
        if root.join("src").is_dir() && !aliases.iter().any(|(k, _)| k == "@/" || k == "@") {
            aliases.push(("@/".to_string(), "/src/".to_string()));
        }
        aliases.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        // Plan 1's verification gate pins the no-metadata default to
        // "Sofuu App". package.json title/name still wins when present.
        let title = package_title(&root).unwrap_or_else(|| "Sofuu App".to_string());

        LoadedConfig {
            root,
            app_dir,
            pages_dir,
            public_dir,
            out_dir,
            cfg: std::mem::take(&mut cfg),
            aliases,
            title,
        }
    }

    pub fn port(&self) -> u16 {
        self.cfg.port.unwrap_or(3000)
    }

    pub fn host(&self) -> &str {
        self.cfg.host.as_deref().unwrap_or("127.0.0.1")
    }

    pub fn ssr_enabled(&self) -> bool {
        self.cfg.ssr.unwrap_or(true)
    }

    /// Resolved `policyFile` from sofuu.web.json (absolute or root-relative).
    pub fn policy_file_path(&self) -> Option<PathBuf> {
        let raw = self.cfg.policy_file.as_deref()?.trim();
        if raw.is_empty() {
            return None;
        }
        let p = Path::new(raw);
        Some(if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.root.join(p)
        })
    }

    /// HMR is on unless `hmr: false` in sofuu.web.json.
    pub fn hmr_enabled(&self) -> bool {
        self.cfg.hmr.unwrap_or(true)
    }

    pub fn relative_url(&self, path: &Path) -> Option<String> {
        let p = path.strip_prefix(&self.root).ok()?;
        let s = p.to_string_lossy().replace('\\', "/");
        Some(format!("/{}", s.trim_start_matches('/')))
    }

    /// Resolve an alias (e.g. "@/lib/db" → "/src/lib/db") to a URL path.
    pub fn resolve_alias(&self, spec: &str) -> Option<String> {
        for (prefix, target) in &self.aliases {
            if let Some(rest) = spec.strip_prefix(prefix.as_str()) {
                if prefix.ends_with('/') || rest.is_empty() || rest.starts_with('/') {
                    let t = target.trim_end_matches('/');
                    let r = rest.trim_start_matches('/');
                    return Some(if r.is_empty() {
                        format!("{t}/")
                    } else {
                        format!("{t}/{r}")
                    });
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jsonc_comment_strip() {
        let s = strip_json_comments("{ // hi\n \"a\": 1, /* x */ \"b\": 2, }");
        let v: serde_json::Value = serde_json::from_str(&s).unwrap();
        assert_eq!(v["a"], 1);
        assert_eq!(v["b"], 2);
    }

    #[test]
    fn aliases_from_tsconfig() {
        let dir = std::env::temp_dir().join(format!("sofuu-web-cfg-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(
            dir.join("tsconfig.json"),
            "{\"compilerOptions\":{\"baseUrl\":\".\",\"paths\":{\"@/*\":[\"./src/*\"]}}}",
        )
        .unwrap();
        let c = LoadedConfig::load(&dir);
        assert_eq!(c.resolve_alias("@/lib/db").as_deref(), Some("/src/lib/db"));
        assert!(c.resolve_alias("react").is_none());
        let _ = fs::remove_dir_all(&dir);
    }
}
