use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub struct Transpiler {
    name: &'static str,
    executable: PathBuf,
    sha256: String,
}

impl Transpiler {
    pub fn select(request: Option<&str>) -> Result<Option<Self>, String> {
        let Some(request) = request else {
            return Ok(None);
        };
        let configured = std::env::var_os("SOFUU_TRANSPILER_PATH");
        let name = match request {
            "auto" if configured.is_none() => return Ok(None),
            "auto" | "esbuild" => "esbuild",
            "swc" => "swc",
            "oxc" => "oxc",
            _ => return Err("expected --transpiler=esbuild|swc|oxc|auto".into()),
        };
        let path = configured
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
            .ok_or("SOFUU_TRANSPILER_PATH must name an absolute executable path")?;
        let executable = path
            .canonicalize()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let sha256 = std::env::var("SOFUU_TRANSPILER_SHA256")
            .map_err(|_| "SOFUU_TRANSPILER_SHA256 must pin the executable")?
            .to_ascii_lowercase();
        if sha256.len() != 64 || !sha256.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err("SOFUU_TRANSPILER_SHA256 must be a SHA-256 hex digest".into());
        }
        let tool = Self {
            name,
            executable,
            sha256,
        };
        tool.verify_pin()?;
        Ok(Some(tool))
    }

    fn verify_pin(&self) -> Result<(), String> {
        let actual = self
            .executable
            .to_str()
            .and_then(crate::rt::wal::sha256_file);
        if actual.as_deref() != Some(&self.sha256) {
            return Err(format!(
                "{} executable does not match SOFUU_TRANSPILER_SHA256",
                self.name
            ));
        }
        Ok(())
    }

    pub fn metadata(&self) -> serde_json::Value {
        serde_json::json!({"provider": self.name, "sha256": self.sha256})
    }

    pub(crate) fn transform(
        &self,
        path: &Path,
        source: &str,
        loader: &str,
    ) -> Result<String, String> {
        self.verify_pin()?;
        let mut cmd = Command::new(&self.executable);
        if self.name == "esbuild" {
            // Transform stdin only. Module resolution stays in the Sofuu bundler.
            cmd.arg(format!("--loader={loader}"))
                .arg(format!("--sourcefile={}", path.display()))
                .args(["--jsx=preserve", "--target=esnext"]);
        } else {
            // SWC and Oxc embedders expose this stdin/stdout adapter contract.
            cmd.args(["--loader", loader]).arg("--sourcefile").arg(path);
        }
        let mut child = cmd
            .env_remove("NODE_OPTIONS")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("cannot start {}: {e}", self.name))?;
        let Some(mut input) = child.stdin.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return Err("cannot open transpiler input".into());
        };
        let (out, write) = std::thread::scope(|scope| {
            let writer = scope.spawn(move || input.write_all(source.as_bytes()));
            (child.wait_with_output(), writer.join())
        });
        let out = out.map_err(|e| format!("{}: {e}", self.name))?;
        if !out.status.success() {
            return Err(format!(
                "{}: {}",
                self.name,
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        write
            .map_err(|_| "transpiler input writer failed")?
            .map_err(|e| format!("transpiler input: {e}"))?;
        String::from_utf8(out.stdout).map_err(|_| "transpiler emitted non-UTF-8 JavaScript".into())
    }
}
