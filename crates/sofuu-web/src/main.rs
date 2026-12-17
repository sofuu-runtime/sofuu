//! sofuu-web CLI: dev | build | preview.

use std::path::PathBuf;

use sofuu_web::build::{self, BuildOptions};
use sofuu_web::dev::{self, ServeOptions};
use sofuu_web::preview::{self, PreviewOptions};

const HELP: &str = "sofuu-web — Sofuu web framework CLI

USAGE:
  sofuu-web dev [dir] [options]        Start the dev server (SSR + HMR + API routes)
  sofuu-web build [dir] [options]      SSR-render static pages into the output directory
  sofuu-web preview [dir] [options]    Serve the build output (ETag/gzip + API/AI)
  sofuu-web compile --web [dir]       AOT web build: bytecode + standalone launcher
  sofuu-web --version                  Print version

OPTIONS
  -p, --port <port>       Port to listen on (default: 3000, or config port)
      --host <host>       Host to bind (default: 127.0.0.1)
  -m, --model <path>      AI model path/name for /api/chat and /api/completion
      --mock              Enable the opt-in labelled mock AI stream (no model needed)
      --open              Open the dev server URL in the browser
  -o, --out <dir>         Build output directory (build/preview; default: dist)

Each command also accepts a positional project directory (default: current directory).
Config: sofuu.config.json / sofuu.config.ts / next.config.js / tsconfig.json paths.
";

struct Common {
    root: Option<PathBuf>,
    port: Option<u16>,
    host: Option<String>,
    mock: bool,
    model: Option<PathBuf>,
    open: bool,
    out: Option<PathBuf>,
}

impl Default for Common {
    fn default() -> Self {
        Common {
            root: None,
            port: None,
            host: None,
            mock: false,
            model: None,
            open: false,
            out: None,
        }
    }
}

fn take_value(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    *i += 1;
    if *i >= args.len() {
        return Err(format!("missing value for {}", flag));
    }
    Ok(args[*i].clone())
}

fn parse_common(args: &[String], allow_out: bool) -> Result<Common, String> {
    let mut c = Common::default();
    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        let (name, inline) = match a.find('=') {
            Some(pos) if a.starts_with('-') => (&a[..pos], Some(a[pos + 1..].to_string())),
            _ => (a.as_str(), None),
        };
        let val = |i: &mut usize| -> Result<String, String> {
            match &inline {
                Some(v) => Ok(v.clone()),
                None => take_value(args, i, name),
            }
        };
        match name {
            "-p" | "--port" => {
                let v = val(&mut i)?;
                c.port = Some(
                    v.parse::<u16>()
                        .map_err(|_| format!("invalid port: {}", v))?,
                );
            }
            "--host" => {
                c.host = Some(val(&mut i)?);
            }
            "-m" | "--model" => {
                c.model = Some(PathBuf::from(val(&mut i)?));
            }
            "--mock" => c.mock = true,
            "--open" => c.open = true,
            "-o" | "--out" => {
                if !allow_out {
                    return Err(format!("{} is only valid for build/preview", name));
                }
                c.out = Some(PathBuf::from(val(&mut i)?));
            }
            _ if a.starts_with('-') => {
                return Err(format!("unknown option: {}", a));
            }
            _ => {
                if c.root.is_some() {
                    return Err(format!("unexpected extra argument: {}", a));
                }
                c.root = Some(PathBuf::from(a));
            }
        }
        i += 1;
    }
    Ok(c)
}

fn cwd() -> PathBuf {
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn run(args: &[String]) -> i32 {
    // A standalone launcher produced by `sofuu-web compile --web` carries its
    // payload in the executable trailer; serve it before parsing CLI args.
    if let Some(code) = sofuu_web::compile_web::try_serve_embedded() {
        return code;
    }
    if args.is_empty() {
        print!("{}", HELP);
        return 0;
    }
    if args
        .iter()
        .any(|a| a == "--help" || a == "-h" || a == "help")
    {
        print!("{}", HELP);
        return 0;
    }
    if args[0] == "--version" || args[0] == "-V" || args[0] == "version" {
        println!("sofuu-web {}", sofuu_web::VERSION);
        return 0;
    }
    let first = args[0].as_str();
    let (cmd, rest): (&str, &[String]) = if first.starts_with('-') {
        ("dev", args)
    } else {
        (first, &args[1..])
    };
    match cmd {
        "dev" | "web" => {
            let c = match parse_common(rest, false) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("sofuu-web: {}", e);
                    eprintln!("Run sofuu-web --help for usage.");
                    return 2;
                }
            };
            let opts = ServeOptions {
                root: c.root.unwrap_or_else(cwd),
                port: c.port.unwrap_or(0),
                host: c.host.unwrap_or_default(),
                mock: c.mock,
                model: c.model,
                open: c.open,
            };
            match dev::serve_dev(&opts) {
                Ok(()) => 0,
                Err(e) => {
                    eprintln!("sofuu-web: {}", e);
                    1
                }
            }
        }
        "build" => {
            let c = match parse_common(rest, true) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("sofuu-web: {}", e);
                    return 2;
                }
            };
            let opts = BuildOptions {
                root: c.root.unwrap_or_else(cwd),
                out: c.out,
            };
            match build::run_build(&opts) {
                Ok(report) => {
                    println!(
                        "Sofuu web build complete: {} page(s) -> {}",
                        report.pages,
                        report.out_dir.display()
                    );
                    if report.skipped_dynamic > 0 {
                        println!("  skipped {} dynamic route(s) (SSR-only; preview renders them on demand)", report.skipped_dynamic);
                    }
                    if report.assets > 0 {
                        println!("  copied {} public asset(s)", report.assets);
                    }
                    0
                }
                Err(e) => {
                    eprintln!("sofuu-web build failed: {}", e);
                    1
                }
            }
        }
        "preview" | "start" => {
            let c = match parse_common(rest, true) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("sofuu-web: {}", e);
                    return 2;
                }
            };
            let opts = PreviewOptions {
                root: c.root.unwrap_or_else(cwd),
                port: c.port.unwrap_or(0),
                host: c.host.unwrap_or_default(),
                mock: c.mock,
                model: c.model,
                out: c.out,
            };
            match preview::serve_preview(&opts) {
                Ok(()) => 0,
                Err(e) => {
                    eprintln!("sofuu-web: {}", e);
                    1
                }
            }
        }
        "compile" => sofuu_web::compile_web::run(rest),
        other => {
            eprintln!("sofuu-web: unknown command: {}", other);
            eprintln!("Run sofuu-web --help for usage.");
            2
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    std::process::exit(run(&args));
}
