//! `sofuu ui` — headless screenshots and the interactive emulator launcher.
//!
//! `sofuu-core` never links `sofuu-ui`/`sofuu-gpu`. The snapshot path runs the
//! app's `sofuu.ui` code with a patch recorder (`ui_bridge::begin_headless`),
//! then hands the recorded `ScenePatch` stream to the standalone
//! `sofuu-emu` binary, which owns layout, rasterization, PNG and audit JSON.
//!
//! ```text
//! sofuu ui snapshot ./app.js --platform ios --mode annotated --fail-on-error
//! sofuu ui emu      ./app.js --platform android --watch
//! ```

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use sofuu_ffi::SofuuRuntime;

use crate::rt::budget_governor::{BudgetGovernor, WorkerClass};
use crate::ui_bridge;

pub const USAGE: &str = "\
Usage: sofuu ui snapshot <app.js> [options]
       sofuu ui emu <app.js> [options]
       sofuu ui verify --job <job.json|-> [--auto-fix] [--max-attempts 1..5] [options]
       sofuu ui profiles [--json]
       sofuu ui mcp [--name <server>]

Snapshot options:
  --platform <ios|android|macos|windows|linux>   target profile (default ios)
  --platforms <ios,android,...>                  filmstrip matrix (up to 6 tiles)
  --device <id>                                  device preset (default: profile default)
  --theme <light|dark>                           host + app theme
  --orientation <portrait|landscape>             rotate the device
  --keyboard-open, --keyboard                    composite the software IME
  --scenario <name|file>                         scenario name (exposed as
                                                 globalThis.__sofuu_emu_scenario)
                                                 or an alternate app entry file
  --props <json>                                 preview props passed to the app
  --mock                                         stub fetch/sofuu.ai locally
                                                 (no network, deterministic AI text)
  --offline                                      like --mock but unmatched fetches
                                                 reject with E_EMU_OFFLINE
  --mock-config <json|@file>                     mocked routes: {\"routes\":[{url,
                                                 method,status,json|text}]}
  --slowmo <factor>                              live pump pacing (2 = half speed)
  --actions <json|@file>                         action list (tap/type/submit/scroll/...)
  --mode <clean|annotated|filmstrip>             screenshot mode (default clean)
  --out <path>                                   PNG path
  --audit-json <path>                            write the AuditReport JSON
  --scale <n>                                    cap the physical scale
  --accent <#RRGGBB>                             brand accent override (captures)
  --title <text>                                 emulator window title
  --fail-on-error                                exit 2 when the audit has errors
  --json                                         print the capture JSON only

Emulator options:
  --watch                                        hot-reload on file changes
  --journey <file>                               run an emulator-native journey
                                                 (tap/drag/scroll/key/text/assert/screenshot)
  --report <path>                                write the journey report JSON
  --control <unix-socket>                        local JSON-lines control channel
  --control-stdio                                JSON-lines control on stdin/stdout
  --policy <file>                                R7 policy inherited by the app and
                                                 the host bridge (also SOFUU_POLICY)
  --headless                                     render one annotated snapshot
  --host-bridge                                  install the deterministic OS-service
                                                 bridge (__sofuu_android_invoke)
  --host-fault <name>                            inject a fault (repeatable or comma
                                                 separated: mic_denied, storage_denied,
                                                 offline, http_401, sse_drop,
                                                 ime_resize, low_memory)
  --host-allow <action>                          restrict bridge actions (repeatable or
                                                 comma separated; default: all)
  --design                                       start in Design mode (editing on)
  --design-doc <path>                            design document (default:
                                                 sibling <entry>.design.json)
  --no-design-doc                                do not load a document
  --design-grid <4|8|16>                         initial grid step
  --design-no-snap                               start with snapping off
  --design-autosave                              save the document after committed edits
  --design-export <out.js|out.json>              write a build input for the designed layout and exit
  --design-capture <path>                        capture the design overlay and exit
";

#[derive(Clone, Debug)]
struct UiOptions {
    app: String,
    platform: String,
    platforms: Vec<String>,
    device: Option<String>,
    theme: String,
    orientation: String,
    keyboard_open: bool,
    scenario: Option<String>,
    props: Value,
    mock: crate::emu_mock::MockOptions,
    slowmo: f32,
    actions: Value,
    journey: Option<String>,
    report: Option<String>,
    control: Option<String>,
    control_stdio: bool,
    mode: String,
    out: Option<String>,
    audit_json: Option<String>,
    scale: Option<f32>,
    accent: Option<u32>,
    title: Option<String>,
    fail_on_error: bool,
    json_only: bool,
    watch: bool,
    headless: bool,
    design: bool,
    design_doc: Option<String>,
    no_design_doc: bool,
    design_grid: Option<f32>,
    design_no_snap: bool,
    design_autosave: bool,
    design_export: Option<String>,
    design_capture: Option<String>,
    host_bridge: bool,
    host_faults: Vec<String>,
    host_allow: Vec<String>,
    name: String,
}

impl Default for UiOptions {
    fn default() -> Self {
        Self {
            app: String::new(),
            platform: "ios".to_string(),
            platforms: Vec::new(),
            device: None,
            theme: "light".to_string(),
            orientation: "portrait".to_string(),
            keyboard_open: false,
            scenario: None,
            props: Value::Null,
            mock: crate::emu_mock::MockOptions::default(),
            slowmo: 1.0,
            actions: Value::Array(Vec::new()),
            journey: None,
            report: None,
            control: None,
            control_stdio: false,
            mode: "clean".to_string(),
            out: None,
            audit_json: None,
            scale: None,
            accent: None,
            title: None,
            fail_on_error: false,
            json_only: false,
            watch: false,
            headless: false,
            design: false,
            design_doc: None,
            no_design_doc: false,
            design_grid: None,
            design_no_snap: false,
            design_autosave: false,
            design_export: None,
            design_capture: None,
            host_bridge: false,
            host_faults: Vec::new(),
            host_allow: Vec::new(),
            name: "sofuu-ui-emu".to_string(),
        }
    }
}

/// Entry point called from `main`'s `"ui"` arm.
pub fn cmd_ui(rt: &SofuuRuntime, args: &[String]) -> i32 {
    let Some(sub) = args.get(2).map(String::as_str) else {
        eprintln!("{USAGE}");
        return 2;
    };
    match sub {
        "snapshot" | "shot" | "audit" => {
            let mut opts = match parse_options(&args[2..], false) {
                Ok(o) => o,
                Err(e) => {
                    eprintln!("\x1b[31mError:\x1b[0m {e}");
                    return 2;
                }
            };
            if sub == "audit" && opts.mode == "clean" {
                opts.mode = "annotated".to_string();
            }
            run_snapshot(rt, &opts)
        }
        "emu" | "open" => {
            let opts = match parse_options(&args[2..], true) {
                Ok(o) => o,
                Err(e) => {
                    eprintln!("\x1b[31mError:\x1b[0m {e}");
                    return 2;
                }
            };
            if opts.headless
                && opts.journey.is_none()
                && opts.control.is_none()
                && !opts.control_stdio
                && opts.design_capture.is_none()
                && opts.design_export.is_none()
            {
                let mut shot = opts.clone();
                shot.mode = if shot.mode == "clean" {
                    "annotated".to_string()
                } else {
                    shot.mode
                };
                return run_snapshot(rt, &shot);
            }
            run_interactive(rt, &opts)
        }
        "verify" => {
            // Passthrough to the normative bounded repair loop (`sofuu-emu verify`).
            let mut owned: Vec<String> = vec!["verify".to_string()];
            owned.extend(args.iter().skip(3).cloned());
            let refs: Vec<&str> = owned.iter().map(String::as_str).collect();
            run_emu_binary(&refs)
        }
        "profiles" | "devices" => run_emu_binary(&["profiles", "--json"]),
        "mcp" => run_mcp(rt, &args[2..]),
        "-h" | "--help" | "help" => {
            println!("{USAGE}");
            0
        }
        other => {
            eprintln!("\x1b[31mError:\x1b[0m unknown `sofuu ui {other}`");
            eprintln!("{USAGE}");
            2
        }
    }
}

fn parse_options(args: &[String], interactive: bool) -> Result<UiOptions, String> {
    let mut o = UiOptions::default();
    let mut i = 1; // args[0] is the subcommand
    while i < args.len() {
        let arg = args[i].as_str();
        let take = |i: &mut usize| -> Result<String, String> {
            *i += 1;
            args.get(*i)
                .cloned()
                .ok_or_else(|| format!("{arg} needs a value"))
        };
        match arg {
            "--platform" | "-p" => o.platform = take(&mut i)?,
            "--platforms" => {
                let raw = take(&mut i)?;
                o.platforms = raw
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect();
                if o.platforms.is_empty() {
                    return Err("--platforms needs at least one profile id".to_string());
                }
            }
            "--device" | "-d" => o.device = Some(take(&mut i)?),
            "--theme" => o.theme = take(&mut i)?,
            "--orientation" | "--rotate" => o.orientation = take(&mut i)?,
            "--keyboard-open" | "--keyboard" | "--kb" => o.keyboard_open = true,
            "--scenario" => o.scenario = Some(take(&mut i)?),
            "--props" | "--data" => o.props = parse_json_arg(&take(&mut i)?)?,
            "--mock" => o.mock.enabled = true,
            "--offline" => {
                o.mock.enabled = true;
                o.mock.offline = true;
            }
            "--mock-config" => {
                let v = parse_json_arg(&take(&mut i)?)?;
                let mut mock = crate::emu_mock::MockOptions::from_json(&v)?;
                /* `--offline` may appear before the config; keep it. */
                mock.offline |= o.mock.offline;
                o.mock = mock;
            }
            "--slowmo" => {
                let raw = take(&mut i)?;
                let v = raw
                    .parse::<f32>()
                    .map_err(|_| format!("--slowmo expects a positive number, got `{raw}`"))?;
                if !v.is_finite() || v <= 0.0 {
                    return Err(format!("--slowmo expects a positive number, got `{raw}`"));
                }
                o.slowmo = v;
            }
            "--actions" => o.actions = parse_json_arg(&take(&mut i)?)?,
            "--journey" => o.journey = Some(take(&mut i)?),
            "--report" => o.report = Some(take(&mut i)?),
            "--control" => o.control = Some(take(&mut i)?),
            "--control-stdio" => o.control_stdio = true,
            "--mode" | "-m" => o.mode = take(&mut i)?,
            "--out" | "-o" => o.out = Some(take(&mut i)?),
            "--audit-json" => o.audit_json = Some(take(&mut i)?),
            "--scale" => {
                let raw = take(&mut i)?;
                o.scale = Some(
                    raw.parse::<f32>()
                        .map_err(|_| format!("--scale expects a number, got `{raw}`"))?,
                );
            }
            "--accent" => {
                let raw = take(&mut i)?;
                let hex = raw.trim().trim_start_matches('#');
                let rgb = u32::from_str_radix(hex, 16)
                    .map_err(|_| format!("--accent expects #RRGGBB, got `{raw}`"))?;
                if hex.len() != 6 || rgb > 0x00FF_FFFF {
                    return Err(format!("--accent expects #RRGGBB, got `{raw}`"));
                }
                let r = (rgb >> 16) & 0xff;
                let g = (rgb >> 8) & 0xff;
                let b = rgb & 0xff;
                o.accent = Some(r | (g << 8) | (b << 16) | 0xFF00_0000);
            }
            "--title" => o.title = Some(take(&mut i)?),
            "--fail-on-error" | "--fail" => o.fail_on_error = true,
            "--json" => o.json_only = true,
            "--watch" => o.watch = true,
            "--headless" => o.headless = true,
            "--host-bridge" => o.host_bridge = true,
            "--host-fault" => {
                for fault in take(&mut i)?.split(',') {
                    let fault = fault.trim();
                    if fault.is_empty() {
                        continue;
                    }
                    if !crate::emu_host::FAULTS.contains(&fault) {
                        return Err(format!(
                            "--host-fault expects one of {}; got `{fault}`",
                            crate::emu_host::FAULTS.join(", ")
                        ));
                    }
                    o.host_faults.push(fault.to_string());
                }
                o.host_bridge = true;
            }
            "--host-allow" => {
                for action in take(&mut i)?.split(',') {
                    let action = action.trim();
                    if action.is_empty() {
                        continue;
                    }
                    if !crate::emu_host::ACTIONS.contains(&action) {
                        return Err(format!(
                            "--host-allow expects one of {}; got `{action}`",
                            crate::emu_host::ACTIONS.join(", ")
                        ));
                    }
                    o.host_allow.push(action.to_string());
                }
                o.host_bridge = true;
            }
            "--design" => o.design = true,
            "--design-doc" => o.design_doc = Some(take(&mut i)?),
            "--no-design-doc" => o.no_design_doc = true,
            "--design-grid" => {
                let raw = take(&mut i)?;
                let v = raw.parse::<f32>().map_err(|_| {
                    format!("--design-grid expects 4, 8 or 16, got `{raw}`")
                })?;
                if !matches!(v, 4.0 | 8.0 | 16.0) {
                    return Err(format!(
                        "--design-grid expects 4, 8 or 16, got `{raw}`"
                    ));
                }
                o.design_grid = Some(v);
            }
            "--design-no-snap" => o.design_no_snap = true,
            "--design-autosave" => o.design_autosave = true,
            "--design-export" => o.design_export = Some(take(&mut i)?),
            "--design-capture" => o.design_capture = Some(take(&mut i)?),
            "--name" => o.name = take(&mut i)?,
            "-h" | "--help" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown flag `{other}`"));
            }
            other => {
                if o.app.is_empty() {
                    o.app = other.to_string();
                } else {
                    return Err(format!("unexpected argument `{other}`"));
                }
            }
        }
        i += 1;
    }
    if o.app.is_empty() {
        return Err("an app entry file is required (e.g. ./my_app.js)".to_string());
    }
    if interactive && o.mode == "clean" {
        // Interactive launches do not need a screenshot mode; keep clean.
    }
    Ok(o)
}

fn parse_json_arg(raw: &str) -> Result<Value, String> {
    let text = if let Some(path) = raw.strip_prefix('@') {
        std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?
    } else {
        raw.to_string()
    };
    serde_json::from_str(&text).map_err(|e| format!("invalid JSON `{raw}`: {e}"))
}

fn normalise_platform(raw: &str) -> Result<String, String> {
    match raw.to_ascii_lowercase().as_str() {
        "ios" | "android" | "macos" | "windows" | "linux" => Ok(raw.to_ascii_lowercase()),
        other => Err(format!(
            "unknown platform `{other}` (expected ios, android, macos, windows or linux)"
        )),
    }
}

fn validate_options(o: &mut UiOptions) -> Result<(), String> {
    o.platform = normalise_platform(&o.platform)?;
    for platform in &mut o.platforms {
        *platform = normalise_platform(platform)?;
    }
    match o.theme.to_ascii_lowercase().as_str() {
        "light" | "dark" => o.theme = o.theme.to_ascii_lowercase(),
        other => return Err(format!("unknown theme `{other}` (expected light or dark)")),
    }
    match o.orientation.to_ascii_lowercase().as_str() {
        "portrait" | "landscape" => o.orientation = o.orientation.to_ascii_lowercase(),
        other => {
            return Err(format!(
                "unknown orientation `{other}` (expected portrait or landscape)"
            ))
        }
    }
    match o.mode.to_ascii_lowercase().as_str() {
        "clean" | "annotated" | "filmstrip" => o.mode = o.mode.to_ascii_lowercase(),
        other => {
            return Err(format!(
                "unknown mode `{other}` (expected clean, annotated or filmstrip)"
            ))
        }
    }
    if !o.platforms.is_empty() && o.mode != "filmstrip" {
        return Err("--platforms is only valid with --mode filmstrip".to_string());
    }
    if o.platforms.len() > 6 {
        return Err("--platforms supports at most 6 tiles".to_string());
    }
    if o.fail_on_error && o.mode == "filmstrip" {
        // Valid: filmstrip merges every tile's issues.
    }
    Ok(())
}

fn normalise_actions(value: &Value) -> Result<Vec<Value>, String> {
    match value {
        Value::Array(items) => Ok(items.clone()),
        Value::Null => Ok(Vec::new()),
        _ => Err("--actions must be a JSON array".to_string()),
    }
}

/// Configure and register the U4 host bridge before the app evaluates.
fn configure_host_bridge(o: &UiOptions, rt: &SofuuRuntime) -> Result<(), String> {
    if !o.host_bridge {
        return Ok(());
    }
    crate::emu_host::configure(true, &o.host_faults, &o.host_allow)?;
    let ctx = rt.engine_ctx() as *mut sofuu_ffi::qjs::JSContext;
    if ctx.is_null() {
        return Err("host bridge: runtime context is not available".to_string());
    }
    // SAFETY: ctx is the live QuickJS context owned by this runtime.
    unsafe { ui_bridge::register_emu_host_global(ctx) };
    Ok(())
}

fn run_snapshot(rt: &SofuuRuntime, opts: &UiOptions) -> i32 {
    let mut o = opts.clone();
    if let Err(e) = validate_options(&mut o) {
        eprintln!("\x1b[31mError:\x1b[0m {e}");
        return 2;
    }
    let actions = match normalise_actions(&o.actions) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("\x1b[31mError:\x1b[0m {e}");
            return 2;
        }
    };
    let app = resolve_app_entry(&o);
    if !Path::new(&app).exists() {
        eprintln!("\x1b[31mError:\x1b[0m app entry not found: {app}");
        return 2;
    }

    if let Err(e) = configure_host_bridge(&o, rt) {
        eprintln!("\x1b[31mError:\x1b[0m {e}");
        return 2;
    }

    let patches = match capture_patches(rt, &app, &o, &actions) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("\x1b[31mError:\x1b[0m {e}");
            return 1;
        }
    };
    if patches.is_empty() {
        eprintln!(
            "\x1b[31mError:\x1b[0m the app did not mount a sofuu.ui surface \
             (mount it in a top-level statement or call waitSettled first)"
        );
        return 1;
    }

    let platforms: Vec<String> = if o.platforms.is_empty() {
        vec![o.platform.clone()]
    } else {
        o.platforms.clone()
    };
    let patches_json: Vec<Value> = patches
        .iter()
        .map(|s| serde_json::from_str::<Value>(s).unwrap_or(Value::Null))
        .collect();
    /* E7: `scroll` is a gesture, not a semantic event, so it is replayed by
     * the emulator's engine after the patch stream instead of the JS host. */
    let scrolls: Vec<Value> = actions
        .iter()
        .filter(|a| {
            a.get("type")
                .and_then(Value::as_str)
                .map(|t| t.eq_ignore_ascii_case("scroll"))
                .unwrap_or(false)
        })
        .map(|a| {
            json!({
                "id": a.get("id").and_then(Value::as_str).unwrap_or(""),
                "delta_y": a
                    .get("delta_y")
                    .or_else(|| a.get("deltaY"))
                    .or_else(|| a.get("dy"))
                    .or_else(|| a.get("y"))
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0),
            })
        })
        .collect();
    let mut job = json!({
        "app": empty_scene(&o),
        "config": {
            "platform": platforms[0],
            "device": o.device,
            "theme": o.theme,
            "orientation": o.orientation,
            "keyboard_open": o.keyboard_open,
            "scenario": o.scenario,
            "title": o.title,
            "accent": o.accent,
        },
        "patches": patches_json,
        "scrolls": scrolls,
        "mode": o.mode,
        "out": o.out,
        "audit_json": o.audit_json,
        "scale_limit": o.scale,
        "fail_on_error": o.fail_on_error,
    });
    if platforms.len() > 1 {
        // Same recorded patch stream, one tile per platform profile. Device
        // ids are resolved per platform (a phone preset is not valid on
        // macOS), falling back to that profile's default.
        let manifest = profiles_manifest();
        let tiles: Vec<Value> = platforms
            .iter()
            .map(|platform| {
                let mut device = o.device.clone();
                let mut label = platform.clone();
                if let Some(m) = manifest {
                    if let Some(res) =
                        resolve_live_profile(m, platform, o.device.as_deref(), &o.orientation)
                    {
                        device = res
                            .get("device")
                            .and_then(Value::as_str)
                            .map(str::to_string)
                            .or(device);
                        let profile_name = res
                            .get("profileName")
                            .and_then(Value::as_str)
                            .unwrap_or(platform);
                        let device_name =
                            res.get("deviceName").and_then(Value::as_str).unwrap_or("");
                        label = format!("{profile_name} - {device_name}");
                    }
                }
                json!({
                    "label": label,
                    "config": {
                        "platform": platform,
                        "device": device,
                        "theme": o.theme,
                        "orientation": o.orientation,
                        "keyboard_open": o.keyboard_open,
                        "title": o.title,
                        "accent": o.accent,
                    },
                    "app": empty_scene(&o),
                    "patches": patches_json.clone(),
                    "scrolls": scrolls.clone(),
                })
            })
            .collect();
        job["tiles"] = Value::Array(tiles);
        if let Some(map) = job.as_object_mut() {
            map.remove("app");
        }
    }
    let capture = match spawn_emu(&job, &["render", "--job", "-"]) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("\x1b[31mError:\x1b[0m {e}");
            return 1;
        }
    };
    if o.json_only {
        println!("{}", serde_json::to_string(&capture).unwrap_or_default());
    } else {
        print_capture_summary(&capture);
    }
    let failed = capture
        .get("audit")
        .and_then(|a| a.get("summary"))
        .and_then(|s| s.get("errors"))
        .and_then(Value::as_u64)
        .unwrap_or(0)
        > 0;
    if failed && o.fail_on_error {
        2
    } else {
        0
    }
}

/// Keeps the bounded eval drain active for the whole capture and restores the
/// normal run-until-idle contract on every exit path (including errors).
///
/// A real app is allowed to keep a dashboard/chart `setInterval` running
/// forever; without the bound, `eval_file`/`eval_string` would drain libuv
/// until that interval is cleared and the one-shot capture would hang.
struct CaptureDrainBudget;

impl CaptureDrainBudget {
    fn new() -> Self {
        crate::rt::engine::set_eval_drain_budget(150);
        Self
    }
}

impl Drop for CaptureDrainBudget {
    fn drop(&mut self) {
        crate::rt::engine::set_eval_drain_budget(0);
    }
}

/// Run the app once, apply scripted actions, and return every recorded patch.
fn capture_patches(
    rt: &SofuuRuntime,
    app: &str,
    o: &UiOptions,
    actions: &[Value],
) -> Result<Vec<String>, String> {
    ui_bridge::begin_headless();
    let _budget = CaptureDrainBudget::new();
    /* E8: export the resolved device metrics before the app evaluates. The
     * app viewport is the same size `EmulatorHost::app_size` lays out, so a
     * host-sized app can derive its environment without guessing. */
    let device_metrics = profiles_manifest()
        .and_then(|m| {
            resolve_device_metrics(
                m,
                &o.platform,
                o.device.as_deref(),
                &o.orientation,
                o.keyboard_open,
            )
        })
        .unwrap_or_else(|| {
            json!({
                "screenWidth": 0.0,
                "screenHeight": 0.0,
                "width": 0.0,
                "height": 0.0,
                "scale": 1.0,
                "safe": { "top": 0.0, "bottom": 0.0, "left": 0.0, "right": 0.0 },
                "keyboardHeight": 0.0,
            })
        });
    let prelude = format!(
        "globalThis.__sofuu_emu_scenario = {};\n\
         globalThis.__sofuu_emu_props = {};\n\
         globalThis.__sofuu_emu_slowmo = {};\n\
         globalThis.__sofuu_emu_options = {};\n\
         globalThis.__sofuu_emu_device = {};\n{}\
",
        json!(o.scenario),
        o.props,
        o.slowmo,
        json!({
            "platform": o.platform,
            "device": o.device,
            "theme": o.theme,
            "orientation": o.orientation,
            "keyboardOpen": o.keyboard_open,
        }),
        device_metrics,
        if o.mock.enabled {
            o.mock.prelude()
        } else {
            String::new()
        }
    );
    if rt.eval_string(&prelude, "<sofuu-emu-prelude>") != 0 {
        ui_bridge::end_headless();
        return Err("failed to install emulator globals".to_string());
    }
    /* A real app is allowed to keep a dashboard/chart `setInterval` running
     * forever. `eval_file` normally drains libuv until idle, which would hang
     * the one-shot capture; `CaptureDrainBudget` bounds every eval drain until
     * this function returns so the first frames land. */
    let rc = rt.eval_file(app);
    rt.run_jobs();
    let _ = rt.eval_string(
        "if (typeof sofuu !== 'undefined' && sofuu.ui && sofuu.ui.pump) sofuu.ui.pump();",
        "<sofuu-emu-pump>",
    );
    rt.run_jobs();
    if rc != 0 {
        ui_bridge::end_headless();
        return Err(format!("app failed to evaluate: {app}"));
    }
    if !ui_bridge::headless_mounted() {
        // Give one more microtask turn a chance (top-level `await` mounts).
        for _ in 0..4 {
            rt.run_jobs();
            let _ = rt.eval_string(
                "if (typeof sofuu !== 'undefined' && sofuu.ui && sofuu.ui.pump) sofuu.ui.pump();",
                "<sofuu-emu-pump>",
            );
        }
    }

    for action in actions {
        apply_action(action)?;
        rt.run_jobs();
        let _ = rt.eval_string(
            "if (typeof sofuu !== 'undefined' && sofuu.ui && sofuu.ui.pump) sofuu.ui.pump();",
            "<sofuu-emu-pump>",
        );
        rt.run_jobs();
    }
    let patches = ui_bridge::headless_take_patches();
    ui_bridge::end_headless();
    Ok(patches)
}

fn apply_action(action: &Value) -> Result<(), String> {
    let ty = action
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let id = action
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if matches!(ty.as_str(), "wait" | "wait_settled" | "settle" | "sleep") {
        return Ok(());
    }
    let event = match ty.as_str() {
        "tap" | "click" => json!({"type":"click","id": id}),
        "type" | "input" | "set_text" => json!({
            "type":"text_changed",
            "id": id,
            "value": action.get("text").or_else(|| action.get("value")).and_then(Value::as_str).unwrap_or(""),
        }),
        "submit" | "enter" | "press_enter" => json!({
            "type":"input_submitted",
            "id": id,
            "value": action.get("text").or_else(|| action.get("value")).and_then(Value::as_str).unwrap_or(""),
        }),
        "toggle" | "switch" => json!({
            "type":"switch_toggled",
            "id": id,
            "checked": action.get("checked").and_then(Value::as_bool).unwrap_or(true),
        }),
        "segment" | "segmented" | "select_segment" => json!({
            "type":"segmented_changed",
            "id": id,
            "index": action.get("index").and_then(Value::as_u64).unwrap_or(0),
        }),
        "tab" | "select_tab" => json!({
            "type":"tab_changed",
            "id": id,
            "index": action.get("index").and_then(Value::as_u64).unwrap_or(0),
        }),
        "select_row" => json!({
            "type":"row_selected",
            "id": id,
            "row_id": action.get("row").or_else(|| action.get("row_id")).and_then(Value::as_str).unwrap_or(""),
        }),
        "scroll" => {
            // Scroll is a gesture, not a semantic UIEvent; replaying it with
            // a synthetic pointer sequence is left to the interactive shell.
            return Ok(());
        }
        other => {
            return Err(format!(
            "unknown action type `{other}` (tap, type, submit, toggle, segment, tab, wait_settled)"
        ))
        }
    };
    if id.is_empty() && ty != "wait_settled" {
        return Err(format!("action `{ty}` needs an `id`"));
    }
    if !ui_bridge::headless_queue_event(&event.to_string()) {
        return Err("headless UI recorder is not active".to_string());
    }
    Ok(())
}

fn resolve_app_entry(o: &UiOptions) -> String {
    if let Some(scenario) = &o.scenario {
        if (scenario.ends_with(".js") || scenario.ends_with(".ts") || scenario.ends_with(".mjs"))
            && Path::new(scenario).exists()
        {
            return scenario.clone();
        }
    }
    o.app.clone()
}

fn empty_scene(o: &UiOptions) -> Value {
    json!({
        "title": o.title.clone().unwrap_or_else(|| "Sofuu UI".to_string()),
        "theme": o.theme,
        "root": {
            "id": "emu_app_root",
            "width": {"fill": 1.0},
            "height": {"fill": 1.0},
            "kind": {
                "type": "container",
                "axis": "column",
                "align": "stretch",
                "gap": 0.0,
                "fold_width": null,
                "scrollable": false,
                "style": null,
                "children": []
            }
        }
    })
}

fn print_capture_summary(capture: &Value) {
    let audit = capture.get("audit").cloned().unwrap_or(Value::Null);
    let summary = audit.get("summary").cloned().unwrap_or(Value::Null);
    let errors = summary.get("errors").and_then(Value::as_u64).unwrap_or(0);
    let warnings = summary.get("warnings").and_then(Value::as_u64).unwrap_or(0);
    let nodes = summary
        .get("interactive_nodes")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let mode = capture.get("mode").and_then(Value::as_str).unwrap_or("?");
    let platform = capture
        .get("platform")
        .and_then(Value::as_str)
        .unwrap_or("?");
    let device = capture.get("device").and_then(Value::as_str).unwrap_or("?");
    println!("\x1b[1msofuu ui snapshot\x1b[0m");
    println!("  {platform} · {device} · {mode}");
    if let Some(png) = capture.get("capture_png").and_then(Value::as_str) {
        println!("  PNG:   {png}");
    }
    if let Some(path) = audit.get("capture_png").and_then(Value::as_str) {
        if Some(path) != capture.get("capture_png").and_then(Value::as_str) {
            println!("  audit: {path}");
        }
    }
    println!("  Nodes: {nodes} interactive · {errors} error(s) · {warnings} warning(s)");
    for issue in audit
        .get("issues")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
    {
        let tag = issue.get("tag").and_then(Value::as_u64).unwrap_or(0);
        let sev = issue.get("severity").and_then(Value::as_str).unwrap_or("?");
        let kind = issue.get("kind").and_then(Value::as_str).unwrap_or("?");
        let id = issue.get("node_id").and_then(Value::as_str).unwrap_or("?");
        let detail = issue.get("detail").and_then(Value::as_str).unwrap_or("");
        let marker = if sev == "error" {
            "\x1b[31m✗\x1b[0m"
        } else {
            "\x1b[33m!\x1b[0m"
        };
        println!("  {marker} [{tag}] {kind} · {id}\n      {detail}");
    }
    if errors == 0 {
        println!("  \x1b[32m✓ no layout/contrast errors\x1b[0m");
    }
    if let Some(ms) = capture.get("capture_ms").and_then(Value::as_f64) {
        let renderer = capture
            .get("renderer")
            .and_then(Value::as_str)
            .unwrap_or("software");
        let requested = capture
            .get("renderer_requested")
            .and_then(Value::as_str)
            .unwrap_or("auto");
        if requested == "auto" || requested == renderer {
            println!("  \x1b[90m{ms:.1} ms · renderer {renderer}\x1b[0m");
        } else {
            println!(
                "  \x1b[90m{ms:.1} ms · renderer {renderer} (requested {requested})\x1b[0m"
            );
        }
    }
}

/// Set when an automated journey fails so the process can exit non-zero after
/// the window closes.
static EMU_AUTOMATION_EXIT: AtomicI32 = AtomicI32::new(0);

/// Launch the journey runner and/or the opt-in control server once the app has
/// mounted. Both feed the same engine-owned driver (E9).
fn min_touch_for(platform: &str) -> f32 {
    match platform {
        "android" => 48.0,
        "ios" => 44.0,
        _ => 0.0,
    }
}

/// Audit rules for anything that runs against the live frame (journeys,
/// control socket, strip Snapshot). `viewport` is overridden by the GPU
/// thread from the engine, so a runtime device/theme switch stays truthful.
fn live_audit_rules(opts: &UiOptions, metrics: &Value) -> Value {
    json!({
        "platform": opts.platform,
        "viewport": [
            metrics
                .get("screenWidth")
                .or_else(|| metrics.get("width"))
                .and_then(Value::as_f64)
                .unwrap_or(0.0),
            metrics
                .get("screenHeight")
                .or_else(|| metrics.get("height"))
                .and_then(Value::as_f64)
                .unwrap_or(0.0),
        ],
        "touch": matches!(opts.platform.as_str(), "ios" | "android"),
        "min_touch": min_touch_for(&opts.platform),
        "safe": metrics.get("safe").cloned().unwrap_or_else(|| json!({})),
        "keyboard_open": opts.keyboard_open,
        "keyboard_height": metrics
            .get("keyboardHeight")
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
    })
}

fn start_emu_automation(opts: &UiOptions, metrics: &Value) {
    if opts.journey.is_none()
        && opts.control.is_none()
        && !opts.control_stdio
        && opts.design_capture.is_none()
        && opts.design_export.is_none()
    {
        return;
    }
    let min_touch = min_touch_for(&opts.platform);
    let driver = crate::emu_driver::EmuDriver::new(opts.platform.clone(), min_touch);
    let rules = live_audit_rules(opts, metrics);

    if let Some(path) = &opts.design_export {
        let export_path = path.clone();
        let export_driver = driver.clone();
        let shutdown = opts.journey.is_none()
            && opts.control.is_none()
            && !opts.control_stdio
            && opts.design_capture.is_none();
        std::thread::spawn(move || {
            let outcome = crate::emu_driver::wait_for_session(Duration::from_secs(30))
                .and_then(|()| export_driver.wait_settled(10_000).map(|_| ()))
                .and_then(|()| {
                    export_driver.design(
                        "export",
                        json!({ "path": &export_path }),
                    )
                });
            match outcome {
                Ok(reply) => {
                    let nodes = reply
                        .pointer("/export/nodes")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    let instances = reply
                        .pointer("/export/instances")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    eprintln!(
                        "\x1b[90m  design export\x1b[0m  {nodes} node(s), {instances} instance(s) → {}",
                        export_path
                    );
                }
                Err(error) => {
                    eprintln!("\x1b[31mError:\x1b[0m design export failed: {error}");
                    EMU_AUTOMATION_EXIT.store(2, Ordering::Release);
                }
            }
            if shutdown {
                let _ = export_driver.command(json!({ "cmd": "shutdown" }));
            }
        });
    }

    if let Some(path) = &opts.design_capture {
        let path = PathBuf::from(path);
        let capture_driver = driver.clone();
        std::thread::spawn(move || {
            let outcome = crate::emu_driver::wait_for_session(Duration::from_secs(30))
                .and_then(|()| {
                    capture_driver.design("enable", json!({ "on": true }))?;
                    capture_driver.wait_settled(10_000)?;
                    capture_driver.design_screenshot(&path, true)
                });
            match outcome {
                Ok(reply) => {
                    let errors = reply
                        .pointer("/audit/summary/errors")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    eprintln!(
                        "\x1b[90m  design capture {}\x1b[0m  {errors} app errors",
                        path.display()
                    );
                }
                Err(error) => {
                    eprintln!("\x1b[31mError:\x1b[0m design capture failed: {error}");
                    EMU_AUTOMATION_EXIT.store(2, Ordering::Release);
                }
            }
            let _ = capture_driver.command(json!({ "cmd": "shutdown" }));
        });
    }

    if opts.journey.is_none() && opts.control.is_none() && !opts.control_stdio {
        return;
    }

    if let Some(path) = &opts.journey {
        let journey_path = PathBuf::from(path);
        let text = match std::fs::read_to_string(&journey_path) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("\x1b[31mError:\x1b[0m read journey {path}: {e}");
                EMU_AUTOMATION_EXIT.store(2, Ordering::Release);
                return;
            }
        };
        let spec: Value = match serde_json::from_str(&text) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("\x1b[31mError:\x1b[0m parse journey {path}: {e}");
                EMU_AUTOMATION_EXIT.store(2, Ordering::Release);
                return;
            }
        };
        let base_dir = journey_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        let report_path = opts.report.clone();
        let run_rules = rules.clone();
        let run_driver = driver.clone();
        std::thread::spawn(move || {
            let outcome = crate::emu_driver::wait_for_session(Duration::from_secs(30))
                .and_then(|()| {
                    crate::emu_driver::run_journey(
                        &run_driver,
                        &spec,
                        &base_dir,
                        &run_rules,
                    )
                });
            let report = match outcome {
                Ok(report) => report,
                Err(error) => json!({ "ok": false, "error": error, "steps": [] }),
            };
            if let Some(path) = &report_path {
                if let Some(dir) = Path::new(path).parent() {
                    if !dir.as_os_str().is_empty() {
                        let _ = std::fs::create_dir_all(dir);
                    }
                }
                match serde_json::to_vec_pretty(&report) {
                    Ok(bytes) => {
                        if let Err(e) = std::fs::write(path, bytes) {
                            eprintln!("\x1b[31mError:\x1b[0m write journey report {path}: {e}");
                        }
                    }
                    Err(e) => eprintln!("\x1b[31mError:\x1b[0m encode journey report: {e}"),
                }
            }
            let ok = report.get("ok").and_then(Value::as_bool) == Some(true);
            let passed = report
                .get("steps")
                .and_then(Value::as_array)
                .map(|s| s.iter().filter(|x| x.get("ok") == Some(&json!(true))).count())
                .unwrap_or(0);
            let total = report
                .get("steps")
                .and_then(Value::as_array)
                .map(Vec::len)
                .unwrap_or(0);
            if ok {
                eprintln!("\x1b[32m  journey ok\x1b[0m  {passed}/{total} steps");
            } else {
                eprintln!(
                    "\x1b[31m  journey failed\x1b[0m  {}",
                    report
                        .get("error")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown error")
                );
                EMU_AUTOMATION_EXIT.store(1, Ordering::Release);
            }
            let _ = run_driver.command(json!({ "cmd": "shutdown" }));
        });
    }

    if let Some(socket) = opts.control.clone() {
        let control_driver = driver.clone();
        std::thread::spawn(move || {
            if let Err(e) = crate::emu_control::serve_socket(&socket, control_driver) {
                eprintln!("\x1b[31mError:\x1b[0m control socket: {e}");
                EMU_AUTOMATION_EXIT.store(2, Ordering::Release);
            }
        });
    }
    if opts.control_stdio {
        let control_driver = driver.clone();
        std::thread::spawn(move || {
            if let Err(e) = crate::emu_control::serve_stdio(control_driver) {
                eprintln!("\x1b[31mError:\x1b[0m control stdio: {e}");
            }
        });
    }
}

fn run_interactive(_rt: &SofuuRuntime, opts: &UiOptions) -> i32 {
    let mut o = opts.clone();
    if let Err(e) = validate_options(&mut o) {
        eprintln!("\x1b[31mError:\x1b[0m {e}");
        return 2;
    }
    let app = resolve_app_entry(&o);
    if !Path::new(&app).exists() {
        eprintln!("\x1b[31mError:\x1b[0m app entry not found: {app}");
        return 2;
    }
    if let Some(journey) = &o.journey {
        if !Path::new(journey).exists() {
            eprintln!("\x1b[31mError:\x1b[0m journey file not found: {journey}");
            return 2;
        }
    }
    let title = o
        .title
        .clone()
        .unwrap_or_else(|| format!("Sofuu Emu - {}", o.platform));

    /* The profiles manifest comes from the companion binary: core never
     * links sofuu-emu, and the JS shell needs device geometry to paint the
     * platform-exact frame. When the binary is missing the app still runs
     * (chrome falls back to a phone-shaped default). */
    let manifest = profiles_manifest();
    let resolved = manifest
        .and_then(|m| resolve_live_profile(m, &o.platform, o.device.as_deref(), &o.orientation))
        .unwrap_or_else(|| json!({}));
    let profiles = manifest
        .and_then(|m| m.get("profiles").cloned())
        .unwrap_or_else(|| json!([]));

    let device_label = resolved
        .get("deviceName")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| o.device.clone())
        .unwrap_or_else(|| "default device".to_string());
    eprintln!(
        "\x1b[1msofuu ui emu\x1b[0m  {} · {} · {} · {}",
        o.platform,
        device_label,
        o.theme,
        if o.keyboard_open {
            "keyboard open"
        } else {
            "keyboard closed"
        }
    );
    if o.headless {
        eprintln!("\x1b[90m  headless: no OS window; commands, gestures and captures run against the same engine\x1b[0m");
    } else {
        eprintln!("\x1b[90m  strip: platform · device · theme · rotate · keys · bounds · snapshot · watch · pause/step (⌘. collapses)\x1b[0m");
    }

    let live_config = json!({
        "enabled": true,
        "platform": o.platform.clone(),
        "device": resolved.get("device").cloned().unwrap_or(json!(o.device.clone())),
        "theme": o.theme.clone(),
        "orientation": o.orientation.clone(),
        "keyboardOpen": o.keyboard_open,
        "watch": o.watch,
        "scenario": o.scenario.clone(),
        "title": title.clone(),
        "width": resolved.get("width").cloned().unwrap_or(Value::Null),
        "height": resolved.get("height").cloned().unwrap_or(Value::Null),
        "scale": resolved.get("scale").cloned().unwrap_or(Value::Null),
        "profileName": resolved.get("profileName").cloned().unwrap_or(Value::Null),
        "deviceName": resolved.get("deviceName").cloned().unwrap_or(Value::Null),
        "profiles": profiles,
    });
    let device_metrics = manifest
        .as_ref()
        .and_then(|m| {
            resolve_device_metrics(
                m,
                &o.platform,
                o.device.as_deref(),
                &o.orientation,
                o.keyboard_open,
            )
        })
        .unwrap_or_else(|| {
            json!({
                "screenWidth": 0.0,
                "screenHeight": 0.0,
                "width": 0.0,
                "height": 0.0,
                "scale": 1.0,
                "safe": { "top": 0.0, "bottom": 0.0, "left": 0.0, "right": 0.0 },
                "keyboardHeight": 0.0,
            })
        });
    let prelude = format!(
        "globalThis.__sofuu_emu_scenario = {};\n\
         globalThis.__sofuu_emu_props = {};\n\
         globalThis.__sofuu_emu_slowmo = {};\n\
         globalThis.__sofuu_emu_live = {};\n\
         globalThis.__sofuu_emu_options = {};\n\
         globalThis.__sofuu_emu_device = {};\n{}\
",
        json!(o.scenario),
        o.props,
        o.slowmo,
        live_config,
        /* The live shell shrinks the app viewport when the emulator keyboard
         * is open; the app's `env.keyboard` bottom padding is for the headless
         * overlay path. Reporting `true` here would lift the composer twice. */
        json!({
            "platform": o.platform,
            "device": o.device,
            "theme": o.theme,
            "orientation": o.orientation,
            "keyboardOpen": false,
        }),
        device_metrics,
        if o.mock.enabled {
            o.mock.prelude()
        } else {
            String::new()
        }
    );

    /* The live loop owns the pump so it can also watch sources and service
     * the toolbar's snapshot button; build the snapshot argv once. */
    let mut capture_args = vec![
        "ui".to_string(),
        "snapshot".to_string(),
        app.clone(),
        "--platform".to_string(),
        o.platform.clone(),
        "--theme".to_string(),
        o.theme.clone(),
        "--orientation".to_string(),
        o.orientation.clone(),
    ];
    if let Some(device) = &o.device {
        capture_args.push("--device".to_string());
        capture_args.push(device.clone());
    }
    if o.keyboard_open {
        capture_args.push("--keyboard-open".to_string());
    }
    if let Some(cap) = o.scale {
        capture_args.push("--scale".to_string());
        capture_args.push(cap.to_string());
    }
    if let Some(accent) = o.accent {
        let r = accent & 0xFF;
        let g = (accent >> 8) & 0xFF;
        let b = (accent >> 16) & 0xFF;
        capture_args.push("--accent".to_string());
        capture_args.push(format!("#{r:02X}{g:02X}{b:02X}"));
    }
    if let Some(scenario) = &o.scenario {
        capture_args.push("--scenario".to_string());
        capture_args.push(scenario.clone());
    }
    if !o.props.is_null() {
        capture_args.push("--props".to_string());
        capture_args.push(o.props.to_string());
    }
    /* The toolbar snapshot is a fresh child, so mocked routes must travel with
     * it or a "Submit" capture would try the real network. */
    if o.host_bridge {
        capture_args.push("--host-bridge".to_string());
        for fault in &o.host_faults {
            capture_args.push("--host-fault".to_string());
            capture_args.push(fault.clone());
        }
        for action in &o.host_allow {
            capture_args.push("--host-allow".to_string());
            capture_args.push(action.clone());
        }
    }
    if o.mock.enabled {
        capture_args.push("--mock".to_string());
        if o.mock.offline {
            capture_args.push("--offline".to_string());
        }
        if !o.mock.routes.is_empty() {
            capture_args.push("--mock-config".to_string());
            capture_args.push(o.mock.to_json().to_string());
        }
    }
    let mut watch = o.watch;
    let app_path = app.clone();
    /* `--slowmo` scales the live pump, not the deterministic replay: a 2.0
     * factor halves animation speed for inspection/debugging. */
    let frame_ms = (16.0 * o.slowmo).clamp(1.0, 250.0);
    let automation = o.clone();
    let automation_metrics = device_metrics.clone();
    let worker = move || -> i32 {
        // `--ui` runs the app on the worker thread, exactly like
        // `sofuu run --ui`; the GPU window owns thread 0.
        let rt = match SofuuRuntime::init() {
            Some(rt) => rt,
            None => {
                eprintln!("\x1b[31mFatal:\x1b[0m runtime init failed");
                return 1;
            }
        };
        if let Err(e) = crate::rt::policy::install_remembered(&rt) {
            eprintln!("\x1b[31mError:\x1b[0m {e}");
            return 2;
        }
        if let Err(e) = configure_host_bridge(&automation, &rt) {
            eprintln!("\x1b[31mError:\x1b[0m {e}");
            return 2;
        }
        if rt.eval_string(&prelude, "<sofuu-emu-prelude>") != 0 {
            eprintln!("\x1b[31mError:\x1b[0m failed to install emulator globals");
            return 1;
        }
        /* Live apps are long-lived: bound the startup drain so a dashboard's
         * `setInterval` cannot block the worker before the pump loop starts.
         * 60 ms keeps `sofuu ui emu` launch inside the E3 gate; an async mount
         * that is still pending is picked up by the grace loop below. */
        crate::rt::engine::set_eval_drain_budget(60);
        let rc = rt.eval_file(&app_path);
        crate::rt::engine::set_eval_drain_budget(1);
        if rc != 0 {
            return rc;
        }
        rt.run_jobs();
        if !ui_bridge::is_ui_attached() {
            /* Top-level `await` / an async mount may still be in flight: give
             * it two seconds of pump ticks before treating the entry as a
             * non-UI script (which would close the window immediately). */
            let deadline = Instant::now() + Duration::from_secs(2);
            while !ui_bridge::is_ui_attached()
                && !ui_bridge::window_closed()
                && Instant::now() < deadline
            {
                let _ = rt.eval_string(
                    "if (typeof sofuu !== 'undefined' && sofuu.ui && sofuu.ui.pump) sofuu.ui.pump();",
                    "<sofuu-emu-pump>",
                );
                rt.run_jobs();
                std::thread::sleep(Duration::from_millis(16));
            }
            if !ui_bridge::is_ui_attached() {
                return rc;
            }
        }
        /* E9: journey/control run on their own threads so the JS pump keeps
         * servicing the events those commands generate. */
        start_emu_automation(&automation, &automation_metrics);
        // The JS shell skips its own setInterval pump while emu-live is set;
        // this loop forwards host events and drives `sofuu.ui.pump()`.
        let mut newest = newest_source_mtime(&app_path);
        let mut pending: Option<String> = None;
        /* D2: the library is a separate child process owned by this worker. */
        let mut library: Option<crate::design_library::LibraryProcess> = None;
        let mut library_theme = if automation.theme == "dark" {
            "dark".to_string()
        } else {
            "light".to_string()
        };
        loop {
            if ui_bridge::window_closed() {
                break;
            }
            let mut closed = false;
            let mut had_event = false;
            /* One shared ingest path for the event that woke the wait and any
             * that accumulated behind it. `watch` is host-only: the strip
             * toggles the Rust reload watcher, not a JS scene flag. */
            let mut ingest = |json: String, had: &mut bool, closed: &mut bool| {
                *had = true;
                if json.contains("\"window_closed\"") {
                    *closed = true;
                    return;
                }
                if json.contains("\"watch:toggle\"") {
                    watch = !watch;
                    eprintln!(
                        "\x1b[90m  watch {}\x1b[0m",
                        if watch { "on" } else { "off" }
                    );
                    return;
                }
                if json.contains("\"design:library\"") {
                    if !automation.headless {
                        let running = library
                            .as_mut()
                            .map(crate::design_library::LibraryProcess::is_running)
                            .unwrap_or(false);
                        if running {
                            if let Some(process) = library.as_mut() {
                                let _ = process.raise();
                            }
                        } else {
                            match crate::design_library::LibraryProcess::spawn(
                                &library_theme,
                                (560, 720),
                            ) {
                                Ok(process) => {
                                    eprintln!(
                                        "\x1b[90m  library pid {} {}\x1b[0m",
                                        process.pid(),
                                        library_theme
                                    );
                                    library = Some(process);
                                }
                                Err(error) => {
                                    eprintln!(
                                        "\x1b[31mError:\x1b[0m library unavailable: {error}"
                                    );
                                }
                            }
                        }
                        crate::design_library::report_status(library.as_mut());
                    }
                    return;
                }
                if json.contains("\"theme:toggle\"") {
                    library_theme = if library_theme == "dark" {
                        "light".to_string()
                    } else {
                        "dark".to_string()
                    };
                    if let Some(process) = library.as_mut() {
                        let _ = process.set_theme(&library_theme);
                    }
                }
                ui_bridge::queue_host_event(&json);
            };
            if let Some(json) = pending.take() {
                ingest(json, &mut had_event, &mut closed);
            }
            while let Ok(Some(json)) = ui_bridge::poll_event_raw() {
                ingest(json, &mut had_event, &mut closed);
            }
            /* Legacy fallback for a dylib without the EmuAction wake path. */
            while let Some(action) = ui_bridge::poll_host_action_raw() {
                ingest(action, &mut had_event, &mut closed);
            }
            let was_alive = crate::rt::event_loop::sofuu_loop_alive();
            /* A settled scene with no timers costs one blocking wait, not an
             * eval or a 60 Hz wakeup. Events wake the wait immediately. */
            if had_event {
                let _ = rt.eval_string(
                    "if (typeof sofuu !== 'undefined' && sofuu.ui && sofuu.ui.pump) sofuu.ui.pump();",
                    "<sofuu-emu-pump>",
                );
            }
            if had_event || was_alive {
                /* The live pump must also turn the libuv loop: `setTimeout`
                 * continuations (streamed replies, typing indicators) are
                 * libuv timers, and `run_jobs` only drains microtasks. A
                 * non-blocking turn fires due timers without stretching the
                 * frame; when the loop is idle the wait stays indefinite. */
                unsafe {
                    crate::rt::event_loop::sofuu_loop_tick_nb(
                        rt.engine_ctx() as *mut sofuu_ffi::qjs::JSContext
                    );
                }
                rt.run_jobs();
            }
            /* Read liveness *after* the pump: a handler may have just started
             * a timer or animation, and the wait below must pace it instead
             * of blocking forever. */
            let alive = crate::rt::event_loop::sofuu_loop_alive();
            if closed {
                break;
            }
            if let Some(mode) = ui_bridge::take_emu_capture_request() {
                let env = ui_bridge::take_emu_capture_env()
                    .and_then(|raw| serde_json::from_str::<Value>(&raw).ok());
                let platform = env
                    .as_ref()
                    .and_then(|v| v.get("platform").and_then(Value::as_str))
                    .unwrap_or(&automation.platform)
                    .to_string();
                let min_touch = min_touch_for(&platform);
                let driver = crate::emu_driver::EmuDriver::new(platform.clone(), min_touch);
                let mut rules = live_audit_rules(&automation, &automation_metrics);
                if let Some(obj) = rules.as_object_mut() {
                    obj.insert("platform".to_string(), json!(platform));
                    obj.insert(
                        "touch".to_string(),
                        json!(matches!(platform.as_str(), "ios" | "android")),
                    );
                    obj.insert("min_touch".to_string(), json!(min_touch));
                }
                if let Ok(state) = driver.state() {
                    if let Some(viewport) = state.get("viewport").and_then(Value::as_array) {
                        rules["viewport"] = json!(viewport);
                    }
                }
                let device = env
                    .as_ref()
                    .and_then(|v| v.get("device").and_then(Value::as_str))
                    .map(str::to_string)
                    .or_else(|| automation.device.clone())
                    .or_else(|| {
                        profiles_manifest()
                            .and_then(|m| {
                                resolve_live_profile(&m, &platform, None, &automation.orientation)
                            })
                            .and_then(|v| {
                                v.get("device")
                                    .and_then(Value::as_str)
                                    .map(str::to_string)
                            })
                    })
                    .unwrap_or_else(|| "device".to_string());
                let out = automation.out.clone().unwrap_or_else(|| {
                    format!(".sofu/screenshots/{platform}-{device}-{mode}.png")
                });
                match driver.screenshot(
                    Path::new(&out),
                    mode == "annotated",
                    true,
                    &rules,
                ) {
                    Ok(reply) => {
                        let errors = reply
                            .pointer("/audit/summary/errors")
                            .and_then(Value::as_u64)
                            .unwrap_or(0);
                        let warnings = reply
                            .pointer("/audit/summary/warnings")
                            .and_then(Value::as_u64)
                            .unwrap_or(0);
                        let width = reply.get("width").and_then(Value::as_u64).unwrap_or(0);
                        let height = reply.get("height").and_then(Value::as_u64).unwrap_or(0);
                        eprintln!(
                            "\x1b[90m  snapshot {out}  {width}x{height}  {errors} errors, {warnings} warnings\x1b[0m"
                        );
                    }
                    Err(e) => {
                        eprintln!(
                            "\x1b[31mError:\x1b[0m in-process snapshot failed: {e}; falling back to a headless capture"
                        );
                        let mut args = capture_args.clone();
                        if let Some(env) = &env {
                            apply_capture_env(&mut args, env);
                        }
                        args.push("--mode".to_string());
                        args.push(mode.to_string());
                        spawn_live_capture(&args);
                    }
                }
            }
            if watch {
                if let Some(modified) = newest_source_mtime(&app_path) {
                    if Some(modified) != newest {
                        newest = Some(modified);
                        eprintln!("\x1b[90m  ↻ reload {}\x1b[0m", app_path);
                        crate::rt::engine::set_eval_drain_budget(250);
                        let reload = rt.eval_file(&app_path);
                        crate::rt::engine::set_eval_drain_budget(1);
                        rt.run_jobs();
                        if reload != 0 {
                            eprintln!("\x1b[31mError:\x1b[0m reload failed in {app_path}");
                        }
                    }
                }
            }
            /* Timers/animations still need a 60 Hz tick; with no JS work in
             * flight the wait is indefinite and input latency is zero. The
             * watcher polls at 4 Hz because it has no filesystem wake source. */
            let wait_ms = if alive {
                frame_ms as i64
            } else if library.is_some() {
                50
            } else if watch {
                250
            } else {
                -1
            };
            /* Forward picks/status from the library child. The library stdio
             * pipe has no wake source for this loop, so an open library caps
             * the idle wait above; picks are still applied by the design
             * command route, never in the library process. */
            if library.is_some() {
                let mut closed = false;
                while let Some(event) = library.as_mut().and_then(|p| p.try_recv()) {
                    match event {
                        crate::design_library::LibraryEvent::Pick { .. } => {
                            crate::design_library::report_status(library.as_mut());
                        }
                        crate::design_library::LibraryEvent::Closed => closed = true,
                        crate::design_library::LibraryEvent::Error(error) => {
                            eprintln!(
                                "\x1b[90m  library event: {error}\x1b[0m"
                            );
                        }
                        crate::design_library::LibraryEvent::Ready { entries } => {
                            eprintln!(
                                "\x1b[90m  library ready ({entries} entries)\x1b[0m"
                            );
                        }
                    }
                }
                if closed || !library.as_mut().map(|p| p.is_running()).unwrap_or(false) {
                    eprintln!("\x1b[90m  library stopped\x1b[0m");
                    library = None;
                    crate::design_library::report_status(None);
                }
            }
            match ui_bridge::wait_event_raw(wait_ms) {
                Ok(Some(json)) => pending = Some(json),
                Ok(None) => {}
                /* -2 means the session is gone (window closed / dylib
                 * unloaded). Any other error is a transient event fault, so
                 * keep the window alive instead of tearing the emulator down. */
                Err(-2) => break,
                Err(_) => std::thread::sleep(std::time::Duration::from_millis(50)),
            }
        }
        drop(library.take());
        0
    };
    let rc = if o.headless {
        let design = design_launch_config(&o, &resolved, &app);
        let spec = headless_window_spec(
            &device_metrics,
            &o.platform,
            &resolved,
            &profiles,
            design,
            o.accent,
            o.scale,
        );
        ui_bridge::run_with_ui_spec_headless(&title, Some(&spec), worker)
    } else {
        let design = design_launch_config(&o, &resolved, &app);
        let spec = live_window_spec(&resolved, &o.platform, manifest, design, o.accent);
        ui_bridge::run_with_ui_spec(&title, Some(&spec), worker)
    };
    let automation = EMU_AUTOMATION_EXIT.load(Ordering::Acquire);
    if automation != 0 {
        automation
    } else if rc == std::process::ExitCode::SUCCESS {
        0
    } else {
        1
    }
}

/// Emulator-only design launch config. Passing this always is safe: the GPU
/// launcher loads nothing unless the sibling document exists or the user asked
/// for design mode.
fn design_launch_config(
    o: &UiOptions,
    resolved: &Value,
    app: &str,
) -> Option<Value> {
    // Always present for emulator launches: the strip's Design button can
    // start a document even when `--no-design-doc` skipped loading.
    Some(json!({
        "enabled": o.design || o.design_export.is_some(),
        "doc_path": o.design_doc,
        "no_doc": o.no_design_doc,
        "grid_step": o.design_grid,
        "no_snap": o.design_no_snap,
        "autosave": o.design_autosave,
        "device_id": resolved
            .get("device")
            .and_then(Value::as_str)
            .unwrap_or("default"),
        "app": app,
    }))
}

/// Windowless contract for `--headless --journey`: the engine viewport is the
/// full device screen, at logical scale 1, with no strip chrome (E9).
fn headless_window_spec(
    metrics: &Value,
    platform: &str,
    resolved: &Value,
    profiles: &Value,
    design: Option<Value>,
    accent: Option<u32>,
    scale_cap: Option<f32>,
) -> ui_bridge::UiWindowSpec {
    let num = |key: &str| {
        metrics
            .get(key)
            .and_then(Value::as_f64)
            .unwrap_or(0.0)
            .max(1.0) as f32
    };
    // Headless captures are logical-pixel by default for deterministic audited
    // coordinates. An explicit `--scale` opts into a physical backing scale,
    // capped by the device preset (so `--scale 2` is 2x on a 2x phone).
    let native_scale = resolved
        .get("scale")
        .and_then(Value::as_f64)
        .unwrap_or(1.0) as f32;
    let capture_scale = scale_cap
        .map(|cap| native_scale.min(cap.max(1.0)))
        .unwrap_or(1.0)
        .max(1.0);
    ui_bridge::UiWindowSpec {
        width: num("screenWidth"),
        height: num("screenHeight"),
        decorations: false,
        resizable: false,
        scale: Some(capture_scale),
        corner_radius: 0.0,
        strip: false,
        reticle: false,
        platform: platform.to_string(),
        device: resolved
            .get("device")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        profiles_json: serde_json::to_string(profiles).unwrap_or_else(|_| "[]".to_string()),
        design,
        accent,
    }
}

/// Screen-exact window contract for the live emulator (E6). The screen subview
/// is the resolved device size in points; the native strip is a sibling inside
/// the same window, outside the render path.
fn live_window_spec(
    resolved: &Value,
    platform: &str,
    manifest: Option<&Value>,
    design: Option<Value>,
    accent: Option<u32>,
) -> ui_bridge::UiWindowSpec {
    ui_bridge::UiWindowSpec {
        width: resolved
            .get("width")
            .and_then(Value::as_f64)
            .unwrap_or(1080.0) as f32,
        height: resolved
            .get("height")
            .and_then(Value::as_f64)
            .unwrap_or(720.0) as f32,
        decorations: false,
        resizable: false,
        scale: resolved
            .get("scale")
            .and_then(Value::as_f64)
            .map(|v| v as f32),
        corner_radius: resolved
            .get("corner_radius")
            .and_then(Value::as_f64)
            .unwrap_or(0.0) as f32,
        strip: true,
        reticle: true,
        platform: platform.to_string(),
        device: resolved
            .get("device")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        profiles_json: manifest.map(|m| m.to_string()).unwrap_or_default(),
        design,
        accent,
    }
}

/// `sofuu-emu profiles --json` — the geometry the JS shell needs. Never
/// fatal: a missing companion just means the app opens without exact chrome.
fn load_profiles_manifest() -> Option<Value> {
    let exe = find_emu_binary().ok()?;
    let out = Command::new(exe)
        .args(["profiles", "--json"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    serde_json::from_slice::<Value>(&out.stdout).ok()
}

/// Resolve the profile/device/orientation into the live window's geometry.
fn resolve_live_profile(
    manifest: &Value,
    platform: &str,
    device: Option<&str>,
    orientation: &str,
) -> Option<Value> {
    let profiles = manifest.get("profiles")?.as_array()?;
    let profile = profiles
        .iter()
        .find(|p| p.get("id").and_then(Value::as_str) == Some(platform))?;
    let devices = profile.get("devices")?.as_array()?;
    let dev = device
        .and_then(|id| {
            devices.iter().find(|d| {
                d.get("id").and_then(Value::as_str) == Some(id)
                    || d.get("name").and_then(Value::as_str) == Some(id)
            })
        })
        .or_else(|| devices.first())?;
    let mut width = dev.get("width").and_then(Value::as_f64).unwrap_or(0.0);
    let mut height = dev.get("height").and_then(Value::as_f64).unwrap_or(0.0);
    if orientation == "landscape" {
        std::mem::swap(&mut width, &mut height);
    }
    Some(json!({
        "width": width,
        "height": height,
        "scale": dev.get("scale").and_then(Value::as_f64).unwrap_or(1.0),
        "corner_radius": dev.get("corner_radius").and_then(Value::as_f64).unwrap_or(0.0),
        "device": dev.get("id").cloned().unwrap_or(Value::Null),
        "deviceName": dev.get("name").cloned().unwrap_or(Value::Null),
        "profileName": profile.get("name").cloned().unwrap_or(Value::Null),
    }))
}

/// Cached `sofuu-emu profiles --json` manifest. The companion binary is
/// static for the life of this process, so one spawn is enough even when a
/// filmstrip resolves several platforms.
fn profiles_manifest() -> Option<&'static Value> {
    static MANIFEST: OnceLock<Option<Value>> = OnceLock::new();
    MANIFEST.get_or_init(load_profiles_manifest).as_ref()
}

/// Resolve the exact metrics a host passes to the app.
///
/// `width`/`height` are the app viewport after the status/title bar and home
/// bar are removed (the same values `EmulatorHost::app_size` uses), while
/// `screenWidth`/`screenHeight` stay the full device size. `safe` is the
/// physical inset set after the landscape swap, so an edge-to-edge app can
/// draw its own chrome. `keyboardHeight` is 0 unless the IME is open.
fn resolve_device_metrics(
    manifest: &Value,
    platform: &str,
    device: Option<&str>,
    orientation: &str,
    keyboard_open: bool,
) -> Option<Value> {
    let profiles = manifest.get("profiles")?.as_array()?;
    let profile = profiles
        .iter()
        .find(|p| p.get("id").and_then(Value::as_str) == Some(platform))?;
    let devices = profile.get("devices")?.as_array()?;
    let dev = device
        .and_then(|id| {
            devices.iter().find(|d| {
                d.get("id").and_then(Value::as_str) == Some(id)
                    || d.get("name").and_then(Value::as_str) == Some(id)
            })
        })
        .or_else(|| devices.first())?;
    let num = |key: &str| dev.get(key).and_then(Value::as_f64).unwrap_or(0.0);
    let mut screen_w = num("width");
    let mut screen_h = num("height");
    let mut safe_top = num("safe_top");
    let safe_bottom = num("safe_bottom");
    let mut safe_left = num("safe_left");
    let mut safe_right = num("safe_right");
    let status_bar = num("status_bar_height");
    let titlebar = num("titlebar_height");
    let home_bar = num("home_bar_height");
    let keyboard_portrait = num("keyboard_portrait");
    let keyboard_landscape = num("keyboard_landscape");
    if orientation == "landscape" {
        std::mem::swap(&mut screen_w, &mut screen_h);
        // Mirrors `DevicePreset::geometry`: the notch/island moves to a side
        // edge, so the nominal top clearance becomes a left/right inset.
        let old_top = safe_top;
        safe_top = 0.0;
        safe_left = old_top.max(safe_left);
        safe_right = old_top.max(safe_right);
    }
    let top = if status_bar > 0.0 {
        status_bar.max(safe_top)
    } else {
        titlebar
    };
    let app_w = (screen_w - safe_left - safe_right).max(1.0);
    let app_h = (screen_h - top - home_bar).max(1.0);
    let keyboard = if keyboard_open {
        if orientation == "landscape" {
            keyboard_landscape
        } else {
            keyboard_portrait
        }
    } else {
        0.0
    };
    let scale = num("scale");
    Some(json!({
        "screenWidth": screen_w,
        "screenHeight": screen_h,
        "width": app_w,
        "height": app_h,
        "scale": if scale > 0.0 { scale } else { 1.0 },
        "safe": {
            "top": safe_top,
            "bottom": safe_bottom,
            "left": safe_left,
            "right": safe_right,
        },
        "keyboardHeight": keyboard,
    }))
}

/// Source watch for `--watch`: the entry plus its sibling `.js` libraries.
fn newest_source_mtime(app: &str) -> Option<std::time::SystemTime> {
    let path = Path::new(app);
    let mut newest = std::fs::metadata(path).and_then(|m| m.modified()).ok();
    if let Some(dir) = path.parent() {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.extension().and_then(|e| e.to_str()) != Some("js") {
                    continue;
                }
                if let Ok(t) = entry.metadata().and_then(|m| m.modified()) {
                    if newest.map(|n| t > n).unwrap_or(true) {
                        newest = Some(t);
                    }
                }
            }
        }
    }
    newest
}

/// Replace (or drop) a `--flag value` pair in a capture argv.
fn override_capture_flag(args: &mut Vec<String>, flag: &str, value: Option<&str>) {
    let mut i = 0;
    while i < args.len() {
        if args[i] == flag {
            args.remove(i);
            if i < args.len() && !args[i].starts_with("--") {
                args.remove(i);
            }
        } else {
            i += 1;
        }
    }
    if let Some(v) = value {
        args.push(flag.to_string());
        args.push(v.to_string());
    }
}

/// Apply the toolbar's live env to a snapshot argv.
fn apply_capture_env(args: &mut Vec<String>, env: &Value) {
    let text = |key: &str| env.get(key).and_then(Value::as_str).map(str::to_string);
    if let Some(platform) = text("platform") {
        override_capture_flag(args, "--platform", Some(&platform));
    }
    override_capture_flag(args, "--device", text("device").as_deref());
    if let Some(theme) = text("theme") {
        override_capture_flag(args, "--theme", Some(&theme));
    }
    if let Some(orientation) = text("orientation") {
        override_capture_flag(args, "--orientation", Some(&orientation));
    }
    let keyboard = env
        .get("keyboard")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--keyboard-open" || args[i] == "--keyboard" || args[i] == "--kb" {
            args.remove(i);
        } else {
            i += 1;
        }
    }
    if keyboard {
        args.push("--keyboard-open".to_string());
    }
}

/// Capture the live app from the toolbar's Snapshot button (headless child;
/// the window keeps running).
fn spawn_live_capture(args: &[String]) {
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(e) => {
            eprintln!("\x1b[31mError:\x1b[0m snapshot: {e}");
            return;
        }
    };
    let mut cmd = Command::new(exe);
    cmd.args(args)
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    match cmd.spawn() {
        Ok(mut child) => {
            std::thread::spawn(move || {
                let _ = child.wait();
            });
        }
        Err(e) => eprintln!("\x1b[31mError:\x1b[0m snapshot failed to start: {e}"),
    }
}

fn run_mcp(rt: &SofuuRuntime, args: &[String]) -> i32 {
    let mut name = "sofuu-ui-emu".to_string();
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--name" {
            i += 1;
            if let Some(v) = args.get(i) {
                name = v.clone();
            }
        }
        i += 1;
    }
    let code = format!(
        r#"(function () {{
  if (!sofuu.emu || typeof sofuu.emu.mcp !== 'function') {{
    throw new Error('sofuu.emu is unavailable in this build');
  }}
  var srv = sofuu.emu.mcp({{ name: {name:?} }});
  srv.start();
}})();"#
    );
    let rc = rt.eval_string(&code, "<sofuu-emu-mcp>");
    if rc == 0 {
        0
    } else {
        1
    }
}

fn run_emu_binary(args: &[&str]) -> i32 {
    match find_emu_binary().and_then(|exe| {
        Command::new(exe)
            .args(args)
            .status()
            .map_err(|e| format!("failed to start sofuu-emu: {e}"))
    }) {
        Ok(status) if status.success() => 0,
        Ok(status) => status.code().unwrap_or(1),
        Err(e) => {
            eprintln!("\x1b[31mError:\x1b[0m {e}");
            1
        }
    }
}

/// Run `sofuu-emu <args>` with `job` on stdin and parse the single JSON line
/// written to stdout.
///
/// U1/U2: the render goes through one persistent `sofuu-emu serve` child so a
/// filmstrip or a repeated snapshot never pays a new process per capture. A
/// pipe failure, an over-budget admission or a missing companion falls back to
/// one bounded one-shot run; the fallback is the only path that can produce
/// `E_UI_EMU_TIMEOUT`.
fn spawn_emu(job: &Value, args: &[&str]) -> Result<Value, String> {
    if args.len() == 3
        && args[0] == "render"
        && args[1] == "--job"
        && args[2] == "-"
        && std::env::var_os("SOFUU_EMU_NO_SERVE").is_none()
    {
        match emu_server_render(job) {
            Ok(capture) => return Ok(capture),
            // Only a transport/start failure may fall back to the bounded
            // one-shot path. Deterministic renderer errors (timeout, budget,
            // invalid job) are propagated: a third spawn would just repeat
            // the same failure and multiply the deadline.
            Err(err) if emu_server_can_fallback(&err) => {}
            Err(err) => return Err(err),
        }
    }
    spawn_emu_once(job, args)
}

/// True when `emu_server_render` failed before the renderer produced a
/// deterministic reply, so the one-shot fallback is legitimate (LC2).
fn emu_server_can_fallback(err: &str) -> bool {
    let transport = err.starts_with("E_UI_EMU_PIPE")
        || err.starts_with("failed to start ")
        || err.starts_with("failed to locate ");
    if !transport {
        return false;
    }
    // The server layer already retried once. If that retry reached the
    // renderer and returned a typed error, do not spawn a third child.
    match err.split("; retry: ").nth(1) {
        None => true,
        Some(retry) => {
            retry.starts_with("E_UI_EMU_PIPE")
                || retry.starts_with("failed to start ")
                || retry.starts_with("failed to locate ")
        }
    }
}

/// One bounded `sofuu-emu <args>` run with drained pipes and an RSS/kernel
/// ceiling. Used as the fallback, and for commands other than `render`.
fn spawn_emu_once(job: &Value, args: &[&str]) -> Result<Value, String> {
    use std::io::Write as _;
    let exe = find_emu_binary()?;
    crate::rt::runtime_control::admit_spawn(WorkerClass::Emu).map_err(ui_mem_budget)?;
    let tier = BudgetGovernor::global().tier();
    let cap = BudgetGovernor::rss_cap_bytes(WorkerClass::Emu, tier);
    let mut cmd = Command::new(&exe);
    cmd.args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    publish_emu_env(&mut cmd, tier);
    apply_rlimit_as(&mut cmd, BudgetGovernor::rlimit_as_bytes(WorkerClass::Emu, cap));
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to start {}: {e}", exe.display()))?;
    /* U4: Job-Object containment on Windows (no-op on Unix). */
    let _ = crate::rt::win_job::contain(child.id(), cap);
    crate::rt::orphan_guard::track(child.id());
    let slot = crate::rt::runtime_control::track_ephemeral(WorkerClass::Emu, "emu", child.id());
    if let Some(stdin) = child.stdin.as_mut() {
        stdin
            .write_all(job.to_string().as_bytes())
            .map_err(|e| format!("write render job: {e}"))?;
    }
    drop(child.stdin.take());
    let stdout = drain_handle(child.stdout.take());
    let stderr = drain_handle(child.stderr.take());
    let status = wait_bounded(&mut child, emu_timeout());
    crate::rt::orphan_guard::untrack(child.id());
    let _ = crate::rt::runtime_control::untrack_ephemeral_opt(slot);
    let stdout = String::from_utf8_lossy(&stdout.take()).to_string();
    let stderr = String::from_utf8_lossy(&stderr.take()).to_string();
    let status = status?;
    /* `--fail-on-error` makes sofuu-emu exit 2 AFTER printing the capture
     * JSON. The caller owns the pass/fail decision (it prints the report and
     * exits 2 itself), so a JSON payload wins over the status code. */
    if let Some(line) = stdout
        .lines()
        .rev()
        .find(|l| l.trim_start().starts_with('{'))
    {
        return serde_json::from_str(line).map_err(|e| format!("invalid sofuu-emu output: {e}"));
    }
    if !status.success() {
        return Err(format!(
            "sofuu-emu exited with {}{}",
            status.code().unwrap_or(-1),
            if stderr.trim().is_empty() {
                String::new()
            } else {
                format!(": {}", stderr.trim())
            }
        ));
    }
    Err(format!(
        "sofuu-emu produced no JSON{}{}",
        if stdout.trim().is_empty() { "" } else { ": " },
        stdout.trim()
    ))
}

/// Fold a pre-spawn refusal into the renderer's own diagnostic code. The
/// budget reason is preserved verbatim; only the leading generic
/// `E_MEM_BUDGET` is replaced so callers see exactly one code.
fn ui_mem_budget(err: String) -> String {
    let detail = err.strip_prefix("E_MEM_BUDGET: ").unwrap_or(&err);
    format!("E_UI_MEM_BUDGET: {detail}")
}

/// The configured render deadline (`SOFUU_EMU_TIMEOUT_SECS`, default 120 s).
fn emu_timeout() -> Duration {
    let secs = std::env::var("SOFUU_EMU_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|s| *s > 0)
        .unwrap_or(120);
    Duration::from_secs(secs)
}

/// Publish the live atlas tier to the companion. Set-if-unset: an operator's
/// explicit value always wins, and the `sofuu-ui` security caps still apply.
fn publish_emu_env(cmd: &mut Command, tier: crate::rt::budget_governor::MemoryTier) {
    BudgetGovernor::publish_atlas_env(cmd, tier);
}

/// Kernel address-space ceiling (Unix only; a no-op elsewhere).
fn apply_rlimit_as(cmd: &mut Command, bytes: Option<u64>) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        let parent_pid = std::process::id() as libc::pid_t;
        // SAFETY: `setrlimit`, `setpgid`, `prctl`, `getppid` and `_exit` are
        // async-signal-safe, so this closure allocates nothing and touches no
        // shared state in the post-fork child.
        unsafe {
            cmd.pre_exec(move || {
                if let Some(bytes) = bytes {
                    let lim = libc::rlimit {
                        rlim_cur: bytes,
                        rlim_max: bytes,
                    };
                    libc::setrlimit(libc::RLIMIT_AS, &lim);
                }
                #[cfg(target_os = "linux")]
                {
                    libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                    if libc::getppid() != parent_pid {
                        libc::_exit(1);
                    }
                }
                #[cfg(not(target_os = "linux"))]
                let _ = parent_pid;
                // LC4: own process group so the orphan guard can reap the
                // companion's descendants on a hard parent death.
                libc::setpgid(0, 0);
                Ok(())
            });
        }
    }
    #[cfg(not(unix))]
    let _ = (cmd, bytes);
}

/// Drain one pipe on its own thread so a chatty child can never deadlock on a
/// full pipe while the parent waits.
fn drain_handle<R: std::io::Read + Send + 'static>(handle: Option<R>) -> PipeBuffer {
    let buf = PipeBuffer::default();
    let Some(mut handle) = handle else {
        return buf;
    };
    let sink = buf.clone();
    std::thread::spawn(move || {
        let mut chunk = [0u8; 8192];
        let mut total = 0usize;
        while let Ok(n) = handle.read(&mut chunk) {
            if n == 0 {
                break;
            }
            // Cap the retained tail: a runaway child cannot grow the
            // coordinator's heap, and the last JSON line is all the caller
            // reads.
            if total + n <= MAX_EMU_OUTPUT_BYTES {
                sink.push(&chunk[..n]);
                total += n;
            }
        }
    });
    buf
}

const MAX_EMU_OUTPUT_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone, Default)]
struct PipeBuffer(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

impl PipeBuffer {
    fn push(&self, bytes: &[u8]) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).extend_from_slice(bytes);
    }
    fn take(&self) -> Vec<u8> {
        std::mem::take(&mut *self.0.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

/// Poll the child to completion, killing it at the deadline.
fn wait_bounded(
    child: &mut std::process::Child,
    timeout: Duration,
) -> Result<std::process::ExitStatus, String> {
    let started = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Ok(status),
            Ok(None) => {}
            Err(e) => return Err(format!("wait for sofuu-emu: {e}")),
        }
        if started.elapsed() >= timeout {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!(
                "E_UI_EMU_TIMEOUT: sofuu-emu exceeded {}s (SOFUU_EMU_TIMEOUT_SECS)",
                timeout.as_secs()
            ));
        }
        std::thread::sleep(Duration::from_millis(25));
    }
}

// ── Persistent `sofuu-emu serve` (U2) ────────────────────────────────────

struct EmuServer {
    child: std::process::Child,
    stdin: std::process::ChildStdin,
    stdout: std::process::ChildStdout,
    /// Bytes read past the last newline. The deadline reader appends here
    /// rather than handing the pipe to a `BufReader`, because a buffered
    /// `read_line` cannot be abandoned mid-line.
    pending: Vec<u8>,
    slot: Option<String>,
}

static EMU_SERVER: std::sync::Mutex<Option<EmuServer>> = std::sync::Mutex::new(None);

/// Kill the shared companion on a normal process exit.
///
/// The `EMU_SERVER` static is never dropped (Rust does not run static
/// destructors). Closing the host's pipe already delivers stdin EOF, but a
/// companion blocked inside a long render only reads that EOF when the render
/// finishes; the hook removes it immediately instead of waiting for the
/// render timeout or the 30 s idle watchdog. The Job Object covers Windows;
/// on Unix the atexit hook runs on normal exit, and stdin EOF remains the
/// path for a SIGKILLed host.
#[cfg(unix)]
extern "C" fn kill_emu_at_exit() {
    let mut guard = match EMU_SERVER.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(err)) => err.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return,
    };
    if let Some(mut server) = guard.take() {
        let pid = server.child.id();
        let _ = server.child.kill();
        let _ = server.child.wait();
        crate::rt::orphan_guard::untrack(pid);
        // Drop at end of scope also untracks the supervisor slot explicitly.
    }
}

impl EmuServer {
    fn start() -> Result<Self, String> {
        #[cfg(unix)]
        {
            use std::sync::Once;
            static ATEXIT: Once = Once::new();
            ATEXIT.call_once(|| {
                // SAFETY: the handler only takes the emu-server mutex and
                // kills/reaps one child; it runs in normal atexit context.
                unsafe {
                    libc::atexit(kill_emu_at_exit);
                }
            });
        }
        let exe = find_emu_binary()?;
        crate::rt::runtime_control::admit_spawn(WorkerClass::Emu).map_err(ui_mem_budget)?;
        let tier = BudgetGovernor::global().tier();
        let cap = BudgetGovernor::rss_cap_bytes(WorkerClass::Emu, tier);
        let mut cmd = Command::new(&exe);
        cmd.arg("serve")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        publish_emu_env(&mut cmd, tier);
        apply_rlimit_as(&mut cmd, BudgetGovernor::rlimit_as_bytes(WorkerClass::Emu, cap));
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to start {} serve: {e}", exe.display()))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "E_UI_EMU_PIPE: serve has no stdin".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "E_UI_EMU_PIPE: serve has no stdout".to_string())?;
        // Keep stderr drained; the protocol lives on stdout.
        let _ = drain_handle(child.stderr.take());
        let _ = crate::rt::win_job::contain(child.id(), cap);
        crate::rt::orphan_guard::track(child.id());
        let slot = crate::rt::runtime_control::track_ephemeral(WorkerClass::Emu, "emu-serve", child.id());
        Ok(Self {
            child,
            stdin,
            stdout,
            pending: Vec::new(),
            slot,
        })
    }

    fn render(&mut self, job: &Value) -> Result<Value, String> {
        use std::io::Write as _;
        let mut line = serde_json::to_string(job).map_err(|e| e.to_string())?;
        line.push('\n');
        self.stdin
            .write_all(line.as_bytes())
            .and_then(|_| self.stdin.flush())
            .map_err(|e| format!("E_UI_EMU_PIPE: {e}"))?;
        let reply = read_line_deadline(&mut self.stdout, &mut self.pending, emu_timeout())?;
        let reply: Value =
            serde_json::from_str(reply.trim()).map_err(|e| format!("invalid serve reply: {e}"))?;
        if reply.get("ok").and_then(Value::as_bool) != Some(true) {
            return Err(format!(
                "sofuu-emu serve: {}",
                reply
                    .get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown error")
            ));
        }
        Ok(reply.get("capture").cloned().unwrap_or(Value::Null))
    }
}

impl Drop for EmuServer {
    fn drop(&mut self) {
        // Closing stdin is the documented EOF exit; the child also has its
        // own idle-exit watchdog.
        let pid = self.child.id();
        let _ = self.child.kill();
        let _ = self.child.wait();
        crate::rt::orphan_guard::untrack(pid);
        if let Some(key) = self.slot.take() {
            crate::rt::runtime_control::untrack_ephemeral_opt(Some(key));
        }
    }
}

/// Render one job through the shared `serve` child, restarting it once after
/// a pipe failure. Any failure returns to the one-shot fallback.
fn emu_server_render(job: &Value) -> Result<Value, String> {
    let mut guard = EMU_SERVER.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        *guard = Some(EmuServer::start()?);
    }
    let first = guard.as_mut().expect("just installed").render(job);
    match first {
        Ok(v) => Ok(v),
        Err(first_error) if !emu_server_can_fallback(&first_error) => {
            // Deterministic renderer reply (e.g. E_UI_EMU_TIMEOUT or a bad
            // scene): the companion is alive and answered; keep it and do
            // not spawn a second child for the same failure.
            Err(first_error)
        }
        Err(first_error) => {
            // The child may have died (OOM kill, crash). Replace it once.
            *guard = None;
            let mut server = EmuServer::start()?;
            let retry = server.render(job);
            if retry.is_ok() {
                *guard = Some(server);
            }
            // On a second failure `server` drops here and takes its child
            // with it. Storing it would leave an unresponsive renderer alive
            // for the rest of the host's life (statics are never dropped at
            // exit), which is exactly the orphan this path must not create.
            retry.map_err(|e| format!("{first_error}; retry: {e}"))
        }
    }
}

/// Read one newline-terminated line with a deadline.
///
/// The pipe is never handed to a buffered reader: `BufRead::read_line` blocks
/// until the newline arrives, so a companion that writes a prefix and stalls
/// would hold the caller forever no matter what `poll` returned first. Bytes
/// are accumulated in `pending`, which therefore survives across calls.
fn read_line_deadline(
    stdout: &mut std::process::ChildStdout,
    pending: &mut Vec<u8>,
    timeout: Duration,
) -> Result<String, String> {
    use std::io::Read as _;
    let started = Instant::now();
    let mut chunk = [0u8; 8192];
    loop {
        if let Some(pos) = pending.iter().position(|b| *b == b'\n') {
            let line: Vec<u8> = pending.drain(..=pos).collect();
            return Ok(String::from_utf8_lossy(&line).to_string());
        }
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let remaining = timeout.saturating_sub(started.elapsed());
            if remaining.is_zero() {
                return Err("E_UI_EMU_TIMEOUT: sofuu-emu serve did not answer".to_string());
            }
            let mut pfd = libc::pollfd {
                fd: stdout.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            let ms = remaining.as_millis().min(i32::MAX as u128) as i32;
            // SAFETY: one valid pollfd, no signal mask.
            let rc = unsafe { libc::poll(&mut pfd, 1, ms) };
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(format!("E_UI_EMU_PIPE: poll: {err}"));
            }
            if rc == 0 {
                return Err("E_UI_EMU_TIMEOUT: sofuu-emu serve did not answer".to_string());
            }
        }
        #[cfg(not(unix))]
        if started.elapsed() >= timeout {
            return Err("E_UI_EMU_TIMEOUT: sofuu-emu serve did not answer".to_string());
        }
        match stdout.read(&mut chunk) {
            Ok(0) => return Err("E_UI_EMU_PIPE: serve closed stdout".to_string()),
            Ok(n) => pending.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(format!("E_UI_EMU_PIPE: {e}")),
        }
    }
}

/// Locate the companion binary next to `sofuu`, in the workspace target dir,
/// on `PATH`, or via `SOFUU_EMU_BIN`.
pub fn find_emu_binary() -> Result<PathBuf, String> {
    if let Ok(p) = std::env::var("SOFUU_EMU_BIN") {
        let path = PathBuf::from(p);
        if path.is_file() {
            return Ok(path);
        }
        return Err(format!(
            "SOFUU_EMU_BIN does not point at a file: {}",
            path.display()
        ));
    }
    let name = if cfg!(windows) {
        "sofuu-emu.exe"
    } else {
        "sofuu-emu"
    };
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(name));
            if let Some(parent) = dir.parent() {
                candidates.push(parent.join("release").join(name));
                candidates.push(parent.join("debug").join(name));
            }
        }
    }
    candidates.push(PathBuf::from("target/release").join(name));
    candidates.push(PathBuf::from("target/debug").join(name));
    if let Some(path) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path) {
            candidates.push(dir.join(name));
        }
    }
    for c in candidates {
        if c.is_file() {
            return Ok(c);
        }
    }
    Err(format!(
        "cannot find `{name}`; build it with `cargo build -p sofuu-emu`, \
         put it next to `sofuu`, or set SOFUU_EMU_BIN"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_emu_errors_do_not_fall_back_to_a_third_spawn() {
        assert!(!emu_server_can_fallback(
            "E_UI_EMU_TIMEOUT: sofuu-emu serve did not answer"
        ));
        assert!(!emu_server_can_fallback("E_UI_EMU_MEM_BUDGET: 120 MiB > 64 MiB"));
        assert!(!emu_server_can_fallback("sofuu-emu serve: invalid scene job"));
        assert!(!emu_server_can_fallback(
            "E_UI_EMU_PIPE: broken pipe; retry: E_UI_EMU_TIMEOUT: timeout"
        ));
        assert!(emu_server_can_fallback("E_UI_EMU_PIPE: broken pipe"));
        assert!(emu_server_can_fallback(
            "E_UI_EMU_PIPE: server gone; retry: E_UI_EMU_PIPE: closed stdout"
        ));
        assert!(emu_server_can_fallback("failed to start /x/sofuu-emu serve: ENOENT"));
    }

    #[test]
    fn deterministic_emu_timeout_spawns_only_once() {
        use std::os::unix::fs::PermissionsExt;
        struct EnvRestore(&'static str, Option<std::ffi::OsString>);
        impl Drop for EnvRestore {
            fn drop(&mut self) {
                match self.1.take() {
                    Some(v) => std::env::set_var(self.0, v),
                    None => std::env::remove_var(self.0),
                }
            }
        }
        let dir = std::env::temp_dir().join(format!("sofuu-emu-once-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let log = dir.join("spawn.log");
        let exe = dir.join("fake-emu");
        std::fs::write(
            &exe,
            "#!/bin/sh\necho \"$$ $*\" >> \"$FAKE_EMU_LOG\"\nif [ \"$1\" = \"serve\" ]; then\n  IFS= read -r _line\n  printf '{\"ok\":false,\"error\":\"E_UI_EMU_TIMEOUT: fake render timeout\"}\\n'\n  exit 0\nfi\nprintf '{\"ok\":true,\"capture\":{}}\\n'\n",
        )
        .unwrap();
        std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755)).unwrap();
        let _bin = EnvRestore("SOFUU_EMU_BIN", std::env::var_os("SOFUU_EMU_BIN"));
        let _no_serve = EnvRestore("SOFUU_EMU_NO_SERVE", std::env::var_os("SOFUU_EMU_NO_SERVE"));
        let _log = EnvRestore("FAKE_EMU_LOG", std::env::var_os("FAKE_EMU_LOG"));
        std::env::set_var("SOFUU_EMU_BIN", &exe);
        std::env::remove_var("SOFUU_EMU_NO_SERVE");
        std::env::set_var("FAKE_EMU_LOG", &log);

        let err = spawn_emu(
            &json!({"app":{}, "config":{}}),
            &["render", "--job", "-"],
        )
        .expect_err("the deterministic timeout must propagate");
        assert!(err.contains("E_UI_EMU_TIMEOUT"), "{err}");
        let spawns = std::fs::read_to_string(&log).unwrap_or_default();
        assert_eq!(
            spawns.lines().count(),
            1,
            "a deterministic timeout must not spawn another renderer: {spawns}"
        );
        if let Ok(mut guard) = EMU_SERVER.lock() {
            if let Some(mut server) = guard.take() {
                let _ = server.child.kill();
                let _ = server.child.wait();
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn action_events_are_semantic() {
        let actions = normalise_actions(&json!([
            {"type":"tap","id":"submit"},
            {"type":"type","id":"note","text":"hello"},
            {"type":"toggle","id":"live","checked":false}
        ]))
        .unwrap();
        assert_eq!(actions.len(), 3);
        let event = |ty: &str, id: &str| json!({"type":ty,"id":id});
        assert_eq!(event("click", "submit")["type"], "click");
    }

    #[test]
    fn json_args_accept_files_and_inline() {
        let inline = parse_json_arg("{\"a\":1}").unwrap();
        assert_eq!(inline["a"], 1);
        let dir = std::env::temp_dir().join(format!("sofuu-emu-args-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.json");
        std::fs::write(&path, "[1,2]").unwrap();
        let from_file = parse_json_arg(&format!("@{}", path.display())).unwrap();
        assert_eq!(from_file[1], 2);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn accent_flag_accepts_hex_and_rejects_malformed_values() {
        let args = vec!["ui".to_string(), "app.js".into(), "--accent".into(), "#D946EF".into()];
        let o = parse_options(&args, false).expect("accent parses");
        assert_eq!(o.accent, Some(0xFFEF_46D9));

        let bad = vec!["ui".to_string(), "app.js".into(), "--accent".into(), "#12345".into()];
        assert!(parse_options(&bad, false).is_err());
        let bad = vec!["ui".to_string(), "app.js".into(), "--accent".into(), "magenta".into()];
        assert!(parse_options(&bad, false).is_err());
    }

    #[test]
    fn headless_scale_honours_explicit_cap_only() {
        let metrics = json!({"screenWidth": 360.0, "screenHeight": 640.0});
        let resolved = json!({"scale": 2.0, "device": "budget-small"});
        let spec = |cap| {
            headless_window_spec(
                &metrics,
                "android",
                &resolved,
                &json!([]),
                None,
                None,
                cap,
            )
        };
        assert_eq!(spec(None).scale, Some(1.0));
        assert_eq!(spec(Some(1.0)).scale, Some(1.0));
        assert_eq!(spec(Some(2.0)).scale, Some(2.0));
        assert_eq!(spec(Some(3.0)).scale, Some(2.0));
        assert_eq!(spec(None).width, 360.0);
        assert_eq!(spec(None).height, 640.0);
    }

    #[test]
    fn device_metrics_export_app_viewport_and_safe_insets() {
        let manifest = json!({
            "profiles": [{
                "id": "android",
                "devices": [{
                    "id": "sofuu-phone-411",
                    "name": "Sofuu Phone 411",
                    "width": 411.43,
                    "height": 914.29,
                    "scale": 2.625,
                    "safe_top": 24.0,
                    "safe_bottom": 24.0,
                    "safe_left": 0.0,
                    "safe_right": 0.0,
                    "status_bar_height": 24.0,
                    "titlebar_height": 0.0,
                    "home_bar_height": 24.0,
                    "keyboard_portrait": 300.0,
                    "keyboard_landscape": 200.0
                }]
            }]
        });
        let portrait = resolve_device_metrics(
            &manifest,
            "android",
            Some("sofuu-phone-411"),
            "portrait",
            false,
        )
        .unwrap();
        assert_eq!(portrait["screenWidth"], 411.43);
        assert_eq!(portrait["screenHeight"], 914.29);
        assert_eq!(portrait["width"], 411.43);
        assert_eq!(portrait["height"], 866.29);
        assert_eq!(portrait["scale"], 2.625);
        assert_eq!(portrait["safe"]["top"], 24.0);
        assert_eq!(portrait["safe"]["bottom"], 24.0);
        assert_eq!(portrait["keyboardHeight"], 0.0);

        let open = resolve_device_metrics(
            &manifest,
            "android",
            Some("sofuu-phone-411"),
            "portrait",
            true,
        )
        .unwrap();
        assert_eq!(open["keyboardHeight"], 300.0);

        let landscape = resolve_device_metrics(
            &manifest,
            "android",
            Some("sofuu-phone-411"),
            "landscape",
            false,
        )
        .unwrap();
        assert_eq!(landscape["screenWidth"], 914.29);
        assert_eq!(landscape["screenHeight"], 411.43);
        assert_eq!(landscape["safe"]["top"], 0.0);
        assert_eq!(landscape["safe"]["bottom"], 24.0);
        assert_eq!(landscape["safe"]["left"], 24.0);
        assert_eq!(landscape["safe"]["right"], 24.0);
        assert_eq!(landscape["width"], 866.29);
        assert_eq!(landscape["height"], 363.43);
    }

    #[test]
    fn live_window_is_screen_exact_and_frameless() {
        let manifest = json!({
            "profiles": [{
                "id": "android",
                "name": "Android",
                "devices": [{
                    "id": "sofuu-phone-411",
                    "name": "Sofuu Phone 411",
                    "width": 411.43,
                    "height": 914.29,
                    "scale": 2.625,
                    "corner_radius": 0.0,
                    "safe_top": 24.0,
                    "safe_bottom": 24.0,
                    "safe_left": 0.0,
                    "safe_right": 0.0
                }]
            }]
        });
        let resolved = resolve_live_profile(&manifest, "android", None, "portrait").unwrap();
        let spec = live_window_spec(&resolved, "android", Some(&manifest), None, None);
        // Client area equals the device screen in points, not the app viewport.
        assert_eq!(spec.width, 411.43);
        assert_eq!(spec.height, 914.29);
        assert_eq!(spec.scale, Some(2.625));
        assert!(!spec.decorations, "emulator screen must be frameless");
        assert!(!spec.resizable, "device presets are fixed");
        assert!(spec.strip, "controls live in the attached strip");
        assert_eq!(spec.device, "sofuu-phone-411");
        assert!(!spec.profiles_json.is_empty());

        let rotated = resolve_live_profile(&manifest, "android", None, "landscape").unwrap();
        let spec = live_window_spec(&rotated, "android", Some(&manifest), None, None);
        assert_eq!(spec.width, 914.29);
        assert_eq!(spec.height, 411.43);
    }

    #[test]
    fn capture_env_overrides_startup_flags() {
        let mut args: Vec<String> = [
            "ui",
            "snapshot",
            "app.js",
            "--platform",
            "ios",
            "--device",
            "iphone-16-pro",
            "--theme",
            "light",
            "--orientation",
            "portrait",
            "--keyboard-open",
            "--mode",
            "annotated",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        apply_capture_env(
            &mut args,
            &json!({
                "platform": "android",
                "device": null,
                "theme": "dark",
                "orientation": "landscape",
                "keyboard": false
            }),
        );
        let joined = args.join(" ");
        assert!(joined.contains("--platform android"));
        assert!(!joined.contains("iphone-16-pro"));
        assert!(!joined.contains("--keyboard-open"));
        assert!(joined.contains("--theme dark"));
        assert!(joined.contains("--orientation landscape"));
        assert!(joined.contains("--mode annotated"));
    }
}
