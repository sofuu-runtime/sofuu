//! `sofuu-library` — separate pure-Rust GPU window for the Design Mode catalog.
//!
//! The emulator spawns this binary with `--stdio` and speaks private JSON
//! lines over stdin/stdout. `--probe` validates the catalog without a window;
//! `--auto-pick` opens the window, waits for the first settled frame, emits a
//! pick and exits (CI smoke without host automation).

use std::io::{BufRead, BufReader, Write};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::Duration;

use serde_json::{json, Value};
use sofuu_gpu::{run_window, HostCommand, ScenePatch, UIEvent, WaitSpec, WindowConfig};
use sofuu_ui::design::catalog;
use sofuu_ui::design::library::{build_scene, entry_for_click, LibraryState, LibraryTab};
use sofuu_ui::theme::ThemeMode;

const USAGE: &str = "\
Usage: sofuu-library [--stdio] [--theme light|dark] [--size 560x720]
                     [--probe] [--auto-pick <entry-id>]
";

#[derive(Clone, Debug)]
enum LibCmd {
    Hello { theme: Option<String> },
    Theme(String),
    Raise,
    Shutdown,
    AutoPick(String),
    Ui(UIEvent),
    Closed,
}

fn main() {
    let mut stdio = false;
    let mut theme = "light".to_string();
    let mut size = (560.0f32, 720.0f32);
    let mut probe = false;
    let mut auto_pick: Option<String> = None;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut index = 0;
    while index < args.len() {
        let take = |i: &mut usize| -> Option<String> {
            *i += 1;
            args.get(*i).cloned()
        };
        match args[index].as_str() {
            "--stdio" => stdio = true,
            "--probe" => probe = true,
            "--theme" => {
                if let Some(value) = take(&mut index) {
                    theme = value;
                }
            }
            "--size" => {
                if let Some(value) = take(&mut index) {
                    if let Some((w, h)) = value.split_once('x') {
                        if let (Ok(w), Ok(h)) = (w.parse::<f32>(), h.parse::<f32>()) {
                            size = (w.max(420.0), h.max(520.0));
                        }
                    }
                }
            }
            "--auto-pick" => {
                auto_pick = take(&mut index);
            }
            "-h" | "--help" => {
                print!("{USAGE}");
                return;
            }
            other => {
                eprintln!("sofuu-library: unknown argument `{other}`");
                eprint!("{USAGE}");
                std::process::exit(2);
            }
        }
        index += 1;
    }

    if probe {
        match probe_catalog() {
            Ok(value) => {
                println!("{value}");
            }
            Err(error) => {
                eprintln!("sofuu-library: catalog probe failed: {error}");
                std::process::exit(1);
            }
        }
        return;
    }

    if let Some(entry) = &auto_pick {
        if catalog::find(entry).is_none() {
            eprintln!("sofuu-library: unknown catalog entry `{entry}`");
            std::process::exit(2);
        }
    }

    let mode = if theme == "dark" {
        ThemeMode::Dark
    } else {
        ThemeMode::Light
    };
    let state = LibraryState {
        theme: mode,
        ..Default::default()
    };
    let scene = build_scene(&state);
    let config = WindowConfig {
        title: "Sofuu Library".to_string(),
        width: size.0,
        height: size.1,
        min_width: 420.0,
        min_height: 520.0,
        decorations: true,
        resizable: true,
        scale: None,
        corner_radius: 10.0,
        strip: false,
        reticle: false,
        emulator: None,
        design: None,
        accent: None,
    };

    let (cmd_tx, cmd_rx) = mpsc::channel::<LibCmd>();
    if stdio {
        spawn_stdin_reader(cmd_tx.clone());
    }
    if let Some(entry) = auto_pick.clone() {
        let tx = cmd_tx.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(120));
            let _ = tx.send(LibCmd::AutoPick(entry));
        });
    }

    let result = run_window(config, scene, move |handle| {
        let (sender, events) = handle.split();
        let event_tx = cmd_tx.clone();
        if let Err(err) = std::thread::Builder::new()
            .name("sofuu-library-events".to_string())
            .spawn(move || {
                for event in events {
                    if event_tx.send(LibCmd::Ui(event)).is_err() {
                        return;
                    }
                }
                let _ = event_tx.send(LibCmd::Closed);
            })
        {
            eprintln!("sofuu-library: failed to spawn event thread: {err}");
            return;
        }
        if let Err(err) = std::thread::Builder::new()
            .name("sofuu-library-controller".to_string())
            .spawn(move || controller(sender, state, cmd_rx))
        {
            eprintln!("sofuu-library: failed to spawn controller thread: {err}");
        }
    });

    if let Err(error) = result {
        eprintln!("sofuu-library: {error}");
        std::process::exit(1);
    }
}

fn probe_catalog() -> Result<Value, String> {
    let catalog_json = catalog::catalog_json();
    let entries = catalog_json
        .get("entries")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if entries.is_empty() {
        return Err("catalog has no entries".to_string());
    }
    for item in &entries {
        let id = item
            .get("id")
            .and_then(Value::as_str)
            .ok_or("catalog entry without id")?;
        let entry = catalog::find(id).ok_or_else(|| format!("entry `{id}` is not findable"))?;
        if entry.kind != sofuu_ui::design::CatalogKind::Fx {
            catalog::entry_source(&entry)
                .map_err(|e| format!("entry `{id}` does not build: {e}"))?;
        } else if catalog::fx_spec(id).is_none() {
            return Err(format!("effect `{id}` has no default spec"));
        }
        let _ = catalog::preview_node(&entry, ThemeMode::Light);
    }
    Ok(catalog_json)
}

fn spawn_stdin_reader(tx: Sender<LibCmd>) {
    std::thread::Builder::new()
        .name("sofuu-library-stdin".to_string())
        .spawn(move || {
            let stdin = std::io::stdin();
            for line in BufReader::new(stdin.lock()).lines() {
                let Ok(line) = line else { break };
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                let Ok(value) = serde_json::from_str::<Value>(line) else {
                    continue;
                };
                let cmd = match value.get("cmd").and_then(Value::as_str).unwrap_or("") {
                    "hello" => LibCmd::Hello {
                        theme: value
                            .get("theme")
                            .and_then(Value::as_str)
                            .map(str::to_string),
                    },
                    "theme" => LibCmd::Theme(
                        value
                            .get("theme")
                            .and_then(Value::as_str)
                            .unwrap_or("light")
                            .to_string(),
                    ),
                    "raise" => LibCmd::Raise,
                    "shutdown" => LibCmd::Shutdown,
                    _ => continue,
                };
                if tx.send(cmd).is_err() {
                    break;
                }
            }
            /* EOF means the emulator exited or closed the pipe. */
            let _ = tx.send(LibCmd::Shutdown);
        })
        .ok();
}

fn write_event(value: Value) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{value}");
    let _ = out.flush();
}

fn ready_event() -> Value {
    let count = catalog::catalog_json()
        .get("count")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    json!({ "event": "ready", "version": 1, "entries": count })
}

fn pick_event(entry: &str) -> Value {
    let source = catalog::find(entry)
        .and_then(|entry| catalog::entry_source(&entry).ok())
        .and_then(|source| serde_json::to_value(source).ok());
    json!({ "event": "pick", "entry": entry, "source": source })
}

fn controller(sender: sofuu_gpu::UiPatchSender, mut state: LibraryState, rx: Receiver<LibCmd>) {
    write_event(ready_event());
    while let Ok(cmd) = rx.recv() {
        match cmd {
            LibCmd::Hello { theme } => {
                if let Some(theme) = theme {
                    apply_theme(&sender, &mut state, &theme);
                }
            }
            LibCmd::Theme(theme) => apply_theme(&sender, &mut state, &theme),
            LibCmd::Raise => {
                let _ = sender.command(HostCommand::Activate);
            }
            LibCmd::Shutdown => {
                let _ = sender.command(HostCommand::Shutdown);
                break;
            }
            LibCmd::AutoPick(entry) => {
                /* The search field's caret keeps the library scene animating,
                 * so `Settled` never resolves here. A short fixed wait is
                 * enough for the first frame before emitting the smoke pick. */
                let (tx, wait_rx) = mpsc::channel();
                let _ = sender.command(HostCommand::Wait {
                    spec: WaitSpec::Ms(200.0),
                    timeout_ms: 3_000,
                    reply: tx,
                });
                let _ = wait_rx.recv_timeout(Duration::from_millis(1_500));
                write_event(pick_event(&entry));
                let _ = sender.command(HostCommand::Shutdown);
                break;
            }
            LibCmd::Ui(UIEvent::Click { id }) => {
                if let Some(entry) = entry_for_click(&id) {
                    write_event(pick_event(&entry));
                }
            }
            LibCmd::Ui(UIEvent::SegmentedChanged { id, index }) if id == "library-tabs" => {
                state.tab = LibraryTab::from_index(index);
                state.focus = 0;
                rebuild(&sender, &state);
            }
            LibCmd::Ui(UIEvent::TextChanged { id, value }) if id == "library-search" => {
                state.query = value;
                state.focus = 0;
                rebuild(&sender, &state);
            }
            LibCmd::Ui(UIEvent::WindowClosed) => {
                write_event(json!({ "event": "closed" }));
                break;
            }
            LibCmd::Ui(_) => {}
            LibCmd::Closed => {
                write_event(json!({ "event": "closed" }));
                break;
            }
        }
    }
}

fn apply_theme(sender: &sofuu_gpu::UiPatchSender, state: &mut LibraryState, theme: &str) {
    let mode = if theme == "dark" {
        ThemeMode::Dark
    } else {
        ThemeMode::Light
    };
    if state.theme == mode {
        return;
    }
    state.theme = mode;
    rebuild(sender, state);
}

fn rebuild(sender: &sofuu_gpu::UiPatchSender, state: &LibraryState) {
    let _ = sender.push_patch(ScenePatch::ReplaceScene(build_scene(state)));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_catalog_lists_every_entry_and_every_entry_builds() {
        let value = probe_catalog().expect("probe");
        let entries = value["entries"].as_array().expect("entries");
        assert_eq!(value["count"].as_u64().unwrap() as usize, entries.len());
        assert!(entries.len() >= 250, "catalog shrank: {}", entries.len());
        for kind in ["kit", "core", "fx", "icon"] {
            assert!(
                entries
                    .iter()
                    .any(|entry| entry["kind"].as_str() == Some(kind)),
                "missing {kind} entries"
            );
        }
    }

    #[test]
    fn pick_event_carries_a_buildable_source() {
        let pick = pick_event("kit:card");
        assert_eq!(pick["event"], "pick");
        assert_eq!(pick["entry"], "kit:card");
        let source: sofuu_ui::design::InstanceSource =
            serde_json::from_value(pick["source"].clone()).expect("source");
        assert!(matches!(
            source,
            sofuu_ui::design::InstanceSource::Kit { .. }
        ));
        assert!(pick_event("fx:not-a-kind")["source"].is_null());
    }
}
