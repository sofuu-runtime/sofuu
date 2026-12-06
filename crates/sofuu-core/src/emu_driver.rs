//! Engine-owned emulator driver (E9).
//!
//! Every automated interaction used by journeys, `sofuu.emu` and the control
//! socket goes through this module. Input is injected into the live
//! `UiEngine` path as real `InputEvent`s; screenshots are rendered by the GPU
//! thread from its current `DrawList`. Nothing here touches macOS events,
//! screen capture or OCR.

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::{json, Value};

use crate::ui_bridge;

/// Default engine-side wait for a tap/drag to stop moving.
const ACTION_TIMEOUT_MS: u64 = 5_000;

#[derive(Clone, Debug)]
pub struct EmuDriver {
    pub platform: String,
    /// Minimum touch target for `min_touch` assertions (44 iOS / 48 Android).
    pub min_touch: f32,
}

impl EmuDriver {
    pub fn new(platform: impl Into<String>, min_touch: f32) -> Self {
        Self {
            platform: platform.into(),
            min_touch,
        }
    }

    fn error(code: i32) -> String {
        match code {
            -2 => "no live emulator session is attached".to_string(),
            -3 => "emulator command timed out".to_string(),
            -4 => "emulator command reply did not fit its buffer".to_string(),
            _ => format!("emulator command failed ({code})"),
        }
    }

    /// Send one frame-serialised command and decode its JSON reply.
    pub fn command(&self, cmd: Value) -> Result<Value, String> {
        let raw = ui_bridge::command_raw(&cmd.to_string()).map_err(Self::error)?;
        if raw.trim().is_empty() {
            return Ok(Value::Null);
        }
        serde_json::from_str(&raw).map_err(|e| format!("invalid emulator reply: {e}: {raw}"))
    }

    /// Current scene/interaction snapshot from the engine.
    pub fn state(&self) -> Result<Value, String> {
        let value = self.command(json!({ "cmd": "state" }))?;
        if value.get("nodes").is_none() {
            return Err(format!("state reply missing nodes: {value}"));
        }
        Ok(value)
    }

    /// Wait for a settled frame (`timed_out` is reported as an error).
    pub fn wait_settled(&self, timeout_ms: u64) -> Result<Value, String> {
        let value = self.command(json!({
            "cmd": "wait",
            "settled": true,
            "timeout_ms": timeout_ms,
        }))?;
        if value.get("timed_out").and_then(Value::as_bool) == Some(true) {
            return Err(format!(
                "wait settled timed out after {timeout_ms} ms (now_s {:?})",
                value.get("now_s")
            ));
        }
        Ok(value)
    }

    /// Wait for emulator-clock milliseconds (never a host sleep).
    pub fn wait_ms(&self, ms: f64) -> Result<Value, String> {
        let value = self.command(json!({
            "cmd": "wait",
            "ms": ms.max(0.0),
            "timeout_ms": (ms.max(0.0) as u64).saturating_add(AGENT_WAIT_SLACK_MS),
        }))?;
        if value.get("timed_out").and_then(Value::as_bool) == Some(true) {
            return Err(format!("wait {ms} ms timed out"));
        }
        Ok(value)
    }

    /// Resolve a node id to its compiled hit rect `[x, y, w, h]`.
    pub fn anchor(&self, id: &str) -> Result<[f32; 4], String> {
        let value = self.command(json!({ "cmd": "anchor", "id": id }))?;
        if value.get("ok").and_then(Value::as_bool) != Some(true) {
            return Err(value
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("anchor lookup failed")
                .to_string());
        }
        let rect = value
            .get("rect")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("anchor reply has no rect: {value}"))?;
        let mut out = [0.0f32; 4];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = rect
                .get(i)
                .and_then(Value::as_f64)
                .ok_or_else(|| format!("anchor rect is not four numbers: {value}"))?
                as f32;
        }
        Ok(out)
    }

    /// Tap a node id at its compiled hit-region centre.
    pub fn tap(&self, id: &str) -> Result<Value, String> {
        let rect = self.anchor(id)?;
        let x = rect[0] + rect[2] * 0.5;
        let y = rect[1] + rect[3] * 0.5;
        self.tap_at(x, y)?;
        Ok(json!({ "id": id, "x": x, "y": y, "rect": rect }))
    }

    /// Tap device-screen coordinates (strip excluded).
    pub fn tap_at(&self, x: f32, y: f32) -> Result<Value, String> {
        self.gesture(
            vec![
                json!({ "type": "pointer_down", "x": x, "y": y, "button": 0 }),
                json!({ "type": "pointer_up", "x": x, "y": y, "button": 0 }),
            ],
            20.0,
        )?;
        self.wait_settled(ACTION_TIMEOUT_MS)?;
        /* The click handler runs on the worker thread; give its scene patch
         * two frames to reach the GPU loop before a state read claims the
         * gesture had no effect. */
        self.wait_ms(32.0)?;
        Ok(json!({ "x": x, "y": y }))
    }

    /// Raw pointer transition (`down`, `move`, `up`).
    pub fn pointer(
        &self,
        action: &str,
        x: f32,
        y: f32,
        button: u8,
        modifiers: u32,
    ) -> Result<Value, String> {
        let event = match action {
            "down" => json!({
                "type": "pointer_down",
                "x": x,
                "y": y,
                "button": button,
                "modifiers": modifiers,
            }),
            "up" => json!({ "type": "pointer_up", "x": x, "y": y, "button": button }),
            "move" => json!({ "type": "pointer_move", "x": x, "y": y }),
            other => return Err(format!("unknown pointer action '{other}'")),
        };
        self.gesture(vec![event], 0.0)?;
        self.wait_ms(16.0)?;
        Ok(json!({ "action": action, "x": x, "y": y }))
    }

    /// Pointer transition at a node id's compiled hit-region centre.
    pub fn pointer_at(
        &self,
        id: &str,
        action: &str,
        button: u8,
        modifiers: u32,
    ) -> Result<Value, String> {
        let rect = self.anchor(id)?;
        let x = rect[0] + rect[2] * 0.5;
        let y = rect[1] + rect[3] * 0.5;
        let mut out = self.pointer(action, x, y, button, modifiers)?;
        out["id"] = json!(id);
        out["rect"] = json!(rect);
        Ok(out)
    }

    /// Press, interpolate `steps` moves and release.
    pub fn drag(
        &self,
        from: [f32; 2],
        to: [f32; 2],
        steps: usize,
        duration_ms: f64,
    ) -> Result<Value, String> {
        let steps = steps.clamp(1, 240);
        let step_ms = (duration_ms.max(1.0) / steps as f64).max(1.0);
        let mut events = vec![json!({
            "type": "pointer_down", "x": from[0], "y": from[1], "button": 0
        })];
        for i in 1..=steps {
            let t = i as f32 / steps as f32;
            let x = from[0] + (to[0] - from[0]) * t;
            let y = from[1] + (to[1] - from[1]) * t;
            events.push(json!({ "type": "pointer_move", "x": x, "y": y }));
        }
        events.push(json!({
            "type": "pointer_up", "x": to[0], "y": to[1], "button": 0
        }));
        self.gesture(events, step_ms)?;
        self.wait_settled(ACTION_TIMEOUT_MS)?;
        self.wait_ms(32.0)?;
        Ok(json!({ "from": from, "to": to, "steps": steps }))
    }

    /// Real wheel gesture at a node id or point.
    pub fn scroll(
        &self,
        id: Option<&str>,
        point: Option<[f32; 2]>,
        delta_x: f32,
        delta_y: f32,
    ) -> Result<Value, String> {
        let (x, y) = match (id, point) {
            (Some(id), _) => {
                let r = self.anchor(id)?;
                (r[0] + r[2] * 0.5, r[1] + r[3] * 0.5)
            }
            (None, Some(p)) => (p[0], p[1]),
            (None, None) => return Err("scroll needs an id or x/y".to_string()),
        };
        self.gesture(
            vec![json!({
                "type": "scroll", "x": x, "y": y,
                "delta_x": delta_x, "delta_y": delta_y
            })],
            0.0,
        )?;
        self.wait_settled(ACTION_TIMEOUT_MS)?;
        self.wait_ms(32.0)?;
        Ok(json!({ "x": x, "y": y, "delta_x": delta_x, "delta_y": delta_y }))
    }

    pub fn key(&self, key: &str, modifiers: u32) -> Result<Value, String> {
        self.gesture(
            vec![json!({ "type": "key_down", "key": key, "modifiers": modifiers })],
            0.0,
        )?;
        self.wait_ms(16.0)?;
        Ok(json!({ "key": key }))
    }

    pub fn text(&self, text: &str) -> Result<Value, String> {
        self.gesture(vec![json!({ "type": "text_input", "text": text })], 0.0)?;
        self.wait_ms(16.0)?;
        Ok(json!({ "text": text }))
    }

    pub fn paste(&self, text: &str) -> Result<Value, String> {
        self.gesture(vec![json!({ "type": "paste", "text": text })], 0.0)?;
        self.wait_ms(16.0)?;
        Ok(json!({ "text": text }))
    }

    pub fn back(&self) -> Result<Value, String> {
        self.gesture(vec![json!({ "type": "back" })], 0.0)?;
        self.wait_settled(ACTION_TIMEOUT_MS)?;
        self.wait_ms(32.0)?;
        Ok(json!({ "back": true }))
    }

    /// Emit a strip-equivalent host action (`keyboard`, `rotate`, `theme`, …).
    pub fn action(&self, action: &str) -> Result<Value, String> {
        self.command(json!({
            "cmd": "event",
            "event": { "type": "emu_action", "action": action },
        }))?;
        self.wait_settled(ACTION_TIMEOUT_MS)?;
        self.wait_ms(32.0)?;
        Ok(json!({ "action": action }))
    }

    /// Toggle the theme through the same `EmuAction` the strip uses, so the
    /// app's own `ui.onThemeChange` listeners rebuild in the new palette.
    pub fn set_theme(&self, theme: &str) -> Result<Value, String> {
        let mode = match theme {
            "dark" => "dark",
            "light" => "light",
            other => return Err(format!("unknown theme '{other}'")),
        };
        let current = self
            .state()?
            .get("theme")
            .and_then(Value::as_str)
            .unwrap_or("light")
            .to_string();
        if current == mode {
            return Ok(json!({ "theme": mode, "changed": false }));
        }
        self.command(json!({
            "cmd": "event",
            "event": { "type": "emu_action", "action": "theme" },
        }))?;
        self.wait_settled(ACTION_TIMEOUT_MS)?;
        /* Let the worker's pump run the app listener and push the rebuilt scene. */
        self.wait_ms(40.0)?;
        let now = self
            .state()?
            .get("theme")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if now != mode {
            return Err(format!("theme did not change: expected '{mode}', got '{now}'"));
        }
        Ok(json!({ "theme": mode, "changed": true }))
    }

    fn gesture(&self, events: Vec<Value>, step_ms: f64) -> Result<(), String> {
        self.command(json!({
            "cmd": "gesture",
            "events": events,
            "step_ms": step_ms,
        }))
        .map(|_| ())
    }

    /// Capture the live frame and its audit. `audit_path` is written by the
    /// GPU thread from the same `DrawList`.
    pub fn screenshot(
        &self,
        path: &Path,
        annotated: bool,
        audit: bool,
        rules: &Value,
    ) -> Result<Value, String> {
        self.screenshot_with(path, annotated, audit, rules, false)
    }

    /// Capture with an optional design-overlay composite. The audit still
    /// describes the app-only list; overlay pixels are review-only.
    pub fn screenshot_with(
        &self,
        path: &Path,
        annotated: bool,
        audit: bool,
        rules: &Value,
        overlay: bool,
    ) -> Result<Value, String> {
        let audit_path = if audit {
            Some(path.with_extension("audit.json"))
        } else {
            None
        };
        let cmd = json!({
            "cmd": "capture",
            "path": path.to_string_lossy(),
            "mode": if annotated { "annotated" } else { "clean" },
            "audit_path": audit_path.as_ref().map(|p| p.to_string_lossy()),
            "rules": rules,
            "overlay": overlay,
        });
        let reply = self.command(cmd)?;
        if reply.get("ok").and_then(Value::as_bool) != Some(true) {
            return Err(reply
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("capture failed")
                .to_string());
        }
        Ok(reply)
    }

    /// Inject a native strip action (`design:grid`, `design:save`, ...) through
    /// the same `UIEvent::EmuAction` path the macOS strip uses. Journeys use
    /// this instead of host automation.
    pub fn strip_action(&self, action: &str) -> Result<Value, String> {
        self.command(json!({ "cmd": "strip_action", "action": action }))?;
        Ok(json!({ "action": action }))
    }

    /// Execute one design command through the frame-serialised host route.
    pub fn design(&self, action: &str, args: Value) -> Result<Value, String> {
        if action == "assert" {
            return self.design_assert(&args);
        }
        let mut cmd = if args.is_object() {
            args
        } else {
            json!({})
        };
        if let Some(obj) = cmd.as_object_mut() {
            obj.insert("cmd".to_string(), json!("design"));
            obj.insert("action".to_string(), json!(action));
        }
        let reply = self.command(cmd)?;
        if reply.get("ok").and_then(Value::as_bool) != Some(true) {
            return Err(reply
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("design command failed")
                .to_string());
        }
        Ok(reply)
    }

    pub fn design_select(&self, key: &str) -> Result<Value, String> {
        self.design("select", json!({ "key": key }))
    }

    pub fn design_move(&self, dx: f32, dy: f32) -> Result<Value, String> {
        self.design("move", json!({ "dx": dx, "dy": dy }))
    }

    pub fn design_save(&self) -> Result<Value, String> {
        self.design("save", json!({}))
    }

    /// D4: write an id-addressed build input (`.js` module or `.json`) for the
    /// current designed layout.
    pub fn design_export(&self, path: &Path) -> Result<Value, String> {
        self.design("export", json!({ "path": path }))
    }

    pub fn design_state(&self) -> Result<Value, String> {
        let reply = self.design("state", json!({}))?;
        Ok(reply.get("state").cloned().unwrap_or(Value::Null))
    }

    pub fn design_screenshot(&self, path: &Path, overlay: bool) -> Result<Value, String> {
        let rules = json!({});
        self.screenshot_with(path, false, false, &rules, overlay)
    }

    /// Assertions against `state_json.design` (journey `do:"design"` steps).
    fn design_assert(&self, spec: &Value) -> Result<Value, String> {
        let state = self.design_state()?;
        let field = |name: &str| state.get(name);
        if let Some(want) = spec.get("dirty").and_then(Value::as_bool) {
            let got = field("dirty").and_then(Value::as_bool).unwrap_or(false);
            if got != want {
                return Err(format!("design.dirty: expected {want}, got {got}"));
            }
        }
        if let Some(want) = spec.get("selected").and_then(Value::as_array) {
            let got: Vec<String> = field("selected")
                .and_then(|v| v.as_array().cloned())
                .unwrap_or_default()
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect();
            let want: Vec<String> = want
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect();
            if got != want {
                return Err(format!(
                    "design.selected: expected {want:?}, got {got:?}"
                ));
            }
        }
        if let Some(want) = spec.get("selected_contains").and_then(Value::as_str) {
            let got = field("selected")
                .and_then(|v| v.as_array().cloned())
                .unwrap_or_default();
            if !got.iter().any(|v| v.as_str() == Some(want)) {
                return Err(format!(
                    "design.selected: expected to contain '{want}', got {got:?}"
                ));
            }
        }
        if let Some(want) = spec.get("selected_ids").and_then(Value::as_array) {
            let selected: Vec<String> = field("selected")
                .and_then(|v| v.as_array().cloned())
                .unwrap_or_default()
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect();
            let state = self.state()?;
            let mut got: Vec<String> = state
                .get("nodes")
                .and_then(Value::as_object)
                .map(|nodes| {
                    nodes
                        .iter()
                        .filter(|(_, node)| {
                            node.get("design_key")
                                .and_then(Value::as_str)
                                .map(|key| selected.iter().any(|s| s == key))
                                .unwrap_or(false)
                        })
                        .map(|(id, _)| id.clone())
                        .collect()
                })
                .unwrap_or_default();
            got.sort();
            let mut want: Vec<String> = want
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect();
            want.sort();
            if got != want {
                return Err(format!(
                    "design.selected_ids: expected {want:?}, got {got:?}"
                ));
            }
        }
        if let Some(want) = spec.get("preview").and_then(Value::as_bool) {
            let got = field("preview").and_then(Value::as_bool).unwrap_or(false);
            if got != want {
                return Err(format!("design.preview: expected {want}, got {got}"));
            }
        }
        if let Some(want) = spec.get("undo_depth").and_then(Value::as_u64) {
            let got = field("undo_depth").and_then(Value::as_u64).unwrap_or(0);
            if got != want {
                return Err(format!("design.undo_depth: expected {want}, got {got}"));
            }
        }
        if let Some(want) = spec.get("redo_depth").and_then(Value::as_u64) {
            let got = field("redo_depth").and_then(Value::as_u64).unwrap_or(0);
            if got != want {
                return Err(format!("design.redo_depth: expected {want}, got {got}"));
            }
        }
        if let Some(want) = spec.get("instances").and_then(Value::as_u64) {
            let got = field("instances").and_then(Value::as_u64).unwrap_or(0);
            if got != want {
                return Err(format!("design.instances: expected {want}, got {got}"));
            }
        }
        if let Some(want) = spec.get("prunable").and_then(Value::as_u64) {
            let got = field("prunable").and_then(Value::as_u64).unwrap_or(0);
            if got != want {
                return Err(format!("design.prunable: expected {want}, got {got}"));
            }
        }
        if let Some(want) = spec.get("measurements").and_then(Value::as_u64) {
            let got = field("measurements").and_then(Value::as_u64).unwrap_or(0);
            if got != want {
                return Err(format!("design.measurements: expected {want}, got {got}"));
            }
        }
        if let Some(want) = spec.get("guides").and_then(Value::as_u64) {
            let got = field("guides").and_then(Value::as_u64).unwrap_or(0);
            if got != want {
                return Err(format!("design.guides: expected {want}, got {got}"));
            }
        }
        if let Some(want) = spec.get("layers").and_then(Value::as_u64) {
            let got = field("layers")
                .and_then(Value::as_array)
                .map(|v| v.len() as u64)
                .unwrap_or(0);
            if got != want {
                return Err(format!("design.layers: expected {want}, got {got}"));
            }
        }
        if let Some(want) = spec.get("autosave").and_then(Value::as_bool) {
            let got = field("autosave").and_then(Value::as_bool).unwrap_or(false);
            if got != want {
                return Err(format!("design.autosave: expected {want}, got {got}"));
            }
        }
        if let Some(want) = spec.get("primary").and_then(Value::as_str) {
            let got = field("primary").and_then(Value::as_str).unwrap_or("");
            if got != want {
                return Err(format!("design.primary: expected '{want}', got '{got}'"));
            }
        }
        if let Some(want) = spec.get("frame").and_then(Value::as_array) {
            let got = field("frame").and_then(Value::as_array).cloned().unwrap_or_default();
            if want.len() != 4 || got.len() != 4 {
                return Err(format!("design.frame: expected 4 values, got {got:?}"));
            }
            for i in 0..4 {
                let want = want[i].as_f64().unwrap_or(0.0);
                let got = got[i].as_f64().unwrap_or(0.0);
                if (want - got).abs() > 0.5 {
                    return Err(format!(
                        "design.frame[{i}]: expected {want}, got {got}"
                    ));
                }
            }
        }
        if let Some(want) = spec.get("writable").and_then(Value::as_bool) {
            let got = field("writable").and_then(Value::as_bool).unwrap_or(true);
            if got != want {
                return Err(format!("design.writable: expected {want}, got {got}"));
            }
        }
        if let Some(want) = spec.get("grid_step").and_then(Value::as_f64) {
            let got = field("grid")
                .and_then(|g| g.get("step").and_then(Value::as_f64))
                .unwrap_or(0.0);
            if (got - want).abs() > 0.01 {
                return Err(format!("design.grid.step: expected {want}, got {got}"));
            }
        }
        if let Some(want) = spec.get("snap").and_then(Value::as_bool) {
            let got = field("grid")
                .and_then(|g| g.get("snap").and_then(Value::as_bool))
                .unwrap_or(true);
            if got != want {
                return Err(format!("design.grid.snap: expected {want}, got {got}"));
            }
        }
        if let Some(want) = spec.get("doc_path").and_then(Value::as_str) {
            let got = field("doc_path").and_then(|v| v.as_str().map(str::to_string));
            let ok = got
                .as_deref()
                .map(|path| path.ends_with(want))
                .unwrap_or(false);
            if !ok {
                return Err(format!(
                    "design.doc_path: expected to end with '{want}', got {got:?}"
                ));
            }
        }
        Ok(json!({ "passed": true, "state": state }))
    }

    /// Evaluate one journey assertion against the current scene graph.
    pub fn assert(&self, spec: &Value) -> Result<(), String> {
        if let Some(items) = spec.as_array() {
            for item in items {
                self.assert(item)?;
            }
            return Ok(());
        }
        let state = self.state()?;
        if let Some(theme) = spec.get("theme").and_then(Value::as_str) {
            let actual = state.get("theme").and_then(Value::as_str).unwrap_or("");
            if actual != theme {
                return Err(format!("theme: expected '{theme}', got '{actual}'"));
            }
        }
        if let Some(expected) = spec.get("settled").and_then(Value::as_bool) {
            let actual = state.get("settled").and_then(Value::as_bool) == Some(true);
            if actual != expected {
                return Err(format!("settled: expected {expected}, got {actual}"));
            }
        }
        if let Some(want) = spec.get("window") {
            let window = state.get("window").filter(|w| !w.is_null()).ok_or_else(|| {
                "window: no window geometry in state (headless runs have no OS window)"
                    .to_string()
            })?;
            assert_window(window, want)?;
        }
        if let Some(want) = spec.get("design") {
            self.design_assert(want)?;
        }
        let Some(id) = spec.get("node").and_then(Value::as_str) else {
            return Ok(());
        };
        let entry = state
            .get("nodes")
            .and_then(|n| n.get(id))
            .cloned();
        let exists = entry.is_some();
        let want_exists = spec.get("exists").and_then(Value::as_bool).unwrap_or(true);
        if want_exists != exists {
            return Err(if want_exists {
                format!("node '{id}' is missing from the scene")
            } else {
                format!("node '{id}' unexpectedly exists")
            });
        }
        let Some(entry) = entry else {
            return Ok(());
        };
        let field = |name: &str| entry.get(name).cloned();
        if let Some(want) = spec.get("visible").and_then(Value::as_bool) {
            let got = field("visible").and_then(|v| v.as_bool()).unwrap_or(true);
            if got != want {
                return Err(format!("visible('{id}'): expected {want}, got {got}"));
            }
        }
        if let Some(want) = spec.get("text").and_then(Value::as_str) {
            let got = ["text", "content", "label", "value", "placeholder"]
                .iter()
                .find_map(|k| field(*k).and_then(|v| v.as_str().map(str::to_string)))
                .unwrap_or_default();
            if got != want {
                return Err(format!("text('{id}'): expected '{want}', got '{got}'"));
            }
        }
        if let Some(want) = spec.get("contains").and_then(Value::as_str) {
            let got = ["text", "content", "label", "value", "placeholder"]
                .iter()
                .find_map(|k| field(*k).and_then(|v| v.as_str().map(str::to_string)))
                .unwrap_or_default();
            if !got.contains(want) {
                return Err(format!("contains('{id}'): '{got}' does not contain '{want}'"));
            }
        }
        if let Some(want) = spec.get("checked").and_then(Value::as_bool) {
            let got = field("checked").and_then(|v| v.as_bool()).unwrap_or(false);
            if got != want {
                return Err(format!("checked('{id}'): expected {want}, got {got}"));
            }
        }
        if let Some(want) = spec.get("open").and_then(Value::as_bool) {
            let got = field("open").and_then(|v| v.as_bool()).unwrap_or(false);
            if got != want {
                return Err(format!("open('{id}'): expected {want}, got {got}"));
            }
        }
        if let Some(want) = spec.get("selected").and_then(Value::as_u64) {
            let got = field("selected").and_then(|v| v.as_u64()).unwrap_or(u64::MAX);
            if got != want {
                return Err(format!("selected('{id}'): expected {want}, got {got}"));
            }
        }
        if let Some(want) = spec.get("focused").and_then(Value::as_bool) {
            let got = state
                .get("focused")
                .and_then(Value::as_str)
                .and_then(|k| k.rsplit("::").next())
                == Some(id);
            if got != want {
                return Err(format!("focused('{id}'): expected {want}, got {got}"));
            }
        }
        if spec.get("min_touch").and_then(Value::as_bool) == Some(true) {
            let rect = field("rect")
                .and_then(|v| v.as_array().cloned())
                .unwrap_or_default();
            let w = rect.get(2).and_then(Value::as_f64).unwrap_or(0.0) as f32;
            let h = rect.get(3).and_then(Value::as_f64).unwrap_or(0.0) as f32;
            if w + 0.5 < self.min_touch || h + 0.5 < self.min_touch {
                return Err(format!(
                    "min_touch('{id}'): {w:.1}x{h:.1} is below {:.0}",
                    self.min_touch
                ));
            }
        }
        if let Some(bounds) = spec.get("bounds").and_then(Value::as_array) {
            let rect = field("rect")
                .and_then(|v| v.as_array().cloned())
                .unwrap_or_default();
            let want: Vec<f32> = bounds
                .iter()
                .filter_map(Value::as_f64)
                .map(|v| v as f32)
                .collect();
            if want.len() == 4 && rect.len() == 4 {
                let got: Vec<f32> = rect
                    .iter()
                    .filter_map(Value::as_f64)
                    .map(|v| v as f32)
                    .collect();
                let inside = got[0] + 0.5 >= want[0]
                    && got[1] + 0.5 >= want[1]
                    && got[0] + got[2] <= want[0] + want[2] + 0.5
                    && got[1] + got[3] <= want[1] + want[3] + 0.5;
                if !inside {
                    return Err(format!("bounds('{id}'): {got:?} not inside {want:?}"));
                }
            }
        }
        if let Some(want) = spec.get("rect").and_then(Value::as_array) {
            let rect = field("rect")
                .and_then(|v| v.as_array().cloned())
                .unwrap_or_default();
            let want: Vec<f32> = want
                .iter()
                .filter_map(Value::as_f64)
                .map(|v| v as f32)
                .collect();
            let tol = spec
                .get("tolerance")
                .and_then(Value::as_f64)
                .unwrap_or(0.75) as f32;
            if want.len() == 4 && rect.len() == 4 {
                let got: Vec<f32> = rect
                    .iter()
                    .filter_map(Value::as_f64)
                    .map(|v| v as f32)
                    .collect();
                let ok = got
                    .iter()
                    .zip(want.iter())
                    .all(|(got, want)| (got - want).abs() <= tol);
                if !ok {
                    return Err(format!(
                        "rect('{id}'): expected {want:?} (±{tol}), got {got:?}"
                    ));
                }
            }
        }
        if let Some(want) = spec.get("design_hidden").and_then(Value::as_bool) {
            let got = field("design_hidden")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if got != want {
                return Err(format!(
                    "design_hidden('{id}'): expected {want}, got {got}"
                ));
            }
        }
        if let Some(want) = spec.get("fx_kind").and_then(Value::as_str) {
            let got = field("fx")
                .and_then(|v| v.as_array().cloned())
                .unwrap_or_default();
            let found = got
                .iter()
                .any(|fx| fx.get("kind").and_then(Value::as_str) == Some(want));
            if !found {
                return Err(format!(
                    "fx_kind('{id}'): expected '{want}', got {got:?}"
                ));
            }
        }
        if let Some(scroll) = spec.get("scroll").and_then(Value::as_object) {
            let got = state
                .get("scrolls")
                .and_then(|s| s.get(id))
                .and_then(|s| s.get("offset_y"))
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            if let Some(min) = scroll.get("min").and_then(Value::as_f64) {
                if got + 1e-3 < min {
                    return Err(format!("scroll('{id}'): {got} < {min}"));
                }
            }
            if let Some(max) = scroll.get("max").and_then(Value::as_f64) {
                if got > max + 1e-3 {
                    return Err(format!("scroll('{id}'): {got} > {max}"));
                }
            }
            if let Some(eq) = scroll.get("equals").and_then(Value::as_f64) {
                if (got - eq).abs() > 0.75 {
                    return Err(format!("scroll('{id}'): {got} != {eq}"));
                }
            }
        }
        Ok(())
    }
}

/// Compare one engine-owned window geometry reply (R3). Headless runs have no
/// `window` key, so the caller reports that explicitly instead of skipping.
fn assert_window(window: &Value, want: &Value) -> Result<(), String> {
    const TOL: f32 = 0.75;
    let rect = |name: &str| -> Result<[f32; 4], String> {
        let value = window
            .get(name)
            .ok_or_else(|| format!("window.{name} missing from state"))?;
        let read = |v: &Value, key: &str| -> Result<f32, String> {
            v.get(key)
                .and_then(Value::as_f64)
                .map(|n| n as f32)
                .ok_or_else(|| format!("window.{name}.{key} is not a number"))
        };
        if let Some(arr) = value.as_array() {
            let mut out = [0.0f32; 4];
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = arr
                    .get(i)
                    .and_then(Value::as_f64)
                    .ok_or_else(|| format!("window.{name}[{i}] is not a number"))?
                    as f32;
            }
            return Ok(out);
        }
        value
            .as_object()
            .ok_or_else(|| format!("window.{name} is neither an array nor an object"))?;
        Ok([
            read(value, "x")?,
            read(value, "y")?,
            read(value, "w")?,
            read(value, "h")?,
        ])
    };
    let close = |a: f32, b: f32| (a - b).abs() <= TOL;
    let check_rect = |got: [f32; 4], expected: &Value, label: &str| -> Result<(), String> {
        let values = expected
            .as_array()
            .ok_or_else(|| format!("window.{label} expectation must be an array"))?;
        // `[w, h]` compares size; `[x, y, w, h]` compares the full rect.
        let offset = if values.len() == 2 { 2 } else { 0 };
        for (i, value) in values.iter().enumerate() {
            let want_v = value
                .as_f64()
                .ok_or_else(|| format!("window.{label}[{i}] must be a number"))?
                as f32;
            if !close(got[i + offset], want_v) {
                return Err(format!(
                    "window.{label}: expected {values:?}, got {got:?}"
                ));
            }
        }
        Ok(())
    };

    if let Some(value) = want.get("collapsed").and_then(Value::as_bool) {
        let got = window
            .get("collapsed")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if got != value {
            return Err(format!("window.collapsed: expected {value}, got {got}"));
        }
    }
    if let Some(value) = want.get("inside_visible").and_then(Value::as_bool) {
        let got = window
            .get("inside_visible")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if got != value {
            return Err(format!(
                "window.inside_visible: expected {value}, got {got} (window {:?}, visible {:?})",
                window.get("window"),
                window.get("visible")
            ));
        }
    }
    for key in ["top_visible", "horizontally_visible"] {
        if let Some(value) = want.get(key).and_then(Value::as_bool) {
            let got = window.get(key).and_then(Value::as_bool).unwrap_or(false);
            if got != value {
                return Err(format!(
                    "window.{key}: expected {value}, got {got} (window {:?}, visible {:?})",
                    window.get("window"),
                    window.get("visible")
                ));
            }
        }
    }
    if let Some(value) = want.get("strip_fits").and_then(Value::as_bool) {
        let got = window
            .get("strip_fits")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if got != value {
            return Err(format!(
                "window.strip_fits: expected {value}, got {got} (screen {:?}, strip {:?}, window {:?})",
                window.get("screen"),
                window.get("strip"),
                window.get("window")
            ));
        }
    }

    if let Some(screen) = want.get("screen") {
        if screen.as_str() == Some("device") {
            let got = rect("screen")?;
            let device = rect("device")?;
            if !close(got[2], device[2]) || !close(got[3], device[3]) {
                return Err(format!(
                    "window.screen: expected device size {:.2}x{:.2}, got {:.2}x{:.2}",
                    device[2], device[3], got[2], got[3]
                ));
            }
        } else {
            check_rect(rect("screen")?, screen, "screen")?;
        }
    }
    if let Some(expected) = want.get("window") {
        check_rect(rect("window")?, expected, "window")?;
    }
    if let Some(expected) = want.get("visible") {
        check_rect(rect("visible")?, expected, "visible")?;
    }
    if let Some(expected) = want.get("strip") {
        let got = rect("strip")?;
        if let Some(width) = expected.as_f64() {
            if !close(got[2], width as f32) {
                return Err(format!(
                    "window.strip: expected width {width}, got {:.2} (rect {got:?})",
                    got[2]
                ));
            }
        } else {
            check_rect(got, expected, "strip")?;
        }
    }
    if let Some(expected) = want.get("strip_height").and_then(Value::as_f64) {
        let got = rect("strip")?;
        if !close(got[3], expected as f32) {
            return Err(format!(
                "window.strip_height: expected {expected}, got {:.2}",
                got[3]
            ));
        }
    }
    if let Some(expected) = want.get("gap").and_then(Value::as_f64) {
        let got = window.get("gap").and_then(Value::as_f64).unwrap_or(-1.0);
        if (got - expected).abs() > 0.01 {
            return Err(format!("window.gap: expected {expected}, got {got}"));
        }
    }
    Ok(())
}

const AGENT_WAIT_SLACK_MS: u64 = 2_000;

/// One screenshot directive inside a journey step.
struct Shot {
    path: PathBuf,
    annotated: bool,
    audit: bool,
    overlay: bool,
}

/// Run a parsed journey after the app has mounted. Returns the report object;
/// the caller decides how to persist it.
pub fn run_journey(
    driver: &EmuDriver,
    journey: &Value,
    base_dir: &Path,
    rules: &Value,
) -> Result<Value, String> {
    let mut steps = journey
        .get("steps")
        .and_then(Value::as_array)
        .cloned()
        .or_else(|| journey.as_array().cloned())
        .ok_or_else(|| "journey must be an array or { \"steps\": [...] }".to_string())?;
    /* A windowed companion can extend the canonical headless journey instead
     * of duplicating it; the parent steps run first, then the local steps. */
    if let Some(parent) = journey.get("extends").and_then(Value::as_str) {
        let path = base_dir.join(parent);
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("read journey parent {}: {e}", path.display()))?;
        let parent_json: Value = serde_json::from_str(&text)
            .map_err(|e| format!("parse journey parent {}: {e}", path.display()))?;
        let mut parent_steps = parent_json
            .get("steps")
            .and_then(Value::as_array)
            .cloned()
            .or_else(|| parent_json.as_array().cloned())
            .ok_or_else(|| format!("journey parent {} has no steps", path.display()))?;
        parent_steps.extend(steps);
        steps = parent_steps;
    }
    let skip_screenshots = journey
        .get("skip_screenshots")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let mut records = Vec::with_capacity(steps.len());
    let mut failure: Option<String> = None;

    for (index, step) in steps.iter().enumerate() {
        let do_ = step.get("do").and_then(Value::as_str).unwrap_or("");
        let started = std::time::Instant::now();
        let mut record = json!({ "index": index, "do": do_ });
        let result = (|| -> Result<(), String> {
            match do_ {
                "tap" => {
                    if let Some(id) = step.get("id").and_then(Value::as_str) {
                        record["result"] = driver.tap(id)?;
                    } else {
                        let (x, y) = point(step)?;
                        record["result"] = driver.tap_at(x, y)?;
                    }
                }
                "pointer" => {
                    let action = step.get("action").and_then(Value::as_str).unwrap_or("move");
                    let button = step.get("button").and_then(Value::as_u64).unwrap_or(0) as u8;
                    let modifiers =
                        step.get("modifiers").and_then(Value::as_u64).unwrap_or(0) as u32;
                    record["result"] = if let Some(id) = step.get("id").and_then(Value::as_str) {
                        driver.pointer_at(id, action, button, modifiers)?
                    } else {
                        let (x, y) = point(step)?;
                        driver.pointer(action, x, y, button, modifiers)?
                    };
                }
                "drag" | "swipe" => {
                    let from = pair(step.get("from")).ok_or("drag needs from [x,y]")?;
                    let to = pair(step.get("to")).ok_or("drag needs to [x,y]")?;
                    let steps_n = step.get("steps").and_then(Value::as_u64).unwrap_or(12) as usize;
                    let ms = step.get("duration_ms").and_then(Value::as_f64).unwrap_or(240.0);
                    record["result"] = driver.drag(from, to, steps_n, ms)?;
                }
                "scroll" => {
                    let id = step.get("id").and_then(Value::as_str);
                    let point = pair(step.get("point"));
                    let dx = step.get("dx").and_then(Value::as_f64).unwrap_or(0.0) as f32;
                    let dy = step.get("dy").and_then(Value::as_f64).unwrap_or(0.0) as f32;
                    record["result"] = driver.scroll(id, point, dx, dy)?;
                }
                "key" => {
                    let key = step
                        .get("key")
                        .and_then(Value::as_str)
                        .ok_or("key needs a key name")?;
                    let mods = step.get("modifiers").and_then(Value::as_u64).unwrap_or(0) as u32;
                    record["result"] = driver.key(key, mods)?;
                }
                "text" => {
                    let text = step
                        .get("text")
                        .and_then(Value::as_str)
                        .ok_or("text needs text")?;
                    record["result"] = driver.text(text)?;
                }
                "paste" => {
                    let text = step
                        .get("text")
                        .and_then(Value::as_str)
                        .ok_or("paste needs text")?;
                    record["result"] = driver.paste(text)?;
                }
                "back" => record["result"] = driver.back()?,
                "action" => {
                    let action = step
                        .get("action")
                        .and_then(Value::as_str)
                        .ok_or("action needs a name")?;
                    record["result"] = driver.action(action)?;
                }
                "keyboard" => {
                    // The on-screen keyboard is strip chrome; `open` documents
                    // intent, the action toggles it (journeys start closed).
                    record["result"] = driver.action("keyboard")?;
                }
                "strip" => {
                    let action = step
                        .get("action")
                        .and_then(Value::as_str)
                        .ok_or("strip needs an action")?;
                    record["result"] = driver.strip_action(action)?;
                    driver.wait_settled(10_000)?;
                }
                "host" => {
                    if let Some(fault) = step.get("fault").and_then(Value::as_str) {
                        record["result"] = crate::emu_host::set_fault(fault)?;
                    } else if let Some(fault) = step.get("clear_fault").and_then(Value::as_str) {
                        record["result"] = crate::emu_host::clear_fault(fault)?;
                    } else if let Some(action) = step.get("action").and_then(Value::as_str) {
                        let args = step.get("args").cloned().unwrap_or_else(|| json!({}));
                        let out = crate::emu_host::invoke(action, &args, None);
                        let ok = out.get("ok").and_then(Value::as_bool).unwrap_or(false);
                        record["result"] = out;
                        if step.get("strict").and_then(Value::as_bool) == Some(true) && !ok {
                            return Err(format!("host action `{action}` failed"));
                        }
                    } else {
                        record["result"] = crate::emu_host::snapshot();
                    }
                }
                "design" => {
                    let action = step
                        .get("action")
                        .and_then(Value::as_str)
                        .unwrap_or("state");
                    record["result"] = driver.design(action, step.clone())?;
                    /* Design steps wait for the projected frame by default;
                     * `"wait": false` keeps a multi-step gesture batched. */
                    if step.get("wait").is_none() {
                        driver.wait_settled(10_000)?;
                    }
                }
                "state" => record["state"] = driver.state()?,
                "assert" => {
                    let spec = step.get("assert").unwrap_or(step);
                    driver.assert(spec)?;
                }
                "set_env" => {
                    if let Some(theme) = step.get("theme").and_then(Value::as_str) {
                        record["result"] = driver.set_theme(theme)?;
                    }
                }
                "wait" | "" => {}
                other => return Err(format!("unknown journey command '{other}'")),
            }

            if let Some(wait) = step.get("wait").filter(|w| w.as_bool() != Some(false)) {
                apply_wait(driver, wait)?;
            } else if matches!(do_, "key" | "text" | "paste") {
                driver.wait_ms(16.0)?;
            }
            if let Some(spec) = step.get("assert") {
                driver.assert(spec)?;
            }
            if let Some(shot) = step.get("screenshot").filter(|_| !skip_screenshots) {
                let shot = parse_shot(shot, index, base_dir)?;
                let reply = driver.screenshot_with(
                    &shot.path,
                    shot.annotated,
                    shot.audit,
                    rules,
                    shot.overlay,
                )?;
                if let Some(errors) = step
                    .get("assert_audit")
                    .and_then(|a| a.get("errors"))
                    .and_then(Value::as_u64)
                {
                    let got = reply
                        .get("audit")
                        .and_then(|a| a.get("summary"))
                        .and_then(|s| s.get("errors"))
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    if got > errors {
                        return Err(format!(
                            "audit after step {index}: {got} errors (max {errors})"
                        ));
                    }
                }
                record["screenshot"] = reply;
            }
            Ok(())
        })();

        record["elapsed_ms"] = json!(started.elapsed().as_millis() as u64);
        match result {
            Ok(()) => record["ok"] = json!(true),
            Err(error) => {
                record["ok"] = json!(false);
                record["error"] = json!(error);
                failure = Some(format!("step {index}: {error}"));
                records.push(record);
                break;
            }
        }
        records.push(record);
    }

    let ok = failure.is_none();
    Ok(json!({
        "ok": ok,
        "steps": records,
        "error": failure,
        "host": crate::emu_host::snapshot(),
    }))
}

fn apply_wait(driver: &EmuDriver, wait: &Value) -> Result<(), String> {
    if let Some(text) = wait.as_str() {
        return match text {
            "settled" => driver.wait_settled(10_000).map(|_| ()),
            "frame" => driver.wait_ms(16.7).map(|_| ()),
            other => Err(format!("unknown wait '{other}'")),
        };
    }
    if let Some(ms) = wait.as_f64() {
        return driver.wait_ms(ms).map(|_| ());
    }
    if let Some(ms) = wait.get("ms").and_then(Value::as_f64) {
        return driver.wait_ms(ms).map(|_| ());
    }
    if wait.get("settled").and_then(Value::as_bool) == Some(true) {
        let timeout = wait.get("timeout_ms").and_then(Value::as_u64).unwrap_or(10_000);
        return driver.wait_settled(timeout).map(|_| ());
    }
    Err(format!("unsupported wait: {wait}"))
}

fn parse_shot(value: &Value, index: usize, base_dir: &Path) -> Result<Shot, String> {
    let (path, annotated, audit, overlay) = if let Some(path) = value.as_str() {
        (path.to_string(), false, true, false)
    } else {
        (
            value
                .get("path")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| format!("step-{index:02}.png")),
            value
                .get("mode")
                .and_then(Value::as_str)
                .map(|m| m == "annotated")
                .unwrap_or(false),
            value.get("audit").and_then(Value::as_bool).unwrap_or(true),
            value.get("overlay").and_then(Value::as_bool).unwrap_or(false),
        )
    };
    let path = if Path::new(&path).is_absolute() {
        PathBuf::from(path)
    } else {
        base_dir.join(path)
    };
    Ok(Shot {
        path,
        annotated,
        audit,
        overlay,
    })
}

fn pair(value: Option<&Value>) -> Option<[f32; 2]> {
    let arr = value?.as_array()?;
    Some([
        arr.first()?.as_f64()? as f32,
        arr.get(1)?.as_f64()? as f32,
    ])
}

fn point(step: &Value) -> Result<(f32, f32), String> {
    let x = step.get("x").and_then(Value::as_f64);
    let y = step.get("y").and_then(Value::as_f64);
    match (x, y) {
        (Some(x), Some(y)) => Ok((x as f32, y as f32)),
        _ => Err("command needs x and y".to_string()),
    }
}

/// Poll until the live session has mounted its first frame (the journey and
/// control server start from the worker thread, which may run before the GPU
/// loop has compiled).
pub fn wait_for_session(timeout: Duration) -> Result<(), String> {
    let start = std::time::Instant::now();
    let mut last = String::new();
    while start.elapsed() < timeout {
        match ui_bridge::command_raw("{\"cmd\":\"state\"}") {
            Ok(raw) if !raw.trim().is_empty() => {
                match serde_json::from_str::<Value>(&raw) {
                    Ok(state)
                        if state
                            .get("nodes")
                            .and_then(Value::as_object)
                            .is_some_and(|nodes| !nodes.is_empty()) =>
                    {
                        /* Let the app's initial mount patch and the first
                         * springs settle before the first journey assertion. */
                        let _ = ui_bridge::command_raw(
                            "{\"cmd\":\"wait\",\"ms\":150,\"timeout_ms\":2000}",
                        );
                        return Ok(());
                    }
                    Ok(_) => last = "scene has no compiled nodes yet".to_string(),
                    Err(e) => last = format!("invalid state reply: {e}"),
                }
            }
            Ok(_) => last = "empty state reply".to_string(),
            Err(code) => last = EmuDriver::error(code),
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    Err(format!("emulator session did not become ready: {last}"))
}

#[cfg(test)]
mod window_assert_tests {
    use super::*;

    fn geometry() -> Value {
        json!({
            "window": { "x": 100.0, "y": 100.0, "w": 589.43, "h": 914.29 },
            "screen": { "x": 0.0, "y": 0.0, "w": 411.43, "h": 914.29 },
            "strip": { "x": 413.43, "y": 0.0, "w": 176.0, "h": 914.29 },
            "visible": { "x": 0.0, "y": 0.0, "w": 1512.0, "h": 982.0 },
            "device": { "x": 0.0, "y": 0.0, "w": 411.43, "h": 914.29 },
            "collapsed": false,
            "inside_visible": true,
            "strip_fits": true,
            "gap": 2.0
        })
    }

    #[test]
    fn device_screen_and_side_strip_are_accepted() {
        assert_window(
            &geometry(),
            &json!({
                "screen": "device",
                "strip": 176,
                "strip_height": 914.29,
                "collapsed": false,
                "inside_visible": true,
                "strip_fits": true,
                "gap": 2
            }),
        )
        .unwrap();
    }

    #[test]
    fn a_strip_that_changes_the_screen_is_rejected() {
        let mut g = geometry();
        g["screen"]["w"] = json!(380.0);
        let err = assert_window(&g, &json!({ "screen": "device" })).unwrap_err();
        assert!(err.contains("expected device size"), "{err}");
    }

    #[test]
    fn headless_state_has_no_window_to_assert() {
        let state = json!({ "nodes": {} });
        assert!(state.get("window").is_none());
    }
}
