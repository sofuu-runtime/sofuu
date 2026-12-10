// rt/continuity.rs — the Snapshot-Before-Kill continuity contract
// (PLAN-ADAPTIVE-COORDINATOR-ON-DEMAND-LIFECYCLE §5).
//
// Killing a worker returns all of its raw heap, GPU buffers and font mmaps to
// the OS. What must survive is a SMALL, bounded description of what the worker
// was doing: enough to rebuild its warm state without re-running expensive
// cold setup, and never enough to defeat the memory goal.
//
// Two tiers:
//
//   L1  in-process LRU ring, <= 2 MiB, compact resumption metadata only
//   L2  on-disk compressed cache, <= 32 MiB, spilled atomically
//
// Sensitive envelopes (brain working facts, session auth hints) are NEVER
// written to L2 in plaintext. With no configured `Sealer` the cache fails
// closed: the envelope stays in L1 and is lost when the coordinator exits.
// That is deliberate — a fabricated "encrypted" file is worse than a bounded
// in-memory cache. A host with the QTSQ vault (or another audited sealer) can
// install one via `set_sealer`.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::CString;
use std::fs;
use std::io::Read;
use std::os::raw::c_int;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use serde::{Deserialize, Serialize};
use sofuu_ffi::qjs::{self, JSContext, JSValue, JSValueConst};

use crate::rt::wal;

pub const MIB: u64 = 1024 * 1024;
pub const L1_CAP_BYTES: usize = 2 * MIB as usize;
pub const L2_CAP_BYTES: u64 = 32 * MIB;

/// L2 file header: magic + one flag byte (bit 0 = sealed by a `Sealer`).
const L2_MAGIC: &[u8; 4] = b"SFWC";

/// Which worker produced an envelope. The kind is part of the cache key so a
/// `main` key in an MCP schema cache can never collide with a brain key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnvelopeKind {
    Brain,
    Ui,
    Agent,
    Mcp,
}

impl EnvelopeKind {
    pub fn as_str(self) -> &'static str {
        match self {
            EnvelopeKind::Brain => "brain",
            EnvelopeKind::Ui => "ui",
            EnvelopeKind::Agent => "agent",
            EnvelopeKind::Mcp => "mcp",
        }
    }
}

/// One compact resumption record. `payload` is always schema-defined JSON;
/// the cache never stores raw heap snapshots.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Envelope {
    pub kind: EnvelopeKind,
    pub key: String,
    pub created_ms: u64,
    pub epoch: u64,
    /// True when the payload contains memory text, credentials or any other
    /// data that must not land on disk unencrypted.
    pub sensitive: bool,
    pub payload: serde_json::Value,
}

impl Envelope {
    pub fn new(
        kind: EnvelopeKind,
        key: impl Into<String>,
        epoch: u64,
        sensitive: bool,
        payload: serde_json::Value,
    ) -> Self {
        Self {
            kind,
            key: key.into(),
            created_ms: now_ms(),
            epoch,
            sensitive,
            payload,
        }
    }

    pub fn cache_key(&self) -> String {
        format!("{}:{}", self.kind.as_str(), self.key)
    }

    /// The serialized size, which is what both tier caps count.
    pub fn size_bytes(&self) -> usize {
        serde_json::to_vec(self).map(|v| v.len()).unwrap_or(0)
    }
}

/// At-rest protection. The default is `None` (fail closed for sensitive L2).
pub trait Sealer: Send + Sync {
    fn seal(&self, plain: &[u8]) -> Result<Vec<u8>, String>;
    fn open(&self, sealed: &[u8]) -> Result<Vec<u8>, String>;
}

// ── §5.2 W_UI warm context ───────────────────────────────────────────

/// The plan's ceiling for a UI resumption envelope (`< 100 KiB`). The live
/// `SceneIR` is compact; the atlases and font mmaps it would otherwise carry
/// are rebuilt by the worker from this description.
pub const UI_WARM_MAX_BYTES: usize = 100 * 1024;
/// Keep the most recent image URIs only; the worker re-decodes on mount.
pub const UI_WARM_ASSET_LRU: usize = 32;
const UI_MAX_STRING: usize = 2048;
const UI_MAX_SCROLL_NODES: usize = 512;
const UI_MAX_FORM_DRAFTS: usize = 128;
const UI_MAX_DRAFT_BYTES: usize = 8192;

/// A caret/selection inside one node. `start == end` is a plain caret.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiFocus {
    pub node_id: String,
    pub start: u32,
    pub end: u32,
}

/// The exact state `W_UI` must restore on frame 1 after a Rule A kill:
/// compact SceneIR root, router URL/tab, scroll offsets, focus/selection,
/// form drafts, and an LRU of the last image URIs. Always marked sensitive:
/// a form draft may contain a password even when the app did not label it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiWarmContext {
    /// Compact `Scene.root` IR. Never the compiled layout or atlases.
    pub scene_ir: serde_json::Value,
    /// Scene title/theme so a replacement W_UI can rebuild the first frame
    /// without re-running app init just to learn them.
    #[serde(default)]
    pub title: String,
    #[serde(default = "ui_default_theme")]
    pub theme: String,
    /// Router URL/tab captured from the host's navigation patches.
    #[serde(default)]
    pub route: String,
    #[serde(default)]
    pub tab: String,
    #[serde(default)]
    pub scroll: BTreeMap<String, [f32; 2]>,
    #[serde(default)]
    pub focus: Option<UiFocus>,
    #[serde(default)]
    pub form_drafts: BTreeMap<String, String>,
    #[serde(default)]
    pub image_lru: VecDeque<String>,
}

fn ui_default_theme() -> String {
    "light".to_string()
}

impl Default for UiWarmContext {
    fn default() -> Self {
        Self {
            scene_ir: serde_json::json!({}),
            title: String::new(),
            theme: ui_default_theme(),
            route: String::new(),
            tab: String::new(),
            scroll: BTreeMap::new(),
            focus: None,
            form_drafts: BTreeMap::new(),
            image_lru: VecDeque::new(),
        }
    }
}

impl UiWarmContext {
    pub fn new(scene_ir: serde_json::Value) -> Self {
        Self {
            scene_ir,
            ..Self::default()
        }
    }

    /// Move `uri` to the most-recent end and cap the ring.
    pub fn touch_asset(&mut self, uri: impl Into<String>) {
        let uri = uri.into();
        if uri.is_empty() || uri.len() > UI_MAX_STRING {
            return;
        }
        self.image_lru.retain(|u| u != &uri);
        self.image_lru.push_back(uri);
        while self.image_lru.len() > UI_WARM_ASSET_LRU {
            self.image_lru.pop_front();
        }
    }

    /// Fail-closed validation. A worker never adopts a context that could
    /// exceed the plan's footprint or address a node it cannot lay out.
    pub fn validate(&self) -> Result<(), String> {
        if !self.scene_ir.is_object() {
            return Err("scene_ir must be a JSON object".into());
        }
        if self.title.len() > UI_MAX_STRING {
            return Err("title exceeds the string cap".into());
        }
        if self.theme != "light" && self.theme != "dark" {
            return Err(format!("unknown theme {:?}", self.theme));
        }
        if self.route.len() > UI_MAX_STRING || self.tab.len() > UI_MAX_STRING {
            return Err("route/tab exceeds the string cap".into());
        }
        if self.scroll.len() > UI_MAX_SCROLL_NODES {
            return Err(format!("scroll has {} nodes (cap {UI_MAX_SCROLL_NODES})", self.scroll.len()));
        }
        for (node, offset) in &self.scroll {
            if node.is_empty() || node.len() > UI_MAX_STRING {
                return Err("scroll node id is empty or too long".into());
            }
            if !offset[0].is_finite() || !offset[1].is_finite() {
                return Err(format!("scroll offset for {node} is not finite"));
            }
            if offset[0].abs() > 1.0e7 || offset[1].abs() > 1.0e7 {
                return Err(format!("scroll offset for {node} is out of range"));
            }
        }
        if let Some(focus) = &self.focus {
            if focus.node_id.is_empty() || focus.node_id.len() > UI_MAX_STRING {
                return Err("focus node id is empty or too long".into());
            }
            if focus.start > focus.end {
                return Err("focus range is reversed".into());
            }
        }
        if self.form_drafts.len() > UI_MAX_FORM_DRAFTS {
            return Err(format!(
                "form drafts has {} entries (cap {UI_MAX_FORM_DRAFTS})",
                self.form_drafts.len()
            ));
        }
        for (node, draft) in &self.form_drafts {
            if node.is_empty() || node.len() > UI_MAX_STRING {
                return Err("form draft node id is empty or too long".into());
            }
            if draft.len() > UI_MAX_DRAFT_BYTES {
                return Err(format!("form draft for {node} exceeds {UI_MAX_DRAFT_BYTES} bytes"));
            }
        }
        if self.image_lru.len() > UI_WARM_ASSET_LRU {
            return Err(format!(
                "image LRU has {} entries (cap {UI_WARM_ASSET_LRU})",
                self.image_lru.len()
            ));
        }
        if self.image_lru.iter().any(|u| u.is_empty() || u.len() > UI_MAX_STRING) {
            return Err("image URI is empty or too long".into());
        }
        let bytes = serde_json::to_vec(self).map_err(|e| e.to_string())?.len();
        if bytes > UI_WARM_MAX_BYTES {
            return Err(format!(
                "UI warm context is {bytes} bytes (cap {UI_WARM_MAX_BYTES})"
            ));
        }
        Ok(())
    }

    /// Wrap in the L1/L2 envelope. Always sensitive: drafts/selection are
    /// user data, so no unsealed L2 write is allowed.
    pub fn to_envelope(&self, key: impl Into<String>, epoch: u64) -> Result<Envelope, String> {
        self.validate()?;
        let payload = serde_json::to_value(self).map_err(|e| e.to_string())?;
        Ok(Envelope::new(EnvelopeKind::Ui, key, epoch, true, payload))
    }

    /// Parse a bare payload (the W_UI child's `warm_capture` reply or a
    /// dump file) and fail closed on an invalid/oversized context.
    pub fn from_value(value: serde_json::Value) -> Result<Self, String> {
        let ctx: Self = serde_json::from_value(value)
            .map_err(|e| format!("invalid ui warm payload: {e}"))?;
        ctx.validate()?;
        Ok(ctx)
    }

    pub fn to_value(&self) -> Result<serde_json::Value, String> {
        self.validate()?;
        serde_json::to_value(self).map_err(|e| e.to_string())
    }

    /// Adopt only a UI envelope whose payload re-validates. A foreign kind,
    /// a stale schema or an oversized payload is a cold start, not a panic.
    pub fn from_envelope(envelope: &Envelope) -> Result<Self, String> {
        if envelope.kind != EnvelopeKind::Ui {
            return Err(format!(
                "expected a ui envelope, got {}",
                envelope.kind.as_str()
            ));
        }
        let ctx: Self = serde_json::from_value(envelope.payload.clone())
            .map_err(|e| format!("invalid ui warm payload: {e}"))?;
        ctx.validate()?;
        Ok(ctx)
    }
}

// ── §5.2 W_AGENT warm context ────────────────────────────────────────

/// The plan's ceiling for one agent resumption envelope (`< 256 KiB`).
/// The old live transcript can be hundreds of MiB; this keeps only the
/// bounded rehydration unit (capped messages + a tool ledger).
pub const AGENT_WARM_MAX_BYTES: usize = 256 * 1024;
/// `OBS_CHECKPOINT_CAP` is 32 KiB, so the message window fits comfortably;
/// the count bound keeps many tiny messages from defeating the byte bound.
pub const AGENT_WARM_MAX_MESSAGES: usize = 128;
pub const AGENT_WARM_MAX_LEDGER: usize = 64;
const AGENT_WARM_MAX_MESSAGE_BYTES: usize = 64 * 1024;
const AGENT_WARM_MAX_TASK: usize = 2000;
const AGENT_WARM_MAX_ID: usize = 256;
const AGENT_WARM_MAX_TEXT: usize = 4096;
const AGENT_WARM_MAX_SIDE: usize = 16 * 1024;

/// One completed/started tool call in the resumption ledger. `state` is
/// `started`, `completed` or `failed`; a crash between `started` and
/// `completed` is exactly the case a caller must not blindly replay.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentToolRecord {
    pub call_id: String,
    pub name: String,
    pub state: String,
}

/// The exact state a fresh `W_AGENT` needs to continue a turn without the
/// old heap: the bounded checkpoint message window, the compacted goal, the
/// tool-call ledger with per-`call_id` state, cwd, the active model/profile
/// and the scoped permissions that were in force. Always marked sensitive:
/// a transcript may carry user data or tool output.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AgentWarmContext {
    pub sid: String,
    pub run_id: String,
    pub agent: String,
    pub task: String,
    pub step: u64,
    #[serde(default)]
    pub messages: Vec<serde_json::Value>,
    #[serde(default)]
    pub tool_ledger: Vec<AgentToolRecord>,
    #[serde(default)]
    pub cwd: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub provider: String,
    #[serde(default)]
    pub profile: String,
    #[serde(default)]
    pub permissions: serde_json::Value,
    #[serde(default)]
    pub tokens: serde_json::Value,
}

impl AgentWarmContext {
    pub fn validate(&self) -> Result<(), String> {
        let ident = |label: &str, value: &str, max: usize| -> Result<(), String> {
            if value.trim().is_empty() {
                return Err(format!("agent warm {label} is empty"));
            }
            if value.len() > max {
                return Err(format!("agent warm {label} is {} bytes (cap {max})", value.len()));
            }
            Ok(())
        };
        ident("sid", &self.sid, AGENT_WARM_MAX_ID)?;
        ident("run_id", &self.run_id, AGENT_WARM_MAX_ID)?;
        ident("agent", &self.agent, 120)?;
        if self.task.len() > AGENT_WARM_MAX_TASK {
            return Err(format!(
                "agent warm task is {} chars (cap {AGENT_WARM_MAX_TASK})",
                self.task.chars().count()
            ));
        }
        if self.messages.len() > AGENT_WARM_MAX_MESSAGES {
            return Err(format!(
                "agent warm has {} messages (cap {AGENT_WARM_MAX_MESSAGES})",
                self.messages.len()
            ));
        }
        for (i, message) in self.messages.iter().enumerate() {
            let bytes = serde_json::to_vec(message)
                .map_err(|e| format!("agent warm message {i}: {e}"))?
                .len();
            if bytes > AGENT_WARM_MAX_MESSAGE_BYTES {
                return Err(format!(
                    "agent warm message {i} is {bytes} bytes (cap {AGENT_WARM_MAX_MESSAGE_BYTES})"
                ));
            }
        }
        if self.tool_ledger.len() > AGENT_WARM_MAX_LEDGER {
            return Err(format!(
                "agent warm ledger has {} entries (cap {AGENT_WARM_MAX_LEDGER})",
                self.tool_ledger.len()
            ));
        }
        for record in &self.tool_ledger {
            ident("tool call_id", &record.call_id, AGENT_WARM_MAX_ID)?;
            ident("tool name", &record.name, 128)?;
            if !matches!(record.state.as_str(), "started" | "completed" | "failed") {
                return Err(format!(
                    "agent warm tool state '{}' is not started/completed/failed",
                    record.state
                ));
            }
        }
        if self.cwd.len() > AGENT_WARM_MAX_TEXT {
            return Err(format!("agent warm cwd is {} bytes", self.cwd.len()));
        }
        if self.model.len() > AGENT_WARM_MAX_ID
            || self.provider.len() > AGENT_WARM_MAX_ID
            || self.profile.len() > AGENT_WARM_MAX_ID
        {
            return Err("agent warm model/provider/profile is too long".into());
        }
        let side = |label: &str, value: &serde_json::Value| -> Result<(), String> {
            let bytes = serde_json::to_vec(value)
                .map_err(|e| format!("agent warm {label}: {e}"))?
                .len();
            if bytes > AGENT_WARM_MAX_SIDE {
                return Err(format!(
                    "agent warm {label} is {bytes} bytes (cap {AGENT_WARM_MAX_SIDE})"
                ));
            }
            Ok(())
        };
        side("permissions", &self.permissions)?;
        side("tokens", &self.tokens)?;
        let total = serde_json::to_vec(self)
            .map_err(|e| format!("agent warm encode: {e}"))?
            .len();
        if total > AGENT_WARM_MAX_BYTES {
            return Err(format!(
                "agent warm is {total} bytes (cap {AGENT_WARM_MAX_BYTES})"
            ));
        }
        Ok(())
    }

    pub fn to_value(&self) -> Result<serde_json::Value, String> {
        self.validate()?;
        serde_json::to_value(self).map_err(|e| format!("agent warm encode: {e}"))
    }

    pub fn from_value(value: serde_json::Value) -> Result<Self, String> {
        let ctx: Self =
            serde_json::from_value(value).map_err(|e| format!("invalid agent warm payload: {e}"))?;
        ctx.validate()?;
        Ok(ctx)
    }

    /// Always sensitive: a checkpoint message window is conversation state.
    /// Without a `Sealer` the cache therefore keeps this in L1 only.
    pub fn to_envelope(&self, key: impl Into<String>, epoch: u64) -> Result<Envelope, String> {
        let envelope = Envelope::new(EnvelopeKind::Agent, key, epoch, true, self.to_value()?);
        if envelope.size_bytes() > AGENT_WARM_MAX_BYTES {
            return Err(format!(
                "agent warm envelope is {} bytes (cap {AGENT_WARM_MAX_BYTES})",
                envelope.size_bytes()
            ));
        }
        Ok(envelope)
    }

    pub fn from_envelope(envelope: &Envelope) -> Result<Self, String> {
        if envelope.kind != EnvelopeKind::Agent {
            return Err(format!(
                "agent warm received a {} envelope",
                envelope.kind.as_str()
            ));
        }
        Self::from_value(envelope.payload.clone())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StoredIn {
    L1,
    L2,
    /// Sensitive and no sealer: kept only in the L1 ring.
    L1OnlyUnsealed,
}

impl StoredIn {
    pub fn as_str(self) -> &'static str {
        match self {
            StoredIn::L1 => "l1",
            StoredIn::L2 => "l2",
            StoredIn::L1OnlyUnsealed => "l1_only_unsealed",
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ContinuityStats {
    pub l1_entries: usize,
    pub l1_bytes: usize,
    pub l2_entries: usize,
    pub l2_bytes: u64,
}

struct L1Entry {
    key: String,
    envelope: Envelope,
    bytes: usize,
}

pub struct ContinuityCache {
    root: PathBuf,
    l1_cap: usize,
    l2_cap: u64,
    l1: Mutex<VecDeque<L1Entry>>,
    sealer: Option<Arc<dyn Sealer>>,
}

impl ContinuityCache {
    /// The default root: `<project>/.sofuu/state/warm-cache`.
    pub fn default_root() -> PathBuf {
        Path::new(".sofuu").join("state").join("warm-cache")
    }

    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self::with_caps(root, L1_CAP_BYTES, L2_CAP_BYTES)
    }

    pub fn with_caps(root: impl Into<PathBuf>, l1_cap: usize, l2_cap: u64) -> Self {
        Self {
            root: root.into(),
            l1_cap,
            l2_cap,
            l1: Mutex::new(VecDeque::new()),
            sealer: None,
        }
    }

    pub fn set_sealer(&mut self, sealer: Arc<dyn Sealer>) {
        self.sealer = Some(sealer);
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Store an envelope. Returns where it landed. Sensitive envelopes with no
    /// sealer stay in L1 only; they are never written to disk.
    pub fn put(&self, envelope: Envelope) -> Result<StoredIn, String> {
        let bytes = envelope.size_bytes();
        if bytes > self.l1_cap {
            // Too large for the ring: spill (or refuse) immediately.
            return self.spill(&envelope);
        }
        let mut l1 = self.l1.lock().unwrap_or_else(|e| e.into_inner());
        // Replace an existing entry and account the delta.
        if let Some(pos) = l1.iter().position(|e| e.key == envelope.cache_key()) {
            let old = l1.remove(pos).expect("position was found");
            let _ = old;
        }
        l1.push_front(L1Entry {
            key: envelope.cache_key(),
            envelope,
            bytes,
        });
        // Evict the oldest entries until the ring fits, spilling each.
        while l1.iter().map(|e| e.bytes).sum::<usize>() > self.l1_cap {
            let Some(oldest) = l1.pop_back() else {
                break;
            };
            drop(l1);
            let _ = self.spill(&oldest.envelope);
            l1 = self.l1.lock().unwrap_or_else(|e| e.into_inner());
        }
        Ok(StoredIn::L1)
    }

    /// Read an envelope, promoting an L2 hit into L1 and touching the LRU.
    pub fn get(&self, kind: EnvelopeKind, key: &str) -> Option<Envelope> {
        let cache_key = format!("{}:{}", kind.as_str(), key);
        {
            let mut l1 = self.l1.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = l1.iter().position(|e| e.key == cache_key) {
                let entry = l1.remove(pos)?;
                let envelope = entry.envelope.clone();
                l1.push_front(entry);
                return Some(envelope);
            }
        }
        let envelope = self.read_l2(kind, key)?;
        // Best effort: a promotion that does not fit is simply not cached.
        let _ = self.put(envelope.clone());
        Some(envelope)
    }

    pub fn remove(&self, kind: EnvelopeKind, key: &str) {
        let cache_key = format!("{}:{}", kind.as_str(), key);
        let mut l1 = self.l1.lock().unwrap_or_else(|e| e.into_inner());
        l1.retain(|e| e.key != cache_key);
        drop(l1);
        let path = self.l2_path(kind, key);
        let _ = fs::remove_file(path);
    }

    pub fn stats(&self) -> ContinuityStats {
        let l1 = self.l1.lock().unwrap_or_else(|e| e.into_inner());
        let mut stats = ContinuityStats {
            l1_entries: l1.len(),
            l1_bytes: l1.iter().map(|e| e.bytes).sum(),
            ..ContinuityStats::default()
        };
        drop(l1);
        if let Ok(entries) = fs::read_dir(&self.root) {
            for entry in entries.flatten() {
                if let Ok(meta) = entry.metadata() {
                    if meta.is_file() {
                        stats.l2_entries += 1;
                        stats.l2_bytes = stats.l2_bytes.saturating_add(meta.len());
                    }
                }
            }
        }
        stats
    }

    // ── L2 ───────────────────────────────────────────────────────────────

    fn spill(&self, envelope: &Envelope) -> Result<StoredIn, String> {
        if envelope.sensitive && self.sealer.is_none() {
            // Fail closed: no plaintext on disk, no invented encryption.
            return Ok(StoredIn::L1OnlyUnsealed);
        }
        let body = serde_json::to_vec(envelope).map_err(|e| format!("encode envelope: {e}"))?;
        let mut packed = gzip(&body)?;
        let mut flags = 0u8;
        if envelope.sensitive {
            let sealer = self
                .sealer
                .as_ref()
                .ok_or("no sealer for sensitive envelope")?;
            packed = sealer.seal(&packed)?;
            flags |= 1;
        }
        fs::create_dir_all(&self.root)
            .map_err(|e| format!("create {}: {e}", self.root.display()))?;
        restrict_dir(&self.root);
        let target = self.l2_path(envelope.kind, &envelope.key);
        let tmp = target.with_extension("warm.tmp");
        let mut framed = Vec::with_capacity(5 + packed.len());
        framed.extend_from_slice(L2_MAGIC);
        framed.push(flags);
        framed.extend_from_slice(&packed);
        fs::write(&tmp, &framed).map_err(|e| format!("stage {}: {e}", tmp.display()))?;
        if !wal::publish_paths(&tmp, &target) {
            let _ = fs::remove_file(&tmp);
            return Err(format!("publish {} failed", target.display()));
        }
        restrict_file(&target);
        self.enforce_l2_cap();
        Ok(StoredIn::L2)
    }

    fn read_l2(&self, kind: EnvelopeKind, key: &str) -> Option<Envelope> {
        let path = self.l2_path(kind, key);
        let bytes = fs::read(&path).ok()?;
        if bytes.len() < L2_MAGIC.len() + 1 || &bytes[..L2_MAGIC.len()] != L2_MAGIC {
            return None;
        }
        let flags = bytes[L2_MAGIC.len()];
        let payload = &bytes[L2_MAGIC.len() + 1..];
        let mut body = if flags & 1 == 1 {
            let sealer = self.sealer.as_ref()?;
            sealer.open(payload).ok()?
        } else {
            payload.to_vec()
        };
        body = gunzip(&body).ok()?;
        let envelope: Envelope = serde_json::from_slice(&body).ok()?;
        (envelope.kind == kind && envelope.key == key).then_some(envelope)
    }

    fn l2_path(&self, kind: EnvelopeKind, key: &str) -> PathBuf {
        let hash = wal::sha256_hex(key.as_bytes());
        let name = format!("{}-{}.warm", kind.as_str(), &hash[..24]);
        self.root.join(name)
    }

    fn enforce_l2_cap(&self) {
        let Ok(entries) = fs::read_dir(&self.root) else {
            return;
        };
        let mut files: Vec<(u64, PathBuf)> = entries
            .flatten()
            .filter_map(|e| {
                let meta = e.metadata().ok()?;
                meta.is_file().then_some((meta.modified().ok()?, e.path()))
            })
            .map(|(t, p)| {
                (
                    t.duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0),
                    p,
                )
            })
            .collect();
        let mut total: u64 = files
            .iter()
            .filter_map(|(_, p)| fs::metadata(p).ok().map(|m| m.len()))
            .sum();
        if total <= self.l2_cap {
            return;
        }
        files.sort_by_key(|(t, _)| *t);
        for (_, path) in files {
            if total <= self.l2_cap {
                break;
            }
            if let Ok(meta) = fs::metadata(&path) {
                total = total.saturating_sub(meta.len());
                let _ = fs::remove_file(&path);
            }
        }
    }
}

fn gzip(body: &[u8]) -> Result<Vec<u8>, String> {
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::Write;
    let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
    enc.write_all(body).map_err(|e| format!("gzip: {e}"))?;
    enc.finish().map_err(|e| format!("gzip finish: {e}"))
}

fn gunzip(body: &[u8]) -> Result<Vec<u8>, String> {
    use flate2::read::GzDecoder;
    let mut out = Vec::new();
    GzDecoder::new(body)
        .read_to_end(&mut out)
        .map_err(|e| format!("gunzip: {e}"))?;
    Ok(out)
}

fn restrict_dir(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o700));
    }
}

fn restrict_file(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }
}

fn now_ms() -> u64 {
    use std::sync::OnceLock;
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
}

// ── Host-facing warm cache (sofuu.continuity.*) ──────────────────────
//
// The agent host is the long-lived process; a `W_AGENT` child dies with its
// batch. The child streams checkpoints, the host stores them here, and the
// NEXT child receives the bounded context in its launch frame. Because the
// envelopes are sensitive and this build has no audited sealer, they stay in
// the 2 MiB L1 ring and never touch disk (fail closed).

/// One cache per host process. `SOFUU_PROJECT` selects the project the same
/// way `sofuu.observability` does; without it the process cwd is the project.
pub fn host_cache() -> &'static ContinuityCache {
    static CACHE: OnceLock<ContinuityCache> = OnceLock::new();
    CACHE.get_or_init(|| {
        let root = match std::env::var("SOFUU_PROJECT") {
            Ok(project) if !project.trim().is_empty() => {
                Path::new(&project).join(".sofuu/state/warm-cache")
            }
            _ => ContinuityCache::default_root(),
        };
        ContinuityCache::new(root)
    })
}

fn validate_warm_key(key: &str) -> Result<(), String> {
    if key.trim().is_empty() {
        return Err("agent warm key is empty".into());
    }
    if key.len() > AGENT_WARM_MAX_ID {
        return Err(format!(
            "agent warm key is {} bytes (cap {AGENT_WARM_MAX_ID})",
            key.len()
        ));
    }
    if key.chars().any(char::is_control) {
        return Err("agent warm key contains a control character".into());
    }
    Ok(())
}

unsafe fn js_arg_string(
    ctx: *mut JSContext,
    argc: c_int,
    argv: *const JSValueConst,
    index: usize,
) -> Option<String> {
    if (argc as usize) <= index || argv.is_null() {
        return None;
    }
    // SAFETY: the caller's argv has argc entries; index < argc.
    let cs = unsafe { qjs::sofuu_js_to_cstring(ctx, *argv.add(index)) };
    if cs.is_null() {
        return None;
    }
    // SAFETY: cs is a live C string owned by this call.
    let text = unsafe { std::ffi::CStr::from_ptr(cs) }
        .to_string_lossy()
        .into_owned();
    unsafe { qjs::sofuu_js_free_cstring(ctx, cs) };
    Some(text)
}

unsafe fn json_out(ctx: *mut JSContext, value: &serde_json::Value) -> JSValue {
    let text = serde_json::to_string(value).unwrap_or_else(|_| "{}".into());
    let cs = CString::new(text).unwrap_or_default();
    // SAFETY: cs outlives the copy QuickJS makes.
    unsafe { qjs::sofuu_js_new_string(ctx, cs.as_ptr()) }
}

unsafe extern "C" fn js_continuity_put_agent_warm(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    // SAFETY: argv is valid for argc entries.
    let key = unsafe { js_arg_string(ctx, argc, argv, 0) };
    let payload = unsafe { js_arg_string(ctx, argc, argv, 1) };
    let out = match (key, payload) {
        (Some(key), Some(payload)) => (|| {
            validate_warm_key(&key)?;
            let value: serde_json::Value = serde_json::from_str(&payload)
                .map_err(|e| format!("agent warm payload is not JSON: {e}"))?;
            let warm = AgentWarmContext::from_value(value)?;
            let envelope = warm.to_envelope(key, now_ms())?;
            let bytes = envelope.size_bytes();
            let stored = host_cache().put(envelope)?;
            Ok::<serde_json::Value, String>(serde_json::json!({
                "ok": true,
                "stored": stored.as_str(),
                "bytes": bytes,
            }))
        })(),
        _ => Err("putAgentWarm(key, json) requires two string arguments".into()),
    };
    let value = match out {
        Ok(value) => value,
        Err(message) => serde_json::json!({
            "ok": false, "code": "E_AGENT_WARM", "message": message,
        }),
    };
    // SAFETY: ctx is the live caller context.
    unsafe { json_out(ctx, &value) }
}

unsafe extern "C" fn js_continuity_get_agent_warm(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    // SAFETY: argv is valid for argc entries.
    let out = match unsafe { js_arg_string(ctx, argc, argv, 0) } {
        Some(key) if validate_warm_key(&key).is_ok() => match host_cache().get(EnvelopeKind::Agent, &key) {
            Some(envelope) => match AgentWarmContext::from_envelope(&envelope) {
                Ok(warm) => match warm.to_value() {
                    Ok(payload) => serde_json::json!({
                        "ok": true,
                        "payload": payload,
                        "created_ms": envelope.created_ms,
                        "sensitive": envelope.sensitive,
                    }),
                    Err(message) => serde_json::json!({
                        "ok": false, "code": "E_AGENT_WARM", "message": message,
                    }),
                },
                Err(message) => serde_json::json!({
                    "ok": false, "code": "E_AGENT_WARM", "message": message,
                }),
            },
            None => serde_json::json!({"ok": false, "code": "E_AGENT_WARM_MISS"}),
        },
        _ => serde_json::json!({
            "ok": false, "code": "E_AGENT_WARM", "message": "getAgentWarm(key) requires a valid key",
        }),
    };
    // SAFETY: ctx is the live caller context.
    unsafe { json_out(ctx, &out) }
}

unsafe extern "C" fn js_continuity_stats(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let _ = (argc, argv);
    let stats = host_cache().stats();
    let out = serde_json::json!({
        "ok": true,
        "l1_entries": stats.l1_entries,
        "l1_bytes": stats.l1_bytes,
        "l2_entries": stats.l2_entries,
        "l2_bytes": stats.l2_bytes,
    });
    // SAFETY: ctx is the live caller context.
    unsafe { json_out(ctx, &out) }
}

/// Register `sofuu.continuity.*`: the host-side warm cache used by the JS
/// agent driver. Called from `engine_register_builtins` after `sofuu.events`.
pub unsafe fn mod_continuity_register(ctx: *mut JSContext) {
    // SAFETY: ctx is live for the whole call; the qjs C API owns the values.
    unsafe {
        let global = qjs::sofuu_js_get_global_object(ctx);
        let mut sofuu_obj = qjs::sofuu_js_get_property_str(ctx, global, c"sofuu".as_ptr());
        if qjs::is_undefined(sofuu_obj) {
            sofuu_obj = qjs::sofuu_js_new_object(ctx);
            qjs::sofuu_js_set_property_str(
                ctx,
                global,
                c"sofuu".as_ptr(),
                qjs::sofuu_js_dup_value(ctx, sofuu_obj),
            );
        }
        let obj = qjs::sofuu_js_new_object(ctx);
        let funcs: [(
            &std::ffi::CStr,
            unsafe extern "C" fn(*mut JSContext, JSValueConst, c_int, *const JSValueConst) -> JSValue,
        ); 3] = [
            (c"putAgentWarm", js_continuity_put_agent_warm),
            (c"getAgentWarm", js_continuity_get_agent_warm),
            (c"stats", js_continuity_stats),
        ];
        for (name, f) in funcs {
            qjs::sofuu_js_set_property_str(
                ctx,
                obj,
                name.as_ptr(),
                qjs::sofuu_js_new_cfunction(ctx, f, name.as_ptr(), 1),
            );
        }
        qjs::sofuu_js_set_property_str(ctx, sofuu_obj, c"continuity".as_ptr(), obj);
        qjs::sofuu_js_free_value(ctx, sofuu_obj);
        qjs::sofuu_js_free_value(ctx, global);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    struct XorSealer(u8);

    impl Sealer for XorSealer {
        fn seal(&self, plain: &[u8]) -> Result<Vec<u8>, String> {
            Ok(plain.iter().map(|b| b ^ self.0).collect())
        }
        fn open(&self, sealed: &[u8]) -> Result<Vec<u8>, String> {
            Ok(sealed.iter().map(|b| b ^ self.0).collect())
        }
    }

    fn temp_root(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "sofuu-continuity-{}-{}-{}",
            tag,
            std::process::id(),
            now_ms()
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn l1_ring_keeps_the_most_recent_and_respects_its_cap() {
        let root = temp_root("l1");
        let cache = ContinuityCache::with_caps(&root, 8 * 1024, 32 * MIB);
        for i in 0..20 {
            cache
                .put(Envelope::new(
                    EnvelopeKind::Mcp,
                    format!("server-{i}"),
                    1,
                    false,
                    serde_json::json!({ "n": i, "pad": "x".repeat(400) }),
                ))
                .unwrap();
        }
        let stats = cache.stats();
        assert!(stats.l1_bytes <= 8 * 1024, "L1 cap enforced");
        assert!(stats.l1_entries < 20, "old entries evicted");
        // The newest is present; the oldest was evicted (and spilled to L2).
        assert!(cache.get(EnvelopeKind::Mcp, "server-19").is_some());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn l2_round_trips_after_l1_eviction_and_stays_compressed() {
        let root = temp_root("l2");
        let cache = ContinuityCache::with_caps(&root, 256, 32 * MIB);
        let envelope = Envelope::new(
            EnvelopeKind::Ui,
            "app.js",
            7,
            false,
            serde_json::json!({ "scroll": [12, 40], "route": "/settings" }),
        );
        assert_eq!(cache.put(envelope).unwrap(), StoredIn::L1);
        // Force the L1 entry out by inserting another envelope.
        cache
            .put(Envelope::new(
                EnvelopeKind::Ui,
                "other.js",
                1,
                false,
                serde_json::json!({ "x": "y".repeat(500) }),
            ))
            .unwrap();
        let hit = cache.get(EnvelopeKind::Ui, "app.js").expect("L2 hit");
        assert_eq!(hit.epoch, 7);
        assert_eq!(hit.payload["route"], "/settings");
        let stats = cache.stats();
        assert!(stats.l2_entries >= 1);
        assert!(stats.l2_bytes > 0);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn sensitive_envelopes_never_hit_disk_without_a_sealer() {
        let root = temp_root("seal");
        let cache = ContinuityCache::with_caps(&root, 1024, 32 * MIB);
        let envelope = Envelope::new(
            EnvelopeKind::Brain,
            "brain.qtsq",
            3,
            true,
            serde_json::json!({ "snippets": ["private fact"], "pad": "x".repeat(4000) }),
        );
        // Too large for L1 -> spill path must refuse.
        assert_eq!(
            cache.put(envelope.clone()).unwrap(),
            StoredIn::L1OnlyUnsealed
        );
        // A normal-sized sensitive envelope stays in L1.
        let small = Envelope::new(
            EnvelopeKind::Brain,
            "small.qtsq",
            3,
            true,
            serde_json::json!({ "n": 1 }),
        );
        assert_eq!(cache.put(small).unwrap(), StoredIn::L1);
        assert!(cache.get(EnvelopeKind::Brain, "small.qtsq").is_some());
        // Nothing sensitive on disk.
        if let Ok(entries) = fs::read_dir(&root) {
            for entry in entries.flatten() {
                let body = fs::read(entry.path()).unwrap();
                assert!(
                    !body.windows(13).any(|w| w == b"private fact\""),
                    "plaintext sensitive payload escaped to disk"
                );
            }
        }
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn a_configured_sealer_wraps_sensitive_l2_bytes() {
        let root = temp_root("sealer");
        let mut cache = ContinuityCache::with_caps(&root, 64, 32 * MIB);
        cache.set_sealer(Arc::new(XorSealer(0xA5)));
        let envelope = Envelope::new(
            EnvelopeKind::Brain,
            "brain.qtsq",
            9,
            true,
            serde_json::json!({ "snippets": ["very secret"] }),
        );
        // Larger than the 64-byte L1 cap -> spilled to L2 through the sealer.
        assert_eq!(cache.put(envelope).unwrap(), StoredIn::L2);
        let hit = cache
            .get(EnvelopeKind::Brain, "brain.qtsq")
            .expect("sealed L2 hit");
        assert_eq!(hit.payload["snippets"][0], "very secret");
        // The bytes on disk are not the plaintext JSON.
        let entries: Vec<_> = fs::read_dir(&root).unwrap().flatten().collect();
        assert_eq!(entries.len(), 1);
        let disk = fs::read(entries[0].path()).unwrap();
        assert!(!disk.windows(11).any(|w| w == b"very secret"));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn lru_touch_keeps_a_hot_entry_over_a_newer_cold_one() {
        let root = temp_root("lru");
        let cache = ContinuityCache::with_caps(&root, 600, 32 * MIB);
        let small = |k: &str| {
            Envelope::new(
                EnvelopeKind::Agent,
                k,
                1,
                false,
                serde_json::json!({ "pad": "q".repeat(150) }),
            )
        };
        cache.put(small("hot")).unwrap();
        cache.put(small("cold")).unwrap();
        // Touch "hot" so it is promoted, then add a third entry; "cold"
        // should be the one evicted.
        assert!(cache.get(EnvelopeKind::Agent, "hot").is_some());
        cache.put(small("newer")).unwrap();
        assert!(
            cache.get(EnvelopeKind::Agent, "hot").is_some(),
            "hot survived"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn ui_warm_context_round_trips_and_is_always_sensitive() {
        let mut ctx = UiWarmContext::new(serde_json::json!({
            "root": { "type": "view", "children": [] },
            "revision": 9
        }));
        ctx.route = "/settings/profile".into();
        ctx.tab = "security".into();
        ctx.scroll.insert("settings.list".into(), [0.0, 480.0]);
        ctx.focus = Some(UiFocus {
            node_id: "input.email".into(),
            start: 3,
            end: 7,
        });
        ctx.form_drafts
            .insert("input.email".into(), "user@example.com".into());
        ctx.touch_asset("asset://logo.png");
        ctx.touch_asset("asset://avatar.png");

        let envelope = ctx.to_envelope("app.js:abc", 42).expect("envelope");
        assert!(envelope.sensitive, "UI drafts/selection must stay sealed");
        assert_eq!(envelope.kind, EnvelopeKind::Ui);
        assert_eq!(envelope.epoch, 42);

        let back = UiWarmContext::from_envelope(&envelope).expect("adopt");
        assert_eq!(back, ctx);
        assert_eq!(back.scroll["settings.list"], [0.0, 480.0]);
        assert_eq!(back.focus.as_ref().unwrap().end, 7);
    }

    #[test]
    fn ui_warm_asset_lru_dedupes_and_caps_at_32() {
        let mut ctx = UiWarmContext::default();
        for i in 0..40 {
            ctx.touch_asset(format!("asset://{i}.png"));
        }
        assert_eq!(ctx.image_lru.len(), UI_WARM_ASSET_LRU);
        assert_eq!(ctx.image_lru.front().unwrap(), "asset://8.png");
        assert_eq!(ctx.image_lru.back().unwrap(), "asset://39.png");

        ctx.touch_asset("asset://20.png");
        assert_eq!(ctx.image_lru.back().unwrap(), "asset://20.png");
        assert_eq!(ctx.image_lru.len(), UI_WARM_ASSET_LRU);
        assert_eq!(
            ctx.image_lru.iter().filter(|u| *u == "asset://20.png").count(),
            1,
            "a touched asset is moved, not duplicated"
        );
    }

    #[test]
    fn ui_warm_context_fails_closed_on_bad_payloads() {
        let foreign = Envelope::new(
            EnvelopeKind::Brain,
            "brain.qtsq",
            1,
            false,
            serde_json::json!({ "scene_ir": {} }),
        );
        assert!(UiWarmContext::from_envelope(&foreign).is_err());

        let mut reversed = UiWarmContext::default();
        reversed.focus = Some(UiFocus {
            node_id: "n".into(),
            start: 9,
            end: 2,
        });
        assert!(reversed.to_envelope("app", 1).is_err());

        let mut big = UiWarmContext::default();
        big.form_drafts.insert("n".into(), "x".repeat(UI_MAX_DRAFT_BYTES + 1));
        assert!(big.to_envelope("app", 1).is_err());

        let mut non_finite = UiWarmContext::default();
        non_finite.scroll.insert("n".into(), [f32::NAN, 0.0]);
        assert!(non_finite.to_envelope("app", 1).is_err());
    }

    fn agent_warm() -> AgentWarmContext {
        AgentWarmContext {
            sid: "run_abc".into(),
            run_id: "run_abc".into(),
            agent: "worker_probe".into(),
            task: "inspect the repository".into(),
            step: 4,
            messages: vec![
                serde_json::json!({"role": "user", "content": "inspect the repository"}),
                serde_json::json!({"role": "assistant", "content": "done"}),
            ],
            tool_ledger: vec![
                AgentToolRecord {
                    call_id: "call_1".into(),
                    name: "read_file".into(),
                    state: "completed".into(),
                },
                AgentToolRecord {
                    call_id: "call_2".into(),
                    name: "shell".into(),
                    state: "started".into(),
                },
            ],
            cwd: "/tmp/project".into(),
            model: "mock-1".into(),
            provider: "custom".into(),
            profile: "coding".into(),
            permissions: serde_json::json!({"approve": "sensitive", "shell": "readonly"}),
            tokens: serde_json::json!({"prompt": 120, "completion": 30}),
        }
    }

    #[test]
    fn agent_warm_context_round_trips_and_is_sensitive() {
        let ctx = agent_warm();
        let envelope = ctx.to_envelope("thread-1/worker_probe", 5).expect("envelope");
        assert_eq!(envelope.kind, EnvelopeKind::Agent);
        assert!(envelope.sensitive, "a checkpoint transcript is always sensitive");
        assert!(envelope.size_bytes() <= AGENT_WARM_MAX_BYTES);

        let back = AgentWarmContext::from_envelope(&envelope).expect("adopt");
        assert_eq!(back, ctx);
        assert_eq!(back.tool_ledger[0].state, "completed");
        assert_eq!(back.tool_ledger[1].state, "started");

        let root = temp_root("agent-warm");
        let cache = ContinuityCache::with_caps(&root, 2 * MIB as usize, 32 * MIB);
        assert_eq!(cache.put(envelope).unwrap(), StoredIn::L1);
        let hit = cache
            .get(EnvelopeKind::Agent, "thread-1/worker_probe")
            .expect("L1 hit");
        assert_eq!(AgentWarmContext::from_envelope(&hit).unwrap(), ctx);
        assert_eq!(cache.stats().l2_entries, 0, "sensitive context never hits disk");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn agent_warm_context_fails_closed_on_bad_payloads() {
        let foreign = Envelope::new(
            EnvelopeKind::Ui,
            "app",
            1,
            true,
            serde_json::json!({"sid": "s"}),
        );
        assert!(AgentWarmContext::from_envelope(&foreign).is_err());

        let mut no_sid = agent_warm();
        no_sid.sid.clear();
        assert!(no_sid.validate().is_err());

        let mut no_messages = agent_warm();
        no_messages.messages.clear();
        assert!(no_messages.validate().is_ok(), "a plain answer has no tool transcript");

        let mut many = agent_warm();
        many.messages = (0..=AGENT_WARM_MAX_MESSAGES)
            .map(|i| serde_json::json!({"role": "user", "content": i.to_string()}))
            .collect();
        assert!(many.validate().is_err());

        let mut huge = agent_warm();
        huge.messages = vec![serde_json::json!({
            "role": "tool",
            "content": "x".repeat(AGENT_WARM_MAX_MESSAGE_BYTES + 1),
        })];
        assert!(huge.validate().is_err());

        let mut total = agent_warm();
        total.messages = (0..5)
            .map(|_| serde_json::json!({"role": "tool", "content": "y".repeat(60 * 1024)}))
            .collect();
        assert!(total.validate().is_err(), "each message fits, the envelope does not");

        let mut bad_state = agent_warm();
        bad_state.tool_ledger[0].state = "maybe".into();
        assert!(bad_state.validate().is_err());

        let mut no_agent = agent_warm();
        no_agent.agent.clear();
        assert!(no_agent.validate().is_err());

        let mut control_key = agent_warm();
        control_key.sid = "a\u{0000}b".into();
        assert!(control_key.validate().is_ok(), "the payload validator is not a key check");
    }

    #[test]
    fn agent_warm_keys_are_bounded_and_printable() {
        assert!(validate_warm_key("thread-1/worker").is_ok());
        assert!(validate_warm_key("").is_err());
        assert!(validate_warm_key("bad\nkey").is_err());
        assert!(validate_warm_key(&"k".repeat(AGENT_WARM_MAX_ID + 1)).is_err());
    }
}
