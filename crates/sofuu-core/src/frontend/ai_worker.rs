// crates/sofuu-core/src/frontend/ai_worker.rs
//
// A supervised, single-threaded AI worker for the dev server. The worker
// owns a SofuuRuntime (QuickJS) and calls the normal `sofuu.ai.stream` /
// `sofuu.ai.complete` APIs, so local GGUFs and configured providers use the
// exact same bridge as the CLI. One worker per server; requests are queued.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::Value;

#[derive(Debug, Clone)]
pub struct AiError {
    pub code: String,
    pub message: String,
}

impl AiError {
    pub fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self { code: code.into(), message: message.into() }
    }
}

impl fmt::Display for AiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for AiError {}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    Delta(String),
    Done { usage: Option<Value> },
}

enum Job {
    Stream { messages: Vec<Value>, schema: Option<Value>, tx: Sender<Result<StreamEvent, AiError>> },
    Complete { messages: Vec<Value>, tx: Sender<Result<String, AiError>> },
    Shutdown,
}

#[derive(Clone, Debug, PartialEq)]
struct ModelSpec {
    provider: String,
    model: String,
    base_url: Option<String>,
    api_key: Option<String>,
}

impl ModelSpec {
    fn new(provider: impl Into<String>, model: impl Into<String>) -> Self {
        Self { provider: provider.into(), model: model.into(), base_url: None, api_key: None }
    }
}

fn env_nonempty(name: &str) -> Option<String> {
    std::env::var(name).ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
}

/// Per-agent `models.json` shape. Looser than model_config::AgentModelsFile
/// (every field defaults) so a hand-written project config that only names a
/// provider/model is accepted, and camelCase endpoint keys are tolerated.
#[derive(Debug, Default, Deserialize)]
struct ModelsFileLoose {
    #[serde(default)]
    active: String,
    #[serde(default)]
    providers: std::collections::BTreeMap<String, ProfileLoose>,
}

#[derive(Debug, Default, Deserialize)]
struct ProfileLoose {
    #[serde(default)]
    provider: String,
    #[serde(default)]
    model: String,
    #[serde(default, alias = "baseUrl")]
    base_url: Option<String>,
    #[serde(default, alias = "apiKey")]
    api_key: Option<String>,
}

fn clean_opt(v: Option<String>) -> Option<String> {
    v.map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

/// Resolve an explicit `--model` path first, then provider keys from the
/// environment (the same OPENAI_API_KEY / ANTHROPIC_API_KEY the runtime uses),
/// then project `sofuu.web.json` `ai`, then project/user `models.json`.
fn resolve_spec(model_path: Option<&Path>, project_root: &Path) -> Option<ModelSpec> {
    let home = std::env::var_os("HOME").filter(|h| !h.is_empty()).map(PathBuf::from);
    resolve_spec_in(model_path, project_root, home.as_deref(), &env_nonempty)
}

fn resolve_spec_in(
    model_path: Option<&Path>,
    project_root: &Path,
    home: Option<&Path>,
    env: &dyn Fn(&str) -> Option<String>,
) -> Option<ModelSpec> {
    if let Some(p) = model_path {
        if p.is_file() {
            let abs = p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
            return Some(ModelSpec::new("local", abs.to_string_lossy().into_owned()));
        }
    }
    if let Some(spec) = resolve_from_env(env) {
        return Some(spec);
    }
    if let Some(spec) = resolve_from_web_config(project_root, home) {
        return Some(spec);
    }
    resolve_from_models_json(project_root, home, env)
}

fn resolve_from_env(env: &dyn Fn(&str) -> Option<String>) -> Option<ModelSpec> {
    let dev_model = clean_opt(env("SOFUU_DEV_MODEL")).or_else(|| clean_opt(env("SOFUU_MODEL")));
    if clean_opt(env("ANTHROPIC_API_KEY")).is_some() {
        if let Some(model) = dev_model.clone().or_else(|| clean_opt(env("ANTHROPIC_MODEL"))) {
            return Some(ModelSpec::new("anthropic", model));
        }
    }
    if clean_opt(env("OPENAI_API_KEY")).is_some() {
        let model = dev_model.or_else(|| clean_opt(env("OPENAI_MODEL"))).unwrap_or_else(|| "gpt-4o-mini".into());
        return Some(ModelSpec::new("openai", model));
    }
    None
}

fn json_string(obj: &Value, keys: &[&str]) -> Option<String> {
    for k in keys {
        if let Some(s) = obj.get(*k).and_then(|v| v.as_str()) {
            let t = s.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
    }
    None
}

/// Resolve the local model path (relative to the project root) and default the
/// provider to `local` when the path exists on disk.
fn finalize_spec(mut spec: ModelSpec, project_root: &Path, home: Option<&Path>) -> ModelSpec {
    let model = spec.model.trim().to_string();
    let mut candidate: Option<PathBuf> = None;
    if let Some(rest) = model.strip_prefix("~/") {
        if let Some(h) = home {
            candidate = Some(h.join(rest));
        }
    } else if Path::new(&model).is_absolute() {
        candidate = Some(PathBuf::from(&model));
    } else if model.starts_with('.') || model.contains('/') || model.ends_with(".gguf") {
        candidate = Some(project_root.join(&model));
    } else if project_root.join(&model).is_file() {
        candidate = Some(project_root.join(&model));
    }
    if let Some(c) = candidate {
        if c.is_file() {
            let abs = c.canonicalize().unwrap_or(c);
            spec.model = abs.to_string_lossy().into_owned();
            if spec.provider.is_empty() {
                spec.provider = "local".into();
            }
        }
    }
    spec
}

fn strip_json_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let b = src.as_bytes();
    let mut i = 0;
    let mut in_str = false;
    while i < b.len() {
        if in_str {
            let ch = src[i..].chars().next().unwrap();
            out.push(ch);
            if ch == '\\' {
                i += ch.len_utf8();
                if i < b.len() {
                    let next = src[i..].chars().next().unwrap();
                    out.push(next);
                    i += next.len_utf8();
                }
                continue;
            }
            if ch == '"' {
                in_str = false;
            }
            i += ch.len_utf8();
            continue;
        }
        if b[i] == b'"' {
            in_str = true;
            out.push('"');
            i += 1;
        } else if i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'/' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
        } else if i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'*' {
            i += 2;
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                if b[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            if i + 1 < b.len() {
                i += 2;
            }
        } else {
            let ch = src[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// `sofuu.web.json` `ai: { provider, model, baseUrl }` (project-local).
fn resolve_from_web_config(project_root: &Path, home: Option<&Path>) -> Option<ModelSpec> {
    let src = std::fs::read_to_string(project_root.join("sofuu.web.json")).ok()?;
    let v: Value = serde_json::from_str(&strip_json_comments(&src)).ok()?;
    let ai = v.get("ai")?;
    if !ai.is_object() {
        return None;
    }
    let model = json_string(ai, &["model"])?;
    let provider = json_string(ai, &["provider"]).unwrap_or_default();
    let base_url = json_string(ai, &["baseUrl", "base_url"]);
    let api_key = json_string(ai, &["apiKey", "api_key"]);
    let spec = ModelSpec { provider, model, base_url, api_key };
    Some(finalize_spec(spec, project_root, home))
}

fn models_json_candidates(project_root: &Path, home: Option<&Path>, env: &dyn Fn(&str) -> Option<String>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(p) = clean_opt(env("SOFUU_MODELS_CONFIG")) {
        out.push(PathBuf::from(p));
        return out;
    }
    out.push(project_root.join("models.json"));
    out.push(project_root.join(".sofuu").join("models.json"));
    out.push(project_root.join("sofuu.models.json"));
    if let Some(h) = home {
        out.push(h.join(".sofuu").join("models.json"));
        out.push(h.join("models.json"));
    }
    out
}

fn resolve_from_models_json(project_root: &Path, home: Option<&Path>, env: &dyn Fn(&str) -> Option<String>) -> Option<ModelSpec> {
    for path in models_json_candidates(project_root, home, env) {
        if !path.is_file() {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(&path) else { continue };
        let Ok(file) = serde_json::from_str::<ModelsFileLoose>(&raw) else { continue };
        if let Some(spec) = spec_from_models_file(&file, project_root, home) {
            return Some(spec);
        }
    }
    None
}

fn spec_from_models_file(file: &ModelsFileLoose, project_root: &Path, home: Option<&Path>) -> Option<ModelSpec> {
    let active = file.active.trim();
    let profile = if !active.is_empty() {
        file.providers
            .get(active)
            .or_else(|| if file.providers.len() == 1 { file.providers.values().next() } else { None })
    } else {
        file.providers.values().next()
    }?;
    let model = clean_opt(Some(profile.model.clone()))?;
    let provider = clean_opt(Some(profile.provider.clone())).unwrap_or_default();
    let spec = ModelSpec {
        provider,
        model,
        base_url: clean_opt(profile.base_url.clone()),
        api_key: clean_opt(profile.api_key.clone()),
    };
    Some(finalize_spec(spec, project_root, home))
}

/// True when a real (non-mock) AI backend is available. No provider keys and
/// no usable --model path means the dev server must fail closed (503).
pub fn ai_configured(model_path: Option<&Path>, project_root: &Path) -> bool {
    resolve_spec(model_path, project_root).is_some()
}

fn no_model_error() -> AiError {
    AiError::new(
        "E_DEV_NO_MODEL",
        "No AI model or provider is configured. Pass --model <path>, configure a provider via models.json, sofuu.web.json ai, or provider API-key env, or pass --mock for a labelled mock stream.",
    )
}

pub struct AiWorker {
    tx: Sender<Job>,
    handle: Option<JoinHandle<()>>,
}

impl AiWorker {
    /// Start the worker thread and wait until its QuickJS runtime is ready.
    pub fn spawn(model_path: Option<&Path>, project_root: &Path) -> Result<Self, AiError> {
        let spec = resolve_spec(model_path, project_root).ok_or_else(no_model_error)?;
        let (tx, rx) = mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(), AiError>>();
        let handle = thread::Builder::new()
            .name("sofuu-ai-worker".into())
            .spawn(move || {
                let rt = match sofuu_ffi::SofuuRuntime::init() {
                    Some(rt) => rt,
                    None => {
                        let _ = ready_tx.send(Err(AiError::new("E_DEV_AI_INIT", "failed to initialize the QuickJS AI runtime")));
                        return;
                    }
                };
                let _ = ready_tx.send(Ok(()));
                worker_loop(rt, spec, rx);
            })
            .map_err(|e| AiError::new("E_DEV_AI_INIT", format!("could not spawn AI worker: {e}")))?;
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self { tx, handle: Some(handle) }),
            Ok(Err(e)) => { let _ = handle.join(); Err(e) }
            Err(_) => { let _ = handle.join(); Err(AiError::new("E_DEV_AI_INIT", "AI worker exited before becoming ready")) }
        }
    }

    /// Queue a streaming chat request. Deltas arrive on the returned channel;
    /// a final Done event ends the stream.
    pub fn chat_stream(&self, messages: &[Value]) -> Receiver<Result<StreamEvent, AiError>> {
        self.chat_stream_for(messages, None)
    }

    /// Queue a streaming chat request whose final text must be a JSON value
    /// satisfying `schema`. The worker turns on the runtime's JSON response
    /// mode and validates the accumulated result before emitting Done; a bad
    /// result arrives as an `E_DEV_AI_SCHEMA` error instead.
    pub fn chat_stream_object(&self, messages: &[Value], schema: Value) -> Receiver<Result<StreamEvent, AiError>> {
        self.chat_stream_for(messages, Some(schema))
    }

    fn chat_stream_for(&self, messages: &[Value], schema: Option<Value>) -> Receiver<Result<StreamEvent, AiError>> {
        let (tx, rx) = mpsc::channel();
        if self.tx.send(Job::Stream { messages: messages.to_vec(), schema, tx: tx.clone() }).is_err() {
            let _ = tx.send(Err(AiError::new("E_DEV_AI_GONE", "AI worker is not running")));
        }
        rx
    }

    /// Queue a non-streaming completion request and wait for its result.
    pub fn complete(&self, messages: &[Value]) -> Result<String, AiError> {
        let (tx, rx) = mpsc::channel();
        if self.tx.send(Job::Complete { messages: messages.to_vec(), tx }).is_err() {
            return Err(AiError::new("E_DEV_AI_GONE", "AI worker is not running"));
        }
        match rx.recv_timeout(Duration::from_secs(180)) {
            Ok(r) => r,
            Err(_) => Err(AiError::new("E_DEV_AI_TIMEOUT", "AI completion timed out")),
        }
    }

    /// Ask the worker to stop. Idempotent; Drop also calls this.
    pub fn shutdown(&mut self) {
        let _ = self.tx.send(Job::Shutdown);
        if let Some(h) = self.handle.take() { let _ = h.join(); }
    }
}

impl Drop for AiWorker {
    fn drop(&mut self) {
        let _ = self.tx.send(Job::Shutdown);
        if let Some(h) = self.handle.take() { let _ = h.join(); }
    }
}

fn worker_loop(rt: sofuu_ffi::SofuuRuntime, spec: ModelSpec, rx: Receiver<Job>) {
    while let Ok(job) = rx.recv() {
        match job {
            Job::Shutdown => break,
            Job::Stream { messages, schema, tx } => run_stream(&rt, &spec, &messages, schema.as_ref(), &tx),
            Job::Complete { messages, tx } => {
                let result = run_complete(&rt, &spec, &messages);
                let _ = tx.send(result);
            }
        }
    }
}

fn js_request_payload(spec: &ModelSpec, messages: &[Value], json_mode: bool) -> String {
    // Omit blank fields: an empty `provider` string would be treated as an
    // explicit unknown provider (Custom) instead of the provider default.
    let mut obj = serde_json::Map::new();
    obj.insert("messages".into(), Value::Array(messages.to_vec()));
    if !spec.model.is_empty() {
        obj.insert("model".into(), Value::String(spec.model.clone()));
    }
    if !spec.provider.is_empty() {
        obj.insert("provider".into(), Value::String(spec.provider.clone()));
    }
    if let Some(b) = spec.base_url.as_deref().filter(|s| !s.is_empty()) {
        obj.insert("baseUrl".into(), Value::String(b.to_string()));
    }
    if let Some(k) = spec.api_key.as_deref().filter(|s| !s.is_empty()) {
        obj.insert("apiKey".into(), Value::String(k.to_string()));
    }
    if json_mode {
        obj.insert("responseFormat".into(), Value::String("json".into()));
    }
    Value::Object(obj).to_string()
}

fn stream_script(spec: &ModelSpec, messages: &[Value], json_mode: bool) -> String {
    let request = js_request_payload(spec, messages, json_mode);
    format!(concat!(
        "globalThis.__sofuu_dev_ai = {{ done: false, chunks: [], error: '' }};\n",
        "(async function() {{\n",
        "  try {{\n",
        "    const __stream = sofuu.ai.stream({request});\n",
        "    for await (const __c of __stream) {{\n",
        "      if (__c && typeof __c.text === 'string' && __c.text.length) globalThis.__sofuu_dev_ai.chunks.push(__c.text);\n",
        "    }}\n",
        "  }} catch (e) {{ globalThis.__sofuu_dev_ai.error = String((e && e.message) || e); }}\n",
        "  finally {{ globalThis.__sofuu_dev_ai.done = true; }}\n",
        "}})();\n"
    ), request = request)
}

fn complete_script(spec: &ModelSpec, messages: &[Value]) -> String {
    let request = js_request_payload(spec, messages, false);
    format!(concat!(
        "globalThis.__sofuu_dev_ai = {{ done: false, result: '', error: '' }};\n",
        "(async function() {{\n",
        "  try {{\n",
        "    const __r = await sofuu.ai.complete({request});\n",
        "    globalThis.__sofuu_dev_ai.result = (__r && typeof __r === 'object' && typeof __r.text === 'string') ? __r.text : String((__r && __r.text) || __r || '');\n",
        "  }} catch (e) {{ globalThis.__sofuu_dev_ai.error = String((e && e.message) || e); }}\n",
        "  finally {{ globalThis.__sofuu_dev_ai.done = true; }}\n",
        "}})();\n"
    ), request = request)
}

fn pump_until_done(rt: &sofuu_ffi::SofuuRuntime, deadline: Instant) -> bool {
    loop {
        rt.run_jobs();
        if rt.eval_string_value("globalThis.__sofuu_dev_ai && globalThis.__sofuu_dev_ai.done ? 'true' : 'false'").as_deref() == Some("true") {
            return true;
        }
        if Instant::now() >= deadline { return false; }
        thread::sleep(Duration::from_millis(15));
    }
}

fn take_chunks(rt: &sofuu_ffi::SofuuRuntime) -> Vec<String> {
    match rt.eval_string_value("JSON.stringify(globalThis.__sofuu_dev_ai.chunks.splice(0))") {
        Some(s) => serde_json::from_str::<Vec<String>>(&s).unwrap_or_default(),
        None => Vec::new(),
    }
}

fn take_error(rt: &sofuu_ffi::SofuuRuntime) -> Option<String> {
    rt.eval_string_value("String(globalThis.__sofuu_dev_ai.error || '')")
        .filter(|s| !s.is_empty())
}

fn run_stream(
    rt: &sofuu_ffi::SofuuRuntime,
    spec: &ModelSpec,
    messages: &[Value],
    schema: Option<&Value>,
    tx: &Sender<Result<StreamEvent, AiError>>,
) {
    let script = stream_script(spec, messages, schema.is_some());
    if rt.eval_string(&script, "<dev-ai-stream>") != 0 {
        let _ = tx.send(Err(AiError::new("E_DEV_AI_START", "failed to start the AI stream")));
        return;
    }
    let deadline = Instant::now() + Duration::from_secs(600);
    let mut accumulated = String::new();
    loop {
        let done = pump_until_done(rt, deadline);
        for chunk in take_chunks(rt) {
            if schema.is_some() {
                accumulated.push_str(&chunk);
            }
            if tx.send(Ok(StreamEvent::Delta(chunk))).is_err() { return; }
        }
        if done { break; }
        if rt.eval_string_value("globalThis.__sofuu_dev_ai.done ? 'true' : 'false'").as_deref() == Some("true") { break; }
    }
    if let Some(err) = take_error(rt) {
        let _ = tx.send(Err(AiError::new("E_DEV_AI_ERROR", err)));
        return;
    }
    if let Some(schema) = schema {
        if let Err(message) = validate_streamed_json(&accumulated, schema) {
            let _ = tx.send(Err(AiError::new("E_DEV_AI_SCHEMA", message)));
            return;
        }
    }
    let _ = tx.send(Ok(StreamEvent::Done { usage: None }));
}

/// Validate the accumulated structured-output text. The schema subset matches
/// the client-side `__sofuuValidateSchema` in `ui_ext.js`: type, properties,
/// required, items, enum, anyOf and the common string/number/array bounds.
pub fn validate_json_schema(value: &Value, schema: &Value) -> Result<(), String> {
    validate_schema_at(value, schema, "$")
}

fn schema_fail(path: &str, message: &str) -> Result<(), String> {
    Err(format!("{}: {}", path, message))
}

fn validate_streamed_json(text: &str, schema: &Value) -> Result<(), String> {
    let trimmed = text.trim();
    let value: Value = serde_json::from_str(trimmed)
        .map_err(|e| format!("AI response is not valid JSON: {}", e))?;
    validate_json_schema(&value, schema)
}

fn validate_schema_at(value: &Value, schema: &Value, path: &str) -> Result<(), String> {
    if schema.is_null() {
        return Ok(());
    }
    if let Some(allowed) = schema.as_array() {
        return if allowed.iter().any(|candidate| candidate == value) {
            Ok(())
        } else {
            schema_fail(path, "value is not one of the allowed values")
        };
    }
    if let Some(allowed) = schema.as_bool() {
        return if allowed { Ok(()) } else { schema_fail(path, "schema is false") };
    }
    let Some(object) = schema.as_object() else { return Ok(()); };
    if let Some(options) = object.get("enum").and_then(Value::as_array) {
        if !options.iter().any(|candidate| candidate == value) {
            return schema_fail(path, "value is not one of the allowed values");
        }
    }
    let ty = object.get("type").and_then(Value::as_str);
    if ty == Some("object") || object.contains_key("properties") {
        let Some(map) = value.as_object() else { return schema_fail(path, "expected object"); };
        if let Some(required) = object.get("required").and_then(Value::as_array) {
            for field in required {
                if let Some(name) = field.as_str() {
                    if !map.contains_key(name) {
                        return schema_fail(&format!("{}.{}", path, name), "is required");
                    }
                }
            }
        }
        if let Some(properties) = object.get("properties").and_then(Value::as_object) {
            for (name, sub_schema) in properties {
                if let Some(sub_value) = map.get(name) {
                    validate_schema_at(sub_value, sub_schema, &format!("{}.{}", path, name))?;
                }
            }
        }
        return Ok(());
    }
    if ty == Some("array") || object.contains_key("items") {
        let Some(items) = value.as_array() else { return schema_fail(path, "expected array"); };
        if let Some(min_items) = object.get("minItems").and_then(Value::as_f64) {
            if (items.len() as f64) < min_items {
                return schema_fail(path, "array is too short");
            }
        }
        if let Some(item_schema) = object.get("items") {
            for (index, item) in items.iter().enumerate() {
                validate_schema_at(item, item_schema, &format!("{}[{}]", path, index))?;
            }
        }
        return Ok(());
    }
    if ty == Some("string") {
        let Some(text) = value.as_str() else { return schema_fail(path, "expected string"); };
        let len = text.chars().count() as f64;
        if let Some(min_len) = object.get("minLength").and_then(Value::as_f64) {
            if len < min_len { return schema_fail(path, "string is too short"); }
        }
        if let Some(max_len) = object.get("maxLength").and_then(Value::as_f64) {
            if len > max_len { return schema_fail(path, "string is too long"); }
        }
        return Ok(());
    }
    if ty == Some("number") || ty == Some("integer") {
        let Some(number) = value.as_f64() else { return schema_fail(path, "expected number"); };
        if !number.is_finite() { return schema_fail(path, "expected number"); }
        if ty == Some("integer") && number.fract() != 0.0 {
            return schema_fail(path, "expected integer");
        }
        if let Some(min) = object.get("minimum").and_then(Value::as_f64) {
            if number < min { return schema_fail(path, "number is too small"); }
        }
        if let Some(max) = object.get("maximum").and_then(Value::as_f64) {
            if number > max { return schema_fail(path, "number is too large"); }
        }
        return Ok(());
    }
    if ty == Some("boolean") {
        return if value.is_boolean() { Ok(()) } else { schema_fail(path, "expected boolean") };
    }
    if ty == Some("null") {
        return if value.is_null() { Ok(()) } else { schema_fail(path, "expected null") };
    }
    if let Some(options) = object.get("anyOf").and_then(Value::as_array) {
        for option in options {
            if validate_schema_at(value, option, path).is_ok() {
                return Ok(());
            }
        }
        return schema_fail(path, "does not match any allowed schema");
    }
    Ok(())
}

fn run_complete(rt: &sofuu_ffi::SofuuRuntime, spec: &ModelSpec, messages: &[Value]) -> Result<String, AiError> {
    let script = complete_script(spec, messages);
    if rt.eval_string(&script, "<dev-ai-complete>") != 0 {
        return Err(AiError::new("E_DEV_AI_START", "failed to start the AI completion"));
    }
    let deadline = Instant::now() + Duration::from_secs(600);
    if !pump_until_done(rt, deadline) {
        return Err(AiError::new("E_DEV_AI_TIMEOUT", "AI completion timed out"));
    }
    if let Some(err) = take_error(rt) { return Err(AiError::new("E_DEV_AI_ERROR", err)); }
    Ok(rt.eval_string_value("String(globalThis.__sofuu_dev_ai.result || '')").unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    fn temp_dir(tag: &str) -> PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "sofuu-ai-worker-{}-{}-{}",
            tag,
            std::process::id(),
            NEXT.fetch_add(1, Ordering::SeqCst)
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    fn no_env(_: &str) -> Option<String> {
        None
    }

    /// Minimal OpenAI-compatible SSE endpoint: captures one request body and
    /// answers with the supplied content deltas followed by `[DONE]`.
    fn fake_openai_stream(deltas: Vec<String>) -> (u16, Receiver<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            let mut head_end = None;
            let mut content_len = 0usize;
            loop {
                let n = s.read(&mut chunk).unwrap();
                if n == 0 { break; }
                buf.extend_from_slice(&chunk[..n]);
                if head_end.is_none() {
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        head_end = Some(pos + 4);
                        let head = String::from_utf8_lossy(&buf[..pos]).to_ascii_lowercase();
                        content_len = head.lines()
                            .find_map(|l| l.strip_prefix("content-length:"))
                            .and_then(|v| v.trim().parse::<usize>().ok())
                            .unwrap_or(0);
                    }
                }
                if let Some(end) = head_end { if buf.len() >= end + content_len { break; } }
            }
            let body = String::from_utf8_lossy(&buf).split("\r\n\r\n").nth(1).unwrap_or("").to_string();
            let _ = tx.send(body);
            let mut out = String::from("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
            for d in deltas {
                out.push_str(&format!("data: {}\n\n", serde_json::json!({"choices":[{"index":0,"delta":{"content":d}}]})));
            }
            out.push_str("data: [DONE]\n\n");
            s.write_all(out.as_bytes()).unwrap();
            s.flush().unwrap();
        });
        (port, rx)
    }

    fn loopback_project(port: u16) -> PathBuf {
        let root = temp_dir("schema-loopback");
        std::fs::write(root.join("models.json"), serde_json::json!({
            "active": "test",
            "providers": {
                "test": { "provider": "openai", "model": "gpt-test", "base_url": format!("http://127.0.0.1:{port}/v1"), "api_key": "sk-test" }
            }
        }).to_string()).unwrap();
        root
    }

    fn drain_object_stream(rx: Receiver<Result<StreamEvent, AiError>>) -> (String, bool, Option<AiError>) {
        let mut text = String::new();
        let mut done = false;
        let mut err = None;
        loop {
            match rx.recv_timeout(Duration::from_secs(60)) {
                Ok(Ok(StreamEvent::Delta(s))) => text.push_str(&s),
                Ok(Ok(StreamEvent::Done { .. })) => { done = true; break; }
                Ok(Err(e)) => { err = Some(e); break; }
                Err(_) => panic!("schema stream timed out after text {text:?}"),
            }
        }
        (text, done, err)
    }

    #[test]
    fn no_model_and_no_provider_is_not_configured() {
        let root = temp_dir("empty");
        let home = temp_dir("empty-home");
        assert!(resolve_spec_in(None, &root, Some(&home), &no_env).is_none());
        assert!(!ai_configured(None, &root));
        let missing = root.join("definitely-not-a-model.sofuu-test.gguf");
        assert!(!ai_configured(Some(&missing), &root));
    }

    #[test]
    fn spawn_without_model_fails_closed_with_no_model() {
        let root = temp_dir("spawn");
        let err = match AiWorker::spawn(None, &root) { Ok(_) => panic!("unexpected worker"), Err(e) => e };
        assert_eq!(err.code, "E_DEV_NO_MODEL");
    }

    #[test]
    fn models_json_active_profile_resolves_provider_endpoint() {
        let root = temp_dir("models-json");
        let home = temp_dir("models-json-home");
        std::fs::write(
            root.join("models.json"),
            r#"{
                "active": "prod",
                "providers": {
                    "backup": { "provider": "anthropic", "model": "claude-backup" },
                    "prod": {
                        "provider": "openai",
                        "model": "gpt-4o-mini",
                        "base_url": "http://127.0.0.1:9123/v1",
                        "api_key": "sk-test"
                    }
                }
            }"#,
        )
        .unwrap();
        let spec = resolve_spec_in(None, &root, Some(&home), &no_env).expect("models.json profile");
        assert_eq!(spec.provider, "openai");
        assert_eq!(spec.model, "gpt-4o-mini");
        assert_eq!(spec.base_url.as_deref(), Some("http://127.0.0.1:9123/v1"));
        assert_eq!(spec.api_key.as_deref(), Some("sk-test"));
        assert!(ai_configured(None, &root));
    }

    #[test]
    fn user_models_json_is_used_when_project_has_none() {
        let root = temp_dir("user-models-project");
        let home = temp_dir("user-models-home");
        let dir = home.join(".sofuu");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("models.json"),
            r#"{ "providers": { "main": { "provider": "openai", "model": "gpt-user" } } }"#,
        )
        .unwrap();
        let spec = resolve_spec_in(None, &root, Some(&home), &no_env).expect("user models.json");
        assert_eq!(spec.provider, "openai");
        assert_eq!(spec.model, "gpt-user");
    }

    #[test]
    fn project_models_json_wins_over_user_models_json() {
        let root = temp_dir("project-vs-user");
        let home = temp_dir("project-vs-user-home");
        std::fs::write(root.join("models.json"), r#"{ "providers": { "p": { "provider": "openai", "model": "gpt-project" } } }"#).unwrap();
        std::fs::create_dir_all(home.join(".sofuu")).unwrap();
        std::fs::write(home.join(".sofuu").join("models.json"), r#"{ "providers": { "u": { "provider": "openai", "model": "gpt-user" } } }"#).unwrap();
        let spec = resolve_spec_in(None, &root, Some(&home), &no_env).unwrap();
        assert_eq!(spec.model, "gpt-project");
    }

    #[test]
    fn sofuu_web_ai_config_resolves_provider_model_and_base_url() {
        let root = temp_dir("web-ai");
        let home = temp_dir("web-ai-home");
        std::fs::write(
            root.join("sofuu.web.json"),
            r#"{ "ai": { "provider": "openai", "model": "gpt-web", "baseUrl": "http://127.0.0.1:7777/v1" } }"#,
        )
        .unwrap();
        let spec = resolve_spec_in(None, &root, Some(&home), &no_env).expect("sofuu.web.json ai");
        assert_eq!(spec.provider, "openai");
        assert_eq!(spec.model, "gpt-web");
        assert_eq!(spec.base_url.as_deref(), Some("http://127.0.0.1:7777/v1"));
    }

    #[test]
    fn sofuu_web_ai_local_model_path_becomes_local_provider() {
        let root = temp_dir("web-ai-local");
        let home = temp_dir("web-ai-local-home");
        std::fs::create_dir_all(root.join("models")).unwrap();
        std::fs::write(root.join("models").join("qwen.gguf"), b"gguf").unwrap();
        std::fs::write(root.join("sofuu.web.json"), r#"{ "ai": { "model": "./models/qwen.gguf" } }"#).unwrap();
        let spec = resolve_spec_in(None, &root, Some(&home), &no_env).unwrap();
        assert_eq!(spec.provider, "local");
        assert!(spec.model.ends_with("models/qwen.gguf"));
        assert!(Path::new(&spec.model).is_absolute());
    }

    #[test]
    fn model_path_overrides_web_and_models_config() {
        let root = temp_dir("model-path-wins");
        let home = temp_dir("model-path-wins-home");
        std::fs::write(root.join("sofuu.web.json"), r#"{ "ai": { "provider": "openai", "model": "gpt-web" } }"#).unwrap();
        let model = root.join("local.gguf");
        std::fs::write(&model, b"gguf").unwrap();
        let spec = resolve_spec_in(Some(&model), &root, Some(&home), &no_env).unwrap();
        assert_eq!(spec.provider, "local");
        assert_eq!(Path::new(&spec.model), model.canonicalize().unwrap().as_path());
    }

    #[test]
    fn env_provider_key_and_model_still_win_over_config() {
        let root = temp_dir("env-wins");
        let home = temp_dir("env-wins-home");
        std::fs::write(root.join("sofuu.web.json"), r#"{ "ai": { "provider": "openai", "model": "gpt-web" } }"#).unwrap();
        let env = |k: &str| -> Option<String> {
            match k {
                "ANTHROPIC_API_KEY" => Some("anthropic-key".into()),
                "SOFUU_DEV_MODEL" => Some("claude-env".into()),
                _ => None,
            }
        };
        let spec = resolve_spec_in(None, &root, Some(&home), &env).unwrap();
        assert_eq!(spec.provider, "anthropic");
        assert_eq!(spec.model, "claude-env");
    }

    #[test]
    fn request_payload_includes_endpoint_fields_and_omits_blank_provider() {
        let spec = ModelSpec { provider: String::new(), model: "m".into(), base_url: Some("http://x/v1".into()), api_key: Some("k".into()) };
        let payload: Value = serde_json::from_str(&js_request_payload(&spec, &[], false)).unwrap();
        assert!(payload.get("provider").is_none());
        assert_eq!(payload["model"], "m");
        assert_eq!(payload["baseUrl"], "http://x/v1");
        assert_eq!(payload["apiKey"], "k");
        assert!(payload["messages"].is_array());
        assert!(payload.get("responseFormat").is_none());
        let json_payload: Value = serde_json::from_str(&js_request_payload(&spec, &[], true)).unwrap();
        assert_eq!(json_payload["responseFormat"], "json");
    }

    #[test]
    fn schema_validator_enforces_required_nested_types_and_numeric_bounds() {
        let schema = serde_json::json!({
            "type": "object",
            "required": ["name", "count", "tags"],
            "properties": {
                "name": { "type": "string", "minLength": 2 },
                "count": { "type": "integer", "minimum": 1 },
                "tags": { "type": "array", "minItems": 1, "items": { "type": "string" } },
                "kind": { "enum": ["a", "b"] }
            }
        });
        let good = serde_json::json!({"name": "Ada", "count": 7, "tags": ["x"], "kind": "a"});
        assert_eq!(validate_json_schema(&good, &schema), Ok(()));

        let missing = serde_json::json!({"count": 7, "tags": ["x"]});
        let err = validate_json_schema(&missing, &schema).unwrap_err();
        assert!(err.contains("$.name") && err.contains("is required"), "{err}");

        let wrong_type = serde_json::json!({"name": "Ada", "count": 7, "tags": [1]});
        let err = validate_json_schema(&wrong_type, &schema).unwrap_err();
        assert!(err.contains("$.tags[0]") && err.contains("expected string"), "{err}");

        let fraction = serde_json::json!({"name": "Ada", "count": 1.5, "tags": ["x"]});
        assert!(validate_json_schema(&fraction, &schema).unwrap_err().contains("expected integer"));

        let out_of_range = serde_json::json!({"name": "Ada", "count": 0, "tags": ["x"]});
        assert!(validate_json_schema(&out_of_range, &schema).unwrap_err().contains("number is too small"));

        let bad_enum = serde_json::json!({"name": "Ada", "count": 7, "tags": ["x"], "kind": "z"});
        assert!(validate_json_schema(&bad_enum, &schema).unwrap_err().contains("allowed values"));
    }

    #[test]
    fn schema_validator_supports_any_of_and_accumulated_json_errors() {
        let schema = serde_json::json!({"anyOf": [{"type": "string"}, {"type": "number"}]});
        assert_eq!(validate_json_schema(&serde_json::json!("ok"), &schema), Ok(()));
        assert_eq!(validate_json_schema(&serde_json::json!(42), &schema), Ok(()));
        assert!(validate_json_schema(&serde_json::json!(true), &schema).is_err());

        let err = validate_streamed_json("{\"a\":", &serde_json::json!({"type": "object"})).unwrap_err();
        assert!(err.contains("not valid JSON"), "{err}");
        assert!(validate_streamed_json("[1,2]", &serde_json::json!({"type": "object"})).is_err());
        assert!(validate_streamed_json("{\"a\":1}", &serde_json::json!({"type": "object"})).is_ok());
    }

    #[test]
    fn chat_stream_object_requests_json_mode_and_accepts_a_valid_stream() {
        let (port, captured) = fake_openai_stream(vec![r#"{"name":"#.into(), r#""Ada","count":7}"#.into()]);
        let root = loopback_project(port);
        std::env::set_var("SOFUU_ALLOW_LOOPBACK", "1");
        let mut worker = AiWorker::spawn(None, &root).expect("spawn loopback AI worker");
        let schema = serde_json::json!({
            "type": "object",
            "required": ["name"],
            "properties": { "name": {"type": "string"}, "count": {"type": "integer"} }
        });
        let rx = worker.chat_stream_object(&[serde_json::json!({"role": "user", "content": "make a person"})], schema);
        let (text, done, err) = drain_object_stream(rx);
        worker.shutdown();
        assert!(err.is_none(), "unexpected worker error: {err:?}");
        assert!(done, "valid schema stream must finish with Done");
        assert_eq!(text, r#"{"name":"Ada","count":7}"#);

        let raw = captured.recv_timeout(Duration::from_secs(5)).expect("provider request body");
        let request: Value = serde_json::from_str(&raw).expect("provider request JSON");
        assert_eq!(request["response_format"], serde_json::json!({"type": "json_object"}), "{request}");
        assert_eq!(request["stream"], true);
        assert_eq!(request["messages"][0]["content"], "make a person");
    }

    #[test]
    fn chat_stream_object_rejects_schema_violation_without_done() {
        let (port, _captured) = fake_openai_stream(vec![r#"{"name":42}"#.into()]);
        let root = loopback_project(port);
        std::env::set_var("SOFUU_ALLOW_LOOPBACK", "1");
        let mut worker = AiWorker::spawn(None, &root).expect("spawn loopback AI worker");
        let schema = serde_json::json!({"type": "object", "required": ["name"], "properties": {"name": {"type": "string"}}});
        let rx = worker.chat_stream_object(&[serde_json::json!({"role": "user", "content": "make a person"})], schema);
        let (_text, done, err) = drain_object_stream(rx);
        worker.shutdown();
        assert!(!done, "an invalid schema result must not deliver Done");
        let e = err.expect("schema violation must surface as an error");
        assert_eq!(e.code, "E_DEV_AI_SCHEMA", "{}", e.message);
        assert!(e.message.contains("$.name") && e.message.contains("expected string"), "{}", e.message);
    }
}
