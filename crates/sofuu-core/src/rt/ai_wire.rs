// rt/ai_wire.rs — request wire structs and provider body builders split out
// of rt/ai.rs (M4.7 modularization). Pure request-formatting code: the CURL
// loop, streaming, local inference and parsing remain in rt/ai.rs.

use super::*;

#[derive(Clone, Default)]
pub(crate) struct AiMessage {
    pub(crate) role: Option<String>,
    pub(crate) content: Option<String>,
    /* Tool-call round-trip: assistant messages carry the raw tool_calls
     * JSON array, tool messages carry the tool_call_id they answer. */
    pub(crate) tool_calls: Option<String>,
    pub(crate) tool_call_id: Option<String>,
    /* Multimodal (P2): user-message images as data URLs
     * ("data:image/png;base64,…"). Empty = text-only message. */
    pub(crate) images: Vec<String>,
    /* AGP-030: audio content parts as data URLs ("data:audio/wav;base64,…").
     * Encoded as OpenAI `input_audio` parts where the wire supports them. */
    pub(crate) audio: Vec<String>,
}

/// Parse the JSON-stringified images array (["data:image/png;base64,…", …])
/// into typed entries; caps count (8) and per-image size (6 MB) so a giant
/// paste cannot balloon the wire. Non-`data:` entries are dropped — the
/// wire builders only inline data URLs.
pub(crate) fn parse_image_urls(json: Option<&str>) -> Vec<String> {
    let Some(json) = json else { return Vec::new() };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(json) else { return Vec::new() };
    let Some(arr) = v.as_array() else { return Vec::new() };
    const MAX_IMAGES: usize = 8;
    const MAX_URL_CHARS: usize = 8 * 1024 * 1024; // ~6 MB binary per image
    arr.iter()
        .filter_map(|x| x.as_str())
        .filter(|u| u.starts_with("data:image/") && u.len() <= MAX_URL_CHARS)
        .take(MAX_IMAGES)
        .map(str::to_string)
        .collect()
}

/// Parse the JSON-stringified audio array ("data:audio/wav;base64,…").
pub(crate) fn parse_audio_urls(json: Option<&str>) -> Vec<String> {
    let Some(json) = json else { return Vec::new() };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(json) else { return Vec::new() };
    let Some(arr) = v.as_array() else { return Vec::new() };
    const MAX_AUDIO: usize = 4;
    const MAX_URL_CHARS: usize = 16 * 1024 * 1024;
    arr.iter()
        .filter_map(|x| x.as_str())
        .filter(|u| u.starts_with("data:audio/") && u.len() <= MAX_URL_CHARS)
        .take(MAX_AUDIO)
        .map(str::to_string)
        .collect()
}

#[derive(Clone, Default)]
pub(crate) struct AiToolDef {
    pub(crate) name: Option<String>,
    pub(crate) description: Option<String>,
    pub(crate) parameters_json: Option<String>,
}

#[derive(Clone)]
pub(crate) struct AiRequestConfig {
    pub(crate) provider: Provider,
    pub(crate) model: Option<String>,
    pub(crate) api_key: Option<String>,
    pub(crate) base_url: Option<String>,        /* full endpoint override; None → built-in */
    pub(crate) profile: Option<String>,         /* PROVIDER_CUSTOM wire format: openai|anthropic|local */
    pub(crate) system_prompt: Option<String>,
    pub(crate) response_format: Option<String>, /* "json" → trigger JSON mode; None → default */
    pub(crate) effort: Option<String>,          /* "low" | "medium" | "high" | "max" | None → omit */
    pub(crate) max_tokens: i32,                 // explicit override; 0 = model's max output (model_caps)
    pub(crate) temperature: f64,                // default: -1.0 (omit)
    pub(crate) top_p: f64,                      // default: -1.0 (omit)
    pub(crate) stream: bool,
    pub(crate) threads: usize,
    pub(crate) timeout_ms: c_long,              /* 0 = unlimited (default); >0 = ms timeout */
    pub(crate) messages: Vec<AiMessage>,
    pub(crate) tools: Vec<AiToolDef>,
    /* P1.2 (2026-10-15): rolling Anthropic cache breakpoint — the count of
     * messages the caller's PREVIOUS request carried (1-based). The message
     * at that boundary (index count-1, after plain-turn merging) gets one
     * `cache_control` on its last content block; every later round re-bills
     * only the growth. None/absent = no anchor (first round, or the prefix
     * was rewritten and marking a stale boundary would cache a lie). */
    pub(crate) cache_anchor: Option<usize>,
}

impl Default for AiRequestConfig {
    fn default() -> Self {
        Self {
            provider: Provider::OpenAi,
            model: None,
            api_key: None,
            base_url: None,
            profile: None,
            system_prompt: None,
            response_format: None,
            effort: None,
            max_tokens: 0,
            temperature: -1.0,
            top_p: -1.0,
            threads: 0,
            stream: false,
            timeout_ms: 0,
            messages: Vec::new(),
            tools: Vec::new(),
            cache_anchor: None,
        }
    }
}

pub(crate) struct AiEmbedConfig {
    pub(crate) provider: Provider,
    pub(crate) provider_explicit: bool, /* true when opts.provider was present */
    pub(crate) model: Option<String>,
    pub(crate) api_key: Option<String>,
    pub(crate) base_url: Option<String>, /* full endpoint override; None → built-in */
    pub(crate) space: Option<String>,   /* local embedding space; None → default */
    pub(crate) inputs: Vec<String>,
}

/* ------------------------------------------------------------------ */
/* Request body builders (owned Strings — the C returned heap strings)  */
/* ------------------------------------------------------------------ */

/* Simple JSON string escaping — NULL-safe, escapes ALL control characters
 * (< 0x20) plus " \ \n \r \t \b \f and the JS line separators U+2028/U+2029,
 * so provider payloads are always valid JSON and cannot smuggle JSON control
 * or escape sequences. Iterates chars(), never bytes, so non-ASCII text
 * (é, 中文, emoji) round-trips intact. */
pub(crate) fn json_escape(s: Option<&str>) -> String {
    let mut out = String::with_capacity(s.map_or(0, |s| s.len() * 2) + 16);
    for c in s.unwrap_or("").chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/* Appends "tools":[...] in the provider's specific wire format. */
pub(crate) fn append_tools_openai(body: &mut String, cfg: &AiRequestConfig) {
    if cfg.tools.is_empty() {
        return;
    }
    let mut seen = std::collections::HashSet::new();
    let mut first = true;
    for t in &cfg.tools {
        let name_str = t.name.as_deref().unwrap_or("");
        if !name_str.is_empty() && !seen.insert(name_str) {
            continue;
        }
        if first {
            body.push_str(",\"tools\":[");
            first = false;
        } else {
            body.push(',');
        }
        let d = json_escape(t.description.as_deref());
        let n = json_escape(t.name.as_deref());
        let p = t.parameters_json.as_deref().unwrap_or("{}");
        body.push_str(&format!(
            "{{\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"description\":\"{}\",\"parameters\":{}}}}}",
            n, d, p
        ));
    }
    if !first {
        body.push(']');
    }
}

pub(crate) fn append_tools_anthropic(body: &mut String, cfg: &AiRequestConfig) {
    if cfg.tools.is_empty() {
        return;
    }
    let mut unique_tools: Vec<&AiToolDef> = Vec::with_capacity(cfg.tools.len());
    let mut seen = std::collections::HashSet::new();
    for t in &cfg.tools {
        let name_str = t.name.as_deref().unwrap_or("");
        if name_str.is_empty() || seen.insert(name_str) {
            unique_tools.push(t);
        }
    }
    if unique_tools.is_empty() {
        return;
    }
    body.push_str(",\"tools\":[");
    let last = unique_tools.len() - 1;
    for (i, t) in unique_tools.iter().enumerate() {
        if i > 0 {
            body.push(',');
        }
        let d = json_escape(t.description.as_deref());
        let n = json_escape(t.name.as_deref());
        let p = t.parameters_json.as_deref().unwrap_or("{}");
        body.push_str(&format!(
            "{{\"name\":\"{}\",\"description\":\"{}\",\"input_schema\":{}",
            n, d, p
        ));
        /* P6 (PLAN-MEMORY-TOKENS): cache marker on the LAST tool — the
         * stable tools+system prefix gets cached across turns. This is a
         * wire-format detail, not a design focus: OpenAI-compatible and
         * local endpoints need nothing (automatic prefix caching). */
        if i == last {
            body.push_str(",\"cache_control\":{\"type\":\"ephemeral\"}");
        }
        body.push('}');
    }
    body.push(']');
}

/// The effective per-response output cap: an explicit config value wins;
/// otherwise the MODEL's published maximum. Capabilities resolve through
/// the endpoint-aware ladder — registry → caps the endpoint itself
/// published for this exact model (discovered store, keyed by cfg.base_url)
/// — so a gateway hosting a known family at a smaller cap is honoured.
/// For the OpenAI wire unknown models omit the field (provider default);
/// Anthropic wire's fallback is endpoint-driven (see build_anthropic).
///
/// Layer 0 of the alloc gate: an explicit value is clamped DOWN to the
/// model's hard output limit when ANY real source knows it. Sending a
/// max_tokens the model cannot honour is a provider 400 and a dead
/// turn — the wire must never carry it, whatever the config says.
/// User-facing notes for the clamp are emitted by the layers above
/// (chat driver / agent plan), which run the same resolve ladder.
pub(crate) fn effective_max_output(cfg: &AiRequestConfig) -> i32 {
    let caps = crate::rt::model_caps::lookup_for(cfg.model.as_deref(), cfg.base_url.as_deref());
    if cfg.max_tokens > 0 {
        if caps.max_output > 0 && cfg.max_tokens > caps.max_output {
            return caps.max_output;
        }
        /* Zero-evidence guard: a flat config cap (the 384k-global class)
         * riding a model the registry, the endpoint's listing AND any
         * learned-400 all know nothing about is a gamble that empties
         * some gateways (200 + zero text). Omit and let the endpoint
         * apply its own default. Once ANY evidence lands (a harvest, a
         * learned limit), config rides again — clamped by it. */
        if caps.max_output == 0
            && caps.ctx_window == 0
            && !crate::ml::alloc::policy::has_any_evidence(
                cfg.model.as_deref(),
                cfg.base_url.as_deref(),
            )
        {
            return 0;
        }
        cfg.max_tokens
    } else {
        caps.max_output
    }
}

/// Fallback for unknown models on the Anthropic wire where max_tokens is
/// REQUIRED. Layer 0 of the alloc gate: conservative and WINDOW-DERIVED —
/// the allocator's unknown-model window (32k) with an eighth reserved for
/// output. The old endpoint-shaped constant (71,680) assumed every
/// unknown model was Claude-class and 400'd on small models hosted
/// behind Anthropic-shaped gateways — exactly the "config does not
/// respect the selected model" failure the allocator exists to kill.
/// Registry-known models never reach this path.
pub(crate) fn anthropic_fallback_max_tokens() -> i32 {
    crate::ml::alloc::policy::UNKNOWN_MAX_OUTPUT as i32
}

pub(crate) fn merge_plain_messages(messages: &[AiMessage]) -> Vec<AiMessage> {
    fn eff_role(m: &AiMessage) -> &'static str {
        match m.role.as_deref() {
            Some("user") => "user",
            Some("assistant") => "assistant",
            Some("system") => "system",
            _ => "user",
        }
    }
    fn is_plain(m: &AiMessage) -> bool {
        if let Some(t) = &m.tool_calls {
            if !t.is_empty() {
                return false;
            }
        }
        if let Some(id) = &m.tool_call_id {
            if !id.is_empty() {
                return false;
            }
        }
        m.images.is_empty() && m.audio.is_empty()
    }
    let mut merged: Vec<AiMessage> = Vec::with_capacity(messages.len());
    for m in messages {
        if is_plain(m) {
            if let Some(prev) = merged.last_mut() {
                if is_plain(prev) && eff_role(prev) == eff_role(m) {
                    let mut joined = prev.content.clone().unwrap_or_default();
                    let add = m.content.clone().unwrap_or_default();
                    if !joined.is_empty() && !add.is_empty() {
                        joined.push_str("\n\n");
                    }
                    joined.push_str(&add);
                    prev.content = Some(joined);
                    continue;
                }
            }
        }
        merged.push(m.clone());
    }
    merged
}

pub(crate) fn build_openai_body_v2(cfg: &AiRequestConfig) -> String {
    build_openai_body_inner(cfg, true)
}

/// `emit_max=false` is used by the local-server wrapper, which carries the
/// output cap in `options.num_predict` instead of a top-level field.
pub(crate) fn build_openai_body_inner(cfg: &AiRequestConfig, emit_max: bool) -> String {
    /* model may be NULL when the user passed a non-string — never emit
     * "(null)" or crash; an empty model is rejected by the provider.
     * The name is JSON-escaped: an unescaped quote turned the body into
     * malformed JSON, and an interior NUL made the whole body copy fail
     * (CString) and turned the request into an EMPTY one. */
    let mut body = format!(
        "{{\"model\":\"{}\"",
        json_escape(cfg.model.as_deref())
    );

    let caps = crate::rt::model_caps::lookup_for(cfg.model.as_deref(), cfg.base_url.as_deref());

    /* Dynamic output cap: explicit config wins, else the MODEL's published
     * max output (registry → endpoint-discovered). Never a flat constant.
     * Unknown-to-everything models omit the field entirely so the
     * endpoint applies its own default. */
    if emit_max {
        let max_out = effective_max_output(cfg);
        if max_out > 0 {
            /* Param name keyed by MODEL family, not endpoint host: the
             * reasoning ladder families (o-series/gpt-5) REJECT
             * `max_tokens` on modern gateways, and every gateway that
             * hosts those names accepts `max_completion_tokens`. All
             * other models — including Claude/deepseek/qwen served over
             * THIS endpoint by third-party providers — keep the widely
             * compatible `max_tokens`. */
            if matches!(caps.thinking, crate::rt::model_caps::Thinking::Effort(_)) {
                body.push_str(&format!(",\"max_completion_tokens\":{}", max_out));
            } else {
                body.push_str(&format!(",\"max_tokens\":{}", max_out));
            }
        }
    }

    if cfg.temperature >= 0.0 {
        body.push_str(&format!(",\"temperature\":{:.2}", cfg.temperature));
    }
    if cfg.top_p >= 0.0 {
        body.push_str(&format!(",\"top_p\":{:.2}", cfg.top_p));
    }

    /* Structured output — OpenAI/Ollama: response_format field. `"json"`
     * keeps the historic json_object mode; a JSON object carries a full
     * response_format (e.g. json_schema grammar-constrained decoding). */
    match cfg.response_format.as_deref().map(str::trim) {
        Some("json") => body.push_str(",\"response_format\":{\"type\":\"json_object\"}"),
        Some(raw) if raw.starts_with('{') => {
            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(raw) {
                if parsed.is_object() {
                    body.push_str(&format!(",\"response_format\":{}", parsed));
                }
            }
        }
        _ => {}
    }

    /* Reasoning effort — OpenAI o-series / GPT-5 style ladders.
     * Capability-aware: unsupported levels fall back to the HIGHEST level
     * the model supports ("max" on a low/medium/high ladder → "high");
     * models without any reasoning support omit the field entirely
     * instead of triggering a provider 400. */
    if let Some(effort) = crate::rt::model_caps::resolve_openai_effort(
        &caps,
        cfg.effort.as_deref(),
    ) {
        body.push_str(&format!(",\"reasoning_effort\":\"{}\"", effort));
    }

    /* OpenAI chat-completions omits the final usage chunk unless this is
     * sent (spec behavior since 2024-06; OpenRouter/vLLM also honor it,
     * and strict gateways tolerate the extra field). Without it every
     * OpenAI-family stream reports usage=0: budget_tokens can never fire,
     * budget_usd never trips, and the ctx meter silently falls back to
     * its estimator. Anthropic is unaffected — usage rides
     * message_start/message_delta unconditionally. `emit_max=false` marks
     * the local-server wrapper (Ollama native /api/chat), which ignores
     * this option and returns usage unprompted. */
    if cfg.stream && emit_max {
        body.push_str(",\"stream_options\":{\"include_usage\":true}");
    }

    body.push_str(&format!(
        ",\"stream\":{},\"messages\":[",
        if cfg.stream { "true" } else { "false" }
    ));

    let mut first = true;
    if let Some(sp) = cfg.system_prompt.as_deref() {
        let es = json_escape(Some(sp));
        body.push_str(&format!("{{\"role\":\"system\",\"content\":\"{}\"}}", es));
        first = false;
    }

    let merged_messages = merge_plain_messages(&cfg.messages);
    for m in &merged_messages {
        let es = json_escape(m.content.as_deref());
        if !first {
            body.push(',');
        }
        /* Multimodal (P2/AGP-030): user images/audio inline as content parts
         * — [{type:text},{type:image_url},{type:input_audio}] per the OpenAI
         * chat shape. Audio data URLs carry raw base64 + the format tag. */
        let erole = json_escape(m.role.as_deref());
        if !m.images.is_empty() || !m.audio.is_empty() {
            body.push_str(&format!("{{\"role\":\"{}\",\"content\":[", erole));
            body.push_str(&format!("{{\"type\":\"text\",\"text\":\"{}\"}}", es));
            for img in &m.images {
                let eimg = json_escape(Some(img));
                body.push_str(&format!(
                    ",{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"{}\"}}}}",
                    eimg
                ));
            }
            for aud in &m.audio {
                let (format, data) = match aud.strip_prefix("data:audio/").and_then(|r| r.split_once(";base64,")) {
                    Some((subtype, b64)) => {
                        let fmt = subtype.split(';').next().unwrap_or("wav");
                        (json_escape(Some(fmt)), json_escape(Some(b64)))
                    }
                    None => (json_escape(Some("wav")), json_escape(Some(aud))),
                };
                body.push_str(&format!(
                    ",{{\"type\":\"input_audio\",\"input_audio\":{{\"data\":\"{}\",\"format\":\"{}\"}}}}",
                    data, format
                ));
            }
            body.push(']');
        } else {
            body.push_str(&format!(
                "{{\"role\":\"{}\",\"content\":\"{}\"",
                erole,
                es
            ));
        }
        /* Assistant tool-call message: splice the tool_calls array. */
        if let Some(tc) = &m.tool_calls {
            if !tc.is_empty() {
                body.push_str(",\"tool_calls\":");
                body.push_str(tc);
            }
        }
        /* Tool result message: the id it answers. */
        if let Some(id) = &m.tool_call_id {
            if !id.is_empty() {
                let eid = json_escape(Some(id));
                body.push_str(&format!(",\"tool_call_id\":\"{}\"", eid));
            }
        }
        body.push('}');
        first = false;
    }

    body.push(']');
    append_tools_openai(&mut body, cfg);
    body.push('}');
    body
}

pub(crate) fn build_anthropic_body_v2(cfg: &AiRequestConfig) -> String {
    /* Dynamic output cap (registry → endpoint-discovered): explicit config →
     * model's published max output → conservative floor for models nobody
     * knows. The old flat `4096` fallback truncated every answer
     * regardless of model. */
    let caps = crate::rt::model_caps::lookup_for(cfg.model.as_deref(), cfg.base_url.as_deref());
    let max_tokens = effective_max_output(cfg);
    let max_tokens = if max_tokens > 0 {
        max_tokens
    } else {
        anthropic_fallback_max_tokens()
    };
    let mut body = format!(
        "{{\"model\":\"{}\",\"max_tokens\":{},\"stream\":{}",
        json_escape(cfg.model.as_deref()),
        max_tokens,
        if cfg.stream { "true" } else { "false" }
    );

    /* Reasoning effort → Anthropic extended thinking.
     * max_tokens is OUTPUT-ONLY (caps.maxOutput, strictly output limit).
     * Thinking lives inside the total context window (caps.ctxWindow) per
     * effort fraction, not inside max_output — so thinking does not define
     * output limit. API requires budget < max_tokens, so budget is capped
     * to max_tokens-10% only to satisfy the wire, otherwise thinking is
     * context-derived and output stays independent. */
    let thinking_budget: Option<i32> = match cfg.effort.as_deref() {
        Some(effort) if !effort.is_empty() && effort != "off" => {
            let mut b = crate::rt::model_caps::resolve_thinking_budget(&caps, effort);
            // Wire requires budget < max_tokens; cap only to satisfy it, keep thinking context-derived
            if let Some(bv) = b {
                let room = ((max_tokens as f64 * 0.10).ceil() as i32).max(1);
                if bv >= max_tokens {
                    // P3 (AUDIT-2026-09-07): with max_tokens=1 the old clamp
                    // produced budget==max_tokens, which the wire REJECTS
                    // (strict budget < max_tokens). Drop the budget instead
                    // of emitting an invalid request.
                    b = if max_tokens > 1 {
                        Some((max_tokens - room).max(1))
                    } else {
                        None
                    };
                }
            }
            b
        }
        _ => None,
    };

    if cfg.temperature >= 0.0 && thinking_budget.is_none() {
        /* Temperature is skipped when extended thinking rides along —
         * the API rejects temperature ≠ 1 on thinking requests. */
        body.push_str(&format!(",\"temperature\":{:.2}", cfg.temperature));
    }
    if cfg.top_p >= 0.0 {
        body.push_str(&format!(",\"top_p\":{:.2}", cfg.top_p));
    }

    /* Anthropic doesn't have a native JSON mode flag, so we must instruct
     * it via the system prompt. P6: the system rides as a content block
     * with a cache_control marker — the stable-prefix anchor for Anthropic's
     * prompt cache (provider-neutral ordering is done at the agent layer).
     * The agent/chat drivers send the system as messages[0] (the OpenAI
     * shape), so a LEADING system message is hoisted here; explicit
     * opts.system still wins. Mid-array system entries (compaction
     * summaries) keep their historical user-role mapping. */
    let mut hoisted: Option<String> = None;
    let start_idx = if cfg.system_prompt.is_none() {
        match cfg.messages.first() {
            Some(m)
                if m.role.as_deref() == Some("system")
                    && m.tool_calls.is_none()
                    && m.tool_call_id.is_none() =>
            {
                hoisted = m.content.clone();
                1
            }
            _ => 0,
        }
    } else {
        0
    };

    let json_mode = cfg
        .response_format
        .as_deref()
        .map(|r| !r.trim().is_empty())
        .unwrap_or(false);
    let eff_sys = cfg.system_prompt.clone().or(hoisted);
    if eff_sys.is_some() || json_mode {
        let mut sys_text = json_escape(eff_sys.as_deref());
        if json_mode {
            sys_text.push_str(" Please format your response as valid JSON.");
        }
        body.push_str(&format!(
            ",\"system\":[{{\"type\":\"text\",\"text\":\"{}\",\"cache_control\":{{\"type\":\"ephemeral\"}}}}]",
            sys_text
        ));
    }

    if let Some(budget) = thinking_budget {
        body.push_str(&format!(
            ",\"thinking\":{{\"type\":\"enabled\",\"budget_tokens\":{}}}",
            budget
        ));
    }

    /* Anthropic requires strictly alternating user/assistant turns. The agent
     * layer can hand us adjacent same-role plain messages (ephemeral context
     * + task on an empty history, or a compaction summary mapped to user
     * followed by the user turn) — merge those into one turn so the wire is
     * valid. Structured messages (tool_calls / tool_call_id) are never
     * merged; they keep their own content blocks. */
    fn eff_role(m: &AiMessage) -> &'static str {
        match m.role.as_deref() {
            Some("user") => "user",
            Some("assistant") => "assistant",
            _ => "user",
        }
    }
    fn is_plain(m: &AiMessage) -> bool {
        m.tool_calls.as_deref().map_or(true, |t| t.is_empty())
            && m.tool_call_id.as_deref().map_or(true, |t| t.is_empty())
    }
    let mut merged: Vec<AiMessage> = Vec::with_capacity(cfg.messages.len());
    /* P1.2: map the anchor's cfg position (0-based index anchor-1) to its
     * merged row — plain same-role messages merge backward, so the anchor
     * lands on the row it joined. */
    let mut cfg_pos: usize = start_idx;
    let mut anchor_merged: Option<usize> = None;
    for m in &cfg.messages[start_idx..] {
        if is_plain(m) {
            if let Some(prev) = merged.last_mut() {
                if is_plain(prev) && eff_role(prev) == eff_role(m) {
                    let mut joined = prev.content.clone().unwrap_or_default();
                    let add = m.content.clone().unwrap_or_default();
                    if !joined.is_empty() && !add.is_empty() {
                        joined.push_str("\n\n");
                    }
                    joined.push_str(&add);
                    prev.content = Some(joined);
                    if Some(cfg_pos) == cfg.cache_anchor.map(|a| a - 1) {
                        anchor_merged = Some(merged.len() - 1);
                    }
                    cfg_pos += 1;
                    continue;
                }
            }
        }
        merged.push(m.clone());
        if Some(cfg_pos) == cfg.cache_anchor.map(|a| a - 1) {
            anchor_merged = Some(merged.len() - 1);
        }
        cfg_pos += 1;
    }

    body.push_str(",\"messages\":[");
    let mut first = true;
    /* P1.2: one cache_control on the anchored row's LAST content block —
     * the rolling breakpoint so every later round re-bills only the tail. */
    let mut anchor_emitted = false;
    for (row, m) in merged.iter().enumerate() {
        /* Anthropic only supports 'user' or 'assistant'. Default to user if
         * role is missing OR not stringifiable (ToCString returned NULL). */
        let role = eff_role(m);
        let es = json_escape(m.content.as_deref());
        let anchored = !anchor_emitted && Some(row) == anchor_merged;
        if !first {
            body.push(',');
        }
        /* Tool-call round-trip:
         *  - assistant message with tool_calls → content:[{type:"tool_use",…}]
         *  - tool message (role "tool") → user content:[{type:"tool_result",…}]
         * The JS driver hands us tool_calls as the raw JSON array (each
         * element {id,type,function:{name,arguments}}). */
        if let Some(tc) = &m.tool_calls {
            if !tc.is_empty() {
                body.push_str(&format!("{{\"role\":\"{}\",\"content\":[", role));
                let mut tc_first = true;
                /* P3 (AUDIT-2026-09-07): parse with serde_json, not the old
                 * find("\"id\"")/rfind('{') string-scan — a tool whose
                 * arguments JSON contained its own "id" key made the scan
                 * grab the INNER object and emit a corrupted tool_use block
                 * on the Anthropic wire. The scan also only decoded
                 * string-valued arguments; object-valued ones are now
                 * re-serialized verbatim. */
                let calls: Vec<serde_json::Value> =
                    serde_json::from_str(tc).unwrap_or_default();
                for call in calls {
                    let id = call
                        .get("id")
                        .and_then(|v| v.as_str())
                        .unwrap_or_default();
                    let fname = call
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|v| v.as_str())
                        .unwrap_or_default();
                    let fargs = match call.get("function").and_then(|f| f.get("arguments")) {
                        Some(serde_json::Value::String(s)) => s.clone(),
                        Some(o @ serde_json::Value::Object(_)) => o.to_string(),
                        _ => String::new(),
                    };
                    if !tc_first {
                        body.push(',');
                    }
                    body.push_str(&format!(
                        "{{\"type\":\"tool_use\",\"id\":\"{}\",\"name\":\"{}\",\"input\":{}}}",
                        json_escape(Some(id)),
                        json_escape(Some(fname)),
                        if fargs.is_empty() { "{}" } else { fargs.as_str() }
                    ));
                    tc_first = false;
                }
                if anchored {
                    /* insert inside the LAST tool_use block object — the
                     * body currently ends `…"input":{…}}`; splicing before
                     * the final '}' puts the marker inside that block. */
                    let cut = body.len() - 1;
                    body.insert_str(cut, ",\"cache_control\":{\"type\":\"ephemeral\"}");
                    anchor_emitted = true;
                }
                body.push(']');
                body.push('}');
                first = false;
                continue;
            }
        }
        if let Some(tid) = &m.tool_call_id {
            if !tid.is_empty() {
                /* tool result → user message with tool_result block */
                if anchored {
                    body.push_str(&format!(
                        "{{\"role\":\"user\",\"content\":[{{\"type\":\"tool_result\",\"tool_use_id\":\"{}\",\"content\":\"{}\",\"cache_control\":{{\"type\":\"ephemeral\"}}}}]}}",
                        json_escape(Some(tid)),
                        es
                    ));
                    anchor_emitted = true;
                } else {
                    body.push_str(&format!(
                        "{{\"role\":\"user\",\"content\":[{{\"type\":\"tool_result\",\"tool_use_id\":\"{}\",\"content\":\"{}\"}}]}}",
                        json_escape(Some(tid)),
                        es
                    ));
                }
                first = false;
                continue;
            }
        }
        /* Multimodal (P2): images → Anthropic base64 image blocks
         * [{type:image, source:{type:base64, media_type, data}}, …]
         * (data URL "data:<mime>;base64,<b64>" split apart). */
        if !m.images.is_empty() {
            body.push_str(&format!("{{\"role\":\"{}\",\"content\":[", role));
            if anchored {
                body.push_str(&format!(
                    "{{\"type\":\"text\",\"text\":\"{}\",\"cache_control\":{{\"type\":\"ephemeral\"}}}}",
                    es
                ));
                anchor_emitted = true;
            } else {
                body.push_str(&format!("{{\"type\":\"text\",\"text\":\"{}\"}}", es));
            }
            for img in &m.images {
                // data:image/png;base64,AAAA → media_type + b64 payload
                let (mime, b64) = match img.strip_prefix("data:") {
                    Some(rest) => match rest.split_once(";base64,") {
                        Some((m_, b_)) => (m_, b_),
                        None => continue,
                    },
                    None => continue,
                };
                let emime = json_escape(Some(mime));
                let eb64 = json_escape(Some(b64));
                body.push_str(&format!(
                    ",{{\"type\":\"image\",\"source\":{{\"type\":\"base64\",\"media_type\":\"{}\",\"data\":\"{}\"}}}}",
                    emime, eb64
                ));
            }
            body.push_str("]}");
            first = false;
            continue;
        }
        if anchored {
            body.push_str(&format!(
                "{{\"role\":\"{}\",\"content\":[{{\"type\":\"text\",\"text\":\"{}\",\"cache_control\":{{\"type\":\"ephemeral\"}}}}]}}",
                role, es
            ));
            anchor_emitted = true;
        } else {
            body.push_str(&format!("{{\"role\":\"{}\",\"content\":\"{}\"}}", role, es));
        }
        first = false;
    }

    body.push(']');
    append_tools_anthropic(&mut body, cfg);
    body.push('}');
    body
}

pub(crate) fn build_ollama_body_v2(cfg: &AiRequestConfig) -> String {
    /* Ollama OpenAI-compat path — always inject options block so
       num_predict (max output) and num_ctx (context window) are explicit.
       Structured output: `"json"` → format:"json"; a response_format object
       (`{"type":"json_schema","json_schema":{"schema":…}}` or a bare JSON
       Schema) → Ollama/llama.cpp grammar `format:<schema>`. */
    let rf = cfg
        .response_format
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let schema_format: Option<serde_json::Value> = rf.and_then(|r| {
        if !r.starts_with('{') {
            return None;
        }
        let v: serde_json::Value = serde_json::from_str(r).ok()?;
        if !v.is_object() {
            return None;
        }
        match v.get("type").and_then(|t| t.as_str()) {
            Some("json_schema") => v
                .get("json_schema")
                .and_then(|j| j.get("schema"))
                .cloned(),
            Some("json_object") => None,
            _ => Some(v),
        }
    });
    let json_mode = rf.is_some();

    /* Build with the OpenAI builder first (clears response_format if json);
     * suppress its top-level max field — the local wire carries the cap
     * in options.num_predict below. */
    let mut tmp = cfg.clone();
    if json_mode {
        tmp.response_format = None; /* we'll add format ourselves */
    }
    let base = build_openai_body_inner(&tmp, false);

    /* Build options + optional format patch — num_predict uses the same
     * dynamic cap (explicit config → model's published max output). */
    let num_predict = effective_max_output(cfg);
    let fmt = if let Some(schema) = &schema_format {
        format!(",\"format\":{}", schema)
    } else if json_mode {
        ",\"format\":\"json\"".to_string()
    } else {
        String::new()
    };
    let patch: String = if num_predict > 0 {
        format!(",\"options\":{{\"num_predict\":{}}}{}}}", num_predict, fmt)
    } else if !fmt.is_empty() {
        format!("{}}}", fmt)
    } else {
        /* no options, no json format, just put the closing brace back */
        "}".to_string()
    };

    /* strip trailing } of base, append patch */
    format!("{}{}", &base[..base.len() - 1], patch)
}

pub(crate) fn build_request_body(cfg: &AiRequestConfig) -> String {
    match effective_provider(cfg) {
        Provider::Anthropic => build_anthropic_body_v2(cfg),
        Provider::Local => build_ollama_body_v2(cfg),
        Provider::OpenAi => build_openai_body_v2(cfg),
        /* llama.cpp's HTTP server accepts the OpenAI chat body verbatim. */
        Provider::LlamaCpp => build_openai_body_v2(cfg),
        _ => build_openai_body_v2(cfg),
    }
}

pub(crate) fn build_openai_embed_body(cfg: &AiEmbedConfig) -> String {
    let mut body = format!(
        "{{\"model\":\"{}\",\"input\":[",
        json_escape(cfg.model.as_deref())
    );
    for (i, input) in cfg.inputs.iter().enumerate() {
        if i > 0 {
            body.push(',');
        }
        let es = json_escape(Some(input));
        body.push_str(&format!("\"{}\"", es));
    }
    body.push_str("]}");
    body
}

pub(crate) fn build_embed_body(cfg: &AiEmbedConfig) -> String {
    match cfg.provider {
        Provider::Local => build_openai_embed_body(cfg),
        /* llama.cpp serves /v1/embeddings with the OpenAI body shape too. */
        Provider::LlamaCpp => build_openai_embed_body(cfg),
        _ => build_openai_embed_body(cfg),
    }
}

