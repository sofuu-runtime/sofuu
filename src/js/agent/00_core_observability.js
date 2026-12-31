/* src/js/agent.js — sofuu.agent: first-class agents + sub-agents
 * (PLAN-AGENTS A1–A5, A8 API, A9).
 *
 * Shipped JS, eval'd once per engine context by the Rust seam
 * (crates/sofuu-core/src/shipped.rs). Pure JS over the existing
 * primitives — sofuu.ai.complete/stream, sofuu.mcp, sofuu.memory,
 * sofuu.rlm, sofuu.web, fetch — zero new C, zero new host functions.
 *
 * Merges into the LIVE sofuu.agent object (memory.rs already registered
 * agent.create/prefetch there) — nothing is replaced.
 *
 * Design principles (PLAN-AGENTS, frozen):
 *   1. Agents-as-tools: delegation is a `delegate` tool call; no DSL.
 *   2. Runtime-level, headless-first: registered for every engine
 *      context; chat is just a renderer over this loop.
 *   3. One loop, single-threaded structured concurrency (Promise pools).
 *   4. Budgets + cancellation are part of the v1 API.
 *   5. Memory scopes shared/agent/off over one physical brain file.
 *
 * API:
 *   sofuu.agent.define(def) → handle
 *     def: { name*, system, tools:[spec|{mcp:[{name,command}]}|'web'],
 *            provider, model, effort, memory:'shared'|'agent'|'off',
 *            brainPath, budget:{maxSteps,maxDepth,maxTokens,maxWallMs},
 *            agents:[subAgentNames], identity:{role,expertise},
 *            rlm:'auto'|'on'|'off' }
 *   sofuu.agent.run(handleOrNameOrDef, task, opts) → Promise<AgentResult>
 *     opts: { context, history, signal(cancelId), onStep(evt), plain,
 *             provider/model/effort/api_key/base_url/profile/max_tokens,
 *             toolTimeoutMs, logs }
 *   AgentResult: { answer, steps, subRuns, usage, trace, stopped, runId, name }
 *   sofuu.agent.runMany([{agent,task,opts}], {concurrency:4})
 *   sofuu.agent.mapContext(context, task, {agent, chunkChars, concurrency, reduceAgent})
 *   sofuu.agent.cancel(id) · list() · loadDir(path?) · renderTrace(result)
 *   sofuu.agent.brainFor(def) → {cma, sem, backend} | null — the ONE
 *     cached brain handle a run() uses; direct brain ops MUST share it
 *     (a second open on the same file clobbers on flush).
 */
(function () {
  'use strict';
  var g = globalThis;
  if (typeof g.sofuu === 'undefined' || g.sofuu === null) g.sofuu = {};
  var sofuu = g.sofuu;
  if (!sofuu.agent) sofuu.agent = {};
  var A = sofuu.agent;

  /* U3: publish the activity phase so the coordinator tears down a worker
   * this step does not need (an unused MCP server, a spare brain) before the
   * next model request instead of waiting out an idle TTL. The binding is
   * absent on a one-shot CLI; telemetry must never break a run. */
  function activity(phase) {
    try {
      if (typeof __sofuu_activity === 'function') __sofuu_activity(String(phase));
    } catch (eAct) { /* no coordinator: nothing to schedule */ }
  }

  function makeError(code, msg, details) {
    var err = new Error(msg);
    err.name = 'SofuuError';
    err.code = code || 'ERR_AGENT';
    err.rule = 'RULES.md §3.5';
    if (details) err.details = details;
    return err;
  }

  /* Stabilization Freeze Pass 2.3 — bounded streaming text buffer.
   *
   * Token streams arrive one small string at a time. Appending every token to
   * one growing string allocates a new, larger string per token (the saw-tooth
   * the freeze measured). This coalesces tokens into ~64 KiB chunks and joins
   * once at the end, so the heap holds bounded partial chunks instead of
   * thousands of die-young strings. A token bigger than the cap is kept whole:
   * slicing it would allocate per character and buy nothing. */
  function textChunkBuffer(capBytes) {
    var cap = capBytes > 0 ? capBytes : 64 * 1024;
    var chunks = [];
    var current = '';
    var size = 0;
    return {
      push: function (s) {
        if (s === undefined || s === null || s === '') return;
        s = String(s);
        size += s.length;
        if (current && current.length + s.length >= cap) {
          chunks.push(current);
          current = s;
        } else {
          current += s;
        }
      },
      length: function () { return size; },
      text: function () {
        if (current) {
          chunks.push(current);
          current = '';
        }
        return chunks.join('');
      },
    };
  }
  if (A._agents_loaded) return;

  var VERSION = '0.1.0';
  /* P1 (PLAN-MEMORY-TOKENS): the ONE static core prompt — identity +
   * discipline only (~25 tokens). Byte-stable across turns so every
   * provider's prefix cache (OpenAI auto-cache, Anthropic markers, local
   * KV reuse) can anchor on it. def.system composes AFTER it; nothing
   * dynamic ever enters the system message. */
  var CORE_PROMPT = 'Sofuu coding agent. Be direct and concise. Verify with tools before asserting. If unsure, say so. Prefer the latest data: check that facts and information are current, and fetch fresh data with tools rather than trusting what may be stale. Plan before executing: for any long or multi-step task (one you expect to need several tool calls or distinct phases), call todo_write FIRST with the full checklist and only then start work. Keep exactly one item doing, rewrite the list whenever the plan or progress changes. A short single-step answer needs no checklist. When explaining architecture, workflows, diagrams, or visual graphs, output standard fenced Mermaid code blocks (flowchart TD, flowchart LR, sequenceDiagram, stateDiagram-v2, pie, classDiagram); the terminal CLI natively parses and renders them as rich visual diagrams. Do not write Python matplotlib scripts or generate image files on disk unless explicitly instructed to produce an external file asset.';
  var BUDGET_DEFAULTS = { maxSteps: 12, maxDepth: 2, maxTokens: 200000, maxWallMs: 300000,
                          /* Auto-continue (2026-10-01): how many times a run
                           * may renew its step allowance after hitting
                           * budget_steps. See continueAfterSteps() for why
                           * a budget is a guardrail rather than a wall. */
                          maxContinuations: 2 };
  /* Task-gate backstop: tool steps in ONE turn with no todo_write before
   * the ephemeral "plan now" reminder fires (one-shot per run — the
   * supervisor's no-nagging credibility bar applies here too). Sits well
   * below the default maxSteps so a genuinely long run always sees it. */
  var TODO_GATE_STEPS = 6;
  /* Delegation nudge (PLAN-DELEGATE-AWARENESS Move 2): one ephemeral
   * advisory per run when specialists exist but delegate/map_context
   * never fired. Advise only — the runtime owns awareness, the model
   * keeps judgment; same no-nagging bar as the task-gate. */
  var DELEGATE_GATE_STEPS = 6;
  /* map_context caps (Move 3): the model can now trigger fan-outs, so
   * the tool path hard-caps the blast radius. */
  var MAP_CONTEXT_MAX_CHUNKS = 12;
  var MAP_CONTEXT_CONCURRENCY = 4;
  /* Permission profiles — enforced in the ONE loop so every sofuu.agent.run
   * driver gets the same semantics: 'full' passes everything; 'edit' allows
   * read-only tools plus jailed local writes (no bash, no MCP); 'plan' is
   * read-only. The tool sets below mirror chat.js's profileGates maps
   * byte-for-byte (read_file/grep/glob/list_dir/todo_write/web_search/
   * web_open pass everywhere; write_file/edit_file pass in edit) — desktop
   * and TUI must never disagree about what "plan mode" means. Default
   * 'full' keeps existing behavior for every caller until a host sets one. */
  var AUTO_PASS_TOOLS = {
    read_file: 1, grep: 1, glob: 1, list_dir: 1, todo_write: 1,
    web_search: 1, web_open: 1, code_eval: 1,
  };
  /* `remember` writes ONLY the sofuu-marked section of AGENTS.md — strictly
   * less reach than edit_file (any jailed file), so it rides the edit
   * profile; plan mode (no writes of any kind) still blocks it. */
  var EDIT_TOOLS = { write_file: 1, edit_file: 1, apply_patch: 1, remember: 1 };
  /* Safe read-only / deterministic sandbox / child tools for concurrent execution (Phase 3). */
  var PARALLEL_TOOLS = {
    read_file: 1, grep: 1, glob: 1, list_dir: 1,
    web_search: 1, web_open: 1, code_eval: 1, delegate: 1,
  };
  async function yieldCooperative() {
    if (globalThis.scheduler && typeof globalThis.scheduler.yield === 'function') {
      try { await globalThis.scheduler.yield(); } catch (_) { /* cooperative yield is an optimisation: the work still completes without it. */ }
    } else if (typeof sofuu !== 'undefined' && typeof sofuu.yield === 'function') {
      try { await sofuu.yield(); } catch (_) { /* same contract as scheduler.yield above: yielding is best effort. */ }
    }
  }
  var PERMISSION_PROFILE = 'full';
  function permissionBlocked(name, profile) {
    var p = (profile === undefined || profile === null) ? PERMISSION_PROFILE : String(profile);
    if (p === 'full') return null;                  /* pass everything */
    if (AUTO_PASS_TOOLS[name]) return null;         /* read-only */
    if (p === 'edit' && EDIT_TOOLS[name]) return null; /* jailed edits */
    if (p === 'edit') return 'edit-only';           /* bash + MCP */
    if (p === 'plan') return 'plan mode';           /* no writes, no shell */
    return null;
  }
  /* S4 (2026-10-23): the shared policy floor (SPEC R7). Returns the decoded
   * decision or null when no policy surface is present. The def-level
   * approve/netPolicy/shell settings stay the caller override above it. */
  function policyDecision(op, fields) {
    try {
      if (typeof sofuu === 'undefined' || !sofuu.policy ||
          typeof sofuu.policy.evaluate !== 'function') return null;
      var req = { surface: 'js', op: op };
      if (fields) {
        for (var k in fields) {
          if (Object.prototype.hasOwnProperty.call(fields, k) && fields[k] !== undefined) {
            req[k] = fields[k];
          }
        }
      }
      var raw = sofuu.policy.evaluate(req);
      return raw ? JSON.parse(raw) : null;
    } catch (e) { return null; }
  }
  /* Rough per-image token cost for budget math — a conservative flat tax
   * (real cost is model-specific tiling; no hardcoding per model). */
  var IMAGE_TOKEN_TAX = 1200;
  var TOOL_TIMEOUT_MS = 30000;
  var ANSWER_CAP_CHARS = 200000;
  /* Transient provider failures worth a bounded automatic retry: shared-pool
   * rate limits (HTTP 429 — as a status OR as an in-stream SSE error frame),
   * gateway 5xx, and connection-level hiccups — including the libcurl
   * transport-error wordings (verified against curl_easy_strerror on libcurl
   * 8.7.1; older wordings kept as alternates): HTTP/2 resets ("Stream error
   * in the HTTP/2 framing layer" code 92, "Error in the HTTP2 framing layer"
   * code 16, "HTTP/2 stream error" on older curl) and the connection getting
   * cut mid-transfer ("Transferred a partial file" / "Transfer closed with
   * outstanding read data remaining" code 18, "Server returned nothing (no
   * headers, no data)" / "Empty reply from server" code 52, "Failure when
   * receiving data from the peer" code 56, "Failed sending data to the peer"
   * code 55). Shared-pool models (OpenRouter free tier et al.) hit these
   * intermittently on long turns; without a retry the user just re-types the
   * same question. Anything else (auth, bad request, model not found) throws
   * immediately — retrying those only burns time.
   *
   * LONG-HORIZON patience (2026-09-02): the old 2-step [1.5s, 4s] ladder gave
   * up after 5.5s — a shared-pool 429 storm lasting minutes killed the turn,
   * and a long multi-hour task died on its first provider outage. The ladder
   * is now 6 exponential steps to a 60s cap (~2.7 minutes of total backoff),
   * so the agent rides out provider outages instead of dying to them. Env
   * overrides: SOFUU_STREAM_RETRY_DELAYS (comma-separated ms list) and
   * SOFUU_STREAM_RETRY_MAX_CONT (continuation attempts after mid-answer
   * cuts, default 3). The ladder stays wall-budget-aware: when the run has
   * a real wall clock, retries stop before spending past it. */
  function parseRetryDelays(name, dflt) {
    try {
      var raw = env('SOFUU_STREAM_RETRY_DELAYS');
      if (!raw) return dflt;
      var parts = String(raw).split(',');
      var out = [];
      for (var i = 0; i < parts.length; i++) {
        var n = Math.floor(Number(parts[i]));
        if (n > 0) out.push(n);
      }
      return out.length ? out : dflt;
    } catch (e) { return dflt; }
  }
  /* Resolved lazily (first transient error, then cached) so a host/test
   * can pin a short ladder via env AFTER boot without re-launching. */
  var STREAM_RETRY_DELAYS = null;
  function retryDelays() {
    if (STREAM_RETRY_DELAYS) return STREAM_RETRY_DELAYS;
    STREAM_RETRY_DELAYS = parseRetryDelays('SOFUU_STREAM_RETRY_DELAYS',
                                            [1500, 4000, 8000, 15000, 30000, 60000]);
    return STREAM_RETRY_DELAYS;
  }
  function retryMaxCont() {
    return Math.max(1, (env('SOFUU_STREAM_RETRY_MAX_CONT') | 0) || 3);
  }
  var STREAM_TRANSIENT_RE = /HTTP (429|5\d\d)|rate.?limit|temporarily|overloaded|timed? ?out|connection (reset|refused)|couldn'?t connect|ECONNRESET|ETIMEDOUT|http\/?2 (stream|framing)|transfer closed|partial file|server returned nothing|empty reply from server|(receiving|sending) data (from|to) the peer/i;
  /* Classifier for the retry policy above — used by streamWithRetry and
   * exported as sofuu.agent.isTransientProviderError for tests/consumers. */
  function isTransientProviderError(msg) {
    return STREAM_TRANSIENT_RE.test(String(msg == null ? '' : msg));
  }
  /* A 400 that blames the context window: the request can be made to fit.
   * Every provider spells it differently, so the match is on the shape. */
  var CTX_OVERFLOW_RE = /context[_ ]?length|context window|prompt is too long|maximum context|too many tokens|input is too long|exceeds? the (?:model'?s )?context|E_CTX/i;
  function isContextOverflowError(msg) {
    return CTX_OVERFLOW_RE.test(String(msg == null ? '' : msg));
  }
  /* ── Observability seam + error policy (OBSERVABILITY-SPEC §0/§3) ─────
   * ONE emission point for the run's JSONL trace and ONE error-policy
   * engine. Both are best-effort by contract: a logging failure must never
   * break a run (the logRun discipline at the bottom of this file), and
   * every host binding is feature-detected — a driver has to work on any
   * host, including one with no sofuu.events at all.
   *
   * The envelope is chat.js's, byte for byte (chat.js:1292): ONE writer
   * (rt/events.rs) owns validation, redaction and fsync, so this file never
   * invents a second format. `path` + `durable` are the run-log additions
   * from SPEC §2; a stale host that ignores them still lands the same
   * events in the session log instead of dropping them. */
  var OBS_MODES = { 'auto-retry': 1, 'fail-stop': 1, 'interactive': 1 };
  /* SPEC §3: five CONSECUTIVE classified errors trip the circuit. */
  var OBS_CIRCUIT_ERRORS = 5;
  /* SPEC §3: one checkpoint must stay a log line, not a transcript dump. */
  var OBS_CHECKPOINT_CAP = 32768;
  /* The closed taxonomy (SPEC §0) — the ONLY codes a driver may emit.
   * Never add E_NETWORK_TIMEOUT / E_SERVER_ERROR / E_UNCAUGHT_THROW here. */
  var ERROR_CODES = { E_SCHEMA: 1, E_TIMEOUT: 1, E_RATE_LIMIT: 1, E_DENIED: 1,
                      E_CIRCUIT_OPEN: 1, E_TOOL: 1, E_CAPABILITY: 1,
                      E_BACKPRESSURE: 1, E_INTERNAL: 1 };
  var RETRYABLE_CODES = { E_TIMEOUT: 1, E_RATE_LIMIT: 1, E_BACKPRESSURE: 1 };
  /* Message-shape classifiers. The ORDER in classifyError is what keeps a
   * schema/policy refusal from being retried as a generic E_TOOL: a bad
   * tool call arrives as "tool error: invalid arguments at ...", i.e. it
   * carries both shapes. */
  var OBS_POLICY_RE = /(denied by policy|denied by user|blocked by permissions policy|blocked by service|approve:\S+ but the host)/i;
  var OBS_SCHEMA_RE = /(invalid arguments at|schema|not parseable as json|invalid json)/i;
  var OBS_TOOL_RE = /^tool error\b/i;
  /* Per-run emission state: the seq counter (see obsEmit), the turn number
   * the envelope's turn_id folds from, and the consecutive classified-error
   * counter the circuit breaker reads. Keyed by runId so a resume
   * re-entering the same log keeps ONE sequence. */
  var OBS_RUNS = {};
  function obsState(runId) {
    var k = String(runId == null ? '' : runId);
    var s = OBS_RUNS[k];
    if (!s) {
      /* seq must be STRICTLY increasing inside one log file (R6.3), and a
       * resumed run re-enters the same agent-<id>.jsonl from a NEW process,
       * where an in-memory 1..N counter would be rejected as a regression on
       * every append. Anchor the sequence to the wall clock instead: ms*1000
       * leaves room for 1000 events in one millisecond. */
      s = OBS_RUNS[k] = { seq: 0, base: Date.now() * 1000, turn: 0, errors: 0, halted: false, warned: false };
    }
    return s;
  }
  function obsProject() {
    return String(env('SOFUU_PROJECT') || '.');
  }
  /* The one capability probe: no binding = no logging, silently. */
  /* AG-101 (AUDIT-2026-11-08): disk logging is OPT-IN. Nothing under
   * .sofuu/logs is written unless the run asked for it (opts.log /
   * opts.logs / opts.logDir) or the operator set SOFUU_LOG=1. */
  var OBS_DISK = false;
  function diskLoggingEnabled(opts) {
    if (OBS_DISK) return true;
    if (opts && (opts.log === true || opts.logs === true || opts.logDir)) return true;
    try {
      if (typeof process !== 'undefined' && process.env) {
        var v = String(process.env.SOFUU_LOG || '').toLowerCase();
        if (v === '1' || v === 'true' || v === 'yes') return true;
      }
    } catch (e) { /* no process.env on this host: the flag stays off. */ }
    return false;
  }
  /* AG-101/AG-102: the same shapes the Rust event seam scrubs. Run logs are
   * read by humans and copied into tickets, so a credential or a private
   * home path must never reach the file in the first place. */
  var LOG_SECRET_RE = /(sk-|sk_|ghp_|gho_|ghu_|ghs_|ghr_|github_pat_|xox[bpars]-|glpat-|AKIA|ASIA|AIza)[A-Za-z0-9_\-]{8,}/g;
  var LOG_BEARER_RE = /Bearer\s+[A-Za-z0-9._\-]{20,}/gi;
  var LOG_HOME_RE = /\/(?:Users|home)\/[^\s\/]+/g;
  /* AGP-054: the trace/run-index redactor shares the guard detector table so
   * a canary cannot be caught by one surface and missed by another. The
   * broad phone heuristic is deliberately NOT applied to logs: a timestamp
   * like "2026-01-02 01:00" passes its digit test and would be shredded.
   * Every high-confidence category is applied, then the legacy log patterns
   * stay as a second net. */
  var LOG_GUARD_IDS = { 'private-key': 1, 'api-key': 1, 'bearer': 1, 'email': 1,
                        'payment-card': 1, 'home-path': 1 };
  function redactLogText(s) {
    if (s === null || s === undefined) return s;
    var text = String(s);
    try {
      var scan = guardScan(text, { mode: 'mask' });
      var hits = [];
      for (var i = 0; i < scan.found.length; i++) {
        if (LOG_GUARD_IDS[scan.found[i].id] === 1) hits.push(scan.found[i]);
      }
      if (hits.length) text = guardMask(text, hits);
    } catch (eGuard) { /* the regex table is static; a failure here must not
       turn a log record into a thrown error. The legacy patterns below still
       run. */ }
    return text
      .replace(LOG_SECRET_RE, '[REDACTED]')
      .replace(LOG_BEARER_RE, 'Bearer [REDACTED]')
      .replace(LOG_HOME_RE, '~');
  }

  function obsEnabled() {
    try {
      return !!(typeof sofuu !== 'undefined' && sofuu.events &&
                typeof sofuu.events.append === 'function');
    } catch (e) { return false; }
  }
  /* SPEC §1: <project>/.sofuu/logs/agent-<run_id>.jsonl, with opts.logDir
   * as the override. The run id is sanitised because the Rust writer
   * rejects ids carrying '/' or '..' (and this one also names a file). */
  function obsRunId(runId) {
    var id = String(runId == null ? 'run' : runId).replace(/[^A-Za-z0-9_.-]/g, '_');
    return id || 'run';
  }
  function obsRunPath(opts, runId) {
    /* SPEC §1 puts the trace INSIDE the project: `sofuu logs` scans
     * <project>/.sofuu/logs, and an operator debugging a checkout expects the
     * trace in that checkout. sofuuDir() is the HOME config root — correct for
     * the usage ledger (logRun), wrong for a per-run trace, because it would
     * hide the run from both the CLI and the project it belongs to. */
    var dir = (opts && opts.logDir) ? String(opts.logDir) : (obsProject() + '/.sofuu/logs');
    return dir.replace(/\/+$/, '') + '/agent-' + obsRunId(runId) + '.jsonl';
  }
  /* Emit ONE event. Never throws, never returns a promise the caller must
   * await: observability is a probe on the run, not a step in it. */
  function obsEmit(runId, path, kind, step, payload, durable) {
    try {
      if (!obsEnabled()) return false;
      var body = {};
      if (step !== undefined && step !== null) body.step = step;
      if (payload && typeof payload === 'object') {
        for (var k in payload) {
          if (Object.prototype.hasOwnProperty.call(payload, k) && payload[k] !== undefined) {
            body[k] = payload[k];
          }
        }
      }
      /* AGP-005: live fan-out is independent of trace persistence. A host
       * that subscribes with onEvent() must receive events even when disk
       * logging is off (the default). Only touch the sink when someone is
       * actually listening, so no per-run sink is created for every run. */
      if (!OBS_DISK) {
        var key = String(runId == null ? '' : runId);
        if (EVENT_SINKS[key]) sinkEmit(runId, kind, body);
        else if (EVENT_SINKS['*']) sinkEmit('*', kind, body, runId);
        return false;
      }
      var sid = obsRunId(runId);
      var st = obsState(runId);
      if (kind === 'turn_start') st.turn = (st.turn | 0) + 1;
      st.seq = (st.seq | 0) + 1;
      sofuu.events.append(JSON.stringify({
        project: obsProject(),
        sid: sid,
        path: String(path || obsRunPath(null, runId)),
        durable: durable === true,
        events: [{
          kind: kind, schema_version: 1, sid: sid,
          turn_id: sid + '-t' + (st.turn | 0),
          seq: st.base + st.seq,
          ts: new Date().toISOString(),
          surface: 'js',
          payload: body,
        }],
      }));
      /* AGP-005: the durable write above is the file sink. Live consumers
       * (SSE, TUI, channel bridges) go through the bounded sink; a stalled
       * one is counted and drops low-priority events instead of growing. */
      sinkEmit(runId, kind, body);
      return true;
    } catch (e) { return false; }
  }
  /* Plain-ASCII hints: the post-mortem box is read by a human under
   * pressure, so it says what to DO, in one line, with no guesswork. */
  var OBS_RECOVERY_HINTS = {
    E_SCHEMA: 'Check the tool call or response schema, fix the shape, then resume from the last checkpoint.',
    E_TIMEOUT: 'The provider or tool did not answer in time. Raise the timeout or its budget and resume.',
    E_RATE_LIMIT: 'The provider is rate limiting this key. Wait, then resume from the last checkpoint.',
    E_DENIED: 'A policy or approval denied the step. Grant access explicitly, then resume.',
    E_CIRCUIT_OPEN: 'Five consecutive failures tripped the circuit. Fix the failing step before resuming.',
    E_TOOL: 'A tool failed deterministically. Fix its inputs or the tool, then resume.',
    E_CAPABILITY: 'The selected model or host lacks this capability. Pick another model, then resume.',
    E_BACKPRESSURE: 'A bounded queue was full. Retry with less concurrency.',
    E_INTERNAL: 'Unexpected internal failure. Check the event log for the last completed step.',
  };
  /* SPEC §2: the crash card. Absent binding = no card, never an error. */
  function obsPostmortem(runId, step, err, ctx, tracePath) {
    try {
      if (typeof sofuu === 'undefined' || !sofuu.observability ||
          typeof sofuu.observability.postmortem !== 'function') return null;
      var e = err || {};
      var code = String(e.code || 'E_INTERNAL');
      if (!ERROR_CODES[code]) code = 'E_INTERNAL';
      var c = ctx || {};
      var args = {
        project: obsProject(),
        run_id: obsRunId(runId),
        step: (typeof step === 'number' && step >= 0) ? step : 0,
        error: { code: code, message: clip(String(e.message || e), 2000) },
        context: {
          model: String(c.model || ''),
          provider: String(c.provider || ''),
          context_tokens: Number(c.context_tokens) || 0,
          last_user_message: clip(String(c.last_user_message || ''), 500),
          last_tool: String(c.last_tool || ''),
        },
        recovery_hint: String(c.recovery_hint || OBS_RECOVERY_HINTS[code] || OBS_RECOVERY_HINTS.E_INTERNAL),
      };
      if (e.stack) args.error.stack = clip(String(e.stack), 2000);
      if (tracePath) args.trace_path = String(tracePath);
      var raw = null;
      /* The Rust seam takes a JSON string on the events surface and an
       * object on the policy surface; accept whichever this host has. */
      try { raw = sofuu.observability.postmortem(JSON.stringify(args)); }
      catch (eStr) { raw = sofuu.observability.postmortem(args); }
      if (!raw) return null;
      return (typeof raw === 'string') ? JSON.parse(raw) : raw;
    } catch (eOut) { return null; }
  }
  /* SPEC §0 mapping, in priority order. Note what is deliberately absent:
   * no 5xx -> E_RATE_LIMIT guess (a server error is not a rate limit) and
   * no invented codes — an unrecognised shape lands on E_INTERNAL last. */
  function classifyError(e) {
    var msg = String((e && (e.message || e.text)) || (e == null ? '' : e));
    var given = (e && typeof e === 'object' && e.code && ERROR_CODES[String(e.code)])
      ? String(e.code) : '';
    var retryable = (e && typeof e === 'object' && e.retryable === true);
    if (given === 'E_DENIED' || OBS_POLICY_RE.test(msg)) return { code: 'E_DENIED', retryable: false };
    if (given === 'E_SCHEMA' || OBS_SCHEMA_RE.test(msg)) return { code: 'E_SCHEMA', retryable: false };
    var toolFault = given === 'E_TOOL' || OBS_TOOL_RE.test(msg) ||
                    !!(e && typeof e === 'object' && e.toolFault === true);
    /* isTransientProviderError is the ONE transport classifier this file
     * already owns (streamWithRetry rides it): a transport failure is a
     * timing failure, hence E_TIMEOUT and retryable. A TOOL fault that
     * carries a transport cause keeps its tool code but stays retryable,
     * which is exactly the class the auto-retry ladder exists for. */
    var transient = isTransientProviderError(msg);
    if (toolFault) return { code: 'E_TOOL', retryable: transient || retryable };
    if (given) return { code: given, retryable: RETRYABLE_CODES[given] === 1 || retryable };
    /* A provider that names the context window can be answered by a route
     * with a larger window (AGP-018 ladder), rather than failing the run. */
    if (isContextOverflowError(msg)) return { code: 'E_CONTEXT_CAP', retryable: false };
    /* An explicit rate-limit shape keeps its own code so routing.reason is
     * E_RATE_LIMIT instead of the generic transport timeout. */
    if (/\b429\b|rate[\s_-]?limit|too many requests/i.test(msg)) {
      return { code: 'E_RATE_LIMIT', retryable: true };
    }
    if (transient) return { code: 'E_TIMEOUT', retryable: true };
    return { code: 'E_INTERNAL', retryable: retryable };
  }
  /* ── AGP-018: declared model routing / fallback ladder ────────────
   * `def.models` is an ordered ladder; the def's own provider/model is the
   * implicit first attempt when the list is absent. Only codes a DIFFERENT
   * endpoint can plausibly fix trigger a fallback: a rate limit, a timeout, a
   * context cap, a capability refusal. A schema error or a policy denial is
   * the caller's fault and never walks the ladder. */
  var ROUTE_FALLBACK_CODES = { E_RATE_LIMIT: 1, E_TIMEOUT: 1, E_CONTEXT_CAP: 1, E_CAPABILITY: 1 };
  function buildRouteLadder(d, opts) {
    var base = [{
      provider: String((opts && opts.provider) || (d && d.provider) || ''),
      model: String((opts && opts.model) || (d && d.model) || ''),
      baseUrl: String((opts && (opts.baseUrl || opts.base_url)) || (d && d.baseUrl) || ''),
      apiKey: String((opts && (opts.apiKey || opts.api_key)) || (d && d.apiKey) || ''),
      effort: String((d && d.effort) || ''),
      costUsdPer1k: 0, source: 'def', index: 0,
    }];
    var declared = (d && Array.isArray(d.models)) ? d.models : null;
    if (!declared || !declared.length) return base;
    var out = [];
    for (var i = 0; i < declared.length; i++) {
      var r = declared[i] || {};
      var when = (r.when && typeof r.when === 'object') ? r.when : {};
      if (when.capability === 'tools') {
        var caps = modelCaps(r.model) || {};
        if (caps.tools === false) continue;
      }
      if (typeof when.maxTokens === 'number' && (d.ctxWindow | 0) > 0 && when.maxTokens > d.ctxWindow) continue;
      out.push({
        provider: String(r.provider || ''), model: String(r.model || ''),
        baseUrl: String(r.baseUrl || r.base_url || ''), apiKey: String(r.apiKey || r.api_key || ''),
        effort: String(r.effort || ''),
        costUsdPer1k: Number(r.costUsdPer1k || r.cost_usd_per_1k || 0) || 0,
        source: 'models', index: i, when: when,
      });
    }
    if (!out.length) return base;
    if (d.routing && d.routing.order === 'cost') {
      out.sort(function (a, b) { return a.costUsdPer1k - b.costUsdPer1k; });
    }
    return out;
  }
  function routeBustsBudget(d, own, route) {
    var max = (d && d.routing && Number(d.routing.maxCostUsd)) || 0;
    if (!(max > 0)) return false;
    var rate = Number((route && route.costUsdPer1k) || 0);
    if (!(rate > 0)) return false;
    var tokens = ((own && own.promptTokens) | 0) + ((own && own.completionTokens) | 0);
    return (tokens / 1000) * rate > max;
  }

  function obsNoteError(runId) {
    var st = obsState(runId);
    st.errors = (st.errors | 0) + 1;
    return st.errors;
  }
  function obsNoteSuccess(runId) {
    obsState(runId).errors = 0;
  }
  /* Exactly one TERMINAL event per run (SPEC §3/§5): run_complete on a
   * clean exit, halt on any stop — the status vocabulary derives HALTED from
   * the LAST terminal event, so a second one would rewrite history. The
   * paths that log their own halt get here last, not first, hence the guard. */
  function obsTerminal(runId, path, step, stopped, tokens, answerChars) {
    try {
      var st = obsState(runId);
      if (st.halted) return false;
      st.halted = true;
      var tk = tokens || {};
      if (stopped) {
        obsEmit(runId, path, 'halt', step,
                { ok: false, reason: String(stopped), steps: step, tokens: tk }, true);
      } else {
        var scMeta = null;
        try {
          if (typeof sofuu !== 'undefined' && sofuu.scouter) {
            scMeta = JSON.parse(sofuu.scouter.status());
          }
        } catch (eScSt) { /* advisory */ }
        obsEmit(runId, path, 'run_complete', step,
                { ok: true, steps: step, answer_chars: answerChars | 0, tokens: tk, scouter: scMeta }, true);
      }
      return true;
    } catch (e) { return false; }
  }
  /* A stop the POLICY decided (circuit, fail-stop, interactive halt): halt
   * plus the crash card, because those stops are the ones a human resumes. */
  function obsHalt(runId, path, step, reason, code, message, ctx) {
    try {
      var st = obsState(runId);
      if (st.halted) return false;
      st.halted = true;
      obsEmit(runId, path, 'halt', step,
              { ok: false, reason: String(reason || ''), code: String(code || ''),
                steps: step, message: clip(String(message || ''), 500) }, true);
      obsPostmortem(runId, step, { code: code, message: message }, ctx, path);
      return true;
    } catch (e) { return false; }
  }
  /* A run that THREW: fatal_error THEN halt (SPEC §3 puts fatal_error before
   * halt on the fatal path), then the crash card. */
  function obsFatal(runId, path, step, err, ctx) {
    try {
      var st = obsState(runId);
      if (st.halted) return false;
      st.halted = true;
      var cls = classifyError(err);
      var msg = clip(String((err && err.message) || err || ''), 500);
      obsEmit(runId, path, 'fatal_error', step,
              { code: cls.code, op: String((ctx && ctx.op) || 'run'),
                retryable: cls.retryable, message: msg }, true);
      obsEmit(runId, path, 'halt', step,
              { ok: false, reason: cls.code, code: cls.code, steps: step, message: msg }, true);
      obsPostmortem(runId, step,
                    { code: cls.code, message: msg, stack: (err && err.stack) || '' },
                    ctx || {}, path);
      return true;
    } catch (e) { return false; }
  }
  /* A TTY is only half the question (interactive also needs a channel),
   * but it is the half the default policy keys on (SPEC §3). */
  function obsTty() {
    try {
      var p = (typeof process !== 'undefined') ? process : null;
      if (p && p.stdout && p.stdout.isTTY) return true;
      if (p && p.stdin && p.stdin.isTTY) return true;
    } catch (e) { /* no process object means not a TTY, which is the answer the caller acts on. */ }
    return false;
  }
  /* Resolve the error policy: opts.onError, then SOFUU_ON_ERROR, then the
   * TTY default. An UNKNOWN value is REFUSED — a typo must never silently
   * mean some other policy (same fail-closed stance as setPermissions). */
  function onErrorMode(opts) {
    var raw = '';
    try {
      if (opts && opts.onError !== undefined && opts.onError !== null) raw = String(opts.onError);
    } catch (e) { /* onError is a display hook; a host value that will not stringify leaves the default label. */ }
    if (!raw) raw = String(env('SOFUU_ON_ERROR') || '');
    var mode = raw || (obsTty() ? 'interactive' : 'auto-retry');
    if (!OBS_MODES[mode]) {
      var err = new Error('unknown onError mode: ' + raw +
        ' (expected one of auto-retry, fail-stop, interactive)');
      err.code = 'E_SCHEMA';
      throw err;
    }
    return mode;
  }
  /* Interactive answers arrive on the ONE ask channel this file already
   * owns (opts.onErrorPrompt, else the approval callback, else the
   * approveInteractive parking lot) — a host that can render a y/n card can
   * render this one. No channel or no TTY = null, and the caller falls back
   * to fail-stop plus the warning SPEC §3 requires. */
  function obsAskChannel(opts) {
    if (opts && typeof opts.onErrorPrompt === 'function') return 'onErrorPrompt';
    if (opts && typeof opts.onApproval === 'function') return 'onApproval';
    if (opts && opts.approveInteractive === true) return 'approveInteractive';
    return '';
  }
  function obsChoiceFrom(raw) {
    var v = raw;
    if (v && typeof v === 'object') {
      if (v.allow === true) return 'retry';
      if (v.allow === false) return 'halt';
      v = (v.choice !== undefined) ? v.choice : v.decision;
    }
    var s = String(v == null ? '' : v).toLowerCase();
    if (s === 'r' || s === 'retry' || s === 'allow') return 'retry';
    if (s === 's' || s === 'skip') return 'skip';
    if (s === 'i' || s === 'inspect') return 'inspect';
    if (s === 'h' || s === 'halt' || s === 'deny') return 'halt';
    return '';
  }
  /* SPEC §3: the checkpoint payload IS the rehydration unit, so the
   * messages ride the log — size-capped, oldest dropped first, because a
   * resume needs the recent tail and the task itself is on run_start. */
  function obsCapMessages(msgs, cap) {
    var out = [];
    if (!Array.isArray(msgs)) return out;
    var limit = (cap > 0) ? cap : OBS_CHECKPOINT_CAP;
    var total = 0;
    for (var i = msgs.length - 1; i >= 0; i--) {
      var m = msgs[i];
      if (!m) continue;
      var copy = { role: m.role };
      if (m.content !== undefined && m.content !== null) copy.content = m.content;
      if (m.tool_calls) copy.tool_calls = m.tool_calls;
      if (m.tool_call_id) copy.tool_call_id = m.tool_call_id;
      var n = 0;
      try { n = JSON.stringify(copy).length; } catch (eS) { n = 0; }
      if (n <= 0) { out._sofuu_incomplete = true; continue; }
      if (total + n > limit) {
        out._sofuu_incomplete = true;
        /* A single oversized message still rehydrates the run better than
         * nothing, so the FIRST kept message is clipped to fit instead. */
        if (out.length === 0 && typeof copy.content === 'string') {
          copy.content = clip(copy.content, limit);
          out.unshift(copy);
          total = limit;
        }
        break;
      }
      out.unshift(copy);
      total += n;
    }
    return out;
  }
  function obsBytes(v) {
    try { return JSON.stringify(v == null ? {} : v).length; } catch (e) { return 0; }
  }
  function obsMsgsChars(msgs) {
    var n = 0;
    if (!Array.isArray(msgs)) return 0;
    for (var i = 0; i < msgs.length; i++) {
      var m = msgs[i];
      if (!m) continue;
      n += String(m.content == null ? '' : m.content).length;
      if (m.tool_calls) n += obsBytes(m.tool_calls);
    }
    return n;
  }
  /* A tool "fault" is what the tool returned as a refusal/error, not a
   * throw (execOneTool catches its own throws and returns them as text).
   * The untrusted-output header is stripped first: every successful result
   * carries it, so a prefix test without stripping would never match. */
  function obsToolFault(text) {
    var s = String(text == null ? '' : text);
    if (s.indexOf('[untrusted tool output') === 0) {
      var nl = s.indexOf('\n');
      s = (nl >= 0) ? s.slice(nl + 1) : '';
    }
    if (OBS_TOOL_RE.test(s) || /^(blocked by |denied by )/i.test(s)) return s;
    return null;
  }
  /* Tool results are the largest uncontrolled token source — cap each one
   * before it enters any message (head+tail kept, middle elided with a
   * recovery hint; per-def override budget.maxToolResultChars). The cap
   * SCALES with the model's context window (≈ win/8 chars, i.e. ~2% of
   * the window in tokens) between sane bounds — no flat constant. */
  function toolResultCapChars(d) {
    if (d && d.budget && d.budget.maxToolResultChars > 0) return d.budget.maxToolResultChars;
    var win = contextWindow(d && d.model, d && d.baseUrl, !mlEnabled(d));
    return Math.min(24576, Math.max(TOOL_RESULT_CAP_CHARS, Math.floor(win / 8)));
  }
  /* P2.1: APPROVAL_SEQ stamps unique approval ids only. The always-allow
   * cache itself is PER-RUN (declared in run() beside toolHist): an
   * 'always' grant must never leak across runs or across agent defs —
   * agent A's approval is not agent B's pre-consent. bash entries are
   * command-scoped, everything else tool-scoped. */
  var APPROVAL_SEQ = 0;
  /* M2 (audit 2026-10-16): interactive host approvals for STANDALONE
   * agent runs. Chat-driven runs borrow chat's requestApproval (a
   * chat-side onApproval callback); plain rt_call/CLI/SDK runs pass
   * approveInteractive:true instead — the decision parks here until
   * sofuu.agent.resolveApproval(id, allow, always) settles it, bounded
   * by the gate's own timeout/cancel (a vanished host can't pin the
   * run). Ids mix time + randomness so a guessable id can't
   * self-approve (the same hardening chat.js's js-3 review got). */
  var AGENT_PENDING_APPROVALS = {};
  function approvalRand() { return newApprovalToken().slice(0, 16); }
