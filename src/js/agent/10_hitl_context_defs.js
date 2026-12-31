  /* ── P4 async HITL (PLAN-AUTONOMOUS-REACTIVE-RUNTIME) ────────────────
   * A background run that needs a human decision parks its exact
   * conversation state in the operational state store (`sofuu.state`,
   * namespace `agent-approvals`) and returns. The approval token only ever
   * goes to the host callback (or an authenticated HTTP response); it is
   * never emitted into the run log. Resolution validates the token in
   * constant time, refuses an expired checkpoint, consumes it exactly once
   * and re-runs the parked tool call through the SAME policy floor. */
  var APPROVAL_MODES = { deny: 1, interactive: 1, async: 1 };
  var APPROVAL_NAMESPACE = 'agent-approvals';
  function approvalModeOf(opts, d) {
    var mode = String((opts && opts.approvalMode) || (d && d.approvalMode) || '');
    if (!mode) {
      mode = (opts && (typeof opts.onApproval === 'function' || opts.approveInteractive === true))
        ? 'interactive' : 'deny';
    }
    if (!APPROVAL_MODES[mode]) {
      throw makeError('E_INVALID_ARGS',
        'approvalMode must be interactive | async | deny (got \'' + mode + '\')');
    }
    return mode;
  }
  function newApprovalToken() {
    if (!sofuu.crypto || typeof sofuu.crypto.randomFill !== 'function') {
      throw makeError('E_CRYPTO_RNG', 'approval requires OS entropy');
    }
    var bytes = new Uint8Array(32);
    sofuu.crypto.randomFill(bytes);
    var token = '';
    for (var i = 0; i < bytes.length; i++) token += bytes[i].toString(16).padStart(2, '0');
    return token;
  }
  /* Constant-time equality: a length leak is unavoidable in JS, but no
   * early return may reveal the first differing byte. */
  function approvalTokenEq(a, b) {
    var x = String(a == null ? '' : a);
    var y = String(b == null ? '' : b);
    if (x.length !== y.length) return false;
    var diff = 0;
    for (var i = 0; i < x.length; i++) diff |= (x.charCodeAt(i) ^ y.charCodeAt(i));
    return diff === 0;
  }
  function approvalMetadata(op, id, value, opts) {
    if (!sofuu.session || typeof sofuu.session._operational !== 'function') {
      throw makeError('E_CAPABILITY', 'approval requires SQLite operational metadata');
    }
    var request = { op: op, id: id, value: value,
      namespace: (opts && opts.approvalNamespace) || APPROVAL_NAMESPACE,
      root: opts && opts.approvalStateRoot };
    var reply = JSON.parse(sofuu.session._operational(JSON.stringify(request)));
    if (!reply.ok) {
      var message = String(reply.message || 'approval storage failed');
      throw makeError(message.indexOf('E_') === 0 ? message.split(':')[0] : 'E_STORAGE', message);
    }
    return reply.value;
  }
  function approvalKey(runId) { return 'run:' + String(runId); }
  function loadApprovalCheckpoint(runId, opts) {
    if (!sofuu.session || typeof sofuu.session._operational !== 'function') return null;
    return approvalMetadata('approval_get', approvalKey(runId), null, opts);
  }
  function saveApprovalCheckpoint(cp, opts) {
    if (!approvalMetadata('approval_put', approvalKey(cp.runId), cp, opts)) {
      throw makeError('E_APPROVAL_PENDING', 'the approval checkpoint was already stored');
    }
  }
  /* Permission profiles are ordered by reach: plan < edit < full. A resume
   * may only ever narrow the originating run's snapshot, never widen it. */
  var PROFILE_RANK = { plan: 0, edit: 1, full: 2 };
  function stricterProfile(a, b) {
    var x = PROFILE_RANK[String(a)] === undefined ? 2 : PROFILE_RANK[String(a)];
    var y = PROFILE_RANK[String(b)] === undefined ? 2 : PROFILE_RANK[String(b)];
    return x <= y ? (String(a) in PROFILE_RANK ? String(a) : 'full')
                  : (String(b) in PROFILE_RANK ? String(b) : 'full');
  }
  var TOOL_RESULT_CAP_CHARS = 4000; /* floor for tiny windows */
  var TOOL_RESULT_HEAD_RATIO = 0.7;
  var TOOL_RESULT_TAIL_RATIO = 0.2;
  /* P1.4 progressive tool schemas: when the serialized toolset (usually a
   * big MCP list) costs more than this roughly-many tokens, the WIRE
   * carries slim specs (name + one-liner, empty schema) for the large
   * tail plus a `tool_schema` meta-tool; calling a slim tool escalates it
   * to a full schema and the round re-streams once. Core/inline tools
   * always ride full. d.toolsMode: 'auto' (default, threshold) |
   * 'progressive' (always) | 'full' (never). */
  var PROGRESSIVE_TOOL_THRESHOLD_TK = 1200;
  var PROGRESSIVE_SLIM_DESC_CHARS = 110;
  /* Always-full specs: user-authored inline tools, the injected meta/
   * delegate layer, and the checklist tool — small and load-bearing. */
  var PROGRESSIVE_KEEP_FULL = {
    remember: 1, delegate: 1, map_context: 1, todo_write: 1, tool_schema: 1,
  };

  /* ══ Track P0-B: Multi-Layer Context Compression ═════════════════════════ */
  /* MS3 schema dedup: every provider round used to rebuild the minified
   * schema of every tool, so a 20-tool run allocated 20 fresh trees per
   * round. The minified form is a pure function of the source spec (which
   * `define` recreates when a caller changes it), so cache it by identity.
   * Inline tools get a new object per define → a new entry; builtin specs
   * are module-stable → one shared tree for the life of the process. */
  var MINIFIED_SCHEMA_CACHE = (typeof WeakMap === 'function') ? new WeakMap() : null;
  var MINIFIED_SCHEMA_HITS = 0;
  function minifyToolSchema(spec) {
    if (!spec || typeof spec !== 'object') return spec;
    if (MINIFIED_SCHEMA_CACHE) {
      var hit = MINIFIED_SCHEMA_CACHE.get(spec);
      if (hit !== undefined) { MINIFIED_SCHEMA_HITS++; return hit; }
    }
    /* M4.6 (D04): the cross-object cache lives in Rust under a bounded
     * LeaseGuard store (sofuu.schemaCache) — a WeakMap miss for an
     * identical schema shape is served natively and the lease released. */
    var natKey = '';
    if (typeof sofuu !== 'undefined' && sofuu.schemaCache &&
        typeof sofuu.schemaCache.acquire === 'function') {
      try {
        var rawKey = String(spec.name || '') + '|' + String(spec.description || '') + '|' +
          JSON.stringify((spec.parameters && typeof spec.parameters === 'object') ? spec.parameters : {});
        natKey = rawKey.length > 420 ? ('h:' + argsDigest(rawKey)) : rawKey;
        var natRaw = sofuu.schemaCache.acquire(natKey);
        var nat = (typeof natRaw === 'string') ? JSON.parse(natRaw) : natRaw;
        if (nat && nat.ok && typeof nat.value === 'string') {
          var parsedHit = null;
          try { parsedHit = JSON.parse(nat.value); } catch (eNatParse) { parsedHit = null; }
          try { sofuu.schemaCache.release(natKey, nat.lease); } catch (eNatRel) { /* lease expires by TTL anyway */ }
          if (parsedHit && typeof parsedHit === 'object') {
            MINIFIED_SCHEMA_HITS++;
            if (MINIFIED_SCHEMA_CACHE) MINIFIED_SCHEMA_CACHE.set(spec, parsedHit);
            return parsedHit;
          }
        }
      } catch (eNat) { /* native cache is a speed layer; never a failure. */ }
    }
    var out = {
      name: spec.name,
      description: clip(String(spec.description || ''), 160),
    };
    if (spec.parameters && typeof spec.parameters === 'object') {
      var p = spec.parameters;
      var props = {};
      var origProps = p.properties || {};
      for (var k in origProps) {
        if (!Object.prototype.hasOwnProperty.call(origProps, k)) continue;
        var prop = origProps[k];
        if (!prop || typeof prop !== 'object') continue;
        var cleanProp = {
          type: prop.type || 'string',
        };
        if (prop.description) {
          var d = String(prop.description).split(/[\r\n.]/)[0].trim();
          cleanProp.description = d.length > 85 ? d.slice(0, 82) + '…' : d;
        }
        if (Array.isArray(prop.enum)) cleanProp.enum = prop.enum;
        if (prop.items && typeof prop.items === 'object') {
          cleanProp.items = { type: prop.items.type || 'string' };
        }
        props[k] = cleanProp;
      }
      out.parameters = {
        type: 'object',
        properties: props,
      };
      if (Array.isArray(p.required) && p.required.length) {
        out.parameters.required = p.required;
      }
    }
    if (MINIFIED_SCHEMA_CACHE) MINIFIED_SCHEMA_CACHE.set(spec, out);
    if (natKey && typeof sofuu !== 'undefined' && sofuu.schemaCache &&
        typeof sofuu.schemaCache.put === 'function') {
      try { sofuu.schemaCache.put(natKey, JSON.stringify(out)); } catch (eNatPut) { /* speed layer */ }
    }
    return out;
  }
  /* Test hook: the wire-schema cache is otherwise invisible. */
  A._minifyToolSchema = minifyToolSchema;
  A._schemaCacheStats = function () { return { hits: MINIFIED_SCHEMA_HITS }; };

  function stripReasoningTraces(messages) {
    if (!Array.isArray(messages)) return messages;
    var out = [];
    for (var i = 0; i < messages.length; i++) {
      var m = messages[i];
      if (m && m.role === 'assistant' && typeof m.content === 'string' && m.content.indexOf('<think>') !== -1) {
        var stripped = m.content.replace(/<think>[\s\S]*?<\/think>\s*/gi, '').trim();
        out.push(Object.assign({}, m, { content: stripped }));
      } else {
        out.push(m);
      }
    }
    return out;
  }

  function foldHistoricalToolResults(messages) {
    if (!Array.isArray(messages)) return messages;
    var out = [];
    for (var i = 0; i < messages.length; i++) {
      var m = messages[i];
      if (m && m.role === 'tool' && typeof m.content === 'string' && m.content.length > 512) {
        if (m.content.indexOf('[folded tool output') !== 0) {
          var preview = m.content.slice(0, 120).replace(/\s+/g, ' ').trim();
          var toolName = m.name || (m.tool_call_id ? ('call ' + m.tool_call_id) : 'tool');
          var ref = m.tool_call_id || ('#res_' + i);
          out.push(Object.assign({}, m, {
            _fullContent: m.content,
            content: '[folded tool output for ' + toolName + ' (' + m.content.length + ' chars): ' + preview + '…; ref=' + ref + ']'
          }));
          continue;
        }
      }
      out.push(m);
    }
    return out;
  }
  /* Recall gating — similarity floor + block token budget (defaults;
   * per-def recallMin / recallBudget override). Calibrated for the bundled
   * TF-IDF embedder where unrelated text scores ~0.27 and paraphrases >0.35
   * on the composite score scale. The budget SCALES with the window
   * (≈ 2% of it) between sane bounds. */
  var RECALL_MIN_SCORE = 0.50;
  var RECALL_BUDGET_TOK = 1024; /* floor for tiny windows */
  /* M1 (Brain Core II): the live-window ceiling — recall may spend at
   * most the MEASURED free window minus this safety margin (estimator
   * error + per-step growth), and stays silent below this much free
   * window: under real pressure memory yields to the conversation. */
  var RECALL_SAFETY_TK = 512;
  var RECALL_MIN_FREE_TK = 768;
  function isLocalEngine(p) {
    return p === 'local' || p === 'ollama' || p === 'llamacpp';
  }
  function recallBudgetTok(d) {
    if (d && d.recallBudget > 0) return d.recallBudget;
    if (d && isLocalEngine(d.provider)) return 256;
    var win = contextWindow(d && d.model, d && d.baseUrl, !mlEnabled(d));
    return Math.min(16384, Math.max(RECALL_BUDGET_TOK, Math.floor(win * 0.02)));
  }
  /* P4: distilled memory writes — conclusions only, not raw dumps. */
  var STORE_CAP_CHARS = 1200;
  /* M4: trace events per run (RLM parity); ring keeps the first-16
   * skeleton + the freshest events beyond that. */
  var TRACE_CAP = 512;
  /* Module state is deliberately tiny (PLAN-AGENTS isolation rule): the
   * immutable registry, run/cancel tables, and infrastructure caches
   * (one brain handle per file, one MCP connection per command). Run
   * state lives in closures, never on the module. */
  var REGISTRY = {};   // name → normalized def (frozen)
  var NEXT_RUN = 1;
  var ACTIVE = {};     // runId → { cancelled, aborts:[] }
  var SIGNALS = {};    // external cancelId → runId
  var ACTIVE_COUNT = 0;
  /* M3: one open handle per brain file, each with its own decay clock —
   * Ebbinghaus decay runs at the turn boundary of the FIRST run after a
   * gap (the runtime owns recall/store, so it owns decay too). */
  var BRAINS = {};     // brainPath → { cma, lastDecay } | null
  var MCP_POOL = {};   // command → Promise<{client, tools}>
  /* M5: honest run counters — {n, day}; n resets when the LOCAL calendar day rolls. */
  var RUN_COUNTS = {}; // name → {n, day}

  function env(name) {
    try { return (typeof process !== 'undefined' && process.env && process.env[name]) || ''; }
    catch (e) { return ''; }
  }
  /* PLAN-ML-GATES §7: local calendar date (YYYY-MM-DD) for the ephemeral
   * context message — the model is never told today's date anywhere else,
   * and no freshness judgment is possible without it. */
  function isoDate() {
    var dt = new Date();
    var p = function (n) { return (n < 10 ? '0' : '') + n; };
    return dt.getFullYear() + '-' + p(dt.getMonth() + 1) + '-' + p(dt.getDate());
  }
  /* Embedded hosts inject __sofuu_embed_config via the capi seam
   * (PLAN-HEADLESS H2.4): { embedded, configRoot, brainPath }. */
  function embedCfg() {
    return (g.__sofuu_embed_config && typeof g.__sofuu_embed_config === 'object')
      ? g.__sofuu_embed_config : null;
  }
  function sofuuDir() {
    var ec = embedCfg();
    return (ec && ec.configRoot) || ((env('HOME') || env('USERPROFILE') || '.') + '/.sofuu');
  }
  function clip(s, n) {
    s = String(s == null ? '' : s);
    return s.length > n ? s.slice(0, n) + '…' : s;
  }
  function estTok(s) {
    if (sofuu.ai && typeof sofuu.ai.estimateTokens === 'function') {
      try { return sofuu.ai.estimateTokens(s) | 0; } catch (e) { /* no tokenizer: the character heuristic below is the fallback. */ }
    }
    return Math.ceil(String(s).length / 4);
  }
  /* Context-breakdown sections (desktop ring's hover card): the token
   * weights of ONE wire request, grouped by what the request actually
   * carries — system prompt, the meta-context block (date/recall/notices),
   * everything conversational, and the tool schemas split by origin
   * (built-in vs MCP). Measured with the same estimator fitGuard uses,
   * AFTER fitGuard so a trimmed request reports trimmed weights. Estimates
   * by design: the ctx meter's total stays anchored to the provider's
   * real promptTokens; these only split it. */
  function reqSections(msgs, tools, mcpNames) {
    var out = { system: 0, meta: 0, messages: 0, systemTools: 0, mcpTools: 0 };
    mcpNames = mcpNames || [];
    if (Array.isArray(msgs)) {
      for (var i = 0; i < msgs.length; i++) {
        var m = msgs[i];
        if (!m) continue;
        var tk = estTok(String(m.content || ''));
        if (m.tool_calls) {
          try { tk += estTok(JSON.stringify(m.tool_calls)); } catch (eTC) { /* tool_calls that will not serialise contribute 0 tokens. */ }
        }
        if (i === 0 && m.role === 'system') out.system += tk;
        else if (i === 1 && m.role === 'user' &&
                 String(m.content || '').indexOf('Current date: ') === 0) out.meta += tk;
        else out.messages += tk;
      }
    }
    if (Array.isArray(tools)) {
      for (var t = 0; t < tools.length; t++) {
        try {
          var spec = tools[t] || {};
          var sTk = estTok(JSON.stringify(spec));
          if (mcpNames.indexOf(spec.name) >= 0) out.mcpTools += sTk;
          else out.systemTools += sTk;
        } catch (eTS) { /* one tool spec that throws contributes no tokens instead of failing the whole estimate. */ }
      }
    }
    return out;
  }
  function withTimeout(p, ms, msg) {
    return new Promise(function (resolve, reject) {
      var t = setTimeout(function () { reject(new Error(msg)); }, ms);
      p.then(function (v) { clearTimeout(t); resolve(v); },
             function (e) { clearTimeout(t); reject(e); });
    });
  }
  /* M5: day-stamped counter bump — the "last 24h" semantics are real now.
   * Local calendar day (P3-12): "N runs today" must match the locally
   * rendered Current date (isoDate), not the UTC epoch bucket it used to
   * use — they disagree between local midnight and UTC midnight. */
  function bumpRunCount(name) {
    var dt = new Date();
    var day = dt.getFullYear() * 10000 + (dt.getMonth() + 1) * 100 + dt.getDate();
    var e = RUN_COUNTS[name];
    if (!e || e.day !== day) { RUN_COUNTS[name] = { n: 1, day: day }; return; }
    e.n++;
  }

  /* ── Per-model context windows ────────────────────────────────────
   * The canonical source is the native capability registry
   * (`sofuu.ai.modelCaps`, rt/model_caps.rs). This prefix table remains
   * only as an offline fallback for hosts without the binding. Prefix
   * rules, first match wins; def.ctx_window (/ctx) still overrides. */
  var MODEL_CTX = [
    ['gpt-5', 400000], ['gpt-4.1', 1000000], ['gpt-4o', 128000], ['gpt-4-turbo', 128000], ['gpt-4', 128000],
    ['o3', 200000], ['o4', 200000], ['o1', 200000],
    ['claude-opus-4', 200000], ['claude-sonnet-4', 200000], ['claude-haiku-4', 200000],
    ['claude-3-7', 200000], ['claude-3-5', 200000], ['claude-3', 200000],     ['claude', 200000],
    /* V4 generation is 1M — must precede the V3-era bare prefix (first
     * match wins) or V4 names collapse into 64k. Kimi K2.5/K2.6 are 256K
     * per Moonshot (not 1M — that figure is Kimi K3). */
    ['deepseek-v4', 1048576],
    ['deepseek', 65536],
    ['kimi-k3', 1048576], ['kimi-k2.6', 262144], ['kimi-k2.5', 262144],
    ['qwen3', 131072], ['qwen2.5', 32768], ['qwen', 32768],
    ['llama4', 1000000], ['llama3.1', 131072], ['llama3', 8192], ['llama', 8192],
    ['mistral', 32768], ['mixtral', 32768],
    ['grok-4', 256000], ['grok', 131072],
  ];
  var DEFAULT_CTX_WINDOW = 32768;

  var _capsCache = {};
  /* Capability resolution: the model name against the registry, and —
   * when the request carries an endpoint (baseUrl) — the caps that
   * endpoint itself published for this exact model (the discovered
   * store, fed by model-listing harvests). Provider-agnostic: any
   * endpoint's numbers beat the name-keyed registry. Cache is keyed by
   * model+root so the two spellings never alias. */
  function modelCaps(model, baseUrl) {
    var m = String(model == null ? '' : model);
    if (!m) return null;
    var root = String(baseUrl == null ? '' : baseUrl);
    var key = m + '|' + root;
    if (Object.prototype.hasOwnProperty.call(_capsCache, key)) return _capsCache[key];
    var caps = null;
    try {
      if (sofuu.ai && typeof sofuu.ai.modelCaps === 'function') {
        caps = JSON.parse(sofuu.ai.modelCaps(m, root || undefined));
        if (!caps || !caps.known) caps = null;
      }
    } catch (e) { caps = null; }
    _capsCache[key] = caps;
    return caps;
  }

  /* Evidence-ladder resolve (same Rust policy as sofuu.ml.alloc.plan /
  * sofuu.ai.resolveCaps): learned-from-400s > endpoint-discovered >
  * registry > conservative default. Agent-side calls carry no user
  * config numbers — this is the raw per-model truth, which is exactly
  * what sub-agents and RLM need (they never inherit a flat global).
  * NOT cached: a mid-run 400 can promote a learned limit and the next
  * resolve must see it (the native is a HashMap lookup — cheap). */
  function resolvedCaps(model, baseUrl) {
    var m = String(model == null ? '' : model);
    if (!m) return null;
    var root = String(baseUrl == null ? '' : baseUrl);
    var v = null;
    try {
      if (sofuu.ai && typeof sofuu.ai.resolveCaps === 'function') {
        v = JSON.parse(sofuu.ai.resolveCaps(m, root || '', 0, 0));
        if (!v || !(v.window > 0)) v = null;
      }
    } catch (e) { v = null; }
    return v;
  }

  function contextWindow(model, baseUrl, noLearned) {
    var m = String(model == null ? '' : model).toLowerCase();
    if (!m) return DEFAULT_CTX_WINDOW;
    /* Full ladder (learned 400s included) unless the caller is a GATE
     * running with ml off — learned limits are gate machinery, and
     * 'off' skips every gate. Registry/discovered truth is basic
     * capability knowledge and always applies. */
    if (!noLearned) {
      var r = resolvedCaps(m, baseUrl);
      if (r && r.window > 0) return r.window;
    }
    var caps = modelCaps(m, baseUrl);
    if (caps && caps.ctxWindow > 0) return caps.ctxWindow;
    for (var i = 0; i < MODEL_CTX.length; i++) {
      if (m.indexOf(MODEL_CTX[i][0]) === 0 || m.indexOf('/' + MODEL_CTX[i][0]) >= 0) {
        return MODEL_CTX[i][1];
      }
    }
    return DEFAULT_CTX_WINDOW;
  }

  /* Effective per-response output cap for a def: explicit override wins
   * (chat.js already passes the LADDER-RESOLVED number here), then the
   * evidence ladder's max-output for this (model, endpoint). A number
   * the ladder DEFAULTED (no registry, no listing, no learned 400) is
   * never sent — the endpoint applies its own default (Pass-31 rule:
   * unknown models are not clamped). 0 = unknown → caller omits. */
  function maxOutputFor(d) {
    if (d.maxTokensOut > 0) return d.maxTokensOut;
    var r = resolvedCaps(d.model, d.baseUrl);
    if (r && r.maxOutput > 0 && r.maxSource !== 'default') return r.maxOutput;
    var caps = modelCaps(d.model, d.baseUrl);
    return (caps && caps.maxOutput > 0) ? caps.maxOutput : 0;
  }

  /* ── alloc gate (PLAN-ML-GATES §14): model-aware config allocation ──
   * Layer 2 of the alloc gate: a tiny net measures context pressure and a
   * deterministic clamped policy maps it to per-turn budgets (compactAt,
   * tool-result cap, recall/attachment budgets, output reserve). The model's
   * capabilities are resolved INSIDE Rust (registry → caps the endpoint
   * itself published for this model → learned limits → conservative
   * defaults) — JS never supplies or overrides caps; it only names the
   * endpoint (baseUrl) so discovery can key against it. Returns null
   * when ML is off (SOFUU_NO_ML / def.ml='off') or the call fails;
   * every caller keeps today's ratios exactly in that case. */
  function allocPlan(d, sess) {
    if (!mlEnabled(d) || !sofuu.ml.alloc || typeof sofuu.ml.alloc.plan !== 'function') return null;
    try {
      var st = {
        model: (d && d.model) || '',
        baseUrl: (d && d.baseUrl) || '',
        cfgWindow: (d && d.ctxWindow) || 0,
        cfgMaxOutput: (d && d.maxTokensOut) || 0,
        overheadTk: (sess && sess.overheadTk) || 0,
        calibrated: !!(sess && sess.calibrated),
        historyTk: (sess && sess.historyTk) || 0,
        turns: (sess && sess.turns) || 0,
        toolFrac: (sess && sess.toolFrac) || 0,
        summary: !!(sess && sess.summary),
        growthTk: (sess && sess.growthTk) || 0,
        growthAccel: (sess && sess.growthAccel) || 0,
        taskTk: (sess && sess.taskTk) || 0,
        attachTk: (sess && sess.attachTk) || 0,
        toolHeavy: !!(sess && sess.toolHeavy),
        writing: !!(sess && sess.writing),
        meanAnswerTk: (sess && sess.meanAnswerTk) || 0,
        maxAnswerTk: (sess && sess.maxAnswerTk) || 0,
        sawLengthStop: !!(sess && sess.sawLengthStop),
      };
      var p = JSON.parse(sofuu.ml.alloc.plan(JSON.stringify(st)));
      return (p && p.window > 0) ? p : null;
    } catch (e) { return null; }
  }
  /* Layer 1 error learning: hand a provider limit-error to the alloc gate.
   * Returns the learned KIND ('context' | 'output') when the text parsed
   * and the real limit is now cached for this model (session-scoped) — the
   * caller re-resolves the plan and retries ONCE PER KIND. '' = nothing
   * learned. */
  function allocNoteLimit(d, errText) {
    if (!mlEnabled(d) || !sofuu.ml.alloc || typeof sofuu.ml.alloc.noteLimit !== 'function') return '';
    try {
      var k = sofuu.ml.alloc.noteLimit(String((d && d.model) || ''), String(errText == null ? '' : errText));
      return (k === 'context' || k === 'output') ? k : '';
    } catch (e) { return ''; }
  }
  /* Length-empty learning: record a WORKING output cap (or the next
   * untried halving) per (endpoint, model) for the session — the resolve
   * ladder's strongest rung, so every later request clamps to it instead
   * of re-burning full turns against the gateway's ceiling. True = the
   * lesson stuck. */
  function allocNoteMaxOutput(d, value) {
    if (!mlEnabled(d) || !sofuu.ml.alloc || typeof sofuu.ml.alloc.noteMaxOutput !== 'function') return false;
    try {
      var r = sofuu.ml.alloc.noteMaxOutput(String((d && d.baseUrl) || ''), String((d && d.model) || ''), Math.floor(value));
      return String(r) === String(Math.floor(value));
    } catch (e) { return false; }
  }

  /* ── Definitions ───────────────────────────────────────────────── */

  function normalizeDef(def, opts) {
    if (!def || typeof def !== 'object') throw makeError('E_INVALID_ARGS', 'agent: definition object required');
    /* E2 (PLAN-EMBED-SDK): an embedded host registers native tools AFTER the
     * runtime exists, so an agent supplied through the C `agents` config can
     * name a tool that is not registered yet. Only that path defers (the
     * capi passes the flag); user code keeps the loud unknown-builtin throw,
     * and a name that never arrives is reported when the agent runs. */
    var allowHostTools = !!(opts && opts.allowHostTools);
    var name = String(def.name || '').trim();
    if (!name) throw makeError('E_INVALID_ARGS', 'agent.define: name is required');
    /* AGP-017: a `prompt` ref resolves BEFORE the def is built, so a missing
     * registry entry fails at define time — never mid-run with a default
     * prompt silently substituted. `system` and `prompt` are mutually
     * exclusive: choosing one would be a guess about the caller's intent. */
    var promptResolved = null;
    if (def.prompt !== undefined && def.prompt !== null) {
      if (def.system !== undefined && def.system !== null) {
        throw makeError('E_PROMPT_INVALID',
          'agent.define: give either system or prompt, not both');
      }
      var promptDir = (def.prompt && typeof def.prompt === 'object' && def.prompt.dir) || undefined;
      promptResolved = resolvePromptSpec(def.prompt, { dir: promptDir });
    }
    var d = {
      _sofuu_agent: true,
      /* AGP-011: the caller's original definition, kept shallow-copied so
       * update() can patch fields the normalizer derives (system default,
       * tool packs) without inventing them back. */
      raw: (function () {
        var o = {};
        for (var rk in def) {
          if (Object.prototype.hasOwnProperty.call(def, rk)) o[rk] = def[rk];
        }
        return o;
      })(),
      name: name,
      /* Prompt Sovereignty:
       * If def.system is provided by the developer, it is 100% sacred and used
       * directly without prepending CORE_PROMPT.
       * If def.system is omitted:
       * - if def.preset === 'coding' or def.profile === 'coding', use CORE_PROMPT.
       * - otherwise, default to an unopinionated neutral assistant prompt. */
      system: promptResolved
        ? promptResolved.text
        : ((def.system !== undefined && def.system !== null)
          ? String(def.system)
          : ((def.preset === 'coding' || def.profile === 'coding')
            ? CORE_PROMPT
            : 'You are a helpful AI assistant.')),
      /* AGP-017: resolved prompt provenance (null when `system` was literal).
       * `ab` holds the variants when the manifest declared an A/B split; the
       * winner is chosen per run by sha256(runId). */
      prompt: promptResolved
        ? { ref: promptResolved.name, version: promptResolved.version,
            hash: promptResolved.hash, path: promptResolved.path }
        : null,
      promptAb: (promptResolved && promptResolved.ab) ? promptResolved.ab : null,
      provider: def.provider || '',
      model: def.model || '',
      effort: def.effort || '',
      apiKey: def.api_key || def.apiKey || '',
      baseUrl: def.base_url || def.baseUrl || '',
      preset: def.preset || (def.profile === 'coding' ? 'coding' : ''),
      profile: def.profile || '',
      maxTokensOut: (def.max_tokens || def.maxTokensOut || 0) | 0,
      ctxWindow: (def.ctx_window || def.ctxWindow || 0) | 0,
      /* R-12 (RULES §1.2): repository-context opt-in, resolved at define
       * time. A def may request AGENTS.md injection with `agentsMd: true`;
       * a run may also request it with `opts.agentsMd: true`. This field
       * used to be a truthy check in the injection gate that nothing ever
       * assigned — a def-level flag was silently ignored. */
      agentsMd: def.agentsMd === true,
      /* P2: recall gating knobs — 0 = scale with the model's window.
       * M1: unset is `undefined`, not 0 — 0 now means "the live window
       * says inject nothing this turn" and must never arise from a
       * default. */
      recallMin: (typeof def.recallMin === 'number') ? def.recallMin : RECALL_MIN_SCORE,
      recallBudget: (def.recallBudget | 0) > 0 ? (def.recallBudget | 0) : undefined,
      /* Optional REMOTE embeddings for the brain (local-first without). */
      embedProvider: def.embed_provider || def.embedProvider || '',
      embedModel: def.embed_model || def.embedModel || '',
      /* Memory embedding backend (PLAN-TINY-SEMANTIC-EMBEDDER §7):
       * 'hash' (default) | 'semantic' (opt-in 64-dim projector).
       * SOFUU_MEMORY_BACKEND env selects when the def is silent. */
      embedding: (typeof def.embedding === 'string') ? def.embedding : '',
      /* P2 (audit 2026-10-14): scope matching is case-insensitive — a def
       * that says 'Shared' used to silently become a PRIVATE agent scope
       * (the strict === fell through to the 'agent' default). Unknown
       * values still default to 'agent' (safer than sharing). */
      memory: (function (ms) {
        ms = String(ms === undefined || ms === null ? '' : ms).toLowerCase();
        return (ms === 'shared' || ms === 'off') ? ms : 'agent';
      })(def.memory),
      brainPath: def.brainPath || '',
      rlm: (def.rlm === 'on' || def.rlm === 'off') ? def.rlm : 'auto',
      /* PLAN-ML-GATES: the context-economy gates (date fix, supervisor
       * rules, later the four models). 'off' disables every gate for this
       * def (chat /ml off); SOFUU_NO_ML=1 unregisters sofuu.ml entirely. */
      ml: def.ml === 'off' ? 'off' : 'on',
      identity: (def.identity && typeof def.identity === 'object')
        ? { role: String(def.identity.role || ''), expertise: String(def.identity.expertise || '') }
        : null,
      budget: {},
      agents: (Array.isArray(def.agents) ? def.agents : []).map(String),
      /* Delegation hint (PLAN-DELEGATE-AWARENESS Move 1): one line on WHEN
       * to route work to this agent — composed into the delegate tool's
       * description so the calling model can pick the right specialist
       * without reading defs. Unknown names stay filtered (whitelist). */
      when: (typeof def.when === 'string') ? clip(String(def.when).trim(), 200) : '',
      inlineTools: [],
      mcpSets: [],
      webTools: [],
      codeTools: [],
      pluginTools: [],
      systemTools: [],
      memoryTools: [],
      /* E2 (PLAN-EMBED-SDK): host-registered native tools (Swift/Kotlin/C
       * callbacks). Tracked separately from codeTools because they resolve
       * by *run time*, not define time — an agent defined from the C `agents`
       * config predates sofuu_rt_register_host_tool. */
      hostTools: [],
      toolTimeoutMs: (def.toolTimeoutMs | 0) || TOOL_TIMEOUT_MS,
      toolSelection: (def.toolSelection && typeof def.toolSelection === 'object') ? def.toolSelection : null,
      /* AGP-036: opt-in guardrails per agent ('off' default). */
      guard: (def.guard === 'mask' || def.guard === 'deny') ? def.guard : 'off',
      /* AGP-033: opt-in durable effect journal. A durable run writes an
       * intent before every tool call and a commit after it, so a resumed
       * attempt can tell "never ran" from "may have applied". */
      durable: def.durable === true,
      /* AGP-018: a declared fallback ladder and its routing policy. Absent
       * means the def's own provider/model — one route, today's behaviour. */
      models: (Array.isArray(def.models) ? def.models.filter(function (m) {
        return m && typeof m === 'object';
      }).slice(0, 8) : null),
      routing: (def.routing && typeof def.routing === 'object')
        ? { order: (def.routing.order === 'cost') ? 'cost' : 'declared',
            maxCostUsd: (typeof def.routing.maxCostUsd === 'number') ? def.routing.maxCostUsd : 0 }
        : { order: 'declared', maxCostUsd: 0 },
    };
    var b = def.budget && typeof def.budget === 'object' ? def.budget : {};
    d.budget.maxSteps = (b.maxSteps | 0) || BUDGET_DEFAULTS.maxSteps;
    /* AG-044/AG-049 (AUDIT-2026-11-08): maxDepth 0 means "no delegation",
     * so it must survive normalization. The old || turned it into the
     * default 2 and sub-agents stayed reachable. */
    d.budget.maxDepth = (b.maxDepth === undefined || b.maxDepth === null)
      ? BUDGET_DEFAULTS.maxDepth
      : Math.max(0, b.maxDepth | 0);
    d.budget.maxTokens = (b.maxTokens | 0) || BUDGET_DEFAULTS.maxTokens;
    d.budget.maxWallMs = (b.maxWallMs | 0) || BUDGET_DEFAULTS.maxWallMs;
    /* Per-def tool-result context cap — 0 = scale with the model window. */
    d.budget.maxToolResultChars = (b.maxToolResultChars | 0) || 0;
    /* P3.2 verify pass (opt-in): after a >=4-step run, ONE extra no-tool
     * round re-checks the draft answer against the gathered evidence.
     * Off by default — it costs one LLM call; the P3.3 ledger below gives
     * the zero-token advisory for everyone else. */
    d.budget.verify = b.verify === true;
    /* Task-gate: tool-aware & STRICTLY opt-in (RULES §1.3). `false` is the
     * default for every def, coding preset included; only an explicit
     * `budget.taskGate: true` (or a run's `opts.taskGate: true`) arms it,
     * and the loop still requires todo_write in the resolved toolset.
     * R-13: the old coding-preset default nagged general-purpose agents. */
    d.budget.taskGate = b.taskGate === true;
    d.budget.taskGateSteps = (b.taskGateSteps | 0) || TODO_GATE_STEPS;
    /* P4.1 structured outputs: an optional LIGHT JSON schema (required +
     * type checks, ≤2 levels of properties) the answer must satisfy —
     * failures get two quiet bounded re-asks, then result.validated:false
     * (never a throw). Array-of forms are accepted at the root when the
     * schema says array. Run opts.responseSchema overrides the def. */
    d.responseSchema = (def.responseSchema && typeof def.responseSchema === 'object' &&
                        !Array.isArray(def.responseSchema))
      ? def.responseSchema : null;
    /* P4.4 learnings harvest (opt-in): after successful >=4-step runs,
     * ONE ≤200-char playbook line lands in this agent's own namespace
     * via the EXISTING CMA store surface ('agent:<name>:playbook',
     * vector = the task's, so future similar tasks recall it). */
    d.learn = def.learn === true;
    /* 0 is meaningful here (renewals disabled → pre-2026-10-01 behaviour),
     * so test with 'in' rather than falling back to the default. */
    d.budget.maxContinuations = ('maxContinuations' in b)
      ? Math.max(0, (b.maxContinuations | 0)) : BUDGET_DEFAULTS.maxContinuations;
    /* Token-economy pack (2026-10-15, default-on — see PLAN agentic core):
     * reuseLedger — identical tool re-calls enter context as a marker;
     * midRunCompaction — structural transcript compaction at the alloc
     * plan's compactAt cliff. Both are correctness-neutral (strict
     * content equality / provider-safe cuts) so they default ON. */
    d.budget.reuseLedger = ('reuseLedger' in b) ? !!b.reuseLedger : true;
    d.budget.midRunCompaction = ('midRunCompaction' in b) ? !!b.midRunCompaction : true;
    /* Tool-schema mode: 'auto' (default — slim only when the serialized
     * toolset crosses PROGRESSIVE_TOOL_THRESHOLD_TK) | 'progressive'
     * (always slim) | 'full' (never). */
    d.toolsMode = (def.toolsMode === 'progressive' || def.toolsMode === 'full' || def.toolsMode === 'auto')
      ? String(def.toolsMode) : 'auto';
    /* P2.1 interactive approvals: 'none' (default) | 'sensitive' (every
     * non-read-only tool prompts) | 'all' (every tool prompts). The
     * decision is the host's (opts.onApproval); fail-closed without one. */
    d.approve = (def.approve === 'all' || def.approve === 'sensitive')
      ? String(def.approve) : 'none';
    /* P4 async HITL: a def may park instead of denying when no approval
     * host is present. approvalModeOf validates the value at run start. */
    if (def.approvalMode !== undefined) d.approvalMode = String(def.approvalMode);
    /* P2.2 policy knobs: shell 'default' (unchanged) | 'readonly'
     * (read-only command allow-list) | array of anchored patterns; net
     * allow/deny consulted by the web tools (infra SSRF guards stay). */
    d.shell = def.shell === 'readonly' ? 'readonly'
      : (Array.isArray(def.shell) ? def.shell.map(function (p) { return String(p); }).filter(function (p) { return !!p; }) : 'default');
    d.netPolicy = (def.netPolicy && typeof def.netPolicy === 'object') ? {
      allow: Array.isArray(def.netPolicy.allow) ? def.netPolicy.allow.map(String) : null,
      deny: Array.isArray(def.netPolicy.deny) ? def.netPolicy.deny.map(String) : null,
    } : null;

    var tools = def.tools || [];
    if (!Array.isArray(tools)) throw makeError('E_INVALID_ARGS', 'agent.define: tools must be an array');
    for (var i = 0; i < tools.length; i++) {
      var t = tools[i];
      if (t === 'web') { d.webTools = ['web_search', 'web_open']; continue; }
      if (t === 'code' || t === 'coding') {
        if (sofuu.tools && sofuu.tools.GROUP) d.codeTools = sofuu.tools.GROUP.slice();
        continue;
      }
      if (t === 'memory') {
        d.memoryTools = ['memory_search', 'memory_remember'];
        continue;
      }
      if (t === 'system') {
        d.systemTools = ['system_info'];
        continue;
      }
      if (t === 'plugins') {
        if (sofuu.plugins && sofuu.plugins.TOOLS) {
          var pKeys = Object.keys(sofuu.plugins.TOOLS);
          for (var pk = 0; pk < pKeys.length; pk++) {
            if (d.pluginTools.indexOf(pKeys[pk]) < 0) d.pluginTools.push(pKeys[pk]);
          }
        }
        continue;
      }
      if (t === 'all') {
        if (sofuu.tools && sofuu.tools.GROUP) d.codeTools = sofuu.tools.GROUP.slice();
        d.webTools = ['web_search', 'web_open'];
        d.memoryTools = ['memory_search', 'memory_remember'];
        d.systemTools = ['system_info'];
        if (sofuu.plugins && sofuu.plugins.TOOLS) {
          var pKeysAll = Object.keys(sofuu.plugins.TOOLS);
          for (var pka = 0; pka < pKeysAll.length; pka++) {
            if (d.pluginTools.indexOf(pKeysAll[pka]) < 0) d.pluginTools.push(pKeysAll[pka]);
          }
        }
        continue;
      }
      if (typeof t === 'string') {
        if (sofuu.web && sofuu.web.TOOLS && sofuu.web.TOOLS[t]) {
          if (d.webTools.indexOf(t) < 0) d.webTools.push(t);
          continue;
        }
        if (t === 'memory_search' || t === 'memory_remember') {
          if (d.memoryTools.indexOf(t) < 0) d.memoryTools.push(t);
          continue;
        }
        if (t === 'system_info') {
          if (d.systemTools.indexOf(t) < 0) d.systemTools.push(t);
          continue;
        }
        if (sofuu.plugins && sofuu.plugins.TOOLS && sofuu.plugins.TOOLS[t]) {
          if (d.pluginTools.indexOf(t) < 0) d.pluginTools.push(t);
          continue;
        }
        if (sofuu.tools && sofuu.tools.TOOLS && sofuu.tools.TOOLS[t]) {
          if (d.codeTools.indexOf(t) < 0) d.codeTools.push(t);
          continue;
        }
      }
      if (t && typeof t === 'object' && typeof t.call === 'function' && typeof t.listTools === 'function') {
        d.mcpSets.push({ name: t.name || ('mcp' + (d.mcpSets.length + 1)), client: t });
        continue;
      }
      if (t && typeof t === 'object' && t.client && typeof t.client.call === 'function') {
        d.mcpSets.push({ name: String(t.name || ('mcp' + (d.mcpSets.length + 1))), client: t.client });
        continue;
      }
      if (t && typeof t === 'object' && Array.isArray(t.mcp)) {
        for (var j = 0; j < t.mcp.length; j++) {
          var s = t.mcp[j];
          if (!s || !s.command) throw makeError('E_INVALID_ARGS', 'agent.define: mcp set entry needs {name, command}');
          /* S6 (2026-10-23): v2 fields carry through to the child spawn and
           * the per-server tool filter. */
          var mset = { name: String(s.name || ('mcp' + (j + 1))), command: String(s.command) };
          if (Array.isArray(s.args)) mset.args = s.args.map(String);
          if (s.env && typeof s.env === 'object') mset.env = s.env;
          if (typeof s.cwd === 'string' && s.cwd) mset.cwd = s.cwd;
          if (s.tools && typeof s.tools === 'object') {
            mset.tools = {
              allow: Array.isArray(s.tools.allow) ? s.tools.allow.map(String) : null,
              deny: Array.isArray(s.tools.deny) ? s.tools.deny.map(String) : null,
            };
          }
          d.mcpSets.push(mset);
        }
        continue;
      }
      if (t && t.builtin) {
        var bn = String(t.builtin);
        if (sofuu.web && sofuu.web.TOOLS && sofuu.web.TOOLS[bn]) {
          if (d.webTools.indexOf(bn) < 0) d.webTools.push(bn);
        } else if (bn === 'memory_search' || bn === 'memory_remember') {
          if (d.memoryTools.indexOf(bn) < 0) d.memoryTools.push(bn);
        } else if (bn === 'system_info') {
          if (d.systemTools.indexOf(bn) < 0) d.systemTools.push(bn);
        } else if (sofuu.tools && sofuu.tools.TOOLS && sofuu.tools.TOOLS[bn]) {
          if (d.codeTools.indexOf(bn) < 0) d.codeTools.push(bn);
        } else if (globalThis.__sofuu_host_tools && globalThis.__sofuu_host_tools[bn]) {
          if (d.hostTools.indexOf(bn) < 0) d.hostTools.push(bn);
        } else if (allowHostTools) {
          if (d.hostTools.indexOf(bn) < 0) d.hostTools.push(bn);
        } else {
          throw makeError('E_UNKNOWN_TOOL', "agent.define: unknown builtin tool '" + bn + "'");
        }
        continue;
      }
      if (t && t.name) {
        d.inlineTools.push({
          name: String(t.name),
          description: String(t.description || ''),
          parameters: t.parameters || { type: 'object', properties: {} },
          execute: (typeof t.execute === 'function') ? t.execute : null,
          /* P1 precision: an inline tool that WRITES data must declare it —
           * writes:true invalidates reuse-ledger entries for its target
           * (args.path/args.pattern), writesAll:true clears the whole
           * ledger (hidden mutations the ledger can't see). Undeclared
           * mutators are the user's contract: a stale "unchanged" is only
           * possible when a writer doesn't declare itself. */
          writes: !!t.writes,
          writesAll: !!t.writesAll,
          parallel: !!(t.parallel || t.readOnly),
          readOnly: !!(t.readOnly || t.parallel),
        });
        continue;
      }
      throw makeError('E_INVALID_ARGS', 'agent.define: bad tools[' + i + '] (need tool name, toolpack ["coding", "web", "memory", "system"], {builtin}, or {name,…})');
    }
    Object.freeze(d.budget);
    Object.freeze(d.identity || {});
    Object.freeze(d);
    return d;
  }

  function define(def, opts) {
    var d = normalizeDef(def, opts);
    if (REGISTRY[d.name]) throw makeError('E_DUPLICATE_NAME', "agent.define: duplicate name '" + d.name + "'");
    REGISTRY[d.name] = d;
    return { name: d.name, _def: d };
  }

  function resolveDef(target) {
    if (typeof target === 'string') {
      var d = REGISTRY[target];
      if (!d) throw makeError('E_UNKNOWN_AGENT', "agent: unknown agent '" + target + "'");
      return d;
    }
    if (target && target._def) return target._def;
    if (target && target._sofuu_agent) return target;
    if (target && typeof target === 'object') return normalizeDef(target); // transient def (e.g. chat)
    throw makeError('E_INVALID_TARGET', 'agent: target must be a name, handle, or definition');
  }

