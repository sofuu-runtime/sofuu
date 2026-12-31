  /* ── Export (merge into the live sofuu.agent object) ───────────── */

  A._agents_loaded = true;
  A.VERSION = VERSION;
  /* P1: the shared static core prompt — chat's driver def and every
   * default compose from this one constant. */
  A.CORE_PROMPT = CORE_PROMPT;
  /* Permission profile control (see permissionBlocked): hosts (TUI /mode,
   * headless flags) set one; unknown profiles are refused so a typo can
   * never silently mean "more access". Default 'full' = today's behavior. */
  A.setPermissions = function (p) {
    var v = String(p || '');
    if (v !== 'full' && v !== 'edit' && v !== 'plan') {
      return { ok: false, error: 'unknown permission profile: ' + v };
    }
    PERMISSION_PROFILE = v;
    return { ok: true, permissions: v };
  };
  A.getPermissions = function () { return PERMISSION_PROFILE; };
  A.getModelConfig = getModelConfig;
  A.define = define;
  A.run = run;
  /* Drop every pooled MCP client and cancel the 45 s idle-grace timer.
   * One-shot CLI runs (`sofuu agent run`) call this after the answer is
   * printed: an armed grace timer would otherwise hold the event loop open
   * (and the pooled stdio server alive) for the full TTL after the run. */
  A.disconnectMcp = function () {
    if (MCP_IDLE_TIMER !== null) {
      try { clearTimeout(MCP_IDLE_TIMER); } catch (e) { /* no timer host */ }
      MCP_IDLE_TIMER = null;
    }
    mcpIdleDisconnect();
  };
  A.runMany = runMany;
  A.mapContext = mapContext;
  A.cancel = cancel;
  A.list = list;
  A.loadDir = loadDir;
  A.createTUI = createTUI;
  A.tui = createTUI;
  A.interact = interact;
  /* Phase 4: Real-time QTSQ trace persistence & replay */
  A.getTrace = getTrace;
  A.resume = resume;
  /* Phase 2: Active context reader via AsyncLocalStorage */
  A.current = function () {
    if (typeof sofuu !== 'undefined' && sofuu.context && typeof sofuu.context.getStore === 'function') {
      var s = sofuu.context.getStore();
      if (s && s.agent) return s.agent;
      if (s && s.runId) return s;
    }
    return null;
  };
  /* AGENTS.md (2026-09-12): drivers call this for /remember so a pinned
   * fact lands in BOTH stores — the brain (semantic recall) and the
   * project context file (explicit standing context). */
  A.pinProjectFact = pinProjectFact;
  /* boundary-v1 Choke Point 4: pure transition kernel decoupled from I/O,
   * timers, and providers. Given (state, event), returns { nextState, effects,
   * decisions } using the shared boundary recovery evaluator so every scenario
   * (denial, ask->receipt, 429 retry, failover degrade, OutcomeUnknown halt,
   * cancellation, budget ceiling, compaction, delegation) is deterministic. */
  function agentStep(state, event) {
    var st = Object.assign({
      phase: 'idle',
      step: 0,
      maxSteps: 8,
      tokens: 0,
      maxTokens: 100000,
      degraded: false,
      pinned: [],
      pending: null,
      haltedReason: null,
      attemptsLeft: 1,
      hasFallback: false,
    }, state || {});
    var ev = event || {};
    var effects = [];
    var decisions = [];
    var decide = function (outcome, sideEffect, attemptsLeft, hasFallback, hasApproval) {
      if (typeof sofuu !== 'undefined' && sofuu.boundary && typeof sofuu.boundary.decide === 'function') {
        try {
          var r = JSON.parse(sofuu.boundary.decide(JSON.stringify({
            outcome: outcome,
            side_effect: sideEffect || 'irreversible_external',
            attempts_left: attemptsLeft | 0,
            has_fallback: !!hasFallback,
            has_approval: !!hasApproval,
          })));
          return r.recovery || 'fail_closed';
        } catch (e) { /* fall through to fail-closed table */ }
      }
      if (outcome === 'fatal') return 'fail_closed';
      if (outcome === 'outcome_unknown' && (sideEffect === 'non_idempotent_write' || sideEffect === 'irreversible_external')) return 'halt_and_persist';
      if (outcome === 'denied') return hasApproval ? 'escalate' : 'no_fallback';
      if (outcome === 'transient' && (sideEffect === 'pure' || sideEffect === 'read_only' || sideEffect === 'idempotent_write')) {
        if (attemptsLeft > 0) return 'retry';
        if (hasFallback) return 'fallback_route';
        return sideEffect === 'idempotent_write' ? 'no_fallback' : 'degrade';
      }
      return 'no_fallback';
    };
    var sideEffectOf = function (name) {
      if (typeof sofuu !== 'undefined' && sofuu.tools && typeof sofuu.tools.sideEffect === 'function') {
        return sofuu.tools.sideEffect(name);
      }
      return 'irreversible_external';
    };

    if (ev.type === 'cancel') {
      st.phase = 'stopped';
      st.haltedReason = 'cancelled';
      effects.push({ kind: 'abort_and_cleanup' });
      decisions.push({ outcome: 'cancelled', recovery: 'no_fallback' });
    } else if (ev.type === 'llm_answer') {
      st.tokens += ev.tokens | 0;
      if (st.tokens > st.maxTokens) {
        st.phase = 'stopped';
        st.haltedReason = 'budget';
        effects.push({ kind: 'emit_stop', reason: 'budget' });
        decisions.push({ outcome: 'cancelled', recovery: 'no_fallback' });
      } else {
        st.phase = 'done';
        effects.push({ kind: 'emit_answer', text: String(ev.text || '') });
        decisions.push({ outcome: 'ok', recovery: 'no_fallback' });
      }
    } else if (ev.type === 'tool_call') {
      st.step += 1;
      if (st.step > st.maxSteps) {
        st.phase = 'stopped';
        st.haltedReason = 'budget';
        effects.push({ kind: 'emit_stop', reason: 'budget' });
        decisions.push({ outcome: 'cancelled', recovery: 'no_fallback' });
      } else {
        var se = ev.side_effect || sideEffectOf(ev.tool);
        st.phase = 'awaiting_tool';
        st.pending = { tool: ev.tool, side_effect: se };
        effects.push({ kind: 'dispatch_tool', tool: ev.tool, side_effect: se });
        decisions.push({ outcome: 'ok', recovery: 'no_fallback' });
      }
    } else if (ev.type === 'tool_result') {
      var outcome = String(ev.outcome || 'fatal');
      var tse = (st.pending && st.pending.side_effect) || ev.side_effect || sideEffectOf(ev.tool);
      var rec = decide(outcome, tse, ev.attempts_left != null ? ev.attempts_left : st.attemptsLeft, !!(ev.has_fallback || st.hasFallback), !!ev.escalation_required);
      decisions.push({ outcome: outcome, side_effect: tse, recovery: rec });
      if (outcome === 'ok') {
        st.pending = null;
        st.phase = 'thinking';
        effects.push({ kind: 'continue_llm' });
      } else if (outcome === 'denied') {
        st.pending = null;
        if (rec === 'escalate') {
          st.phase = 'awaiting_approval';
          effects.push({ kind: 'request_approval', tool: ev.tool, rule: ev.rule || 'R7' });
        } else {
          // Non-throwing structured denial: loop keeps control.
          st.phase = 'thinking';
          effects.push({ kind: 'record_denial', tool: ev.tool, code: ev.code || 'E_POLICY_DENIED' });
        }
      } else if (rec === 'retry') {
        st.attemptsLeft = Math.max(0, (ev.attempts_left != null ? ev.attempts_left : st.attemptsLeft) - 1);
        effects.push({ kind: 'retry_tool', tool: ev.tool, side_effect: tse });
      } else if (rec === 'fallback_route') {
        st.degraded = true;
        st.phase = 'thinking';
        st.pending = null;
        effects.push({ kind: 'fallback_route', tool: ev.tool, degraded: true, original_code: ev.code || '' });
      } else if (rec === 'halt_and_persist') {
        st.phase = 'halted';
        st.haltedReason = 'outcome_unknown';
        effects.push({ kind: 'persist_reconcile', tool: ev.tool, outcome_unknown: true });
      } else if (rec === 'fail_closed') {
        st.phase = 'halted';
        st.haltedReason = 'fatal';
        effects.push({ kind: 'fail_closed', code: ev.code || 'E_INTERNAL' });
      } else {
        st.pending = null;
        st.phase = 'thinking';
        effects.push({ kind: 'record_error', code: ev.code || 'E_TOOL', outcome: outcome });
      }
    } else if (ev.type === 'provider_error') {
      var po = String(ev.outcome || 'transient');
      var pr = decide(po, 'read_only', ev.attempts_left != null ? ev.attempts_left : st.attemptsLeft, !!(ev.has_fallback || st.hasFallback), false);
      decisions.push({ outcome: po, side_effect: 'read_only', recovery: pr });
      if (pr === 'retry') {
        st.attemptsLeft = Math.max(0, (ev.attempts_left != null ? ev.attempts_left : st.attemptsLeft) - 1);
        effects.push({ kind: 'retry_provider', backoff_ms: ev.backoff_ms || 500 });
      } else if (pr === 'fallback_route') {
        st.degraded = true;
        effects.push({ kind: 'switch_provider', degraded: true, fallback_kind: 'failover_route', original_code: ev.code || 'E_RATE_LIMIT' });
      } else {
        st.phase = 'halted';
        st.haltedReason = po;
        effects.push({ kind: 'fail_closed', code: ev.code || 'E_INTERNAL' });
      }
    } else if (ev.type === 'approval_resolved') {
      if (ev.allow) {
        st.phase = 'awaiting_tool';
        effects.push({ kind: 'dispatch_tool', tool: ev.tool, receipt: ev.receipt || 'receipt' });
        decisions.push({ outcome: 'ok', recovery: 'no_fallback' });
      } else {
        st.phase = 'thinking';
        st.pending = null;
        effects.push({ kind: 'record_denial', tool: ev.tool, code: 'E_POLICY_DENIED' });
        decisions.push({ outcome: 'denied', recovery: 'no_fallback' });
      }
    } else if (ev.type === 'compact') {
      // Preserve pinned items across context compaction.
      st.tokens = Math.min(st.tokens, ev.target_tokens | 0);
      effects.push({ kind: 'compact_history', preserved_pinned: st.pinned.slice() });
      decisions.push({ outcome: 'ok', recovery: 'no_fallback' });
    } else if (ev.type === 'delegate') {
      var childMs = (typeof sofuu !== 'undefined' && sofuu.boundary && typeof sofuu.boundary.childContext === 'function')
        ? JSON.parse(sofuu.boundary.childContext(JSON.stringify({
            parent: { run_id: ev.run_id || 'r', span_id: ev.span_id || 's', deadline_ms: ev.parent_ms || 10000 },
            span_id: ev.child_span || 'sub',
            child_ms: ev.child_ms || 5000,
            margin_ms: ev.margin_ms || 1000,
          })))
        : { ok: true, context: { deadline_ms: Math.min(ev.child_ms || 5000, Math.max(0, (ev.parent_ms || 10000) - (ev.margin_ms || 1000))) } };
      if (childMs.ok) {
        effects.push({ kind: 'spawn_subagent', deadline_ms: childMs.context.deadline_ms });
        decisions.push({ outcome: 'ok', recovery: 'no_fallback' });
      } else {
        st.phase = 'halted';
        st.haltedReason = 'cancelled';
        effects.push({ kind: 'emit_stop', reason: 'budget' });
        decisions.push({ outcome: 'cancelled', recovery: 'no_fallback' });
      }
    }
    return { nextState: st, effects: effects, decisions: decisions };
  }

  A.step = agentStep;
  A.renderTrace = renderTrace;
  /* Read-only: the per-model context-window lookup used for RLM routing
   * (def.ctx_window / /ctx overrides still win at the gate). */
  A.contextWindow = contextWindow;
  /* Capability helpers for consumers (chat driver pickers/budgets). */
  A.modelCaps = modelCaps;
  A.maxOutputFor = function (defOrModel) {
    if (defOrModel && typeof defOrModel === 'object') return maxOutputFor(defOrModel);
    var caps = modelCaps(defOrModel);
    return (caps && caps.maxOutput) || 0;
  };
  /* Retry-policy classifier (see STREAM_TRANSIENT_RE) — exposed for tests
   * and consumers that need the same transient/permanent distinction. */
  A.isTransientProviderError = isTransientProviderError;
  /* Observability + error policy (OBSERVABILITY-SPEC §0/§3): the ONE
   * classifier the policy engine runs, the resolved policy mode (throws on
   * an unknown value so a typo cannot silently mean another policy), and
   * the run-log path a CLI or a test can compute without starting a run. */
  /* CLI-3: Unified provider wire normalization, quirk cache, Retry-After,
   * and truncated tool-call recovery helpers. */
  function joinEndpoint(baseUrl, provider) {
    var b = String(baseUrl || '').trim().replace(/\/+$/, '');
    var p = String(provider || '').toLowerCase();
    if (!b) {
      if (p === 'anthropic') return 'https://api.anthropic.com/v1/messages';
      if (p === 'ollama') return 'http://127.0.0.1:11434/api/chat';
      if (p === 'openai') return 'https://api.openai.com/v1/chat/completions';
      return '';
    }
    if (/\/(?:chat\/completions|messages|responses|api\/chat)$/i.test(b)) return b;
    if (p === 'anthropic') return /\/v1$/i.test(b) ? (b + '/messages') : (b + '/v1/messages');
    if (p === 'ollama') return /\/api$/i.test(b) ? (b + '/chat') : (b + '/api/chat');
    return /\/v1$/i.test(b) ? (b + '/chat/completions') : (b + '/v1/chat/completions');
  }

  function validateWireResponse(contentType, body) {
    var ct = String(contentType || '').toLowerCase();
    var text = String(body == null ? '' : body).trim();
    if (!text) {
      return { ok: false, code: 'E_WIRE_INVALID_ENDPOINT', message: 'provider returned empty HTTP 200 body' };
    }
    if (ct.indexOf('text/html') >= 0 || /^<(?:!doctype|html|head|body)/i.test(text)) {
      return { ok: false, code: 'E_WIRE_INVALID_ENDPOINT', message: 'provider returned HTML instead of JSON/SSE — check base URL' };
    }
    return { ok: true };
  }

  function parseRetryAfter(headers) {
    if (!headers) return null;
    var get = function (k) {
      if (typeof headers.get === 'function') return headers.get(k);
      var lk = k.toLowerCase();
      var keys = Object.keys(headers);
      for (var i = 0; i < keys.length; i++) {
        if (keys[i].toLowerCase() === lk) return headers[keys[i]];
      }
      return null;
    };
    var ra = get('retry-after');
    if (ra != null && String(ra).trim() !== '') {
      var s = String(ra).trim();
      if (/^\d+(?:\.\d+)?$/.test(s)) return Math.min(300000, Math.max(0, Math.round(Number(s) * 1000)));
      var dt = Date.parse(s);
      if (!isNaN(dt)) return Math.min(300000, Math.max(0, dt - Date.now()));
    }
    var reset = get('x-ratelimit-reset-requests') || get('x-ratelimit-reset-tokens') || get('x-ratelimit-reset');
    if (reset != null && /^\d+(?:\.\d+)?$/.test(String(reset).trim())) {
      var n = Number(String(reset).trim());
      return Math.min(300000, Math.max(0, Math.round(n * 1000)));
    }
    return null;
  }

  function recoverTruncatedToolArgs(rawArgs) {
    var s = String(rawArgs == null ? '' : rawArgs);
    try {
      return { ok: true, repaired: false, value: JSON.parse(s) };
    } catch (e0) {
      var t = s.trim();
      if (!t || (t[0] !== '{' && t[0] !== '[')) {
        return { ok: false, code: 'E_TOOL_ARGS_TRUNCATED', message: 'E_TOOL_ARGS_TRUNCATED: arguments cut at byte ' + s.length + '; retry with smaller chunk or write_file' };
      }
      var stack = [];
      var inStr = false;
      var esc = false;
      for (var i = 0; i < t.length; i++) {
        var ch = t[i];
        if (inStr) {
          if (esc) esc = false;
          else if (ch === '\\') esc = true;
          else if (ch === '"') inStr = false;
        } else {
          if (ch === '"') inStr = true;
          else if (ch === '{') stack.push('}');
          else if (ch === '[') stack.push(']');
          else if (ch === '}' || ch === ']') {
            if (stack.length && stack[stack.length - 1] === ch) stack.pop();
          }
        }
      }
      var candidate = t.replace(/,\s*$/, '');
      if (inStr) candidate += '"';
      while (stack.length) candidate += stack.pop();
      try {
        return { ok: true, repaired: true, value: JSON.parse(candidate) };
      } catch (e1) {
        return { ok: false, code: 'E_TOOL_ARGS_TRUNCATED', message: 'E_TOOL_ARGS_TRUNCATED: arguments cut at byte ' + s.length + '; retry with smaller chunk or write_file' };
      }
    }
  }

  var QUIRKS_TTL_MS = 7 * 24 * 3600 * 1000;
  function quirksPath() {
    return '.sofuu/state/provider-quirks.json';
  }
  function loadQuirksStore() {
    try {
      var fsMod = require('fs');
      if (!fsMod.existsSync(quirksPath())) return { schema: 1, entries: {} };
      var j = JSON.parse(fsMod.readFileSync(quirksPath(), 'utf8'));
      return (j && typeof j === 'object' && j.entries && typeof j.entries === 'object') ? j : { schema: 1, entries: {} };
    } catch (e) {
      return { schema: 1, entries: {} };
    }
  }
  function quirkKey(origin, model) {
    return String(origin || '').trim().toLowerCase().replace(/\/+$/, '') + '|' + String(model || '').trim().toLowerCase();
  }
  function getProviderQuirks(origin, model) {
    var store = loadQuirksStore();
    var entry = store.entries[quirkKey(origin, model)];
    if (!entry || (entry.updatedAt && (Date.now() - entry.updatedAt) > QUIRKS_TTL_MS)) return {};
    return Object.assign({}, entry.quirks || {});
  }
  function recordProviderQuirk(origin, model, key, value) {
    var store = loadQuirksStore();
    var k = quirkKey(origin, model);
    var cur = store.entries[k] || { quirks: {}, updatedAt: 0 };
    cur.quirks[String(key)] = value;
    cur.updatedAt = Date.now();
    store.entries[k] = cur;
    try {
      var fsMod = require('fs');
      fsMod.mkdirSync('.sofuu/state', { recursive: true });
      fsMod.writeFileSync(quirksPath(), JSON.stringify(store, null, 2) + '\n', 'utf8');
    } catch (e) { /* best-effort cache persistence */ }
    return cur.quirks;
  }

  /* CLI-5: Token-calibrated auto-compaction trigger & Working Set Manifest. */
  function computeCompactTrigger(lastPromptTokens, pendingDeltaEst, windowTokens, ratio) {
    var win = Number(windowTokens || 0);
    var used = Math.max(0, Number(lastPromptTokens || 0)) + Math.max(0, Number(pendingDeltaEst || 0));
    var r = (typeof ratio === 'number' && ratio > 0 && ratio < 1) ? ratio : 0.78;
    if (!(win > 0)) return { trigger: false, utilization: 0, threshold: r };
    var util = used / win;
    return { trigger: util >= r, utilization: Math.round(util * 1000) / 1000, threshold: r, used: used, window: win };
  }

  function buildWorkingSetManifest(opts) {
    var o = opts || {};
    var lines = ['[Working Set Manifest]'];
    if (o.goal) lines.push('Goal: ' + String(o.goal).slice(0, 300));
    if (Array.isArray(o.files) && o.files.length) {
      lines.push('Files: ' + o.files.slice(0, 20).map(function (f) {
        return typeof f === 'string' ? f : (f.path + (f.sha256 ? '@' + String(f.sha256).slice(0, 8) : ''));
      }).join(', '));
    }
    if (Array.isArray(o.failingTests) && o.failingTests.length) {
      lines.push('Failing: ' + o.failingTests.slice(0, 10).join(' | '));
    }
    if (Array.isArray(o.constraints) && o.constraints.length) {
      lines.push('Constraints: ' + o.constraints.slice(0, 10).join('; '));
    }
    if (Array.isArray(o.nextSteps) && o.nextSteps.length) {
      lines.push('Next: ' + o.nextSteps.slice(0, 10).join(' -> '));
    }
    return lines.join('\n');
  }

  A.joinEndpoint = joinEndpoint;
  A.validateWireResponse = validateWireResponse;
  A.parseRetryAfter = parseRetryAfter;
  A.recoverTruncatedToolArgs = recoverTruncatedToolArgs;
  A.getProviderQuirks = getProviderQuirks;
  A.recordProviderQuirk = recordProviderQuirk;
  A.computeCompactTrigger = computeCompactTrigger;
  A.buildWorkingSetManifest = buildWorkingSetManifest;
  A.classifyError = classifyError;
  A.onErrorMode = onErrorMode;
  A.obsRunPath = obsRunPath;
  /* (A.memoryBackend export removed — AUDIT-2026-09-07 P3: zero consumers;
   * the backend a brain opens is resolved internally at run()/brainFor.) */
  /* The ONE brain handle for a def — the same BRAINS-cached entry a run()
   * turn recalls and stores with ({cma, sem, backend}), or null when
   * memory is off / the backend is unavailable. Hosts and drivers must
   * route direct brain ops (/remember, /share, …) through THIS instead of
   * opening a second handle: a QTSQ flush rewrites the whole file, so two
   * long-lived handles on one brain clobber each other (last flush wins). */
  A.brainFor = function (target) {
    try {
      var d = resolveDef(target);
      if (d.memory === 'off') return null;
      var backend = resolveBackend(d);
      if (!backend) return null;
      return brainFor(d, backend);
    } catch (e) { return null; }
  };
  /* M3 (Brain Core II): land a compacted session's distilled gist in the
   * brain — shared scope stores it as a first-class record with provenance
   * 'compact'; agent scope namespaces it like any turn. The SEM2 mirror
   * rides along (the exact text is the cross-channel join key). Gists
   * decay like any episodic fact — use keeps them alive (M2), and the
   * DeathLedger says when one goes. */
  A.rememberGist = async function (target, text) {
    try {
      var d = resolveDef(target);
      if (d.memory === 'off') return { ok: false, reason: 'memory off' };
      text = String(text == null ? '' : text).trim().slice(0, STORE_CAP_CHARS);
      if (!text) return { ok: false, reason: 'empty gist' };
      var backend = resolveBackend(d);
      if (!backend) return { ok: false, reason: 'no embed backend' };
      var entry = brainFor(d, backend);
      if (!entry || !entry.cma) return { ok: false, reason: 'no brain' };
      var qemb = await embedTextFor(d, backend, text);
      if (!qemb || !qemb.vec) return { ok: false, reason: 'no embedding' };
      var gist, ns = null;
      if (d.memory === 'agent') {
        ns = nsTurnKey('agent:' + d.name);
        if (typeof entry.cma.rememberEntityTurn === 'function') {
          gist = entry.cma.rememberEntityTurn(qemb.vec, text, ns, 'compact');
        } else {
          gist = entry.cma.rememberEntity(qemb.vec, text, ns, 'compact');
        }
      } else {
        gist = entry.cma.remember(qemb.vec, text, 'user', 0, 'compact');
      }
      try { entry.cma.flush(); } catch (eF) { /* the compacted memory is in memory; a failed flush retries on the next open. */ }
      if (entry.sem) {
        try {
          var sv = embedSemV2(text);
          if (sv) {
            if (ns && typeof entry.sem.rememberEntityTurn === 'function') {
              entry.sem.rememberEntityTurn(sv, text, ns, 'compact');
            } else if (ns && typeof entry.sem.rememberEntity === 'function') {
              entry.sem.rememberEntity(sv, text, ns, 'compact');
            } else {
              entry.sem.remember(sv, text, 'user', 0, 'compact');
            }
            entry.sem.flush();
          }
        } catch (eS) { /* cache flush; state is rebuilt on load. */ }
      }
      return { ok: typeof gist === 'number', id: gist, ns: ns };
    } catch (e) {
      return { ok: false, error: String((e && e.message) || e) };
    }
  };
  /* M2: resolve an interactive agent approval — the counterpart of the
   * approval_request events agent runs emit under approveInteractive.
   * allow=false keeps the gate's fail-closed 'denied by user' path;
   * allow=true with always=true pre-approves the tool for the REST of
   * that run only (the always-cache is per-run). */
  A.resolveApproval = function (id, allow, always) {
    var key = String(id == null ? '' : id);
    var p = AGENT_PENDING_APPROVALS[key];
    if (!p) return { ok: false, error: 'no pending agent approval with that id' };
    delete AGENT_PENDING_APPROVALS[key];
    p.resolve(allow ? (always ? { allow: true, always: true } : true) : false);
    return { ok: true };
  };
  /* Snapshot of the parked interactive approvals ({id, tool}) — a host
   * can list what it owes a decision on without keeping ids around from
   * the event stream (approval_request payloads already carry both).
   * Non-pending state reads as []; cheap enough to poll. */
  A.pendingApprovals = function () {
    var out = [];
    for (var k in AGENT_PENDING_APPROVALS) {
      out.push({ id: k, tool: AGENT_PENDING_APPROVALS[k].tool,
                 runId: AGENT_PENDING_APPROVALS[k].runId || '' });
    }
    return out;
  };

  /* ── AGP-004: approval receipts ───────────────────────────────────
   * _approvalAllows is the executor-facing check (src/js/tools.js calls it
   * at every `ask` verdict). The other two are for hosts and tests. */
  A._approvalAllows = approvalAllows;
  A.approvalStats = approvalReceiptStats;
  A.mintApproval = function (tool, args, runId) {
    return mintApprovalReceipt(tool, args, runId);
  };

  /* ── AGP-005: bounded live-event sink ─────────────────────────────
   * onEvent(runId|'*', fn) returns an unsubscribe function. The listener
   * receives {kind, runId, ts, payload}; return false to signal "not ready"
   * and the event stays queued (bounded, never unbounded). */
  A.onEvent = onAgentEvent;
  A.drainEvents = sinkDrain;
  A.sinkStats = eventSinkStats;
  /* Test/host hook: drive the sink directly (the loop reaches it through
   * obsEmit, which is private). */
  A._sinkEmit = sinkEmit;
  /* AGP-005 explicit flow control: setEventSinkMode(runId,'drop'|'fail'|'pause'),
   * pauseEvents/resumeEvents (async consumer pause()/resume()), sinkBackpressure. */
  A.setEventSinkMode = setEventSinkMode;
  A.pauseEvents = pauseEventSink;
  A.resumeEvents = resumeEventSink;
  A.sinkBackpressure = function (runId) {
    var s = EVENT_SINKS[String(runId == null ? '' : runId)];
    return !!(s && s.backpressure);
  };

  /* ── AGP-010: deterministic sub-agent synthesis ───────────────────
   * {text, mode, used, dropped, confidence}. No model call unless the caller
   * supplies opts.merge. */
  A.synthesize = synthesize;

  /* ── AGP-012: run index (derived from the real traces) ────────────
   * runs({status, agent, since, limit}) / runInfo(id) / pruneRuns({...}) */
  A.runs = runs;
  A.runInfo = runInfo;
  A.runEvents = runEvents;
  A.pruneRuns = pruneRuns;
  /* ── AGP-014: usage ─────────────────────────────────────────────
   * The same canonicalizer sofuu.events.canonicalUsage exposes, applied to a
   * run-shaped usage object. */
  A.canonicalUsage = canonicalUsage;

  /* ── M4.7: typed SDK inspection surface (session/memory/model/tool) ──
   * One JSON contract shared by JS callers, the C-ABI funnel
   * (`agent.inspectSession` …), and the typed Swift/Kotlin wrappers.
   * Every shape carries a canonical `usage` envelope where usage exists. */
  A.inspectSession = function (arg, opts) {
    var isObj = !!(arg && typeof arg === 'object');
    var o = isObj ? arg : (opts && typeof opts === 'object' ? opts : {});
    var id = isObj ? String(arg.id || arg.sid || '') : String(arg || '');
    var project = String(o.project || '.');
    if (!id) {
      var rawList = (sofuu.session && typeof sofuu.session.list === 'function')
        ? sofuu.session.list(JSON.stringify({ project: project })) : '{"ok":true,"sessions":[]}';
      var listObj = JSON.parse(rawList);
      var arr = (listObj && Array.isArray(listObj.sessions)) ? listObj.sessions : [];
      var outList = [];
      for (var i = 0; i < arr.length; i++) {
        var s0 = arr[i] || {};
        outList.push({
          id: String(s0.id || ''), title: String(s0.title || ''),
          updated: s0.updated || '', turns: Number(s0.turns) || 0,
          kind: s0.kind || undefined, status: s0.status || undefined,
          error: s0.error || undefined,
        });
      }
      return { ok: true, object: 'list', sessions: outList };
    }
    if (!sofuu.session || typeof sofuu.session.export !== 'function') {
      throw makeError('E_CAPABILITY', 'session inspection requires sofuu.session.export');
    }
    var docText = sofuu.session.export(JSON.stringify({ project: project, sid: id }));
    var doc = JSON.parse(docText);
    if (!doc || doc.ok === false) {
      throw makeError((doc && doc.code) || 'E_SESSION_NOT_FOUND',
        String((doc && doc.message) || ('session not found: ' + id)));
    }
    var session = (doc && doc.session) || {};
    var turnsRaw = Array.isArray(doc && doc.turns) ? doc.turns : [];
    var agg = { promptTokens: 0, completionTokens: 0, llmCalls: 0, toolCalls: 0 };
    var turns = [];
    for (var t = 0; t < turnsRaw.length; t++) {
      var tr = turnsRaw[t] || {};
      var cu = canonicalUsage(tr.usage || {});
      agg.promptTokens += cu.promptTokens | 0;
      agg.completionTokens += cu.completionTokens | 0;
      agg.llmCalls += cu.llmCalls | 0;
      agg.toolCalls += Array.isArray(tr.tools) ? tr.tools.length : 0;
      turns.push({
        id: String(tr.id || ''), index: Number(tr.index) || t,
        status: String(tr.status || 'done'),
        promptChars: String(tr.prompt == null ? '' : tr.prompt).length,
        answerChars: String(tr.answer == null ? '' : tr.answer).length,
        toolPairs: Array.isArray(tr.tool_pairs) ? tr.tool_pairs.length : 0,
        usage: cu,
      });
    }
    agg.model = String(session.model || '');
    agg.provider = String(session.provider || '');
    return {
      ok: true, id: String(session.id || id), title: String(session.title || ''),
      model: String(session.model || ''), provider: String(session.provider || ''),
      kind: String(session.kind || 'chat'), status: String(session.status || 'active'),
      created: String(session.created || ''), updated: String(session.updated || ''),
      turns: turns, usage: canonicalUsage(agg),
    };
  };

  A.inspectMemory = function (opts) {
    opts = (opts && typeof opts === 'object') ? opts : {};
    var target = { name: 'inspect', memory: 'on' };
    if (opts.brainPath) target.brainPath = String(opts.brainPath);
    if (opts.backend) target.memoryBackend = String(opts.backend);
    var entry = A.brainFor(target);
    if (!entry || !entry.cma) {
      return { ok: true, available: false, count: 0, brainPath: String(opts.brainPath || '') };
    }
    var cma = entry.cma;
    var stats = null;
    try { stats = (typeof cma.stats === 'function') ? cma.stats() : null; } catch (eSt) { stats = null; }
    if (typeof stats === 'string') {
      try { stats = JSON.parse(stats); } catch (eSt2) { /* keep as JSON string */ }
    }
    var count = 0;
    try { count = (typeof cma.count === 'function') ? (cma.count() | 0) : 0; } catch (eCnt) { count = 0; }
    var items = [];
    if (opts.limit && typeof cma.list === 'function') {
      try {
        var lr = cma.list({ offset: opts.offset || 0, limit: Math.min(200, opts.limit | 0) });
        var lo = (typeof lr === 'string') ? JSON.parse(lr) : lr;
        var arrM = (lo && Array.isArray(lo.items)) ? lo.items : [];
        for (var i = 0; i < arrM.length; i++) {
          var it = arrM[i] || {};
          items.push({ id: it.id, text: clip(String(it.text || ''), 200), role: String(it.role || '') });
        }
      } catch (eList) { /* optional listing */ }
    }
    return {
      ok: true, available: true, count: count,
      backend: String(entry.backend || ''),
      brainPath: String(opts.brainPath || ''),
      stats: stats || undefined,
      items: items.length ? items : undefined,
    };
  };

  A.inspectModel = function (arg, baseUrl) {
    var isObj = !!(arg && typeof arg === 'object');
    var m = String(isObj ? (arg.model || '') : (arg || ''));
    var bu = String(isObj ? (arg.baseUrl || '') : (baseUrl || ''));
    if (!m) throw makeError('E_INVALID_ARGS', 'inspectModel: model is required');
    var capsRaw = null;
    try {
      if (sofuu.ai && typeof sofuu.ai.modelCaps === 'function') {
        capsRaw = sofuu.ai.modelCaps(m, bu || undefined);
      }
    } catch (eCaps) { capsRaw = null; }
    var caps = null;
    if (typeof capsRaw === 'string') {
      try { caps = JSON.parse(capsRaw); } catch (eP) { caps = null; }
    } else if (capsRaw && typeof capsRaw === 'object') {
      caps = capsRaw;
    }
    return {
      ok: true, model: m, baseUrl: bu,
      contextWindow: (caps && (caps.contextWindow || caps.context_window || caps.window)) || null,
      maxOutput: (caps && (caps.maxOutput || caps.max_output)) || null,
      caps: caps || null,
    };
  };

  A.inspectTool = function (arg) {
    var isObj = !!(arg && typeof arg === 'object');
    var name = isObj ? String(arg.name || '') : String(arg || '');
    var inv = [];
    try { inv = (sofuu.tools && typeof sofuu.tools.list === 'function') ? sofuu.tools.list() : []; }
    catch (eL) { inv = []; }
    if (!name) return { ok: true, object: 'list', tools: inv };
    var found = null;
    for (var i = 0; i < inv.length; i++) {
      if (inv[i] && String(inv[i].name || '') === name) { found = inv[i]; break; }
    }
    if (!found) throw makeError('E_TOOL_NOT_FOUND', "no tool named '" + name + "'");
    var verdict = null;
    try { verdict = JSON.parse(sofuu.policy.evaluate({ op: 'tool.run', tool: name })); }
    catch (eV) { verdict = null; }
    return { ok: true, tool: found, policy: verdict || undefined };
  };

  /* ── AGP-018: routing ──────────────────────────────────────────
   * routePlan(def, opts) is the pure planner the run uses; exposing it makes
   * the ladder reviewable without spending a provider call. */
  A.routePlan = buildRouteLadder;
  A.routeBustsBudget = routeBustsBudget;
  A.routeFallbackCodes = function () { return Object.keys(ROUTE_FALLBACK_CODES); };

  /* ── AGP-017: prompt registry ───────────────────────────────────
   * resolve(ref, version) reads a version without defining an agent;
   * put() writes one (used by `sofuu prompts`); list() enumerates. */
  A.prompts = {
    resolve: function (ref, version, opts) {
      return readPromptVersion(String(ref), String(version), opts || {});
    },
    resolveSpec: function (spec, opts) { return resolvePromptSpec(spec, opts || {}); },
    put: putPrompt,
    list: listPrompts,
    dir: function (opts) { return promptsRoot(opts); },
  };

  /* ── AGP-011: lifecycle ──────────────────────────────────────────
   * register(def,{source}) / update(name,patch) / remove(name) /
   * describe(name). define/list/loadDir keep their exact behaviour. */
  A.register = register;
  A.update = updateAgent;
  A.remove = removeAgent;
  A.describe = describeAgent;

  /* ── MS3: optional halves (PLAN-SOFUU-MEMORY-AND-SPEED-STABILIZATION) ──
   * Durable execution, OTel export, the workflow engine and the evaluation
   * harness are not needed by a normal turn. Their engine lives in
   * `agent_extras.js` and is evaluated on first use, exactly like a lazy
   * driver. The wrappers below are the whole cost a core-only caller pays.
   * `ensureExtras()` is also what run() calls when an opt-in (`durable`,
   * `otel`) asks for the optional half. */
  function ensureExtras() {
    if (A._extras_loaded) return A.__extrasApi || null;
    if (typeof __sofuu_agent_extras_load === 'function') {
      try { __sofuu_agent_extras_load(); }
      catch (e) {
        /* A torn/missing snapshot must fail the opt-in, not the whole agent
         * namespace. The wrapper's throw names the capability. */
        A._extras_error = e;
      }
    }
    return A.__extrasApi || null;
  }
  function requireExtras() {
    var api = ensureExtras();
    if (!api) {
      var why = A._extras_error ? (' (' + String((A._extras_error && A._extras_error.message) || A._extras_error) + ')') : '';
      throw makeError('E_CAP_MISSING', 'agent extras are unavailable in this build' + why);
    }
    return api;
  }
  /* The run loop calls these names directly; each forwards to the optional
   * half only when the caller opted in (durable effects / OTel export). */
  function _fx_effectsRead(runId, opts2) { return requireExtras().effectsRead(runId, opts2); }
  function _fx_effectsAppend(runId, kind, rec) { return requireExtras().effectsAppend(runId, kind, rec); }
  function _fx_effectsHash(tool, args) { return requireExtras().effectsHash(tool, args); }
  function _fx_otelEnabled(opts2) { return requireExtras().otelEnabled(opts2); }
  function _fx_otelSpans(trace, opts2) { return requireExtras().otelSpans(trace, opts2); }
  function _fx_otelExport(spans, opts2) { return requireExtras().otelExport(spans, opts2); }

  A.effects = {
    journalPath: function () { return requireExtras().effectsPath.apply(null, arguments); },
    intent: function (runId, rec) { return requireExtras().effectsAppend(runId, 'intent', rec); },
    commit: function (runId, rec) { return requireExtras().effectsAppend(runId, 'committed', rec); },
    abort: function (runId, rec) { return requireExtras().effectsAppend(runId, 'aborted', rec); },
    read: function () { return requireExtras().effectsRead.apply(null, arguments); },
    reconcile: function () { return requireExtras().effectsReconcile.apply(null, arguments); },
    replay: function () { return requireExtras().effectsReplay.apply(null, arguments); },
    hash: function (tool, args) { return requireExtras().effectsHash(tool, args); },
  };
  A.timers = {
    set: function () { return requireExtras().timerSet.apply(null, arguments); },
    list: function () { return requireExtras().timerList.apply(null, arguments); },
    due: function () { return requireExtras().timerDue.apply(null, arguments); },
    fire: function () { return requireExtras().timerFire.apply(null, arguments); },
    cancel: function () { return requireExtras().timerCancel.apply(null, arguments); },
  };
  A.otel = {
    enabled: function () { return requireExtras().otelEnabled.apply(null, arguments); },
    spans: function () { return requireExtras().otelSpans.apply(null, arguments); },
    payload: function () { return requireExtras().otelPayload.apply(null, arguments); },
    export: function () { return requireExtras().otelExport.apply(null, arguments); },
    sampleRate: function () { return requireExtras().otelSampleRate.apply(null, arguments); },
    sampled: function () { return requireExtras().otelSampled.apply(null, arguments); },
  };
  A.evalSuite = function () { return requireExtras().evalSuite.apply(null, arguments); };
  A.scoreCase = function () { return requireExtras().scoreCase.apply(null, arguments); };
  A.workflow = {
    define: function (spec) { return requireExtras().workflow.define(spec); },
    validate: function (spec) { return requireExtras().workflow.validate(spec); },
    run: function (specOrDef, opts2) { return requireExtras().workflow.run(specOrDef, opts2); },
    resume: function (runId, opts2) { return requireExtras().workflow.resume(runId, opts2); },
  };

  /* The bridge exposes the core privates the optional half shares. It is
   * read once, when agent_extras.js evaluates; a missing name is a build
   * error in that module, not a silent undefined. */
  Object.defineProperty(A, '__extrasBridge', {
    configurable: true,
    value: function () {
      return {
        makeError: makeError,
        obsProject: obsProject,
        REGISTRY: REGISTRY,
        argsDigest: argsDigest,
        clip: clip,
        run: run,
        VERSION: VERSION,
      };
    },
  });


  /* ── AGP-031: handoff state machine ─────────────────────────────
   * Exposed so a host can validate a transfer without a provider call. */
  A.handoffPlan = planHandoff;
  A.handoff = planHandoff;

  /* ── AGP-030: multimodal content parts ───────────────────────────
   * validateParts(content) -> {ok, parts}|{ok:false, code, error};
   * requireParts(parts, model) throws E_CAPABILITY when the model cannot
   * accept the modality (never a silent text downgrade). */
  A.validateParts = validateContentParts;
  A.requireParts = function (content, model) {
    var v = validateContentParts(content);
    if (!v.ok) {
      throw makeError(v.code || 'E_SCHEMA', v.error || 'invalid content parts');
    }
    requirePartsCapability(v.parts, model);
    return v.parts;
  };

  /* ── AGP-036: guardrails ──────────────────────────────────────────
   * Off by default; a def opts in with `guard: 'mask'|'deny'`. */
  /* AGP-054: one canonical text redactor for logs, traces, the run index and
   * hosts that want the same net. */
  A.redact = redactLogText;

  A.guard = {
    scan: guardScan,
    mask: guardMask,
    apply: guardApply,
    redactObject: guardObjectStrings,
    /* AGP-036 hook surface. A caller can run the same detector table at the
     * four boundaries without reimplementing the modes; the agent loop uses
     * the same functions internally. */
    beforeModel: function (text, opts) {
      return guardApply(text, opts || {}).text;
    },
    afterModel: function (text, opts) {
      return guardApply(text, opts || {}).text;
    },
    beforeTool: function (args, opts) {
      var copy = args;
      if (args && typeof args === 'object' && !Array.isArray(args)) {
        try { copy = JSON.parse(JSON.stringify(args)); } catch (eC) { copy = args; }
      }
      var masked = guardObjectStrings(copy, opts || {});
      return { args: copy, masked: masked,
               scan: guardScan(JSON.stringify(copy), opts || {}) };
    },
    afterTool: function (result, opts) {
      if (typeof result === 'string') return guardApply(result, opts || {}).text;
      if (result && typeof result === 'object') {
        var copy = result;
        try { copy = JSON.parse(JSON.stringify(result)); } catch (eC2) { copy = result; }
        guardObjectStrings(copy, opts || {});
        return copy;
      }
      return result;
    },
    /* Provider moderation is explicitly configured and never inferred: a
     * missing endpoint is E_CAP_MISSING, not a silent "clean". The request
     * shape is the OpenAI-compatible moderation protocol, but the endpoint
     * is the caller's; no vendor URL is baked in. */
    moderate: async function (text, opts) {
      opts = opts || {};
      var endpoint = String(opts.endpoint || '');
      if (!endpoint) {
        throw makeError('E_CAP_MISSING',
          'guard.moderate: configure a moderation endpoint (opts.endpoint); no moderation capability is assumed');
      }
      var headers = { 'content-type': 'application/json' };
      if (opts.apiKey) headers.authorization = 'Bearer ' + String(opts.apiKey);
      var body = { input: String(text == null ? '' : text) };
      if (opts.model) body.model = String(opts.model);
      var res;
      try {
        res = await fetch(endpoint, { method: 'POST', headers: headers, body: JSON.stringify(body) });
      } catch (eF) {
        throw makeError('E_PROVIDER', 'guard.moderate: endpoint unreachable: ' + clip(String((eF && eF.message) || eF), 160));
      }
      if (!res || !res.ok) {
        throw makeError('E_PROVIDER', 'guard.moderate: endpoint answered ' + String(res && res.status));
      }
      var j = null;
      try { j = await res.json(); } catch (eJ) {
        throw makeError('E_PROVIDER', 'guard.moderate: endpoint did not return JSON');
      }
      var results = (j && Array.isArray(j.results)) ? j.results : [];
      if (!results.length) {
        throw makeError('E_PROVIDER', 'guard.moderate: endpoint returned no results');
      }
      var cats = {};
      for (var i = 0; i < results.length; i++) {
        var c = (results[i] && results[i].categories) || {};
        Object.keys(c).forEach(function (k) { if (c[k]) cats[k] = true; });
      }
      return { flagged: results.some(function (r) { return !!(r && r.flagged); }),
               categories: Object.keys(cats), results: results };
    },
    setMode: function (mode) {
      var m = String(mode || '');
      if (m !== 'off' && m !== 'mask' && m !== 'deny') {
        throw makeError('E_INVALID_ARGS', "guard.setMode: expected 'off', 'mask' or 'deny'");
      }
      GUARD_MODE = m;
      return { ok: true, mode: m };
    },
    getMode: function () { return GUARD_MODE; },
    detectors: function () {
      return GUARD_DETECTORS.map(function (d) { return d.id; });
    },
  };
})();
