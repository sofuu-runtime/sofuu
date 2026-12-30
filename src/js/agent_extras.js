/* src/js/agent_extras.js — the optional half of the agent driver.
 *
 * MS3 (PLAN-SOFUU-MEMORY-AND-SPEED-STABILIZATION): `agent.js` keeps the turn
 * loop and direct tool dispatch. These surfaces are not needed by a normal
 * turn and are evaluated on first use:
 *   - AGP-033 durable execution (effect journal + durable timers)
 *   - AGP-034 OpenTelemetry export
 *   - AGP-032 workflow / DAG engine
 *   - AGP-016 evaluation harness
 *
 * agent.js installs small forwarding wrappers; this file replaces them with
 * the real values and publishes `__extrasApi` for the core run loop's opt-in
 * effect/OTel path. A build may omit this snapshot: the wrappers then throw
 * E_CAP_MISSING instead of pretending the surface exists.
 */
(function () {
  'use strict';
  var g = globalThis;
  var sofuu = g.sofuu;
  var A = sofuu && sofuu.agent;
  if (!A || A._extras_loaded) return;
  var bridge = (typeof A.__extrasBridge === 'function') ? A.__extrasBridge() : null;
  if (!bridge) throw new Error('agent_extras: the core agent driver must load first');
  var makeError = bridge.makeError;
  var obsProject = bridge.obsProject;
  var REGISTRY = bridge.REGISTRY;
  var argsDigest = bridge.argsDigest;
  var clip = bridge.clip;
  var run = bridge.run;
  var VERSION = bridge.VERSION || '0.1.0';

  /* ── AGP-033: durable execution ────────────────────────────────────
   * Checkpoints already survive a restart; tool EFFECTS did not. The
   * SQLite ledger holds an `intent` before a
   * side-effecting tool, a `committed` (or `aborted`) after. A resumed run
   * that finds an intent with no commit must reconcile — exactly-once is
   * only promised when the tool can be queried or takes an idempotency
   * key; otherwise the honest answer is E_EFFECT_UNKNOWN, never a retry. */
  function effectsDir(opts) {
    return obsProject().replace(/\/+$/, '') + '/.sofuu/effects';
  }
  function effectsPath(runId, opts) {
    var safe = String(runId || 'run').replace(/[^A-Za-z0-9._-]/g, '_').slice(0, 120);
    return effectsDir(opts) + '/' + safe + '.jsonl';
  }
  function effectsHash(tool, args) {
    var h = argsDigest({ tool: String(tool || ''), args: args || {} });
    return h || '';
  }
  function effectsRecord(kind, rec) {
    var o = { t: new Date().toISOString(), kind: kind };
    rec = rec || {};
    var keys = ['runId', 'stepId', 'effectId', 'tool', 'argsHash', 'resultRef', 'error', 'idempotencyKey'];
    for (var i = 0; i < keys.length; i++) {
      if (rec[keys[i]] !== undefined && rec[keys[i]] !== null) o[keys[i]] = rec[keys[i]];
    }
    return o;
  }
  function effectMetadata(op, runId, value, legacy) {
    if (!sofuu.session || typeof sofuu.session._operational !== 'function') {
      throw makeError('E_CAPABILITY', 'durable effects require SQLite WAL');
    }
    var reply = JSON.parse(sofuu.session._operational(JSON.stringify({
      op: op, project: obsProject(), id: String(runId), value: value, legacy: legacy,
    })));
    if (!reply.ok) throw makeError('E_EFFECT_IO', reply.message);
    return reply.value;
  }
  async function effectsAppend(runId, kind, rec) {
    var record = effectsRecord(kind, Object.assign({}, rec, { runId: String(runId) }));
    var rows = effectMetadata('effect_read', runId);
    var legacy = rows.length ? [] : (await readLegacyEffects(runId)).records;
    return { ok: true, path: effectMetadata('effect_append', runId, record, legacy) };
  }
  async function readLegacyEffects(runId) {
    var text = '';
    try { text = await sofuu.fs.readFile(effectsPath(runId), 'utf8'); }
    catch (e) {
      if (String((e && e.message) || e).indexOf('no such file') >= 0) {
        return { records: [], bad: 0 };
      }
      throw makeError('E_EFFECT_IO', 'effect journal read failed: ' + String((e && e.message) || e));
    }
    var records = [];
    var bad = 0;
    var lines = String(text).split('\n');
    for (var i = 0; i < lines.length; i++) {
      if (!lines[i].trim()) continue;
      try {
        var r = JSON.parse(lines[i]);
        if (r && typeof r === 'object' && r.kind) records.push(r);
        else bad++;
      } catch (eP) { bad++; }
    }
    return { records: records, bad: bad };
  }
  async function effectsRead(runId) {
    var records = effectMetadata('effect_read', runId);
    var path = obsProject().replace(/\/+$/, '') + '/.sofuu/runtime.sqlite3';
    var bad = 0;
    if (!records.length) {
      var legacy = await readLegacyEffects(runId);
      records = legacy.records;
      bad = legacy.bad;
      if (records.length) path = effectsPath(runId);
    }
    var byEffect = {};
    for (var j = 0; j < records.length; j++) {
      var r2 = records[j];
      var id = String(r2.effectId || '');
      if (!id) continue;
      if (r2.kind === 'intent') {
        if (!byEffect[id]) byEffect[id] = { intent: r2, commit: null, abort: null };
        else { byEffect[id].intent = r2; byEffect[id].abort = null; }
      } else if (r2.kind === 'committed') {
        if (!byEffect[id]) byEffect[id] = { intent: null, commit: null, abort: null };
        byEffect[id].commit = r2;
      } else if (r2.kind === 'aborted') {
        if (!byEffect[id]) byEffect[id] = { intent: null, commit: null, abort: null };
        byEffect[id].abort = r2;
      }
    }
    var intents = [];
    var unknown = [];
    for (var eid in byEffect) {
      if (!Object.prototype.hasOwnProperty.call(byEffect, eid)) continue;
      var ent = byEffect[eid];
      if (ent.intent) intents.push(ent.intent);
      if (ent.intent && !ent.commit && !ent.abort) unknown.push(ent.intent);
    }
    return { runId: String(runId), path: path, records: records, byEffect: byEffect,
             intents: intents, unknown: unknown, corruptLines: bad };
  }
  /* Resolve every intent without a commit. `resolvers` is
   * {effectId: fn(intent) -> {status:'committed', resultRef}|{status:'aborted'}|null}.
   * An unresolved intent FAILS CLOSED with E_EFFECT_UNKNOWN. */
  async function effectsReconcile(runId, resolvers) {
    var j = await effectsRead(runId);
    var resolved = [];
    var unknown = [];
    for (var i = 0; i < j.unknown.length; i++) {
      var intent = j.unknown[i];
      var eid = String(intent.effectId);
      var fn = resolvers && resolvers[eid];
      var verdict = null;
      if (typeof fn === 'function') {
        try { verdict = await fn(intent); } catch (e) { verdict = null; }
      }
      if (verdict && verdict.status === 'committed') {
        await effectsAppend(runId, 'committed', { effectId: eid, tool: intent.tool,
          resultRef: verdict.resultRef, reconciled: true });
        resolved.push({ effectId: eid, status: 'committed', resultRef: verdict.resultRef });
      } else if (verdict && verdict.status === 'aborted') {
        await effectsAppend(runId, 'aborted', { effectId: eid, tool: intent.tool,
          error: String(verdict.error || 'reconciled as not applied') });
        resolved.push({ effectId: eid, status: 'aborted' });
      } else {
        unknown.push(intent);
      }
    }
    if (unknown.length) {
      var err = makeError('E_EFFECT_UNKNOWN',
        unknown.length + ' effect(s) were started but never confirmed: ' +
        unknown.map(function (u) { return String(u.tool || '?') + '/' + String(u.effectId || '?'); }).join(', ') +
        ' — query the tool or refuse to retry');
      err.effects = unknown;
      throw err;
    }
    return { runId: String(runId), resolved: resolved, unknown: [] };
  }
  /* Rebuild the deterministic step list from the journal. With `execute`,
   * committed effects are replayed through it in order; the journal is the
   * source of truth, not the transcript. */
  async function effectsReplay(runId, opts) {
    opts = opts || {};
    var j = await effectsRead(runId);
    var from = opts.fromStep === undefined || opts.fromStep === null ? null : String(opts.fromStep);
    var started = false;
    var steps = [];
    for (var i = 0; i < j.records.length; i++) {
      var r = j.records[i];
      if (!r.effectId) continue;
      if (!started) {
        if (from === null || String(r.stepId || '') === from) started = true;
        else continue;
      }
      if (r.kind === 'committed') {
        var step = { effectId: r.effectId, stepId: r.stepId, tool: r.tool,
                     argsHash: r.argsHash, resultRef: r.resultRef };
        if (typeof opts.execute === 'function') {
          step.replayed = await opts.execute(step);
        }
        steps.push(step);
      }
    }
    return { runId: String(runId), steps: steps, unknown: j.unknown };
  }

  /* ── AGP-033: durable timers ──────────────────────────────────────
   * A timer is a deadline + a JSON action in sofuu.state, so a restart
   * can still answer "what was due while we were down". */
  function timerStore() {
    if (typeof sofuu === 'undefined' || !sofuu.state ||
        typeof sofuu.state.open !== 'function') {
      throw makeError('E_CAP_MISSING', 'durable timers need sofuu.state (unavailable in this build)');
    }
    return sofuu.state.open('durable-timers');
  }
  function timerSet(name, atMs, action, opts) {
    var n = String(name || '');
    if (!n) throw makeError('E_INVALID_ARGS', 'timer.set: name is required');
    var at = Number(atMs);
    if (!Number.isFinite(at) || at <= 0) {
      throw makeError('E_INVALID_ARGS', 'timer.set: at must be a positive epoch-ms value');
    }
    var rec = { name: n, at: Math.floor(at), action: action === undefined ? null : action,
                createdAt: Date.now(), idempotencyKey: (opts && opts.idempotencyKey) || undefined };
    timerStore().set('timer:' + n, rec);
    return rec;
  }
  function timerList() {
    var st = timerStore();
    var keys = st.keys('timer:');
    var out = [];
    for (var i = 0; i < keys.length; i++) {
      var v = st.get(keys[i]);
      if (v && typeof v === 'object') out.push(v);
    }
    out.sort(function (a, b) { return a.at - b.at || String(a.name).localeCompare(String(b.name)); });
    return out;
  }
  function timerDue(nowMs) {
    var now = Number(nowMs) || Date.now();
    return timerList().filter(function (t) { return t.at <= now; });
  }
  function timerFire(name, nowMs) {
    var n = String(name || '');
    var st = timerStore();
    var rec = st.get('timer:' + n);
    if (!rec) return null;
    var now = Number(nowMs) || Date.now();
    if (rec.at > now) return null;
    st.delete('timer:' + n);
    return rec;
  }
  function timerCancel(name) {
    return timerStore().delete('timer:' + String(name || ''));
  }

  /* ── AGP-034: OpenTelemetry export ────────────────────────────────
   * OTLP/HTTP JSON over the runtime's existing fetch, opt-in. The span
   * map is a pure function of the run trace; attributes are an explicit
   * allowlist (no prompt, no task, no key, no tool arguments). Export is
   * best-effort: a collector that is down must never fail the run. */
  function otelEnv(name) {
    try { return process.env && process.env[name] ? String(process.env[name]) : ''; }
    catch (e) { return ''; }
  }
  function otelEnabled(opts) {
    if (opts && opts.endpoint) return true;
    return !!otelEnv('SOFUU_OTEL_ENDPOINT');
  }
  function otelHex32(s) {
    /* FNV-1a, twice with different seeds → 32 hex chars. Deterministic per
     * run so a re-export lands on the same trace id. */
    function fnv(str, seed) {
      var h = seed >>> 0;
      for (var i = 0; i < str.length; i++) {
        h ^= str.charCodeAt(i);
        h = Math.imul(h, 16777619) >>> 0;
      }
      return ('00000000' + h.toString(16)).slice(-8);
    }
    return fnv(s, 2166136261) + fnv(s, 2246822519) + fnv(s, 3266489917) + fnv(s, 668265263);
  }
  function otelHex16(s) { return otelHex32(s).slice(0, 16); }
  function otelSampleRate() {
    var raw = otelEnv('SOFUU_OTEL_SAMPLE');
    if (!raw) return 1;
    var v = Number(raw);
    return Number.isFinite(v) && v >= 0 && v <= 1 ? v : 1;
  }
  function otelSampled(runId, rate) {
    if (rate >= 1) return true;
    if (rate <= 0) return false;
    var h = otelHex32(String(runId)).slice(0, 8);
    return (parseInt(h, 16) / 0x100000000) < rate;
  }
  function otelAttr(key, value) {
    if (value === undefined || value === null || value === '') return null;
    if (typeof value === 'number' && isFinite(value)) {
      return { key: key, value: { intValue: String(Math.trunc(value)) } };
    }
    if (typeof value === 'boolean') return { key: key, value: { boolValue: value } };
    var s = String(value);
    if (s.length > 200) s = s.slice(0, 200);
    return { key: key, value: { stringValue: s } };
  }
  function otelSpans(traceEvents, meta) {
    meta = meta || {};
    var evs = Array.isArray(traceEvents) ? traceEvents : [];
    var runId = String(meta.runId || 'run');
    var traceId = otelHex32(runId);
    var base = null;
    var endT = 0;
    for (var i = 0; i < evs.length; i++) {
      var e0 = evs[i];
      var t0 = Number(e0.t) || 0;
      if (base === null || t0 < base) base = t0;
      if (t0 > endT) endT = t0;
    }
    if (base === null) base = 0;
    var wallStart = Number(meta.startedAt) || (Date.now() - Math.max(0, endT - base));
    /* Nanoseconds since the epoch do not fit a double exactly (1.7e18 is far
     * past 2^53). Keep the milliseconds exact and append the six zeroes as
     * text, so two spans' difference is the true duration rather than the
     * rounding error of a 1.7e18 multiply. */
    function ns(offsetMs) { return String(Math.round(wallStart + Number(offsetMs || 0))) + '000000'; }
    var spans = [];
    var rootId = otelHex16(runId + ':root');
    var model = String(meta.model || '');
    var agent = String(meta.agent || '');
    var rootAttrs = [otelAttr('agent.name', agent), otelAttr('run.id', runId),
                     otelAttr('gen_ai.request.model', model),
                     otelAttr('service.name', 'sofuu')].filter(Boolean);
    spans.push({ traceId: traceId, spanId: rootId, name: 'agent.run', kind: 1,
                 startTimeUnixNano: ns(base), endTimeUnixNano: ns(endT || base),
                 attributes: rootAttrs, status: { code: meta.status === 'failed' ? 2 : 1 } });
    /* One `llm` event marks the COMPLETION of a model call (agent.js emits
     * it with that call's usage). The span runs from the previous settled
     * event to this one: turn latency is the gap, and a gap is all the
     * trace can honestly claim without a per-request start stamp. */
    var last = base;
    var turnN = 0;
    var openTool = null;
    for (var m = 0; m < evs.length; m++) {
      var em = evs[m];
      var tm = Number(em.t) || 0;
      if (em.kind === 'llm') {
        turnN++;
        var p = em.payload || {};
        var u = p.usage || {};
        var s0 = (tm >= last) ? last : tm;
        spans.push({ traceId: traceId, spanId: otelHex16(runId + ':turn:' + turnN),
                     parentSpanId: rootId, name: 'agent.turn', kind: 1,
                     startTimeUnixNano: ns(s0), endTimeUnixNano: ns(tm),
                     attributes: [otelAttr('gen_ai.usage.prompt_tokens', u.promptTokens),
                                  otelAttr('gen_ai.usage.completion_tokens', u.completionTokens),
                                  otelAttr('gen_ai.usage.cached_tokens', u.cacheReadTokens),
                                  otelAttr('agent.turn.round', p.round),
                                  otelAttr('gen_ai.request.model', model)].filter(Boolean),
                     status: { code: 1 } });
        last = tm;
      } else if (em.kind === 'tool') {
        openTool = { t: tm, name: String((em.payload && em.payload.name) || 'tool'), n: m };
      } else if (em.kind === 'tool_result') {
        var pr = em.payload || {};
        var op = openTool || { t: tm, name: String(pr.name || 'tool'), n: m };
        var dur = Number(pr.duration_ms);
        var startT = Number.isFinite(dur) && dur >= 0 ? Math.max(op.t, tm - dur) : op.t;
        spans.push({ traceId: traceId, spanId: otelHex16(runId + ':tool:' + op.n),
                     parentSpanId: rootId, name: 'tool.call', kind: 3,
                     startTimeUnixNano: ns(startT), endTimeUnixNano: ns(tm),
                     attributes: [otelAttr('tool.name', op.name || pr.name),
                                  otelAttr('tool.ok', pr.ok !== false),
                                  otelAttr('tool.blocked', pr.blocked),
                                  otelAttr('tool.source', pr.source),
                                  otelAttr('tool.error_code', pr.error_code)].filter(Boolean),
                     status: { code: pr.ok === false ? 2 : 1 } });
        openTool = null;
        last = tm;
      }
    }
    if (openTool) {
      spans.push({ traceId: traceId, spanId: otelHex16(runId + ':tool:' + openTool.n),
                   parentSpanId: rootId, name: 'tool.call', kind: 3,
                   startTimeUnixNano: ns(openTool.t), endTimeUnixNano: ns(endT || openTool.t),
                   attributes: [otelAttr('tool.name', openTool.name), otelAttr('tool.ok', false)].filter(Boolean),
                   status: { code: 2 } });
    }
    return { traceId: traceId, spans: spans, sampled: otelSampled(runId, otelSampleRate()) };
  }
  function otelPayload(spans, meta) {
    return {
      resourceSpans: [{
        resource: { attributes: [{ key: 'service.name', value: { stringValue: 'sofuu' } }] },
        scopeSpans: [{
          scope: { name: 'sofuu.agent', version: VERSION },
          spans: (spans || []).map(function (s) {
            return {
              traceId: s.traceId, spanId: s.spanId,
              parentSpanId: s.parentSpanId || undefined,
              name: s.name, kind: s.kind,
              startTimeUnixNano: s.startTimeUnixNano,
              endTimeUnixNano: s.endTimeUnixNano,
              attributes: s.attributes || [],
              status: s.status || { code: 1 },
            };
          }),
        }],
      }],
    };
  }
  function otelHeaders() {
    var out = { 'content-type': 'application/json' };
    var raw = otelEnv('SOFUU_OTEL_HEADERS');
    if (raw) {
      try {
        var o = JSON.parse(raw);
        if (o && typeof o === 'object') {
          for (var k in o) {
            if (Object.prototype.hasOwnProperty.call(o, k) && typeof o[k] === 'string' &&
                !/[\r\n]/.test(o[k])) out[k] = o[k];
          }
        }
      } catch (e) { /* malformed headers are ignored, never echoed */ }
    }
    return out;
  }
  async function otelExport(spans, opts) {
    opts = opts || {};
    var endpoint = String(opts.endpoint || otelEnv('SOFUU_OTEL_ENDPOINT'));
    if (!endpoint) return { ok: false, code: 'E_CAP_MISSING', error: 'SOFUU_OTEL_ENDPOINT is not set' };
    if (!spans || !spans.spans || !spans.spans.length) return { ok: true, skipped: true, spans: 0 };
    if (!spans.sampled) return { ok: true, skipped: true, sampled: false, spans: spans.spans.length };
    var body = JSON.stringify(otelPayload(spans.spans, opts));
    var ctrl = (typeof AbortController === 'function') ? new AbortController() : null;
    var timer = null;
    var timeoutMs = Number(opts.timeoutMs) || 5000;
    var race = null;
    if (ctrl) {
      timer = setTimeout(function () { try { ctrl.abort(); } catch (e) { /* already settled */ } }, timeoutMs);
    } else {
      race = new Promise(function (_, rej) { setTimeout(function () { rej(new Error('timeout')); }, timeoutMs); });
    }
    try {
      var req = fetch(endpoint, { method: 'POST', headers: otelHeaders(), body: body,
                                  signal: ctrl ? ctrl.signal : undefined });
      var res = await (race ? Promise.race([req, race]) : req);
      return { ok: !!(res && res.ok), status: res && res.status, spans: spans.spans.length };
    } catch (e) {
      /* A collector that is down is a coverage gap, never a run failure. */
      return { ok: false, error: String((e && e.message) || e), spans: spans.spans.length };
    } finally {
      if (timer) clearTimeout(timer);
    }
  }

  /* ── AGP-032: workflow / DAG engine ────────────────────────────────
   * `triggers` are event loops; this is an explicit graph. One validator
   * and one deterministic scheduler live here; steps are either a tool or
   * an agent, references are `{from:'stepId.path'}`, and state (including
   * finished step outputs) is persisted after every step so a failed run
   * can resume without repeating completed work.
   *
   * Determinism: a level is the set of steps whose dependencies are all
   * done; steps execute concurrently within a level but are recorded in
   * declaration order, and the output map is keyed by id. Retry policy is
   * part of the step, never ambient. */
  var WORKFLOW_MAX_STEPS = 256;
  var WORKFLOW_DEFAULT_TIMEOUT = 30000;

  function workflowRefs(node, out) {
    out = out || [];
    if (!node || typeof node !== 'object') return out;
    if (Array.isArray(node)) {
      for (var i = 0; i < node.length; i++) workflowRefs(node[i], out);
      return out;
    }
    var keys = Object.keys(node);
    for (var k = 0; k < keys.length; k++) {
      var v = node[keys[k]];
      if (keys[k] === 'from' && typeof v === 'string' && v) {
        out.push(v);
      } else if (v && typeof v === 'object') {
        workflowRefs(v, out);
      }
    }
    return out;
  }

  /* Validate structure, ids, references and cycles. Pure; never runs a
   * step. {ok:true, plan:{levels:[[id...]], deps}} or {ok:false, errors}. */
  function workflowValidate(spec) {
    var errors = [];
    if (!spec || typeof spec !== 'object' || Array.isArray(spec)) {
      return { ok: false, errors: ['workflow spec must be an object'] };
    }
    var name = String(spec.name || '');
    if (!name) errors.push('workflow needs a name');
    var steps = Array.isArray(spec.steps) ? spec.steps : null;
    if (!steps || !steps.length) {
      return { ok: false, errors: errors.concat(['workflow needs a non-empty steps array']) };
    }
    if (steps.length > WORKFLOW_MAX_STEPS) {
      errors.push('workflow has ' + steps.length + ' steps (cap ' + WORKFLOW_MAX_STEPS + ')');
    }
    var byId = {};
    var deps = {};
    for (var i = 0; i < steps.length; i++) {
      var st = steps[i];
      var id = String((st && st.id) || '');
      if (!id) { errors.push('step ' + i + ' needs an id'); continue; }
      if (byId[id]) { errors.push('duplicate step id "' + id + '"'); continue; }
      byId[id] = st;
      var hasTool = !!(typeof st.tool === 'string' && st.tool);
      var hasAgent = !!(typeof st.agent === 'string' && st.agent);
      if (hasTool === hasAgent) {
        errors.push('step "' + id + '" needs exactly one of tool|agent');
      }
      if (st.input !== undefined && (st.input === null || typeof st.input !== 'object')) {
        errors.push('step "' + id + '" input must be an object');
      }
      if (st.retry !== undefined) {
        if (typeof st.retry !== 'object' || st.retry === null ||
            !Number.isFinite(Number(st.retry.max)) || Number(st.retry.max) < 0 ||
            Number(st.retry.max) > 10) {
          errors.push('step "' + id + '" retry.max must be 0..10');
        }
      }
      if (st.timeoutMs !== undefined &&
          (!Number.isFinite(Number(st.timeoutMs)) || Number(st.timeoutMs) <= 0)) {
        errors.push('step "' + id + '" timeoutMs must be > 0');
      }
      if (st.when !== undefined && (!st.when || typeof st.when !== 'object' ||
          typeof st.when.step !== 'string' || !st.when.step)) {
        errors.push('step "' + id + '" when needs {step, ok|equals}');
      }
      var d = [];
      var refs = workflowRefs(st.input || {});
      if (st.when && typeof st.when.step === 'string') refs.push(st.when.step);
      for (var r = 0; r < refs.length; r++) {
        var target = refs[r].split('.')[0];
        if (!byId[target] && !(target in byId)) {
          /* forward references are legal; resolved after the pass */
          if (target === id) errors.push('step "' + id + '" references itself');
          d.push(target);
        } else if (target === id) {
          errors.push('step "' + id + '" references itself');
        } else {
          d.push(target);
        }
      }
      deps[id] = d.filter(function (x, ix) { return d.indexOf(x) === ix; });
    }
    for (var id2 in deps) {
      for (var j = 0; j < deps[id2].length; j++) {
        if (!byId[deps[id2][j]]) {
          errors.push('step "' + id2 + '" references unknown step "' + deps[id2][j] + '"');
        }
      }
    }
    if (errors.length) return { ok: false, errors: errors };
    /* Kahn: a cycle leaves steps unplaced. */
    var levels = [];
    var done = {};
    var remaining = Object.keys(byId);
    while (remaining.length) {
      var level = [];
      for (var q = 0; q < remaining.length; q++) {
        var cand = remaining[q];
        var ok = true;
        for (var dd = 0; dd < deps[cand].length; dd++) {
          if (!done[deps[cand][dd]]) { ok = false; break; }
        }
        if (ok) level.push(cand);
      }
      if (!level.length) {
        return { ok: false, errors: ['workflow has a cycle among: ' + remaining.join(', ')] };
      }
      for (var l = 0; l < level.length; l++) done[level[l]] = 1;
      levels.push(level);
      remaining = remaining.filter(function (x) { return !done[x]; });
    }
    return { ok: true, plan: { levels: levels, deps: deps, byId: byId }, errors: [] };
  }

  function workflowResolvePath(record, path) {
    var cur = record;
    var parts = String(path || '').split('.');
    for (var i = 0; i < parts.length; i++) {
      if (cur === null || cur === undefined) return undefined;
      cur = cur[parts[i]];
    }
    return cur;
  }
  /* Deep-copy the input, replacing every {from:'stepId.path'} with the
   * referenced step's output (or its `output.path`). An unresolved
   * reference is a typed refusal, never `undefined` sent to a tool. */
  function workflowResolveInput(node, steps, stepId) {
    if (Array.isArray(node)) {
      return node.map(function (v) { return workflowResolveInput(v, steps, stepId); });
    }
    if (node && typeof node === 'object') {
      var keys = Object.keys(node);
      if (keys.length === 1 && keys[0] === 'from') {
        var ref = String(node.from || '');
        var dot = ref.indexOf('.');
        var target = dot < 0 ? ref : ref.slice(0, dot);
        var trail = dot < 0 ? '' : ref.slice(dot + 1);
        var rec = steps[target];
        if (!rec || rec.ok !== true || rec.skipped) {
          throw makeError('E_WORKFLOW_REF',
            'step "' + stepId + '" references "' + ref + '", which did not produce an output');
        }
        if (!trail) return rec.output;
        /* Paths are relative to the step's OUTPUT; `output.x` is accepted
         * as an explicit spelling of the same thing. */
        var v2 = trail.indexOf('output.') === 0
          ? workflowResolvePath(rec, trail)
          : workflowResolvePath(rec.output, trail);
        if (v2 === undefined) {
          throw makeError('E_WORKFLOW_REF',
            'step "' + stepId + '" references "' + ref + '", which has no such field');
        }
        return v2;
      }
      var out = {};
      for (var k = 0; k < keys.length; k++) {
        out[keys[k]] = workflowResolveInput(node[keys[k]], steps, stepId);
      }
      return out;
    }
    return node;
  }
  function workflowWhen(when, steps) {
    if (!when) return true;
    var rec = steps[String(when.step || '')];
    if (!rec) return false;
    if ('ok' in when) return !!rec.ok === !!when.ok;
    if ('equals' in when) return rec.output === when.equals;
    return !!rec.ok;
  }
  function workflowTimeout(promise, ms, id) {
    return new Promise(function (resolve, reject) {
      var settled = false;
      var timer = setTimeout(function () {
        if (settled) return;
        settled = true;
        reject(makeError('E_WORKFLOW_TIMEOUT', 'workflow step "' + id + '" timed out after ' + ms + 'ms'));
      }, ms);
      Promise.resolve(promise).then(function (v) {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        resolve(v);
      }, function (e) {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        reject(e);
      });
    });
  }
  function workflowStateStore() {
    if (typeof sofuu === 'undefined' || !sofuu.state ||
        typeof sofuu.state.open !== 'function') {
      return null;
    }
    return sofuu.state.open('workflows');
  }

  /* Run (or resume) a workflow. Returns {runId, status, steps, output,
   * trace}. Invalid graphs throw; step failures are recorded and the run
   * returns status:'failed' so a caller can inspect which step broke. */
  async function workflowRun(spec, opts) {
    opts = opts || {};
    var store = opts.store || workflowStateStore();
    var runId = String(opts.runId || ('wf-' + Date.now().toString(36) + '-' +
      Math.floor(Math.random() * 1e6).toString(36)));
    var saved = null;
    if (opts.resume && store) {
      try { saved = store.get('run:' + runId); } catch (eS) { saved = null; }
      if (saved && saved.spec && !spec) spec = saved.spec;
      if (saved && !saved.spec && !spec) {
        throw makeError('E_WORKFLOW_REF', 'workflow resume: no saved spec for run ' + runId);
      }
    }
    var v = workflowValidate(spec);
    if (!v.ok) {
      var err = makeError('E_WORKFLOW_INVALID', 'invalid workflow: ' + v.errors.join('; '));
      err.errors = v.errors;
      throw err;
    }
    var steps = {};
    var trace = [];
    if (saved && saved.steps) {
      for (var sid in saved.steps) {
        if (Object.prototype.hasOwnProperty.call(saved.steps, sid)) steps[sid] = saved.steps[sid];
      }
    }
    function emitStep(rec) {
      trace.push(rec);
      if (typeof opts.onEvent === 'function') {
        try { opts.onEvent(rec); } catch (eEv) { /* a host hook never breaks the graph */ }
      }
    }
    function persist(status) {
      if (!store) return;
      var snap = { spec: spec, runId: runId, status: status, steps: {}, updatedAt: Date.now() };
      for (var k in steps) {
        if (!Object.prototype.hasOwnProperty.call(steps, k)) continue;
        var r = steps[k];
        snap.steps[k] = { ok: !!r.ok, skipped: !!r.skipped, output: r.output,
                          error: r.error, attempts: r.attempts, stepId: r.stepId };
      }
      try { store.set('run:' + runId, snap); } catch (eP) { /* a failed checkpoint loses resume, not the run */ }
    }
    var defs = v.plan.byId;
    var failed = false;
    var failure = null;
    for (var li = 0; li < v.plan.levels.length; li++) {
      var level = v.plan.levels[li];
      var runnable = [];
      for (var ri = 0; ri < level.length; ri++) {
        var id = level[ri];
        var rec = steps[id];
        if (rec && (rec.ok || rec.skipped)) continue;       /* resumed: already done */
        if (!workflowWhen(defs[id].when, steps)) {
          var skip = { stepId: id, ok: true, skipped: true, output: undefined,
                       attempts: 0, reason: 'when' };
          steps[id] = skip;
          emitStep({ kind: 'workflow_step', workflow: runId, id: id, status: 'skipped',
                     step: 'when' });
          continue;
        }
        var blocked = false;
        var deps = v.plan.deps[id] || [];
        for (var di = 0; di < deps.length; di++) {
          var dr = steps[deps[di]];
          if (!dr || (!dr.ok && !dr.skipped)) { blocked = true; break; }
        }
        if (blocked) {
          steps[id] = { stepId: id, ok: false, skipped: true, blocked: true,
                        attempts: 0, error: 'dependency failed' };
          emitStep({ kind: 'workflow_step', workflow: runId, id: id, status: 'blocked' });
          continue;
        }
        runnable.push(id);
      }
      if (failed && !runnable.length) continue;
      var results = await Promise.all(runnable.map(async function (id) {
        var def = defs[id];
        var attempts = 0;
        var maxRetry = (def.retry && Number(def.retry.max)) || 0;
        var lastErr = null;
        var startedAt = Date.now();
        for (;;) {
          attempts++;
          try {
            var input;
            try {
              input = workflowResolveInput(def.input || {}, steps, id);
            } catch (eRef) {
              throw eRef;
            }
            var out;
            var timeoutMs = Number(def.timeoutMs) || WORKFLOW_DEFAULT_TIMEOUT;
            if (typeof def.tool === 'string') {
              var toolFn = (opts.tools && opts.tools[def.tool]) ||
                (sofuu.tools && typeof sofuu.tools.execute === 'function'
                  ? function (args) { return sofuu.tools.execute(def.tool, args, { workflow: runId }); }
                  : null);
              if (!toolFn) {
                throw makeError('E_CAP_MISSING', 'workflow tool executor unavailable: ' + def.tool);
              }
              out = await workflowTimeout(Promise.resolve(toolFn(input)), timeoutMs, id);
            } else {
              var agentDef = (opts.agents && opts.agents[def.agent]) || REGISTRY[def.agent];
              if (!agentDef) {
                throw makeError('E_WORKFLOW_REF', 'workflow step "' + id + '" names unknown agent "' + def.agent + '"');
              }
              var agentTask = (input && (input.task || input.prompt || input.text)) ||
                String(opts.task || ('workflow ' + spec.name + ': ' + id));
              out = await workflowTimeout(Promise.resolve(
                (opts.executors && opts.executors.agent
                  ? opts.executors.agent(def.agent, agentTask, input)
                  : run(agentDef, agentTask, { budget: opts.budget || undefined }))
              ), timeoutMs, id);
            }
            var recOk = { stepId: id, ok: true, output: out, attempts: attempts,
                          ms: Date.now() - startedAt };
            steps[id] = recOk;
            emitStep({ kind: 'workflow_step', workflow: runId, id: id, status: 'ok',
                       attempts: attempts, ms: recOk.ms,
                       tool: def.tool || undefined, agent: def.agent || undefined });
            return recOk;
          } catch (e) {
            lastErr = e;
            if (attempts <= maxRetry && !(e && e.code === 'E_WORKFLOW_REF')) {
              var delay = Number(def.retry && def.retry.delayMs) || 0;
              if (delay > 0) {
                await new Promise(function (res) { setTimeout(res, Math.min(delay, 60000)); });
              }
              continue;
            }
            break;
          }
        }
        var recErr = { stepId: id, ok: false, error: String((lastErr && lastErr.message) || lastErr),
                       code: (lastErr && lastErr.code) || 'E_WORKFLOW_STEP', attempts: attempts,
                       ms: Date.now() - startedAt };
        steps[id] = recErr;
        emitStep({ kind: 'workflow_step', workflow: runId, id: id, status: 'failed',
                   attempts: attempts, code: recErr.code, error: clip(recErr.error, 300) });
        return recErr;
      }));
      for (var rj = 0; rj < results.length; rj++) {
        if (!results[rj].ok) { failed = true; failure = results[rj]; }
      }
      persist(failed ? 'failed' : 'running');
      if (failed) {
        /* A failed level ends the run, but every remaining step must still
         * be accounted for: an undefined record reads as "the engine forgot
         * it", while `blocked` says exactly why it never ran. */
        var leftover = Object.keys(defs);
        for (var lx = 0; lx < leftover.length; lx++) {
          var lid = leftover[lx];
          if (steps[lid]) continue;
          steps[lid] = { stepId: lid, ok: false, skipped: true, blocked: true,
                         attempts: 0, error: 'not run: an earlier step failed' };
          emitStep({ kind: 'workflow_step', workflow: runId, id: lid, status: 'blocked' });
        }
        break;
      }
    }
    /* Output: the last step in declaration order that produced one. */
    var order = Object.keys(defs);
    var output = undefined;
    for (var oi = order.length - 1; oi >= 0; oi--) {
      var orec = steps[order[oi]];
      if (orec && orec.ok && !orec.skipped && orec.output !== undefined) {
        output = orec.output;
        break;
      }
    }
    var status = failed ? 'failed' : 'ok';
    persist(status);
    var result = { runId: runId, name: String(spec.name), status: status, steps: steps,
                   output: output, trace: trace, plan: v.plan.levels };
    if (failed) result.error = failure;
    return result;
  }

  /* ── AGP-016: evaluation harness ──────────────────────────────────
   * Benchmarks measured orchestration overhead. Nothing measured whether
   * the agent actually did the task. evalSuite scores real runs against
   * declared expectations: exact, contains, bounded regex, JSON schema, and
   * a tool-sequence check read from the run's own trace. A case with no
   * usable expectation is INVALID (counted, never passed). */
  function scoreCase(res, expect) {
    var answer = String((res && res.answer) || '');
    var e = expect || {};
    if (typeof e.exact === 'string') {
      return answer.trim() === e.exact.trim() ? null : 'answer is not the expected text';
    }
    if (typeof e.contains === 'string') {
      return answer.indexOf(e.contains) >= 0 ? null : 'answer does not contain ' + JSON.stringify(e.contains);
    }
    if (typeof e.regex === 'string') {
      /* The bounded pattern compiler lives in tools.js and is reached through
       * the schema validator — one regex guard for the whole runtime. */
      var rv = sofuu.tools.validateArgs({ type: 'string', pattern: e.regex }, answer);
      return rv.ok ? null : 'answer does not match /' + e.regex + '/';
    }
    if (e.schema && typeof e.schema === 'object') {
      var data = null;
      try { data = JSON.parse(answer); } catch (eJ) { return 'answer is not JSON'; }
      var v = sofuu.tools.validateArgs(e.schema, data);
      return v.ok ? null : 'answer violates the schema at ' + (v.path || '$') + ': ' + v.error;
    }
    if (Array.isArray(e.tools)) {
      var used = [];
      var tr = (res && res.trace) || [];
      for (var i = 0; i < tr.length; i++) {
        var t = tr[i];
        if (t && (t.type === 'tool' || t.kind === 'tool_call') && t.name) used.push(String(t.name));
      }
      for (var k = 0; k < e.tools.length; k++) {
        if (used.indexOf(e.tools[k]) < 0) return 'tool ' + e.tools[k] + ' never ran';
      }
      return null;
    }
    return 'INVALID: the case declares no usable expectation';
  }
  async function evalSuite(cases, opts) {
    opts = opts || {};
    var list = Array.isArray(cases) ? cases : [];
    if (!list.length) throw makeError('E_INVALID_ARGS', 'agent.evalSuite: at least one case is required');
    var out = { total: list.length, passed: 0, failed: 0, invalid: 0, results: [], model: String(opts.model || '') };
    for (var i = 0; i < list.length; i++) {
      var c = list[i] || {};
      var id = String(c.id || ('case-' + (i + 1)));
      var r = { id: id, status: 'failed', reason: '', answer: '', steps: 0 };
      try {
        var res = await run(c.agent || opts.agent, c.task, Object.assign({}, opts.runOpts || {}, {
          budget: c.budget || (opts.runOpts && opts.runOpts.budget) || undefined,
        }));
        r.answer = String((res && res.answer) || '');
        r.steps = (res && res.steps) || 0;
        var why = scoreCase(res, c.expect);
        if (why && why.indexOf('INVALID:') === 0) { r.status = 'invalid'; out.invalid++; r.reason = why; }
        else if (why) { r.status = 'failed'; out.failed++; r.reason = why; }
        else { r.status = 'passed'; out.passed++; }
      } catch (e) {
        r.status = 'failed';
        r.reason = String((e && e.code) || '') + ': ' + String((e && e.message) || e);
        out.failed++;
      }
      if (r.answer.length > 400) r.answer = r.answer.slice(0, 400) + '…';
      out.results.push(r);
    }
    out.ok = out.failed === 0 && out.invalid === 0;
    return out;
  }

  /* Exports. Assigning over the core's forwarding wrappers installs the real
   * values; a second access never re-enters the loader. */
  A.effects = {
    journalPath: effectsPath,
    intent: function (runId, rec) { return effectsAppend(runId, 'intent', rec); },
    commit: function (runId, rec) { return effectsAppend(runId, 'committed', rec); },
    abort: function (runId, rec) { return effectsAppend(runId, 'aborted', rec); },
    read: effectsRead,
    reconcile: effectsReconcile,
    replay: effectsReplay,
    hash: effectsHash,
  };
  A.timers = {
    set: timerSet,
    list: timerList,
    due: timerDue,
    fire: timerFire,
    cancel: timerCancel,
  };
  A.otel = {
    enabled: otelEnabled,
    spans: otelSpans,
    payload: otelPayload,
    export: otelExport,
    sampleRate: otelSampleRate,
    sampled: otelSampled,
  };
  A.evalSuite = evalSuite;
  A.scoreCase = scoreCase;
  A.workflow = {
    define: function (spec) {
      var v = workflowValidate(spec);
      if (!v.ok) {
        var err = makeError('E_WORKFLOW_INVALID', 'invalid workflow: ' + v.errors.join('; '));
        err.errors = v.errors;
        throw err;
      }
      var copy = JSON.parse(JSON.stringify(spec));
      return { spec: copy, plan: v.plan, validate: function () { return workflowValidate(copy); } };
    },
    validate: workflowValidate,
    run: function (specOrDef, opts) {
      var spec = (specOrDef && specOrDef.spec) ? specOrDef.spec : specOrDef;
      return workflowRun(spec, opts || {});
    },
    resume: function (runId, opts) {
      return workflowRun(null, Object.assign({}, opts || {}, { resume: true, runId: runId }));
    },
  };
  /* The core's run() dispatches its opt-in effect/OTel work through this
   * private surface; it is never enumerable or copied. */
  Object.defineProperty(A, '__extrasApi', {
    configurable: true,
    value: {
      effectsPath: effectsPath,
      effectsAppend: effectsAppend,
      effectsHash: effectsHash,
      effectsRead: effectsRead,
      effectsReconcile: effectsReconcile,
      effectsReplay: effectsReplay,
      timerSet: timerSet,
      timerList: timerList,
      timerDue: timerDue,
      timerFire: timerFire,
      timerCancel: timerCancel,
      otelEnabled: otelEnabled,
      otelSpans: otelSpans,
      otelPayload: otelPayload,
      otelExport: otelExport,
      otelSampleRate: otelSampleRate,
      otelSampled: otelSampled,
      evalSuite: evalSuite,
      scoreCase: scoreCase,
      workflow: A.workflow,
    },
  });
  A._extras_loaded = true;
})();
