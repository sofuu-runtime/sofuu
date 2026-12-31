  /* ── AGP-004: approval receipts ────────────────────────────────────
   * An `allow` from a human used to be a boolean that lived only inside the
   * approval block. The tool executor never saw it, so `approval.mode:
   * "always"` asked the human, got "allow", and then refused the dispatch
   * with E_POLICY_APPROVAL_REQUIRED anyway (README documented the gap).
   *
   * A receipt is now minted on every granted dispatch and consumed by the
   * tool executor through sofuu.agent._approvalAllows(tool, args). It binds
   * the exact tool AND a hash of the exact arguments, is single use, and
   * expires in 60 s. The table is module-private, so a tool cannot forge one
   * by adding a field to its arguments.
   *
   * The receipt carries no secret: the binding that matters is the in-process
   * table entry, which no wire message can reach. */
  var APPROVAL_RECEIPT_TTL_MS = 60000;
  var APPROVAL_RECEIPTS = [];
  var APPROVAL_RECEIPT_SEQ = 0;
  var APPROVAL_RECEIPT_STATS = { minted: 0, consumed: 0, expired: 0, mismatched: 0, refused: 0 };

  /* Deterministic JSON: key order is the ONLY thing that differs between two
   * otherwise identical arg objects, and a hash that changes with key order
   * would refuse a legitimate retry. */
  function canonicalJson(v) {
    if (v === null || v === undefined) return 'null';
    if (typeof v !== 'object') return JSON.stringify(v);
    if (Array.isArray(v)) {
      var items = [];
      for (var i = 0; i < v.length; i++) items.push(canonicalJson(v[i]));
      return '[' + items.join(',') + ']';
    }
    var keys = Object.keys(v).sort();
    var parts = [];
    for (var k = 0; k < keys.length; k++) {
      parts.push(JSON.stringify(keys[k]) + ':' + canonicalJson(v[keys[k]]));
    }
    return '{' + parts.join(',') + '}';
  }
  function utf8Hex(s) {
    var bytes;
    if (typeof TextEncoder !== 'undefined') {
      bytes = new TextEncoder().encode(String(s));
    } else {
      var enc = unescape(encodeURIComponent(String(s)));
      bytes = new Uint8Array(enc.length);
      for (var i = 0; i < enc.length; i++) bytes[i] = enc.charCodeAt(i);
    }
    var hex = '';
    for (var j = 0; j < bytes.length; j++) {
      var h = bytes[j].toString(16);
      hex += (h.length < 2 ? '0' : '') + h;
    }
    return hex;
  }
  function argsDigest(args) {
    try {
      if (typeof sofuu === 'undefined' || !sofuu.crypto ||
          typeof sofuu.crypto.digest !== 'function') return '';
      return String(sofuu.crypto.digest('sha256', utf8Hex(canonicalJson(args || {}))) || '');
    } catch (e) { return ''; }
  }
  function pruneApprovalReceipts(now) {
    var keep = [];
    for (var i = 0; i < APPROVAL_RECEIPTS.length; i++) {
      var r = APPROVAL_RECEIPTS[i];
      if (r.consumed) continue;
      if (now > r.expiresAt) { APPROVAL_RECEIPT_STATS.expired++; continue; }
      keep.push(r);
    }
    APPROVAL_RECEIPTS = keep;
  }
  function mintApprovalReceipt(tool, args, runId) {
    var now = Date.now();
    pruneApprovalReceipts(now);
    APPROVAL_RECEIPT_SEQ++;
    var rec = {
      v: 1,
      runId: String(runId == null ? '' : runId),
      tool: String(tool == null ? '' : tool),
      argsHash: argsDigest(args),
      issuedAt: now,
      expiresAt: now + APPROVAL_RECEIPT_TTL_MS,
      nonce: 'ar-' + obsRunId(runId) + '-' + APPROVAL_RECEIPT_SEQ + '-' + approvalRand(),
    };
    if (!rec.argsHash || !approvalMetadata('approval_put', rec.nonce, rec, { approvalNamespace: 'agent-receipts' })) {
      throw makeError('E_STORAGE', 'could not persist a scoped approval receipt');
    }
    APPROVAL_RECEIPTS.push(rec);
    APPROVAL_RECEIPT_STATS.minted++;
    return { v: 1, runId: rec.runId, tool: rec.tool, argsHash: rec.argsHash,
             issuedAt: rec.issuedAt, expiresAt: rec.expiresAt, nonce: rec.nonce };
  }
  /* Consume the receipt that authorises THIS exact dispatch. Returns true
   * only for an unconsumed, unexpired entry whose tool and argument hash
   * match. Called from src/js/tools.js at every `ask` verdict. */
  function approvalAllows(tool, args) {
    var now = Date.now();
    pruneApprovalReceipts(now);
    var t = String(tool == null ? '' : tool);
    var h = argsDigest(args);
    for (var i = 0; i < APPROVAL_RECEIPTS.length; i++) {
      var r = APPROVAL_RECEIPTS[i];
      if (r.consumed) continue;
      if (r.tool !== t) continue;
      /* An empty digest means the host has no sha256 (a stripped embedding).
       * Fail closed: an unverifiable receipt authorises nothing. */
      if (!r.argsHash || !h) { APPROVAL_RECEIPT_STATS.refused++; return false; }
      if (r.argsHash !== h) { APPROVAL_RECEIPT_STATS.mismatched++; continue; }
      var spent = approvalMetadata('approval_consume', r.nonce, r, { approvalNamespace: 'agent-receipts' });
      r.consumed = true;
      if (!spent) continue;
      APPROVAL_RECEIPT_STATS.consumed++;
      return true;
    }
    APPROVAL_RECEIPT_STATS.refused++;
    return false;
  }
  function approvalReceiptStats() {
    pruneApprovalReceipts(Date.now());
    var out = { pending: APPROVAL_RECEIPTS.length };
    for (var k in APPROVAL_RECEIPT_STATS) {
      if (Object.prototype.hasOwnProperty.call(APPROVAL_RECEIPT_STATS, k)) {
        out[k] = APPROVAL_RECEIPT_STATS[k];
      }
    }
    return out;
  }

  /* ── AGP-005: bounded event sink ───────────────────────────────────
   * obsEmit writes the JSONL trace synchronously: that is the durable sink
   * and it must not change. What had no bound was the FAN-OUT to live
   * consumers (SSE, TUI, channel bridges). A stalled consumer could grow an
   * unbounded queue, and a failing one was silently swallowed.
   *
   * One sink per run, 256 events. High-priority kinds are never dropped
   * (they are the run's skeleton). Low-priority kinds coalesce: token deltas
   * merge into one pending delta per run, tool output merges per tool. A
   * consumer that stays full is counted, not allowed to grow memory, and the
   * run summary reports the counters so a host can see it happened. */
  var EVENT_SINK_CAP = 256;
  var EVENT_SINKS = {};
  var EVENTSINK_NEVER_DROP = {
    run_start: 1, run_end: 1, run_complete: 1, halted: 1,
    tool_call: 1, tool_result: 1, approval_request: 1, approval_resolved: 1,
    error: 1, fatal_error: 1, checkpoint: 1, handoff: 1,
  };
  function eventSinkFor(runId) {
    var key = String(runId == null ? '' : runId);
    var s = EVENT_SINKS[key];
    if (s) return s;
    s = {
      runId: key,
      cap: EVENT_SINK_CAP,
      q: [],
      observers: [],
      closed: false,
      /* AGP-005 explicit flow control: 'drop' is the interactive default;
       * 'fail' turns an overflow into a run-ending E_BACKPRESSURE; 'pause'
       * makes the producer wait for the consumer to drain. */
      mode: 'drop',
      paused: false,
      backpressure: false,
      gateWaiters: [],
      counters: { emitted: 0, delivered: 0, coalesced: 0, dropped: 0, full: 0, observer_errors: 0, backpressure: 0 },
      pendingDelta: null,
      pendingTool: {},
    };
    EVENT_SINKS[key] = s;
    return s;
  }
  function sinkNoteBackpressure(s) {
    s.backpressure = true;
    s.counters.backpressure++;
  }
  function sinkReleaseGate(s) {
    var ws = s.gateWaiters;
    s.gateWaiters = [];
    for (var i = 0; i < ws.length; i++) {
      try { ws[i](); } catch (eG) { /* a gate waiter that threw must not block the rest. */ }
    }
  }
  function sinkDeliver(s, ev) {
    if (!s.observers.length) return true;
    for (var i = 0; i < s.observers.length; i++) {
      try {
        var r = s.observers[i](ev);
        if (r === false) {
          s.counters.dropped++;
          return false;
        }
      } catch (eObs) {
        s.counters.observer_errors++;
      }
    }
    s.counters.delivered++;
    return true;
  }
  function sinkEmit(runId, kind, payload, origin) {
    var s = eventSinkFor(runId);
    if (s.closed) return false;
    s.counters.emitted++;
    var ev = { kind: kind, runId: String(origin || s.runId), ts: Date.now(), payload: payload || {} };
    /* onEvent('*', fn) is the fleet-level listener: it sees every run's
     * events through its own bounded sink, never by touching the run's. */
    if (s.runId !== '*' && EVENT_SINKS['*']) sinkEmit('*', kind, payload, s.runId);
    if (!s.observers.length) return true;
    var priority = EVENTSINK_NEVER_DROP[kind] === 1;
    /* Coalesce the two high-volume low-value kinds before they queue. */
    if (kind === 'token' || kind === 'delta') {
      s.counters.coalesced++;
      s.pendingDelta = { kind: kind, runId: s.runId, ts: ev.ts,
                         payload: { text: String((payload && payload.text) || '') } };
      return true;
    }
    if (s.q.length >= s.cap) {
      var terminalKind = (kind === 'run_end' || kind === 'run_complete' || kind === 'halted' || kind === 'fatal_error');
      if (priority) {
        /* Make room by evicting the oldest low-priority event; if every
         * queued event is priority, the sink is genuinely stuck and the
         * counter records that (the terminal event is still attempted). */
        var evicted = false;
        for (var i = 0; i < s.q.length; i++) {
          if (EVENTSINK_NEVER_DROP[s.q[i].kind] !== 1) { s.q.splice(i, 1); evicted = true; break; }
        }
        if (!evicted) {
          s.counters.full++;
          if (s.mode === 'fail' || s.mode === 'pause') sinkNoteBackpressure(s);
          if (!terminalKind) return false;
        }
      } else {
        s.counters.full++;
        s.counters.dropped++;
        if (s.mode === 'fail' || s.mode === 'pause') sinkNoteBackpressure(s);
        return false;
      }
    }
    s.q.push(ev);
    /* A drained observer gets the queue immediately; a paused/full one keeps
     * it bounded and reports the drop above. */
    if (s.observers.length && !s.paused) sinkDrain(s.runId, s.cap);
    return true;
  }
  function sinkDrain(runId, max) {
    var s = EVENT_SINKS[String(runId == null ? '' : runId)];
    if (!s) return 0;
    if (s.paused) return 0;
    var n = 0;
    var cap = (typeof max === 'number' && max > 0) ? max : s.cap;
    while (s.q.length && n < cap) {
      var ev = s.q.shift();
      if (!sinkDeliver(s, ev)) { s.q.unshift(ev); break; }
      n++;
    }
    if (s.pendingDelta && n < cap) {
      var d = s.pendingDelta;
      s.pendingDelta = null;
      sinkDeliver(s, d);
    }
    if (s.q.length < s.cap) {
      s.backpressure = false;
      sinkReleaseGate(s);
    }
    return n;
  }
  /* AGP-005 explicit flow-control surface. */
  function setEventSinkMode(runId, mode) {
    var m = String(mode || '');
    if (m !== 'drop' && m !== 'fail' && m !== 'pause') {
      throw makeError('E_INVALID_ARGS', "setEventSinkMode: expected 'drop', 'fail' or 'pause'");
    }
    var s = eventSinkFor(runId);
    s.mode = m;
    if (m !== 'fail') s.backpressure = false;
    if (m === 'drop') s.paused = false;
    return { ok: true, mode: m };
  }
  function pauseEventSink(runId) {
    var s = eventSinkFor(runId);
    s.paused = true;
    return { ok: true, paused: true, queued: s.q.length };
  }
  function resumeEventSink(runId) {
    var s = EVENT_SINKS[String(runId == null ? '' : runId)];
    if (!s) return { ok: true, drained: 0 };
    s.paused = false;
    s.backpressure = false;
    var drained = sinkDrain(s.runId, s.cap);
    sinkReleaseGate(s);
    return { ok: true, drained: drained, queued: s.q.length };
  }
  function eventSinkStats(runId) {
    var s = EVENT_SINKS[String(runId == null ? '' : runId)];
    if (!s) return null;
    var out = { cap: s.cap, queued: s.q.length, observers: s.observers.length };
    for (var k in s.counters) {
      if (Object.prototype.hasOwnProperty.call(s.counters, k)) out[k] = s.counters[k];
    }
    return out;
  }
  function onAgentEvent(target, fn) {
    var runId = (target === '*' || target === undefined || target === null) ? '*' : String(target);
    if (typeof fn !== 'function') {
      throw makeError('E_INVALID_ARGS', 'agent.onEvent: a listener function is required');
    }
    var s = eventSinkFor(runId);
    s.observers.push(fn);
    return function off() {
      var at = s.observers.indexOf(fn);
      if (at >= 0) s.observers.splice(at, 1);
    };
  }

  /* ── AGP-010: sub-agent result synthesis ───────────────────────────
   * delegate/map_context returned a bag of child results and left "what do
   * these mean together" to the model. synthesize() is a deterministic
   * combiner: no model call in the default mode, stable ordering, provenance
   * headers, and a typed refusal when nothing usable came back. */
  function synthProvenance(r, i) {
    return '[' + (r && r.name ? r.name : 'agent') + ' #' + (i + 1) +
           (r && r.runId ? ' run:' + String(r.runId).slice(0, 12) : '') + ']';
  }
  function synthOk(r) {
    if (!r) return false;
    if (r.error) return false;
    var stopped = String(r.stopped || '');
    if (stopped === 'error' || stopped === 'fail_stop' || stopped === 'cancelled') return false;
    return String(r.answer == null ? '' : r.answer).trim().length > 0;
  }
  function synthScore(r) {
    var s = 0;
    if (r && r.validated === true) s += 100;
    if (synthOk(r)) s += 50;
    var u = (r && r.usage) || {};
    var calls = (u.toolCalls || 0);
    var fails = (r && r.toolErrors) || 0;
    s += Math.max(0, 10 - Math.min(10, calls > 0 ? Math.round((fails / calls) * 10) : 0));
    s -= Math.min(20, Math.round(((r && r.steps) || 0) / 5));
    return s;
  }
  function synthesize(results, opts) {
    opts = opts || {};
    var mode = String(opts.mode || 'auto');
    var maxChars = (typeof opts.maxChars === 'number' && opts.maxChars > 0) ? opts.maxChars : 12000;
    var arr = Array.isArray(results) ? results.slice() : [];
    if (!arr.length) throw makeError('E_SYNTHESIS_EMPTY', 'synthesize: no results');
    var dropped = [];
    var usable = [];
    for (var i = 0; i < arr.length; i++) {
      if (synthOk(arr[i])) usable.push({ r: arr[i], i: i });
      else dropped.push({ index: i, reason: arr[i] && arr[i].error ? 'error' : 'no-answer' });
    }
    /* "unless all failed" — an all-failed batch is a real signal the caller
     * must see, not an empty string. */
    if (!usable.length) {
      throw makeError('E_SYNTHESIS_EMPTY', 'synthesize: every child failed, so there is nothing to combine');
    }
    if (mode === 'llm' || mode === 'merge-llm') {
      if (typeof opts.merge !== 'function') {
        throw makeError('E_SYNTHESIS_LLM_UNAVAILABLE',
          'synthesize: mode "llm" needs opts.merge(results, prompt) — this layer never picks a model on its own');
      }
      var prompt = 'Combine the child answers below into one answer. Keep every fact; drop repetition.\n\n' +
        usable.map(function (u) { return synthProvenance(u.r, u.i) + '\n' + String(u.r.answer); }).join('\n\n');
      var merged = opts.merge(usable.map(function (u) { return u.r; }), prompt);
      if (merged && typeof merged.then === 'function') {
        throw makeError('E_INVALID_ARGS',
          'synthesize: opts.merge must be synchronous (await it yourself, then pass the text)');
      }
      return { text: String(merged == null ? '' : merged).slice(0, maxChars),
               mode: 'llm', used: usable.length, dropped: dropped, confidence: 1 };
    }
    var chosen;
    if (mode === 'concat') {
      chosen = usable.slice();
    } else if (mode === 'rank') {
      chosen = usable.slice().sort(function (a, b) {
        var d = synthScore(b.r) - synthScore(a.r);
        return d !== 0 ? d : a.i - b.i;   /* stable tie-break: input order */
      });
      chosen = [chosen[0]];
    } else {
      /* auto / merge: rank, then dedupe identical answers, keep provenance. */
      chosen = usable.slice().sort(function (a, b) {
        var d = synthScore(b.r) - synthScore(a.r);
        return d !== 0 ? d : a.i - b.i;
      });
      var seen = {};
      var deduped = [];
      for (var j = 0; j < chosen.length; j++) {
        var key = String(chosen[j].r.answer).replace(/\s+/g, ' ').trim();
        if (seen[key]) { dropped.push({ index: chosen[j].i, reason: 'duplicate' }); continue; }
        seen[key] = 1;
        deduped.push(chosen[j]);
      }
      chosen = deduped;
    }
    var blocks = [];
    for (var k = 0; k < chosen.length; k++) {
      blocks.push(synthProvenance(chosen[k].r, chosen[k].i) + ' ' + String(chosen[k].r.answer).trim());
    }
    var text = blocks.join('\n\n');
    var overflow = text.length > maxChars;
    if (overflow) {
      if (opts.truncate === true) {
        text = text.slice(0, maxChars);
      } else {
        throw makeError('E_SYNTHESIS_OVERFLOW',
          'synthesize: ' + text.length + ' chars exceeds maxChars ' + maxChars +
          ' (raise maxChars, pass {truncate:true}, or use mode "rank")');
      }
    }
    if (opts.schema && typeof opts.schema === 'object') {
      var data = null;
      try { data = JSON.parse(text); } catch (eJ) { data = null; }
      var vSyn = null;
      if (data !== null && sofuu.tools && typeof sofuu.tools.validateArgs === 'function') {
        vSyn = sofuu.tools.validateArgs(opts.schema, data);
      }
      if (data === null || !vSyn || vSyn.ok !== true) {
        throw makeError('E_SYNTHESIS_SCHEMA',
          'synthesize: merged answer violates the schema at ' +
          ((vSyn && vSyn.path) || '$') + ': ' + ((vSyn && vSyn.error) || 'not JSON'));
      }
    }
    var top = synthScore(chosen[0].r);
    var confidence = Math.max(0, Math.min(1, top / 160));
    return { text: text, mode: mode, used: chosen.length, dropped: dropped, confidence: confidence };
  }

  /* ── AGP-036: content guardrails ───────────────────────────────────
   * Regex redaction existed for logs. Nothing checked what the model sees or
   * what a tool is about to do. guard.scan is the ONE detector table (so the
   * trace redactor can share it), with three modes: off, mask (default),
   * deny. A detector that cannot run (no crypto for Luhn is not a thing, but
   * a missing binding for a future check) fails CLOSED to deny. */
  var GUARD_MODE = 'off';  /* opt-in: masking by default would rewrite tool output */
  var GUARD_DETECTORS = [
    { id: 'private-key', re: /-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]{0,4096}?-----END [A-Z ]*PRIVATE KEY-----/g },
    { id: 'email', re: /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/g },
    { id: 'api-key', re: /\b(?:sk|pk|rk|ghp|gho|github_pat|xoxb|xoxp|AKIA)[-_A-Za-z0-9]{16,}\b/g },
    { id: 'bearer', re: /\bBearer\s+[A-Za-z0-9._~+/=-]{20,}/g },
    { id: 'home-path', re: /(?:\/Users\/|\/home\/|\/root\/)[A-Za-z0-9._-]+/g },
    { id: 'phone', re: /\b\+?[0-9][0-9 ().-]{8,}[0-9]\b/g },
  ];
  function luhnOk(digits) {
    var sum = 0, alt = false;
    for (var i = digits.length - 1; i >= 0; i--) {
      var n = digits.charCodeAt(i) - 48;
      if (n < 0 || n > 9) return false;
      if (alt) { n *= 2; if (n > 9) n -= 9; }
      sum += n;
      alt = !alt;
    }
    return sum > 0 && sum % 10 === 0;
  }
  function guardScan(text, opts) {
    opts = opts || {};
    var mode = String(opts.mode || GUARD_MODE);
    var s = String(text == null ? '' : text);
    var found = [];
    for (var i = 0; i < GUARD_DETECTORS.length; i++) {
      var det = GUARD_DETECTORS[i];
      det.re.lastIndex = 0;
      var m;
      while ((m = det.re.exec(s)) !== null) {
        var hit = m[0];
        if (det.id === 'phone') {
          var digits = hit.replace(/[^0-9]/g, '');
          if (digits.length < 10 || digits.length > 19) continue;
        }
        if (det.id === 'api-key' && hit.length < 20) continue;
        found.push({ id: det.id, index: m.index, length: hit.length });
        if (m.index === det.re.lastIndex) det.re.lastIndex++;  /* zero-width guard */
      }
    }
    /* Card numbers: digits + Luhn, checked separately so a 16-digit order
     * id is not mistaken for a card unless it actually validates. */
    var cardRe = /\b(?:[0-9][ -]?){12,18}[0-9]\b/g;
    var cm;
    while ((cm = cardRe.exec(s)) !== null) {
      var d = cm[0].replace(/[^0-9]/g, '');
      if (d.length >= 13 && d.length <= 19 && luhnOk(d)) {
        found.push({ id: 'payment-card', index: cm.index, length: cm[0].length });
      }
    }
    found.sort(function (a, b) { return a.index - b.index || b.length - a.length; });
    return { mode: mode, found: found, clean: found.length === 0 };
  }
  function guardMask(text, hits) {
    var s = String(text == null ? '' : text);
    var list = hits || guardScan(s).found;
    var out = '';
    var at = 0;
    for (var i = 0; i < list.length; i++) {
      var h = list[i];
      if (h.index < at) continue;
      out += s.slice(at, h.index) + '[' + h.id.toUpperCase() + '_REDACTED]';
      at = h.index + h.length;
    }
    out += s.slice(at);
    return out;
  }
  function guardApply(text, opts) {
    var scan = guardScan(text, opts);
    var mode = scan.mode;
    if (mode === 'off' || scan.clean) return { text: String(text == null ? '' : text), scan: scan };
    if (mode === 'deny') {
      var err = makeError('E_GUARD_DENIED',
        'guard: content refused (' + scan.found.map(function (h) { return h.id; }).join(', ') + ')');
      err.findings = scan.found.map(function (h) { return h.id; });
      throw err;
    }
    return { text: guardMask(text, scan.found), scan: scan };
  }
  /* Walk a tool's argument object and mask string leaves. Returns the number
   * of masked values. Never replaces non-strings, so a typed argument stays
   * typed. */
  function guardObjectStrings(obj, opts) {
    if (!obj || typeof obj !== 'object') return 0;
    var n = 0;
    for (var k in obj) {
      if (!Object.prototype.hasOwnProperty.call(obj, k)) continue;
      var v = obj[k];
      if (typeof v === 'string') {
        var g = guardApply(v, opts);
        if (g.text !== v) { obj[k] = g.text; n++; }
      } else if (v && typeof v === 'object' && !Array.isArray(v)) {
        n += guardObjectStrings(v, opts);
      }
    }
    return n;
  }

  /* ── AGP-030: multimodal part validation ───────────────────────────
   * The loop accepts text. A caller may now pass content parts; they are
   * validated here and REFUSED with a typed error unless the target model
   * advertises the capability. No silent text downgrade: dropping an image
   * and answering anyway is the failure mode this refuses. */
  var PART_TYPES = { text: 1, image: 1, audio: 1 };
  function validateContentParts(content) {
    if (typeof content === 'string') return { ok: true, parts: [{ type: 'text', text: content }] };
    if (!Array.isArray(content)) {
      return { ok: false, code: 'E_SCHEMA', error: 'content must be a string or an array of parts' };
    }
    var parts = [];
    for (var i = 0; i < content.length; i++) {
      var p = content[i];
      if (!p || typeof p !== 'object') {
        return { ok: false, code: 'E_SCHEMA', error: 'part ' + i + ' is not an object' };
      }
      var t = String(p.type || '');
      if (!PART_TYPES[t]) {
        return { ok: false, code: 'E_SCHEMA', error: 'part ' + i + ' has unknown type "' + t + '"' };
      }
      if (t === 'text') {
        if (typeof p.text !== 'string') {
          return { ok: false, code: 'E_SCHEMA', error: 'text part ' + i + ' needs a string .text' };
        }
        parts.push({ type: 'text', text: p.text });
        continue;
      }
      var mime = String(p.mime || '');
      if (!/^[a-z]+\/[a-z0-9.+-]+$/i.test(mime)) {
        return { ok: false, code: 'E_SCHEMA', error: t + ' part ' + i + ' needs a valid .mime' };
      }
      var hasData = (typeof p.data === 'string' && p.data.length > 0) ||
                    (p.data && typeof p.data.byteLength === 'number' && p.data.byteLength > 0);
      var hasPath = typeof p.path === 'string' && p.path.length > 0;
      if (!hasData && !hasPath) {
        return { ok: false, code: 'E_SCHEMA', error: t + ' part ' + i + ' needs .data or .path' };
      }
      parts.push({ type: t, mime: mime, bytes: hasData ? (p.data.byteLength || p.data.length) : -1,
                   path: hasPath ? p.path : undefined });
    }
    return { ok: true, parts: parts };
  }
  function requirePartsCapability(parts, model) {
    var needs = {};
    for (var i = 0; i < parts.length; i++) {
      if (parts[i].type !== 'text') needs[parts[i].type] = 1;
    }
    var keys = Object.keys(needs);
    if (!keys.length) return true;
    var caps = modelCaps(model) || {};
    var vision = caps.vision === true || caps.image === true || caps.multimodal === true;
    var audio = caps.audio === true || caps.speech === true;
    for (var k = 0; k < keys.length; k++) {
      if (keys[k] === 'image' && !vision) {
        throw makeError('E_CAPABILITY', 'model "' + String(model) + '" does not accept image parts');
      }
      if (keys[k] === 'audio' && !audio) {
        throw makeError('E_CAPABILITY', 'model "' + String(model) + '" does not accept audio parts');
      }
    }
    return true;
  }
  /* AGP-030: which provider wires can carry audio content parts. OpenAI-
   * compatible chat completions accepts `input_audio`; Anthropic messages
   * and the native local Ollama wire have no audio part encoding. */
  function wireSupportsAudio(provider) {
    var p = String(provider || '').toLowerCase();
    if (p === 'anthropic' || p === 'local' || p === 'ollama' || p === 'llamacpp') return false;
    return true;
  }
  /* Validate + encode one content-part array into the wire shape shared by
   * the current task and every history/resume message:
   * { text, images:[dataURL], audio:[dataURL] }. Capability and wire checks
   * run BEFORE anything is encoded, so an unsupported modality fails closed. */
  async function partsToWire(rawContent, model, provider) {
    var v = validateContentParts(rawContent);
    if (!v.ok) throw makeError(v.code || 'E_SCHEMA', v.error || 'invalid content parts');
    var hasAudio = false;
    for (var i = 0; i < v.parts.length; i++) {
      if (v.parts[i].type === 'audio') hasAudio = true;
    }
    if (hasAudio && !wireSupportsAudio(provider)) {
      throw makeError('E_CAP_MISSING', 'audio message parts are not supported by the "' +
        String(provider || '') + '" chat wire; transcribe the audio first');
    }
    requirePartsCapability(v.parts, model);
    var texts = [], images = [], audio = [];
    var src = Array.isArray(rawContent) ? rawContent : [{ type: 'text', text: String(rawContent == null ? '' : rawContent) }];
    for (var j = 0; j < src.length; j++) {
      var pr = src[j];
      var type = String((pr && pr.type) || '');
      if (type === 'text') { texts.push(String(pr.text)); continue; }
      if (type !== 'image' && type !== 'audio') continue;
      var b64 = null;
      if (typeof pr.data === 'string' && pr.data.length) {
        if (pr.data.indexOf('data:') === 0) {
          if (type === 'image') images.push(pr.data); else audio.push(pr.data);
          continue;
        }
        b64 = pr.data;
      } else if (pr.path) {
        var bytes = await sofuu.fs.readFileBytes(String(pr.path));
        b64 = bytesToBase64(bytes);
      } else if (pr.data && typeof pr.data.byteLength === 'number' && pr.data.byteLength > 0) {
        b64 = bytesToBase64(pr.data);
      }
      if (b64 === null) continue;
      var url = 'data:' + String(pr.mime) + ';base64,' + b64;
      if (type === 'image') images.push(url); else audio.push(url);
    }
    return { text: texts.join('\n'), images: images, audio: audio };
  }
  /* AGP-030: history messages survive multi-turn resumes with their media.
   * Accepts either content-part arrays or already-encoded images/audio
   * arrays; re-validates capabilities for the CURRENT model on every turn
   * (switching to a text-only model on resume refuses typed, never drops). */
  async function normalizeHistoryMultimodal(list, model, provider) {
    if (!Array.isArray(list)) return list;
    var out = [];
    for (var i = 0; i < list.length; i++) {
      var m = list[i];
      if (!m || typeof m !== 'object') { out.push(m); continue; }
      var isParts = Array.isArray(m.content);
      var imgs = (Array.isArray(m.images) && m.images.length) ? m.images : null;
      var auds = (Array.isArray(m.audio) && m.audio.length) ? m.audio : null;
      if (!isParts && !imgs && !auds) { out.push(m); continue; }
      var copy = Object.assign({}, m);
      if (isParts) {
        var wire = await partsToWire(m.content, model, provider);
        copy.content = wire.text;
        if (wire.images.length) copy.images = wire.images; else delete copy.images;
        if (wire.audio.length) copy.audio = wire.audio; else delete copy.audio;
      } else {
        var meta = [];
        if (imgs) {
          for (var ii = 0; ii < imgs.length; ii++) {
            if (typeof imgs[ii] !== 'string' || imgs[ii].indexOf('data:image/') !== 0) {
              throw makeError('E_SCHEMA', 'history message image must be a data:image/ URL');
            }
            meta.push({ type: 'image', mime: 'image/png', data: 'x' });
          }
        }
        if (auds) {
          for (var aa = 0; aa < auds.length; aa++) {
            if (typeof auds[aa] !== 'string' || auds[aa].indexOf('data:audio/') !== 0) {
              throw makeError('E_SCHEMA', 'history message audio must be a data:audio/ URL');
            }
            meta.push({ type: 'audio', mime: 'audio/wav', data: 'x' });
          }
          if (!wireSupportsAudio(provider)) {
            throw makeError('E_CAP_MISSING', 'audio message parts in history are not supported by the "' +
              String(provider || '') + '" chat wire; transcribe the audio first');
          }
        }
        requirePartsCapability(meta, model);
      }
      out.push(copy);
    }
    return out;
  }
  /* Small, dependency-free base64 for image bytes read from a path. */
  function bytesToBase64(bytes) {
    var abc = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
    var out = '';
    var n = bytes && bytes.length ? bytes.length : 0;
    for (var i = 0; i < n; i += 3) {
      var b0 = bytes[i] & 255;
      var b1 = (i + 1 < n) ? (bytes[i + 1] & 255) : 0;
      var b2 = (i + 2 < n) ? (bytes[i + 2] & 255) : 0;
      out += abc.charAt(b0 >> 2);
      out += abc.charAt(((b0 & 3) << 4) | (b1 >> 4));
      out += (i + 1 < n) ? abc.charAt(((b1 & 15) << 2) | (b2 >> 6)) : '=';
      out += (i + 2 < n) ? abc.charAt(b2 & 63) : '=';
    }
    return out;
  }



  /* ── AGP-012: run index ────────────────────────────────────────────
   * Runs were only JSONL traces under .sofuu/logs; `sofuu logs` scanned them
   * and nothing could answer "what ran, did it finish, and where is it".
   * The index reads the SAME traces (no second write path to keep in sync)
   * and derives a stable summary. A corrupt or partial trace is reported as
   * `unknown`, never guessed. */
  function runIndexDir(opts) {
    return ((opts && opts.logDir) ? String(opts.logDir) : (obsProject() + '/.sofuu/logs')).replace(/\/+$/, '');
  }
  function parseTraceSummary(runId, text) {
    var lines = String(text || '').split('\n');
    var summary = { runId: runId, agent: '', status: 'unknown', startedAt: null, endedAt: null,
                    steps: 0, events: 0, usage: null, tracePath: null,
                    promptRef: null, promptVersion: null, promptHash: null };
    for (var i = 0; i < lines.length; i++) {
      var line = lines[i];
      if (!line) continue;
      var ev;
      try { ev = JSON.parse(line); } catch (e) { continue; }
      summary.events++;
      if (!summary.startedAt && ev.ts) summary.startedAt = ev.ts;
      if (ev.ts) summary.endedAt = ev.ts;
      var kind = String(ev.kind || '');
      var p = ev.payload || {};
      if (kind === 'run_start') {
        summary.agent = String(p.agent || p.name || summary.agent || '');
        /* AGP-017: the prompt provenance rides run_start, so the index can
         * report which prompt bytes produced a run without opening the def. */
        if (p.prompt_ref) summary.promptRef = String(p.prompt_ref);
        if (p.prompt_version) summary.promptVersion = String(p.prompt_version);
        if (p.prompt_hash) summary.promptHash = String(p.prompt_hash);
      }
      if (kind === 'run_complete') summary.status = 'complete';
      if (kind === 'halted') summary.status = String(p.status || 'halted');
      if (kind === 'fatal_error') summary.status = 'error';
      if (kind === 'llm' && typeof p.round === 'number') summary.steps = Math.max(summary.steps, p.round);
      if (kind === 'model_complete' && p.tokens) summary.usage = p.tokens;
    }
    return summary;
  }
  async function runs(opts) {
    opts = opts || {};
    var dir = runIndexDir(opts);
    if (!sofuu.fs || typeof sofuu.fs.readdir !== 'function') {
      throw makeError('E_CAPABILITY', 'agent.runs: this host has no filesystem');
    }
    var names = [];
    try { names = await sofuu.fs.readdir(dir); } catch (eNo) { return []; }
    names = names.filter(function (n) { return /^agent-.*\.jsonl$/.test(String(n)); }).sort();
    var out = [];
    var limit = (typeof opts.limit === 'number' && opts.limit > 0) ? opts.limit : 50;
    for (var i = names.length - 1; i >= 0 && out.length < limit * 4; i--) {
      var name = String(names[i]);
      var id = name.replace(/^agent-/, '').replace(/\.jsonl$/, '');
      var text = '';
      try { text = await sofuu.fs.readFile(dir + '/' + name); } catch (eRd) { continue; }
      var s = parseTraceSummary(id, text);
      s.tracePath = dir + '/' + name;
      if (opts.status && String(opts.status) !== s.status) continue;
      if (opts.agent && String(opts.agent) !== s.agent) continue;
      if (opts.since && s.startedAt && String(s.startedAt) < String(opts.since)) continue;
      out.push(s);
    }
    out.sort(function (a, b) { return String(b.startedAt || '').localeCompare(String(a.startedAt || '')); });
    return out.slice(0, limit);
  }
  async function runInfo(runId, opts) {
    var id = String(runId == null ? '' : runId).replace(/[^A-Za-z0-9_.-]/g, '_');
    if (!id) throw makeError('E_INVALID_ARGS', 'agent.runInfo: runId required');
    var dir = runIndexDir(opts);
    if (!sofuu.fs || typeof sofuu.fs.readFile !== 'function') {
      throw makeError('E_CAPABILITY', 'agent.runInfo: this host has no filesystem');
    }
    var path = dir + '/agent-' + id + '.jsonl';
    var text;
    try { text = await sofuu.fs.readFile(path); }
    catch (eMiss) { throw makeError('E_RUN_NOT_FOUND', "agent.runInfo: no trace for run '" + id + "'"); }
    var s = parseTraceSummary(id, text);
    s.tracePath = path;
    return s;
  }
  /* AGP-037: paginated trace events. The trace is the source of truth; the
   * viewer and the HTTP surface page the SAME JSONL rather than building a
   * second event store. A corrupt line is surfaced as an entry, never
   * silently skipped, so a damaged trace cannot look shorter than it is. */
  async function runEvents(runId, opts) {
    opts = opts || {};
    var id = String(runId == null ? '' : runId).replace(/[^A-Za-z0-9_.-]/g, '_');
    if (!id) throw makeError('E_INVALID_ARGS', 'agent.runEvents: runId required');
    var offset = Number(opts.offset);
    if (!isFinite(offset) || offset < 0) offset = 0;
    offset = Math.floor(offset);
    var limit = Number(opts.limit);
    if (!isFinite(limit) || limit <= 0) limit = 100;
    limit = Math.min(Math.floor(limit), 1000);
    var dir = runIndexDir(opts);
    if (!sofuu.fs || typeof sofuu.fs.readFile !== 'function') {
      throw makeError('E_CAPABILITY', 'agent.runEvents: this host has no filesystem');
    }
    var path = dir + '/agent-' + id + '.jsonl';
    var text;
    try { text = await sofuu.fs.readFile(path); }
    catch (eMiss) { throw makeError('E_RUN_NOT_FOUND', "agent.runEvents: no trace for run '" + id + "'"); }
    var lines = String(text || '').split('\n');
    var all = [];
    for (var i = 0; i < lines.length; i++) {
      if (!lines[i]) continue;
      try { all.push(JSON.parse(lines[i])); }
      catch (eLine) {
        all.push({ invalid: true, line: i + 1,
                   error: clip(String((eLine && eLine.message) || eLine), 200) });
      }
    }
    var page = all.slice(offset, offset + limit);
    var next = offset + page.length;
    return {
      runId: id, tracePath: path, total: all.length, offset: offset, limit: limit,
      hasMore: next < all.length, nextOffset: next < all.length ? next : null,
      data: page,
    };
  }
  async function pruneRuns(opts) {
    opts = opts || {};
    var keepFailed = opts.keepFailed !== false;
    var olderThanMs = 30 * 24 * 3600 * 1000;
    if (typeof opts.olderThanMs === 'number') olderThanMs = opts.olderThanMs;
    var all = await runs({ logDir: opts.logDir, limit: 100000 });
    var cutoff = Date.now() - olderThanMs;
    var removed = [];
    for (var i = 0; i < all.length; i++) {
      var r = all[i];
      if (keepFailed && (r.status === 'error' || r.status === 'halted')) continue;
      var when = r.endedAt ? Date.parse(r.endedAt) : (r.startedAt ? Date.parse(r.startedAt) : 0);
      if (!when || when > cutoff) continue;
      var removeFn = (sofuu.fs && typeof sofuu.fs.unlink === 'function') ? sofuu.fs.unlink
                   : (sofuu.fs && typeof sofuu.fs.rm === 'function') ? sofuu.fs.rm : null;
      if (removeFn) {
        try { await removeFn(r.tracePath); removed.push(r.runId); } catch (eRm) { /* a locked trace survives; the next gc reports it again. */ }
      }
    }
    return { removed: removed, count: removed.length };
  }

  /* ── AGP-011: agent lifecycle ─────────────────────────────────────
   * define/list/loadDir could create and read, never update or remove, and
   * nothing carried a version. register/update/remove/describe close that:
   * the registry stays the single source of truth, and a persisted agent
   * gets a manifest beside its source so a directory load can tell which
   * version it is looking at.
   *
   * Source text is NOT synthesised from a live def (the def holds functions
   * that do not round-trip). A persisted write therefore requires the
   * caller's source; without it the agent is registered in memory and the
   * result says persisted:false with the reason. */
  function agentsDir(opts) {
    return String((opts && opts.dir) || (sofuuDir() + '/agents')).replace(/\/+$/, '');
  }
  function agentFiles(dir, name) {
    var safe = String(name).replace(/[^A-Za-z0-9_.-]/g, '_');
    /* Two suffixes exist in the wild: `sofuu agent init` writes <name>.js and
     * agent.register({source}) writes <name>.agent.js. Both load; remove and
     * update must treat them as the same definition or a file is left behind
     * that resurrects the agent on the next load. */
    return { safe: safe, js: dir + '/' + safe + '.agent.js',
             legacy: dir + '/' + safe + '.js',
             declarative: dir + '/' + safe + '.agent.json',
             manifest: dir + '/' + safe + '.manifest.json' };
  }
  /* AGP-011: a declarative definition is persisted as JSON instead of
   * requiring raw JS source. Function values (inline tool handlers, hooks)
   * cannot cross JSON; they are dropped and named in `omitted` so the
   * limitation is explicit, never silent. */
  function containsFunctionValue(v, depth) {
    if ((depth || 0) > 6) return false;
    if (typeof v === 'function') return true;
    if (v && typeof v === 'object') {
      if (Array.isArray(v)) {
        for (var i = 0; i < v.length; i++) if (containsFunctionValue(v[i], (depth || 0) + 1)) return true;
        return false;
      }
      for (var k in v) {
        if (Object.prototype.hasOwnProperty.call(v, k) && containsFunctionValue(v[k], (depth || 0) + 1)) return true;
      }
    }
    return false;
  }
  function declarativeDoc(d) {
    var src = (d && d.raw) || {};
    var doc = { schema: 1, name: String(d.name || '') };
    var omitted = [];
    for (var k in src) {
      if (!Object.prototype.hasOwnProperty.call(src, k)) continue;
      if (k === 'name' || k === 'schema') continue;
      var v = src[k];
      if (typeof v === 'function' || containsFunctionValue(v, 0)) { omitted.push(k); continue; }
      try {
        if (v === undefined) continue;
        var json = JSON.stringify(v);
        if (json === undefined) { omitted.push(k); continue; }
        doc[k] = JSON.parse(json);
      } catch (eJ) { omitted.push(k); }
    }
    if (doc.system === undefined && typeof d.system === 'string') doc.system = d.system;
    if (doc.provider === undefined && d.provider) doc.provider = d.provider;
    if (doc.model === undefined && d.model) doc.model = d.model;
    return { doc: doc, omitted: omitted };
  }
  async function writeDeclarative(dir, d) {
    if (!sofuu.fs || typeof sofuu.fs.writeFile !== 'function') {
      return { ok: false, omitted: [], reason: 'host cannot write agent files' };
    }
    var f = agentFiles(dir, d.name);
    var built = declarativeDoc(d);
    try {
      if (sofuu.fs.mkdir) { try { await sofuu.fs.mkdir(dir, { recursive: true }); } catch (eMk) { /* existing dir */ } }
      await sofuu.fs.writeFile(f.declarative, JSON.stringify(built.doc, null, 2) + '\n');
      return { ok: true, omitted: built.omitted, path: f.declarative };
    } catch (eW) {
      return { ok: false, omitted: built.omitted, reason: String((eW && eW.message) || eW) };
    }
  }
  function systemHash(d) {
    /* AGP-017: a prompt-backed def is versioned by the prompt BYTES, not by
     * the placeholder text the manifest's `current` happened to resolve to. */
    return argsDigest({ system: String((d && d.system) || ''), name: String((d && d.name) || ''),
                        prompt: (d && d.prompt) ? String(d.prompt.hash || '') : '' }).slice(0, 16);
  }
  async function writeManifest(dir, d) {
    if (!sofuu.fs || typeof sofuu.fs.writeFile !== 'function') return false;
    var f = agentFiles(dir, d.name);
    var man = {
      schema: 1, name: d.name, version: systemHash(d), updatedAt: new Date().toISOString(),
      provider: d.provider || null, model: d.model || null, memory: d.memory,
      tools: (d.inlineTools || []).length + (d.webTools || []).length + (d.codeTools || []).length,
      systemBytes: String(d.system || '').length,
    };
    try {
      if (sofuu.fs.mkdir) { try { await sofuu.fs.mkdir(dir, { recursive: true }); } catch (eMk) { /* an existing dir is the normal case. */ } }
      await sofuu.fs.writeFile(f.manifest, JSON.stringify(man, null, 2) + '\n');
      return true;
    } catch (eW) { return false; }
  }
  async function register(def, opts) {
    opts = opts || {};
    var handle = define(def, opts);
    var d = handle._def;
    var dir = agentsDir(opts);
    var persisted = false;
    var declarative = false;
    var omitted = [];
    var reason = '';
    if (opts.source) {
      if (!sofuu.fs || typeof sofuu.fs.writeFile !== 'function') {
        throw makeError('E_CAPABILITY', 'agent.register: this host cannot write agent files');
      }
      var f = agentFiles(dir, d.name);
      if (sofuu.fs.mkdir) { try { await sofuu.fs.mkdir(dir, { recursive: true }); } catch (eMk2) { /* existing dir */ } }
      /* The fs binding has no rename(), so the write goes straight to the
       * final path. A torn write is possible in theory; the manifest version
       * is written afterwards, so a half-file never claims to be current. */
      await sofuu.fs.writeFile(f.js, String(opts.source));
      persisted = true;
    } else {
      /* AGP-011: declarative persistence — the definition is written as
       * <name>.agent.json so no raw JS source is required to survive a
       * restart. Function-valued fields (inline tool handlers) cannot cross
       * JSON and are reported in `omitted`. */
      var wd = await writeDeclarative(dir, d);
      omitted = wd.omitted || [];
      if (wd.ok) { persisted = true; declarative = true; }
      else reason = 'registered in memory only: ' + (wd.reason || 'could not persist') +
        (omitted.length ? '; omitted function fields: ' + omitted.join(', ') : '');
    }
    await writeManifest(dir, d);
    return { name: d.name, version: systemHash(d), persisted: persisted, declarative: declarative,
             omitted: omitted, dir: dir, reason: reason };
  }
  async function updateAgent(name, patch, opts) {
    opts = opts || {};
    var d = REGISTRY[String(name)];
    if (!d) throw makeError('E_AGENT_NOT_FOUND', "agent.update: unknown agent '" + String(name) + "'");
    if (!patch || typeof patch !== 'object') {
      throw makeError('E_INVALID_ARGS', 'agent.update: a patch object is required');
    }
    if (patch.name && String(patch.name) !== d.name) {
      throw makeError('E_AGENT_INVALID', 'agent.update: renaming is not supported (remove + register instead)');
    }
    var merged = {};
    for (var k in d.raw) { if (Object.prototype.hasOwnProperty.call(d.raw, k)) merged[k] = d.raw[k]; }
    for (var pk in patch) {
      if (Object.prototype.hasOwnProperty.call(patch, pk) && pk !== 'name') merged[pk] = patch[pk];
    }
    /* AGP-017: system and prompt are mutually exclusive. A patch that sets
     * one intentionally replaces the other; keeping both would make
     * normalizeDef refuse a legitimate update. */
    if (Object.prototype.hasOwnProperty.call(patch, 'prompt')) delete merged.system;
    if (Object.prototype.hasOwnProperty.call(patch, 'system')) delete merged.prompt;
    var next = normalizeDef(merged, opts);
    REGISTRY[d.name] = next;
    var dir = agentsDir(opts);
    var persisted = false;
    var declarative = false;
    var omitted = [];
    if (opts.source) {
      var f = agentFiles(dir, d.name);
      if (sofuu.fs && typeof sofuu.fs.writeFile === 'function') {
        if (sofuu.fs.mkdir) { try { await sofuu.fs.mkdir(dir, { recursive: true }); } catch (eMk3) { /* existing dir */ } }
        await sofuu.fs.writeFile(f.js, String(opts.source));
        persisted = true;
      }
    } else {
      var wd = await writeDeclarative(dir, next);
      omitted = wd.omitted || [];
      if (wd.ok) { persisted = true; declarative = true; }
    }
    await writeManifest(dir, next);
    return { name: next.name, version: systemHash(next), updated: true,
             persisted: persisted, declarative: declarative, omitted: omitted };
  }
  async function removeAgent(name, opts) {
    opts = opts || {};
    var key = String(name || '');
    if (!REGISTRY[key]) throw makeError('E_AGENT_NOT_FOUND', "agent.remove: unknown agent '" + key + "'");
    delete REGISTRY[key];
    var dir = agentsDir(opts);
    var f = agentFiles(dir, key);
    var trashed = false;
    if (opts.trash !== false && sofuu.fs && typeof sofuu.fs.writeFile === 'function' &&
        typeof sofuu.fs.rm === 'function') {
      var sources = [f.js, f.legacy];
      for (var si = 0; si < sources.length; si++) {
        try {
          var src = await sofuu.fs.readFile(sources[si]);
          if (sofuu.fs.mkdir) { try { await sofuu.fs.mkdir(dir + '/.trash', { recursive: true }); } catch (eMk4) { /* existing */ } }
          /* No rename(): copy the bytes to .trash, then remove the original. */
          await sofuu.fs.writeFile(dir + '/.trash/' + f.safe + '.' + Date.now() + '-' + si + '.js', src);
          await sofuu.fs.rm(sources[si]);
          trashed = true;
        } catch (eTr) { /* this suffix has no persisted file */ }
      }
    }
    var rmManifest = (sofuu.fs && typeof sofuu.fs.unlink === 'function') ? sofuu.fs.unlink
                   : (sofuu.fs && typeof sofuu.fs.rm === 'function') ? sofuu.fs.rm : null;
    if (rmManifest) {
      try { await rmManifest(f.manifest); } catch (eUn) { /* no manifest */ }
      /* AGP-011: the declarative sidecar is part of the definition too. */
      try { await rmManifest(f.declarative); } catch (eJson) { /* none */ }
      /* Derived AOT snapshots are never a source of truth, but a stale one
       * next to a deleted definition is just litter. */
      try { await rmManifest(dir + '/' + f.safe + '.bc'); } catch (eBc1) { /* none */ }
      try { await rmManifest(dir + '/' + f.safe + '.agent.bc'); } catch (eBc2) { /* none */ }
    }
    return { name: key, removed: true, trashed: trashed };
  }
  function describeAgent(name) {
    var d = REGISTRY[String(name)];
    if (!d) throw makeError('E_AGENT_NOT_FOUND', "agent.describe: unknown agent '" + String(name) + "'");
    return {
      name: d.name, version: systemHash(d),
      prompt: d.prompt || null,
      provider: d.provider || null, model: d.model || null,
      memory: d.memory, approve: d.approve || 'none', guard: d.guard || 'off',
      models: (d.models || []).map(function (m) { return { provider: m.provider || '', model: m.model || '' }; }),
      routing: d.routing || { order: 'declared', maxCostUsd: 0 },
      systemBytes: String(d.system || '').length,
      systemHash: argsDigest({ system: String(d.system || '') }).slice(0, 32),
      tools: { inline: (d.inlineTools || []).length, web: (d.webTools || []).length,
               code: (d.codeTools || []).length, plugin: (d.pluginTools || []).length,
               memory: (d.memoryTools || []).length },
      agents: d.agents.slice(),
      budget: d.budget,
    };
  }


  /* ── AGP-017: prompt registry and versioning ─────────────────────
   * Agent system prompts were literals inside definitions: no version, no
   * hash, no way to tell two runs apart. A prompt now resolves from
   *
   *   <root>/prompts/<name>/manifest.json
   *   <root>/prompts/<name>/<version>.md        (root defaults to ~/.sofuu)
   *
   * and `define({ prompt: { ref, version } })` is REFUSED, never silently
   * defaulted, when the ref or the version is missing. The resolved hash is
   * written to the def, the trace and the run result so a regression can be
   * tied to the exact bytes that produced it.
   *
   * A/B is opt-in: a manifest may declare `ab: [{version, weight}, ...]` and
   * the def `prompt: { ref, ab: true }`. The split is sha256(runId) % 100,
   * recorded on the run — deterministic for a run id, never random. */
  var PROMPT_NAME_RE = /^[A-Za-z0-9][A-Za-z0-9_.-]*$/;
  var PROMPT_SEMVER_RE = /^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$/;
  function promptsRoot(opts) {
    return String((opts && opts.dir) || (sofuuDir() + '/prompts')).replace(/\/+$/, '');
  }
  function promptKey(name) {
    return String(name).replace(/[^A-Za-z0-9_.-]/g, '_');
  }
  function promptPaths(name, opts) {
    var key = promptKey(name);
    var dir = promptsRoot(opts) + '/' + key;
    return { key: key, dir: dir, manifest: dir + '/manifest.json' };
  }
  function semverCmp(a, b) {
    var pa = String(a).split('-')[0].split('.');
    var pb = String(b).split('-')[0].split('.');
    for (var i = 0; i < 3; i++) {
      var na = parseInt(pa[i] || '0', 10) || 0;
      var nb = parseInt(pb[i] || '0', 10) || 0;
      if (na !== nb) return na - nb;
    }
    /* A pre-release sorts before its release: 1.0.0-rc < 1.0.0. */
    var ra = String(a).indexOf('-') >= 0, rb = String(b).indexOf('-') >= 0;
    if (ra !== rb) return ra ? -1 : 1;
    return String(a) < String(b) ? -1 : (String(a) > String(b) ? 1 : 0);
  }
  function promptHash(text) {
    if (typeof sofuu === 'undefined' || !sofuu.crypto ||
        typeof sofuu.crypto.digest !== 'function') {
      throw makeError('E_CAPABILITY', 'prompt registry: this host has no sha256');
    }
    return String(sofuu.crypto.digest('sha256', utf8Hex(String(text))));
  }
  function readPromptManifest(name, opts) {
    var p = promptPaths(name, opts);
    if (!sofuu.fs || typeof sofuu.fs.readFileSync !== 'function' ||
        typeof sofuu.fs.existsSync !== 'function') {
      throw makeError('E_CAPABILITY', 'prompt registry: this host cannot read files');
    }
    if (!sofuu.fs.existsSync(p.manifest)) {
      throw makeError('E_PROMPT_NOT_FOUND',
        "prompt '" + String(name) + "' is not registered (no " + p.manifest + ')');
    }
    var raw = null;
    try { raw = JSON.parse(String(sofuu.fs.readFileSync(p.manifest, 'utf8'))); }
    catch (e) { throw makeError('E_PROMPT_INVALID', "prompt '" + String(name) + "': manifest is not valid JSON"); }
    if (!raw || typeof raw !== 'object' || !raw.versions || typeof raw.versions !== 'object' ||
        Array.isArray(raw.versions)) {
      throw makeError('E_PROMPT_INVALID', "prompt '" + String(name) + "': manifest has no versions map");
    }
    return { manifest: raw, paths: p };
  }
  function readPromptVersion(name, version, opts) {
    var got = readPromptManifest(name, opts);
    var man = got.manifest;
    var e = man.versions[String(version)];
    if (!e || typeof e !== 'object') {
      var avail = Object.keys(man.versions).sort(semverCmp).join(', ') || '(none)';
      throw makeError('E_PROMPT_VERSION',
        "prompt '" + String(name) + "' has no version '" + String(version) +
        "' (available: " + avail + ')');
    }
    var file = String(e.file || (String(version) + '.md'));
    var path = got.paths.dir + '/' + file;
    var text;
    try { text = String(sofuu.fs.readFileSync(path, 'utf8')); }
    catch (eR) {
      throw makeError('E_PROMPT_INVALID',
        "prompt '" + String(name) + "' version '" + String(version) + "': file missing (" + path + ')');
    }
    var hash = promptHash(text);
    if (e.sha256 && String(e.sha256) !== hash) {
      throw makeError('E_PROMPT_INVALID',
        "prompt '" + String(name) + "' version '" + String(version) +
        "': content hash does not match the manifest (edited on disk?)");
    }
    return { name: String(name), version: String(version), text: text, hash: hash, path: path };
  }
  /* Resolve the `prompt` field of a definition into text + provenance. A
   * string shorthand ('researcher@1.2.0') is accepted; an object is the
   * documented form. Both require the version. */
  function resolvePromptSpec(spec, opts) {
    var ref = '', version = '', ab = false, dir = opts && opts.dir;
    if (typeof spec === 'string') {
      var at = spec.lastIndexOf('@');
      ref = at > 0 ? spec.slice(0, at) : spec;
      version = at > 0 ? spec.slice(at + 1) : '';
    } else if (spec && typeof spec === 'object') {
      ref = String(spec.ref || spec.name || '');
      version = (spec.version === undefined || spec.version === null) ? '' : String(spec.version);
      ab = spec.ab === true;
      if (spec.dir) dir = spec.dir;
    } else {
      throw makeError('E_PROMPT_INVALID', 'agent.define: prompt must be a ref string or { ref, version }');
    }
    ref = String(ref).trim();
    if (!PROMPT_NAME_RE.test(ref)) {
      throw makeError('E_PROMPT_NOT_FOUND',
        "agent.define: prompt ref '" + ref + "' is missing or invalid (expected [A-Za-z0-9][A-Za-z0-9_.-]*)");
    }
    if (ab) {
      var got = readPromptManifest(ref, { dir: dir });
      var list = Array.isArray(got.manifest.ab) ? got.manifest.ab : null;
      if (!list || !list.length) {
        throw makeError('E_PROMPT_NOT_FOUND',
          "prompt '" + ref + "': the manifest declares no ab variants");
      }
      var variants = [];
      for (var i = 0; i < list.length; i++) {
        var vv = list[i] && list[i].version;
        if (!vv) throw makeError('E_PROMPT_INVALID', "prompt '" + ref + "': an ab entry has no version");
        var one = readPromptVersion(ref, vv, { dir: dir });
        variants.push({ version: one.version, text: one.text, hash: one.hash,
                        weight: Math.max(0, parseInt((list[i].weight | 0) || 0, 10)) });
      }
      var cur = String(got.manifest.current || variants[0].version);
      var chosen = null;
      for (var c2 = 0; c2 < variants.length; c2++) {
        if (variants[c2].version === cur) { chosen = variants[c2]; break; }
      }
      if (!chosen) chosen = variants[0];
      return { name: ref, version: chosen.version, text: chosen.text, hash: chosen.hash,
               path: got.paths.dir, ab: variants };
    }
    if (!version) {
      throw makeError('E_PROMPT_VERSION',
        "agent.define: prompt '" + ref + "' needs an explicit version (or ab:true) — " +
        'an unpinned prompt makes a run irreproducible');
    }
    if (version === 'current' || version === 'latest') {
      var gm = readPromptManifest(ref, { dir: dir });
      version = String(gm.manifest.current || '');
      if (!version) {
        throw makeError('E_PROMPT_VERSION', "prompt '" + ref + "': the manifest declares no current version");
      }
    }
    if (!PROMPT_SEMVER_RE.test(version)) {
      throw makeError('E_PROMPT_VERSION',
        "prompt '" + ref + "': version '" + version + "' is not semver");
    }
    return readPromptVersion(ref, version, { dir: dir });
  }
  /* Deterministic A/B split: sha256(runId) % 100 against cumulative weights.
   * The same run id always selects the same variant. */
  function pickPromptVariant(variants, runId) {
    if (!variants || !variants.length) return null;
    var total = 0, i;
    for (i = 0; i < variants.length; i++) total += variants[i].weight;
    if (total <= 0) return variants[0];
    var bucket = parseInt(promptHash(String(runId)).slice(0, 8), 16) % total;
    var acc = 0;
    for (i = 0; i < variants.length; i++) {
      acc += variants[i].weight;
      if (bucket < acc) return variants[i];
    }
    return variants[variants.length - 1];
  }
  /* Write one version and refresh the manifest. Used by `sofuu prompts put`
   * and by tests; the registry is a directory, not a database. */
  function putPrompt(name, version, text, opts) {
    opts = opts || {};
    var ref = String(name || '').trim();
    if (!PROMPT_NAME_RE.test(ref)) throw makeError('E_PROMPT_INVALID', 'prompts.put: invalid name');
    if (!PROMPT_SEMVER_RE.test(String(version || ''))) {
      throw makeError('E_PROMPT_VERSION', 'prompts.put: version must be semver');
    }
    if (typeof text !== 'string' || !text) throw makeError('E_PROMPT_INVALID', 'prompts.put: text is required');
    if (!sofuu.fs || typeof sofuu.fs.writeFileSync !== 'function') {
      throw makeError('E_CAPABILITY', 'prompts.put: this host cannot write files');
    }
    var p = promptPaths(ref, { dir: opts.dir });
    try { sofuu.fs.mkdirSync(p.dir, { recursive: true }); } catch (eMk) { /* existing */ }
    var file = String(version) + '.md';
    sofuu.fs.writeFileSync(p.dir + '/' + file, text, 'utf8');
    var man = { schema: 1, name: ref, versions: {}, current: String(version) };
    if (sofuu.fs.existsSync(p.manifest)) {
      try { man = JSON.parse(String(sofuu.fs.readFileSync(p.manifest, 'utf8'))); }
      catch (eOld) { throw makeError('E_PROMPT_INVALID', "prompts.put: existing manifest is corrupt (" + p.manifest + ')'); }
      if (!man.versions || typeof man.versions !== 'object') {
        throw makeError('E_PROMPT_INVALID', "prompts.put: existing manifest has no versions map");
      }
    }
    man.schema = 1;
    man.name = ref;
    man.versions[String(version)] = { file: file, sha256: promptHash(text), createdAt: new Date().toISOString() };
    man.current = String(version);
    if (opts.ab && Array.isArray(opts.ab)) man.ab = opts.ab;
    sofuu.fs.writeFileSync(p.manifest, JSON.stringify(man, null, 2) + '\n', 'utf8');
    return { name: ref, version: String(version), hash: promptHash(text), path: p.dir + '/' + file };
  }
  function listPrompts(opts) {
    var root = promptsRoot(opts);
    var out = [];
    if (!sofuu.fs || typeof sofuu.fs.readdirSync !== 'function' ||
        typeof sofuu.fs.existsSync !== 'function' || !sofuu.fs.existsSync(root)) return out;
    var names;
    try { names = sofuu.fs.readdirSync(root); } catch (eRe) { return out; }
    for (var i = 0; i < names.length; i++) {
      var p = promptPaths(names[i], opts);
      if (!sofuu.fs.existsSync(p.manifest)) continue;
      try {
        var man = JSON.parse(String(sofuu.fs.readFileSync(p.manifest, 'utf8')));
        out.push({ name: String(man.name || names[i]), current: String(man.current || ''),
                   versions: Object.keys(man.versions || {}).sort(semverCmp) });
      } catch (eBad) {
        out.push({ name: String(names[i]), current: '', versions: [], invalid: true });
      }
    }
    out.sort(function (a, b) { return a.name < b.name ? -1 : (a.name > b.name ? 1 : 0); });
    return out;
  }

  /* ── AGP-014: one usage envelope ──────────────────────────────────
   * Three producers reported usage three ways (chat log: {in,out}; agent:
   * {promptTokens,completionTokens}; ai.complete: provider raw). The
   * canonicalizer lives in Rust (sofuu.events.canonicalUsage) and is shared
   * with the trace event contract; this wrapper only re-exposes it on the run
   * result and keeps the counters the trace payload does not carry.
   *
   * The local mirror below runs only when a host ships no events module —
   * never as a preferred path — so there cannot be two live behaviours. */
  function canonicalUsage(u) {
    u = u || {};
    var base = null;
    try {
      if (typeof sofuu !== 'undefined' && sofuu.events &&
          typeof sofuu.events.canonicalUsage === 'function') {
        base = JSON.parse(sofuu.events.canonicalUsage(JSON.stringify(u)));
      }
    } catch (eCU) { base = null; }
    if (!base) {
      var p = u.promptTokens | 0, c = u.completionTokens | 0;
      var cost = (typeof u.costUsd === 'number' && isFinite(u.costUsd)) ? u.costUsd : 0;
      base = {
        in: p, out: c, promptTokens: p, completionTokens: c,
        totalTokens: (typeof u.totalTokens === 'number') ? u.totalTokens : p + c,
        model: String(u.model || 'unknown'), provider: String(u.provider || 'unknown'),
        cost_usd: cost, costUsd: cost,
        llmCalls: u.llmCalls | 0, toolCalls: u.toolCalls | 0, wallMs: u.wallMs | 0,
        estimated: u.estimated === true,
      };
    }
    base.cacheReadTokens = u.cacheReadTokens | 0;
    base.cacheWriteTokens = u.cacheWriteTokens | 0;
    if (u.finishReason) base.finishReason = u.finishReason;
    if (u.model && (base.model === 'unknown' || !base.model)) base.model = String(u.model);
    if (u.provider && (base.provider === 'unknown' || !base.provider)) base.provider = String(u.provider);
    if (u.estimated === true) base.estimated = true;
    return base;
  }

