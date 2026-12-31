  /* ── W_AGENT: task-scoped worker process (PLAN-ADAPTIVE-COORDINATOR L5) ──
   *
   * `runMany` fan-outs and heavy `code_eval` calls are the two places a host
   * QuickJS heap peaks without the user asking for a long-lived agent. The
   * host ships a JSON-only definition + batch to
   * `sofuu __worker agent --ipc stdio`; the child boots a fresh runtime,
   * executes the batch, answers on stdout and exits immediately (Rule A).
   *
   * The contract is deliberately lossless-or-nothing: inline/plugin/host
   * tools, MCP client objects, approval callbacks and orchestration state
   * cannot cross a process boundary, so any of those keeps the existing
   * in-process path. A serializable `onStep` is replayed by the parent from
   * the child's event frames, so streaming observers still work. */
  var WORKER_PROTO = 1;
  var WORKER_FRAME = '@@sofuu-agent@@';
  /* A child boot costs tens of milliseconds; a <4 KiB deterministic eval is
   * faster in-process. Larger evals are the heap bursts the plan isolates. */
  var WORKER_EVAL_MIN_CHARS = 4096;
  var WORKER_TIMEOUT_MS = 10 * 60 * 1000;
  var WORKER_PROVIDER_ENV = [
    'OPENAI_API_KEY', 'ANTHROPIC_API_KEY', 'GEMINI_API_KEY',
    'GOOGLE_API_KEY', 'OPENROUTER_API_KEY', 'XAI_API_KEY', 'DEEPSEEK_API_KEY',
    /* A local llama-server endpoint is configured by env, not by the def;
     * without it the child would silently fall back to the default host. */
    'LLAMA_CPP_HOST',
  ];

  function jsonSafe(v, depth) {
    if (v === null || typeof v === 'string' || typeof v === 'boolean') return true;
    if (typeof v === 'number') return isFinite(v);
    if (typeof v !== 'object' || depth > 8) return false;
    if (Array.isArray(v)) {
      for (var i = 0; i < v.length; i++) if (!jsonSafe(v[i], depth + 1)) return false;
      return true;
    }
    for (var k in v) {
      if (!Object.prototype.hasOwnProperty.call(v, k)) continue;
      if (!jsonSafe(v[k], depth + 1)) return false;
    }
    return true;
  }

  function workerExe() {
    var over = env('SOFUU_AGENT_WORKER_BIN');
    if (over) return over;
    var argv0 = '';
    try {
      argv0 = (typeof process !== 'undefined' && process.argv && process.argv[0]) || '';
    } catch (e) { argv0 = ''; }
    var base = String(argv0).replace(/\\/g, '/').split('/').pop();
    /* A standalone compiled agent cannot answer `__worker agent`; it keeps
     * the in-process path so isolation never costs correctness. */
    if (base === 'sofuu' || base === 'sofuu-core' || base.indexOf('sofuu-') === 0) {
      return String(argv0);
    }
    return '';
  }

  function workerWanted() {
    if (env('SOFUU_AGENT_WORKER') === '0') return false;
    if (env('SOFUU_AGENT_WORKER_CHILD') === '1') return false;
    if (!workerExe()) return false;
    return !!(sofuu && typeof sofuu.spawn === 'function');
  }

  /* ── AgentWarmContext (PLAN-ADAPTIVE-COORDINATOR §5.2) ────────────
   *
   * The checkpoint messages are already the run's bounded rehydration unit.
   * A W_AGENT child streams that unit to the host as a `warm` frame; the
   * host stores it in `sofuu.continuity` (L1 only without an audited sealer)
   * and the NEXT child receives it as history for the same thread. A caller
   * opts in with `opts.warmKey` (capture) and `opts.resume` (continue).
   * Nothing is inherited implicitly between unrelated tasks. */
  var AGENT_WARM_MEM = {};
  var AGENT_WARM_ORDER = [];
  var AGENT_WARM_BYTES = 0;
  var AGENT_WARM_L1_BYTES = 2 * 1024 * 1024;
  var AGENT_WARM_FALLBACK_MAX = 64;
  var AGENT_WARM_MAX_LEDGER = 64;

  function warmKeyOf(opts) {
    return String((opts && (opts.warmKey || opts.threadId)) || '');
  }

  function agentWarmFn(name) {
    try {
      return (typeof sofuu !== 'undefined' && sofuu.continuity &&
              typeof sofuu.continuity[name] === 'function') ? sofuu.continuity : null;
    } catch (eBind) { return null; }
  }

  /* Fallback for embedded hosts without `sofuu.continuity`: the same 2 MiB /
   * 64-entry bound the Rust L1 applies, so a long-lived host cannot grow a
   * second unbounded transcript cache here. */
  function warmMemPut(sk, warm) {
    var text;
    try { text = JSON.stringify(warm); } catch (eJson) { return false; }
    if (text.length > AGENT_WARM_L1_BYTES) return false;
    var row = AGENT_WARM_MEM[sk];
    if (row) AGENT_WARM_BYTES -= row.bytes;
    else AGENT_WARM_ORDER.push(sk);
    AGENT_WARM_MEM[sk] = { warm: warm, bytes: text.length };
    AGENT_WARM_BYTES += text.length;
    while (AGENT_WARM_ORDER.length > AGENT_WARM_FALLBACK_MAX ||
           AGENT_WARM_BYTES > AGENT_WARM_L1_BYTES) {
      var old = AGENT_WARM_ORDER.shift();
      var gone = old && AGENT_WARM_MEM[old];
      if (gone) {
        AGENT_WARM_BYTES -= gone.bytes;
        delete AGENT_WARM_MEM[old];
      }
    }
    return true;
  }

  function storeAgentWarm(key, warm) {
    key = String(key == null ? '' : key);
    if (!key || !warm || !warm.agent) return false;
    var sk = key + '/' + String(warm.agent);
    /* The Rust L1 cache is the single authority when the binding exists.
     * Mirroring every payload here would keep evicted envelopes alive in the
     * host heap, bypassing the 2 MiB cap for a long-lived serve host. */
    var c = agentWarmFn('putAgentWarm');
    if (c) {
      try {
        var put = JSON.parse(String(c.putAgentWarm(sk, JSON.stringify(warm)) || '{}'));
        return !!(put && put.ok === true);
      } catch (ePut) { return false; }
    }
    return warmMemPut(sk, warm);
  }

  function loadAgentWarm(key, agent) {
    key = String(key == null ? '' : key);
    if (!key) return null;
    var sk = key + '/' + String(agent || '');
    var c = agentWarmFn('getAgentWarm');
    if (c) {
      try {
        var res = JSON.parse(String(c.getAgentWarm(sk) || '{}'));
        return (res && res.ok && res.payload) ? res.payload : null;
      } catch (eGet) { return null; }
    }
    var row = AGENT_WARM_MEM[sk];
    return row ? row.warm : null;
  }

  function agentWarmPayload(runId, d, task, messages, step, meta) {
    var ledger = [];
    var byId = {};
    for (var i = 0; i < messages.length; i++) {
      var m = messages[i];
      if (!m) continue;
      if (m.role === 'assistant' && Array.isArray(m.tool_calls)) {
        for (var j = 0; j < m.tool_calls.length; j++) {
          var tc = m.tool_calls[j] || {};
          var id = String(tc.id || '');
          if (!id) continue;
          var rec = {
            call_id: id,
            name: String((tc.function && tc.function.name) || ''),
            state: 'started',
          };
          if (!byId[id]) { byId[id] = rec; ledger.push(rec); }
        }
      } else if (m.role === 'tool' && m.tool_call_id && byId[String(m.tool_call_id)]) {
        byId[String(m.tool_call_id)].state = 'completed';
      }
    }
    if (ledger.length > AGENT_WARM_MAX_LEDGER) ledger = ledger.slice(-AGENT_WARM_MAX_LEDGER);
    var cwd = '';
    try { cwd = String(process.cwd()); } catch (eCwd) { /* embedded host */ }
    return {
      sid: obsRunId(runId),
      run_id: String(runId == null ? '' : runId),
      agent: String((d && d.name) || ''),
      task: clip(String(task == null ? '' : task), 2000),
      step: step | 0,
      messages: messages,
      tool_ledger: ledger,
      cwd: cwd,
      model: String((meta && meta.model) || ''),
      provider: String((meta && meta.provider) || ''),
      profile: String((d && (d.profile || d.preset)) || ''),
      permissions: {
        approve: String((d && d.approve) || 'none'),
        shell: (d && d.shell) || 'default',
        net: (d && d.netPolicy) || null,
      },
      tokens: (meta && meta.tokens) || {},
    };
  }

  function agentWarmCheckpoint(opts, warm) {
    try {
      if (opts && typeof opts._warmSink === 'function') { opts._warmSink(warm); return; }
      var key = warmKeyOf(opts || {});
      if (key) storeAgentWarm(key, warm);
    } catch (eWarm) { /* a warm-context probe never fails the run */ }
  }

  /* Next-turn restore: the bounded checkpoint window becomes conversation
   * history and the new task stays the live task. A same-task crash resume
   * is a different shape (`opts.resumeFrom`) and is driven by the replay
   * barrier, not by this opt-in continuation. */
  function applyWarmResume(opts, agentName) {
    if (!opts || opts.resume !== true) return opts;
    var key = warmKeyOf(opts);
    if (!key) return opts;
    var warm = loadAgentWarm(key, agentName);
    if (!warm || !Array.isArray(warm.messages) || !warm.messages.length) return opts;
    var hist = Array.isArray(opts.history) ? opts.history.slice() : [];
    opts.history = hist.concat(warm.messages);
    opts._warmResumed = { sid: warm.sid, run_id: warm.run_id, step: warm.step };
    return opts;
  }

  function wireField(out, key, value) {
    if (value !== undefined) out[key] = value;
  }

  /* A portable definition is the normalized, already-resolved surface (not
   * `raw`): the child re-runs normalizeDef with the same resolved system
   * prompt and explicit tool names, so it never needs the parent's prompt
   * registry or tool-pack state. Anything carrying a function/client is
   * refused rather than silently dropped. */
  function portableDef(d) {
    if (!d || d._sofuu_agent !== true) return null;
    if ((d.inlineTools && d.inlineTools.length) ||
        (d.pluginTools && d.pluginTools.length) ||
        (d.hostTools && d.hostTools.length) ||
        (d.mcpSets && d.mcpSets.length)) return null;
    var out = {};
    wireField(out, 'name', d.name);
    wireField(out, 'system', d.system);
    wireField(out, 'provider', d.provider);
    wireField(out, 'model', d.model);
    wireField(out, 'effort', d.effort);
    wireField(out, 'api_key', d.apiKey);
    wireField(out, 'base_url', d.baseUrl);
    wireField(out, 'preset', d.preset);
    wireField(out, 'profile', d.profile);
    wireField(out, 'max_tokens', d.maxTokensOut);
    wireField(out, 'ctx_window', d.ctxWindow);
    wireField(out, 'agentsMd', d.agentsMd);
    wireField(out, 'recallMin', d.recallMin);
    wireField(out, 'recallBudget', d.recallBudget);
    wireField(out, 'embed_provider', d.embedProvider);
    wireField(out, 'embed_model', d.embedModel);
    wireField(out, 'embedding', d.embedding);
    wireField(out, 'memory', d.memory);
    wireField(out, 'brainPath', d.brainPath);
    wireField(out, 'rlm', d.rlm);
    wireField(out, 'ml', d.ml);
    wireField(out, 'identity', d.identity);
    wireField(out, 'budget', d.budget);
    wireField(out, 'agents', d.agents);
    wireField(out, 'when', d.when);
    wireField(out, 'toolTimeoutMs', d.toolTimeoutMs);
    wireField(out, 'toolSelection', d.toolSelection);
    wireField(out, 'guard', d.guard);
    wireField(out, 'durable', d.durable);
    wireField(out, 'models', d.models);
    wireField(out, 'routing', d.routing);
    wireField(out, 'responseSchema', d.responseSchema);
    wireField(out, 'learn', d.learn);
    wireField(out, 'toolsMode', d.toolsMode);
    wireField(out, 'approve', d.approve);
    wireField(out, 'approvalMode', d.approvalMode);
    wireField(out, 'shell', d.shell);
    wireField(out, 'netPolicy', d.netPolicy);
    out.tools = (d.codeTools || []).concat(d.webTools || [], d.memoryTools || [], d.systemTools || []);
    return jsonSafe(out, 0) ? out : null;
  }

  /* A delegating definition only works in the child if its declared
   * sub-agents travel too; a non-portable dependency refuses the whole batch
   * rather than failing at delegation time in a process that cannot see it. */
  function collectPortable(d, defs, seen) {
    if (!d || !d.name) return false;
    if (seen[d.name]) return true;
    var wire = portableDef(d);
    if (!wire) return false;
    seen[d.name] = 1;
    defs.push(wire);
    var kids = d.agents || [];
    for (var i = 0; i < kids.length; i++) {
      var cd = REGISTRY[String(kids[i])];
      if (cd && !collectPortable(cd, defs, seen)) return false;
    }
    return true;
  }

  function portableOpts(opts) {
    opts = opts || {};
    var out = {};
    for (var k in opts) {
      if (!Object.prototype.hasOwnProperty.call(opts, k)) continue;
      /* onStep is replayed by the parent from event frames. The others are
       * process-local: approvals must never be silently granted by a child,
       * and orchestration state/cancellation needs the parent's tree. */
      if (k === 'onStep' || k === 'onApproval' || k === 'signal' ||
          k === '_orch' || k === '_cancelState' || k === '_treeUsage' ||
          k.charAt(0) === '_') continue;
      if (!jsonSafe(opts[k], 0)) return null;
      out[k] = opts[k];
    }
    return out;
  }

  function workerTimeoutMs() {
    var raw = Number(env('SOFUU_AGENT_WORKER_TIMEOUT_MS') || 0);
    if (!isFinite(raw) || raw <= 0) return WORKER_TIMEOUT_MS;
    return Math.max(1000, Math.min(60 * 60 * 1000, Math.floor(raw)));
  }

  function workerErr(msg, code) {
    var e = makeError(code || 'E_AGENT_WORKER', 'agent worker: ' + msg);
    return e;
  }

  /* One child, one batch. Resolves with `{value, pid, timings}` after the
   * child exits; the result frame must arrive before exit. */
  function workerSpawn(launch, onEvent) {
    return new Promise(function (resolve, reject) {
      var exe = workerExe();
      if (!exe || !sofuu || typeof sofuu.spawn !== 'function') {
        reject(workerErr('worker executable unavailable', 'E_AGENT_WORKER_SPAWN'));
        return;
      }
      var childEnv = {
        SOFUU_AGENT_WORKER_CHILD: '1',
        SOFUU_RUNTIME_ROLE: 'agent',
      };
      var logPath = env('SOFUU_AGENT_WORKER_LOG');
      if (logPath) childEnv.SOFUU_AGENT_WORKER_LOG = logPath;
      for (var pe = 0; pe < WORKER_PROVIDER_ENV.length; pe++) {
        var pv = env(WORKER_PROVIDER_ENV[pe]);
        if (pv) childEnv[WORKER_PROVIDER_ENV[pe]] = pv;
      }
      var timeoutMs = workerTimeoutMs();
      launch.timeout_ms = timeoutMs;

      var buf = '';
      var stderr = '';
      var result = null;
      var fatal = null;
      var timedOut = false;
      var done = false;
      var timer = null;
      var timings = { started_ms: Date.now(), result_ms: 0, exit_ms: 0 };

      var child;
      try {
        child = sofuu.spawn({
          command: exe,
          args: ['__worker', 'agent', '--ipc', 'stdio'],
          env: childEnv,
          onStdout: function (chunk) {
            buf += String(chunk == null ? '' : chunk);
            var nl;
            while ((nl = buf.indexOf('\n')) >= 0) {
              var line = buf.slice(0, nl);
              buf = buf.slice(nl + 1);
              if (line.indexOf(WORKER_FRAME) !== 0) continue;
              var frame;
              try { frame = JSON.parse(line.slice(WORKER_FRAME.length)); }
              catch (e) { fatal = 'invalid worker frame'; continue; }
              if (!frame || typeof frame !== 'object') continue;
              if (frame.t === 'event') {
                if (typeof onEvent === 'function') {
                  try { onEvent(frame.v, frame.i); } catch (eEv) { /* observer errors never fail the batch */ }
                }
              } else if (frame.t === 'warm') {
                /* §5.2: the child streams its bounded checkpoint; the host
                 * keeps it in the continuity L1 ring so a replacement child
                 * can continue this thread without the dead heap. */
                storeAgentWarm(String(frame.key || ''), frame.v);
              } else if (frame.t === 'result') {
                result = frame;
                timings.result_ms = Date.now();
              } else if (frame.t === 'fatal') {
                fatal = String(frame.e || 'worker failed');
              }
            }
          },
          onStderr: function (chunk) {
            stderr += String(chunk == null ? '' : chunk);
            if (stderr.length > 8192) stderr = stderr.slice(-8192);
          },
          onExit: finish,
        });
      } catch (e) {
        reject(workerErr('spawn failed: ' + String((e && e.message) || e), 'E_AGENT_WORKER_SPAWN'));
        return;
      }
      if (!child || typeof child.stdin !== 'object' || !child.stdin ||
          typeof child.stdin.write !== 'function') {
        try { if (child && child.kill) child.kill('SIGKILL'); } catch (eK) { /* already gone */ }
        reject(workerErr('spawn returned no writable child', 'E_AGENT_WORKER_SPAWN'));
        return;
      }

      function finish(code, signal) {
        if (done) return;
        done = true;
        if (timer) clearTimeout(timer);
        timings.exit_ms = Date.now();
        timings.pid = (child && child.pid) || (result && result.pid) || 0;
        AGENT_WORKER.last = timings;
        if (timedOut) {
          reject(workerErr('timed out after ' + timeoutMs + ' ms', 'E_AGENT_WORKER_TIMEOUT'));
          return;
        }
        if (fatal) {
          reject(workerErr(fatal + (stderr ? ' (' + stderr.slice(-400) + ')' : '')));
          return;
        }
        if (!result) {
          reject(workerErr('exited before a result (code ' + String(code) +
                           (signal ? ', signal ' + String(signal) : '') + ')' +
                           (stderr ? ': ' + stderr.slice(-400) : '')));
          return;
        }
        resolve({ value: result.v, pid: result.pid || timings.pid, timings: timings });
      }

      timer = setTimeout(function () {
        if (done) return;
        timedOut = true;
        try { child.kill('SIGTERM'); } catch (eT) { /* already gone */ }
        setTimeout(function () {
          if (done) return;
          try { child.kill('SIGKILL'); } catch (eK2) { /* already gone */ }
        }, 350);
      }, timeoutMs);

      try {
        child.stdin.write(JSON.stringify(launch) + '\n');
      } catch (eW) {
        try { child.kill('SIGKILL'); } catch (eK3) { /* already gone */ }
        done = true;
        if (timer) clearTimeout(timer);
        reject(workerErr('cannot write the launch frame: ' + String((eW && eW.message) || eW),
                         'E_AGENT_WORKER_SPAWN'));
      }
    });
  }

  async function runManyOnWorker(items, opts) {
    /* A single run is a one-shot, not the burst this worker exists for. */
    if (items.length < 2 || !workerWanted()) return null;
    if (opts.onApproval || opts._orch || opts._cancelState || opts._treeUsage || opts.signal) {
      return null;
    }
    var defs = [];
    var wireItems = [];
    var seen = {};
    for (var i = 0; i < items.length; i++) {
      var it = items[i] || {};
      var d = REGISTRY[String(it.agent || '')];
      if (!d) return null;
      if (!collectPortable(d, defs, seen)) return null;
      var po = portableOpts(it.opts || {});
      if (po === null) return null;
      wireItems.push({
        agent: d.name,
        task: String(it.task == null ? '' : it.task),
        opts: po,
        warmKey: warmKeyOf(po),
      });
    }
    try {
      var wr = await workerSpawn({
        t: 'launch', proto: WORKER_PROTO, mode: 'runMany',
        defs: defs, items: wireItems,
        concurrency: Math.max(1, (opts.concurrency | 0) || 4),
      }, function (ev, idx) {
        var orig = items[idx] && items[idx].opts && items[idx].opts.onStep;
        if (typeof orig === 'function') {
          try { orig(ev); } catch (e) { /* an observer throwing never fails the run */ }
        }
      });
      if (!Array.isArray(wr.value) || wr.value.length !== items.length) {
        throw workerErr('returned ' + (Array.isArray(wr.value) ? wr.value.length : typeof wr.value) +
                        ' results for ' + items.length + ' items', 'E_AGENT_WORKER_PROTOCOL');
      }
      try { if (typeof __sofuu_gc === 'function') __sofuu_gc(); }
      catch (eGc) { /* a host without GC still runs; the bound is a courtesy. */ }
      return wr.value;
    } catch (e) {
      /* A synchronous spawn refusal means nothing executed; the caller can
       * still run the batch in-process. Once a child started, re-running
       * would duplicate side effects, so the batch reports its failure. */
      if (e && e.code === 'E_AGENT_WORKER_SPAWN') return null;
      var msg = String((e && e.message) || e);
      var failed = [];
      for (var j = 0; j < items.length; j++) {
        failed.push({
          runId: '', name: String((items[j] && items[j].agent) || ''), answer: '',
          steps: 0, subRuns: [],
          usage: { promptTokens: 0, completionTokens: 0, cacheReadTokens: 0,
                   cacheWriteTokens: 0, llmCalls: 0, toolCalls: 0 },
          trace: [], stopped: 'error', error: msg,
        });
      }
      try { if (typeof __sofuu_gc === 'function') __sofuu_gc(); }
      catch (eGc2) { /* same courtesy as the success path */ }
      return failed;
    }
  }

  async function runEvalOnWorker(args, code) {
    if (!workerWanted()) return null;
    if (String(code || '').length < WORKER_EVAL_MIN_CHARS) return null;
    if (args && (args.session_id || args.persist === true || args.reset === true)) return null;
    var wire = { code: code };
    if (args && typeof args.timeout_ms === 'number') wire.timeout_ms = args.timeout_ms;
    if (args && typeof args.fuel_limit === 'number') wire.fuel_limit = args.fuel_limit;
    try {
      var wr = await workerSpawn({ t: 'launch', proto: WORKER_PROTO, mode: 'eval', args: wire }, null);
      return String(wr.value);
    } catch (e) {
      if (e && e.code === 'E_AGENT_WORKER_SPAWN') return null;
      throw e;
    }
  }

  var AGENT_WORKER = {
    proto: WORKER_PROTO,
    evalMinChars: WORKER_EVAL_MIN_CHARS,
    exe: workerExe,
    wanted: workerWanted,
    runMany: runManyOnWorker,
    runEval: runEvalOnWorker,
    last: null,
    /* Read-only diagnostics the lifecycle gate uses to prove capture and
     * fail-closed storage; never a second write path. */
    warmContext: function (key, agent) { return loadAgentWarm(key, agent); },
    warmStats: function () {
      try {
        if (typeof sofuu !== 'undefined' && sofuu.continuity &&
            typeof sofuu.continuity.stats === 'function') {
          return JSON.parse(String(sofuu.continuity.stats()));
        }
      } catch (eStats) { /* fall through to the in-memory count */ }
      var n = 0;
      for (var k in AGENT_WARM_MEM) {
        if (Object.prototype.hasOwnProperty.call(AGENT_WARM_MEM, k)) n++;
      }
      return { ok: true, l1_entries: n, l1_bytes: 0, l2_entries: 0, l2_bytes: 0 };
    },
  };
  /* tools.js checks this global instead of touching `sofuu.agent`, so a
   * code_eval call never forces the agent driver open just to ask whether a
   * worker exists. */
  g.__sofuu_agent_worker = AGENT_WORKER;
  if (A && typeof A === 'object') A._worker = AGENT_WORKER;

  /* ── Parallel fan-out (A2.3) ───────────────────────────────────── */

  async function runMany(items, opts) {
    opts = opts || {};
    if (!Array.isArray(items)) throw makeError('E_INVALID_ARGS', 'agent.runMany: items array required');
    /* §5.2: a thread opt-in prepares BOTH paths the same way — the bound
     * checkpoint window becomes history, and this process captures the new
     * checkpoint. Without `warmKey` nothing changes. */
    var prepared = items;
    var anyWarm = false;
    for (var wk = 0; wk < items.length; wk++) {
      if (items[wk] && items[wk].opts && warmKeyOf(items[wk].opts)) { anyWarm = true; break; }
    }
    if (anyWarm) {
      prepared = items.map(function (item) {
        if (!item || !item.opts) return item;
        var key = warmKeyOf(item.opts);
        if (!key) return item;
        var o = Object.assign({}, item.opts);
        applyWarmResume(o, String(item.agent || ''));
        if (typeof o._warmSink !== 'function') {
          o._warmSink = function (w) { storeAgentWarm(key, w); };
        }
        return { agent: item.agent, task: item.task, opts: o };
      });
    }
    var viaWorker = await runManyOnWorker(prepared, opts);
    if (viaWorker) return viaWorker;
    var conc = Math.max(1, (opts.concurrency | 0) || 4);
    var results = new Array(items.length);
    var next = 0;
    var workers = [];
    var n = Math.min(conc, items.length);
    for (var w = 0; w < n; w++) {
      workers.push((async function () {
        for (;;) {
          var i = next++;
          if (i >= prepared.length) return;
          var it = prepared[i] || {};
          await yieldCooperative();
          try {
            results[i] = await run(it.agent, it.task, it.opts || {});
          } catch (e) {
            if (e && e._sofuuApprovalPark) throw e;
            results[i] = { runId: '', name: String(it.agent || ''), answer: '',
                           steps: 0, subRuns: [], usage: { promptTokens: 0, completionTokens: 0, cacheReadTokens: 0, cacheWriteTokens: 0, llmCalls: 0, toolCalls: 0 },
                           trace: [], stopped: 'error', error: String((e && e.message) || e) };
          }
        }
      })());
    }
    await Promise.all(workers);
    /* M2: fan-outs allocate N runs' worth of streams/traces at once — one
     * full GC after the batch bounds the garbage (mapContext rides through
     * here too). The bridge is host-provided; missing = no-op. */
    try { if (typeof __sofuu_gc === 'function') __sofuu_gc(); } catch (e) { /* a host without GC still runs; the bound is a courtesy. */ }
    return results;
  }

  /* ── Map-reduce over long context (A4.3, the headliner) ────────── */

  function chunkText(text, chunkChars) {
    var overlap = 200;
    var paras = String(text).split(/\n\n+/);
    var chunks = [];
    var cur = '';
    for (var i = 0; i < paras.length; i++) {
      var p = paras[i];
      if (cur.length + p.length + 2 > chunkChars && cur.length > 0) {
        chunks.push(cur);
        cur = cur.slice(Math.max(0, cur.length - overlap));
      }
      cur = cur ? cur + '\n\n' + p : p;
      while (cur.length > chunkChars * 2) { /* one huge paragraph: hard-split */
        chunks.push(cur.slice(0, chunkChars));
        cur = cur.slice(chunkChars - overlap);
      }
    }
    if (cur.trim()) chunks.push(cur);
    return chunks;
  }

  async function mapContext(context, task, opts) {
    opts = opts || {};
    if (!opts.agent || !REGISTRY[opts.agent]) {
      throw makeError('E_INVALID_ARGS', 'agent.mapContext: opts.agent must name a defined agent');
    }
    var chunkChars = (opts.chunkChars | 0) || 16000;
    var chunks = chunkText(String(context == null ? '' : context), chunkChars);
    if (!chunks.length) throw makeError('E_INVALID_ARGS', 'agent.mapContext: empty context');
    /* Blast-radius guard (2026-10-15): the model-callable tool path hard-
     * caps the fan-out (MAP_CONTEXT_MAX_CHUNKS); the host API was
     * unbounded — a multi-MB string queued thousands of full agent runs.
     * 256 covers any real document at default chunking (~4 MB); an
     * explicit opts.maxChunks lifts it for genuinely huge jobs. */
    var mCap = (opts.maxChunks | 0) > 0 ? (opts.maxChunks | 0) : 256;
    if (chunks.length > mCap) {
      throw makeError('E_CONTEXT_CAP', 'agent.mapContext: ' + chunks.length + ' chunks exceeds the ' + mCap +
        '-chunk fan-out cap — raise chunkChars (currently ' + chunkChars + ') or pass opts.maxChunks');
    }
    /* Orchestration threading (PLAN-DELEGATE-AWARENESS Move 3): when the
     * caller supplies _orch (the model-callable map_context tool path),
     * every chunk run and the reduce run execute as CHILDREN of that run
     * — shared tree accounting, depth+1, cycle-guarded chain, split
     * budgets. Host callers omit it and get the classic fresh depth-0
     * runs with independent budgets (byte-identical to the old shape). */
    var orch = opts._orch || null;
    function orchOpts(extra) {
      if (!orch) return extra;
      return Object.assign({ depth: orch.depth, chain: orch.chain, _treeUsage: orch.tree,
                             /* cancel threading: a parent cancel must mark
                              * every chunk + reduce run (same state object
                              * as execDelegate's children). */
                             _cancelState: orch.cancelState,
                             onStep: orch.onStep, onApproval: orch.onApproval,
                             toolTimeoutMs: orch.toolTimeoutMs,
                             budget: orch.budget }, extra);
    }
    var items = chunks.map(function (c, i) {
      return { agent: opts.agent, task: String(task), opts: orchOpts({ context: '[chunk ' + (i + 1) + '/' + chunks.length + ']\n' + c }) };
    });
    var sub = await runMany(items, { concurrency: opts.concurrency || 4 });
    var parts = [];
    for (var i = 0; i < sub.length; i++) {
      parts.push('## chunk ' + (i + 1) + ' of ' + sub.length + '\n' + (sub[i].answer || '(no answer)'));
    }
    var reduceTarget = opts.reduceAgent || opts.agent;
    await yieldCooperative();
    var merged = await run(reduceTarget,
      String(task) + '\n\nMerge these partial findings into one final answer. Keep the facts, drop duplicates:\n\n' + parts.join('\n\n'),
      orchOpts({ context: '' }));
    merged.subRuns = sub.concat(merged.subRuns || []);
    return merged;
  }

  /* ── Cancellation (A5.2) ───────────────────────────────────────── */

  function cancel(id) {
    var runId = SIGNALS[id] || id;
    var st = ACTIVE[runId];
    if (!st) return false;
    st.cancelled = true;
    for (var i = 0; i < st.aborts.length; i++) {
      try { st.aborts[i](); } catch (e) { /* one abort handler throwing must not stop the others. */ }
    }
    return true;
  }

  /* ── Registry / config dir (A8) ────────────────────────────────── */

  function list() {
    return Object.keys(REGISTRY).sort().map(function (name) {
      var d = REGISTRY[name];
      return {
        name: name,
        system: clip(d.system, 80),
        when: clip(d.when || '', 80),
        provider: d.provider, model: d.model,
        memory: d.memory,
        tools: d.inlineTools.length + d.webTools.length + d.codeTools.length + (d.pluginTools ? d.pluginTools.length : 0) + (d.memoryTools ? d.memoryTools.length : 0) + (d.systemTools ? d.systemTools.length : 0),
        mcpServers: d.mcpSets.length,
        agents: d.agents.slice(),
        runs24h: (RUN_COUNTS[name] && RUN_COUNTS[name].n) || 0,
      };
    });
  }

  /* Load ~/.sofuu/agents/*.js (or an explicit dir). Each file is a plain
   * script that calls sofuu.agent.define({...}) - evaluated in global
   * scope with the runtime's own eval, i.e. trusted like any user script
   * (documented trust model). A script's first load also writes a
   * hash-keyed .bc snapshot next to it (sofuu.aotEval) so later loads
   * skip parse+compile. Invalid files are listed, never fatal. */
  async function loadDir(dir) {
    var out = { loaded: [], broken: [], aotHits: 0, compiled: 0, declarative: 0 };
    dir = dir || (sofuuDir() + '/agents');
    if (!sofuu.fs || !sofuu.fs.readdir) return out;
    /* The agents folder is sofuu's to provide: create it on load so the user
     * only ever drops .js files in. Best-effort - a read-only home falls
     * through to the readdir below and yields an empty registry. */
    if (sofuu.fs.mkdir) {
      try { await sofuu.fs.mkdir(dir, { recursive: true }); } catch (e) { /* read-only home: the readdir below returns an empty registry. */ }
    }
    var names;
    try { names = await sofuu.fs.readdir(dir); } catch (e) { return out; }
    var files = names.filter(function (f) { return /\.js$/.test(String(f)); }).sort();
    for (var i = 0; i < files.length; i++) {
      var before = Object.keys(REGISTRY).slice();
      var jsPath = dir + '/' + files[i];
      try {
        var src = await sofuu.fs.readFile(jsPath);
        if (typeof src !== 'string') src = String(src);
        /* AOT (Phase 6): the script is compiled once into a .bc snapshot
         * beside it, keyed by a hash of its source, so later starts skip
         * parse+compile. Every unhappy path (no host binding, stale or
         * corrupt snapshot, compile error) falls back to the source eval
         * below - a speed layer, never a dependency. A bytecode run that
         * THREW is reported as-is instead of re-running the script, so a
         * side effect can never happen twice. */
        var aot = null;
        try {
          aot = typeof sofuu.aotEval === 'function'
            ? sofuu.aotEval(jsPath, jsPath.replace(/\.js$/, '.bc'))
            : null;
        } catch (eAot) { aot = null; }
        var aotStatus = aot && aot.status;
        if (aotStatus === 'hit') out.aotHits++;
        else if (aotStatus === 'compiled') out.compiled++;
        else if (aotStatus === 'threw') {
          throw makeError('E_BYTECODE_ERROR', aot.error || 'bytecode run threw');
        } else {
          (0, eval)(src); /* indirect eval -> global scope */
        }
        var after = Object.keys(REGISTRY);
        for (var k = 0; k < after.length; k++) {
          if (before.indexOf(after[k]) < 0) out.loaded.push(after[k]);
        }
      } catch (e) {
        out.broken.push({ file: files[i], error: clip(String((e && e.message) || e), 200) });
      }
    }
    /* AGP-011: declarative definitions (<name>.agent.json) load as first-class
     * agents; an explicit .js source for the same name wins when both exist. */
    var jfiles = names.filter(function (f) { return /\.agent\.json$/.test(String(f)); }).sort();
    for (var j = 0; j < jfiles.length; j++) {
      try {
        var jraw = await sofuu.fs.readFile(dir + '/' + jfiles[j]);
        var jdoc = JSON.parse(String(jraw));
        if (!jdoc || typeof jdoc !== 'object' || jdoc.schema !== 1 || !jdoc.name) {
          throw makeError('E_AGENT_INVALID', 'declarative agent document needs schema:1 and name');
        }
        var jn = String(jdoc.name);
        if (REGISTRY[jn]) continue;
        var def0 = {};
        for (var jk in jdoc) {
          if (Object.prototype.hasOwnProperty.call(jdoc, jk) && jk !== 'schema') def0[jk] = jdoc[jk];
        }
        define(def0, {});
        out.loaded.push(jn);
        out.declarative++;
      } catch (eJson) {
        out.broken.push({ file: jfiles[j], error: clip(String((eJson && eJson.message) || eJson), 200) });
      }
    }
    return out;
  }

  /* ── Observability (A9) ────────────────────────────────────────── */

  function renderTrace(result, indent) {
    indent = indent || '';
    var lines = [];
    var r = result;
    lines.push(indent + r.name + ' · ' + (r.steps || 0) + ' steps · ' +
      ((r.usage && r.usage.llmCalls) || 0) + ' llm · ' +
      ((r.usage && r.usage.toolCalls) || 0) + ' tools · ' +
      (((r.usage && r.usage.promptTokens) || 0) + '→' + ((r.usage && r.usage.completionTokens) || 0)) + ' tk' +
      (r.stopped ? ' · stopped: ' + r.stopped : ''));
    var tr = r.trace || [];
    for (var i = 0; i < tr.length; i++) {
      var e = tr[i];
      var p = e.payload;
      var line = indent + '  · ' + e.kind + ' +' + e.t + 'ms';
      if (p && typeof p === 'object') {
        if (p.name) line += ' ' + p.name;
        if (p.agent) line += ' → ' + p.agent;
        if (p.task) line += ' (' + clip(p.task, 60) + ')';
        if (p.answer) line += ' ' + clip(p.answer, 60);
        if (p.error) line += ' ! ' + clip(p.error, 80);
      } else if (p !== undefined) {
        line += ' ' + clip(p, 80);
      }
      lines.push(line);
    }
    var subs = r.subRuns || [];
    for (var s = 0; s < subs.length; s++) {
      lines.push(indent + '  └ sub-run:');
      lines.push(renderTrace(subs[s], indent + '    '));
    }
    return lines.join('\n');
  }

  /* One JSON line per run to ~/.sofuu/logs/agent_runs.jsonl (5MB rotate).
   * Silent failure — logging must never break a run. */
  async function logRun(res, task, wall) {
    try {
      var dir = sofuuDir() + '/logs';
      try { await sofuu.fs.mkdir(dir); } catch (e2) { /* already exists, which is the common case. */ }
      var path = dir + '/agent_runs.jsonl';
      try {
        var prev = await sofuu.fs.readFile(path);
        if (prev && prev.length > 5 * 1024 * 1024) {
          await sofuu.fs.writeFile(path + '.1', prev);
          await sofuu.fs.writeFile(path, '');
        }
      } catch (e) { /* rotation is best effort: an unreadable or oversized log
         still gets appended to, which is better than dropping the record. */ }
      var line = JSON.stringify({
        t: Date.now(), runId: res.runId, name: res.name,
        task: redactLogText(clip(task, 500)),
        answer: redactLogText(clip(res.answer, 500)),
        steps: res.steps, stopped: res.stopped,
        usage: res.usage, subRuns: (res.subRuns || []).length,
        /* transcript is deliberately absent: run logs are a usage ledger,
         * not a context store — persisted transcripts live in the drivers'
         * history + session archives. */
      });
      await sofuu.fs.appendFile(path, line + '\n');
    } catch (e) { /* see the contract above: logging never breaks a run, so the
       outer guard is deliberate silence, not a forgotten handler. */ }
  }

  /* ── Focused Agent Interaction TUI ─────────────────────────────── */
  function createTUI(opts) {
    opts = opts || {};
    var isTTY = (typeof process !== 'undefined' && process.stdout && process.stdout.isTTY) || false;
    var useColor = opts.color !== undefined ? !!opts.color : isTTY;
    var isJson = !!opts.json;
    var quiet = !!opts.quiet;

    var c = useColor ? {
      reset: '\x1b[0m',
      bold: '\x1b[1m',
      dim: '\x1b[2m',
      cyan: '\x1b[36m',
      green: '\x1b[32m',
      yellow: '\x1b[33m',
      magenta: '\x1b[35m',
      blue: '\x1b[34m',
      red: '\x1b[31m',
      gray: '\x1b[90m',
    } : {
      reset: '', bold: '', dim: '', cyan: '', green: '', yellow: '',
      magenta: '', blue: '', red: '', gray: '',
    };

    function formatToolArgs(raw) {
      if (!raw) return '';
      if (typeof raw === 'string') {
        try { raw = JSON.parse(raw); } catch (e) { return clip(raw, 40); }
      }
      if (typeof raw !== 'object' || raw === null) return clip(String(raw), 40);
      var parts = [];
      for (var k in raw) {
        if (!Object.prototype.hasOwnProperty.call(raw, k)) continue;
        var v = raw[k];
        if (typeof v === 'string') {
          parts.push(k + '="' + clip(v.replace(/\n/g, ' '), 30) + '"');
        } else if (typeof v === 'number' || typeof v === 'boolean') {
          parts.push(k + '=' + v);
        } else {
          parts.push(k + '={...}');
        }
      }
      return parts.join(' ');
    }

    var inThinking = false;
    var hasStdoutWrite = typeof process !== 'undefined' && process.stdout && typeof process.stdout.write === 'function';

    function endThinking() {
      if (!inThinking) return;
      inThinking = false;
      if (hasStdoutWrite) {
        process.stdout.write(c.reset + '\n');
      }
    }

    function onStep(e) {
      if (!e || quiet) return;
      if (isJson) {
        try {
          console.error(JSON.stringify(e));
        } catch (eJ) { /* stream error; ignore */ }
        return;
      }

      var kind = e.kind;
      var p = e.payload || {};

      if (kind !== 'think' && kind !== 'thought') {
        endThinking();
      }

      switch (kind) {
        case 'start':
          console.log(c.bold + c.cyan + '⚡ Starting task:' + c.reset + ' ' + (p.task || ''));
          break;
        case 'plan':
          if (p.step || p.plan) {
            console.log(c.blue + '📋 Plan:' + c.reset + ' ' + (p.step || p.plan));
          }
          break;
        case 'think':
        case 'thought':
          if (p.text) {
            var chunk = String(p.text);
            if (hasStdoutWrite) {
              if (!inThinking) {
                process.stdout.write(c.dim + '💭 Thinking:\n  ');
                inThinking = true;
              }
              process.stdout.write(c.dim + chunk.replace(/\r?\n/g, '\n  ') + c.reset);
            } else {
              console.log(c.dim + '💭 ' + clip(chunk.trim().replace(/\n/g, ' '), 120) + c.reset);
            }
          }
          break;
        case 'tool':
          var name = p.name || 'tool';
          var argsStr = formatToolArgs(p.args);
          console.log(c.yellow + '⚙ [tool: ' + name + (argsStr ? ' ' + argsStr : '') + ']' + c.reset);
          break;
        case 'tool_result':
          var tName = p.name || 'tool';
          var isErr = !!p.error;
          var dur = p.duration ? ' (' + p.duration + 'ms)' : '';
          if (isErr) {
            console.log('  ' + c.red + '└─▶ ✗ ' + tName + ' failed: ' + clip(p.error, 80) + dur + c.reset);
          } else {
            var resStr = '';
            if (typeof p.result === 'string') {
              var lines = p.result.split('\n').length;
              resStr = lines > 1 ? lines + ' lines' : clip(p.result, 50);
            } else if (p.result != null) {
              resStr = clip(JSON.stringify(p.result), 50);
            }
            console.log('  ' + c.green + '└─▶ ✓ ' + (resStr ? resStr + dur : 'OK' + dur) + c.reset);
          }
          break;
        case 'delegate':
          console.log(c.magenta + '🤝 [delegate ──▶ ' + (p.agent || 'sub-agent') + ']' + c.reset);
          break;
        case 'error':
          console.log(c.bold + c.red + '❌ [error] ' + (p.error || 'unknown error') + c.reset);
          break;
      }
    }

    function onApproval(name, args, apId) {
      endThinking();
      if (!isTTY || opts.headless) {
        return false; /* Fail-closed in non-interactive/headless environments */
      }
      var argsFormatted = formatToolArgs(args);
      console.log('\n' + c.bold + c.yellow + '⚠ [HITL Approval Required]' + c.reset);
      console.log('  ' + c.bold + 'Tool:' + c.reset + '   ' + c.cyan + name + c.reset);
      if (argsFormatted) {
        console.log('  ' + c.bold + 'Args:' + c.reset + '   ' + argsFormatted);
      }
      var promptFn = (typeof globalThis !== 'undefined' && typeof globalThis.__prompt === 'function')
        ? globalThis.__prompt
        : null;
      if (!promptFn) return false;

      var reply = promptFn(c.bold + 'Allow this action? [y/N/always]: ' + c.reset);
      if (!reply) return false;
      var ans = reply.trim().toLowerCase();
      if (ans === 'y' || ans === 'yes') return true;
      if (ans === 'a' || ans === 'always') return { allow: true, always: true };
      return false;
    }

    function renderAnswer(answer) {
      endThinking();
      if (!answer || isJson) return;
      console.log('\n' + c.bold + c.green + 'Answer:' + c.reset + '\n' + answer);
    }

    function renderSummary(res) {
      endThinking();
      if (isJson || quiet || !res) return;
      var usage = res.usage || {};
      var steps = res.steps || 0;
      var tools = usage.toolCalls || 0;
      var tokens = (usage.promptTokens || 0) + (usage.completionTokens || 0);
      var stopped = res.stopped ? ' · stopped: ' + res.stopped : '';
      console.log('\n' + c.dim + '─── ' + steps + ' steps · ' + tools + ' tool calls · ' + tokens + ' tokens' + stopped + ' ───' + c.reset);
    }

    function badge(type, text) {
      if (quiet || isJson) return;
      var colorMap = {
        'AGENT': c.cyan,
        'AI': c.magenta,
        'TOOL': c.yellow,
        'POLICY': c.blue,
        'MEMORY': c.cyan,
        'STEP': c.dim,
        'VERDICT': c.bold,
        'RESULT': c.green,
        'STATUS': c.dim,
        'INFO': c.cyan,
        'WARN': c.yellow,
        'ERROR': c.red,
      };
      var col = colorMap[type] || c.bold;
      console.log(col + '[' + type + ']' + c.reset + ' ' + text);
    }

    return {
      onStep: onStep,
      onApproval: onApproval,
      renderAnswer: renderAnswer,
      renderSummary: renderSummary,
      badge: badge,
      colors: c,
    };
  }

  async function interact(target, opts) {
    opts = opts || {};
    var d = applyAgentModelDefaults(resolveDef(target), opts);
    /* When `--ui` is attached and the caller did not set an approval channel,
     * enable interactive approvals so HITL gates surface in the GPU UI bar. */
    if (opts.approveInteractive === undefined && !opts.approvalMode && !d.approvalMode &&
        typeof opts.onApproval !== 'function' &&
        typeof sofuu !== 'undefined' && sofuu.ui &&
        typeof sofuu.ui.isAttached === 'function' && sofuu.ui.isAttached()) {
      opts = Object.assign({}, opts, { approveInteractive: true });
    }
    var tui = createTUI(opts);
    var promptFn = (typeof globalThis !== 'undefined' && typeof globalThis.__prompt === 'function')
      ? globalThis.__prompt
      : null;

    var initialTask = opts.task || opts.initialTask;
    if (!initialTask && typeof sofuu !== 'undefined' && Array.isArray(sofuu.args) && sofuu.args.length > 0) {
      var valFlags = {
        '--provider': 1, '-p': 1, '--model': 1, '-m': 1, '--api-key': 1,
        '--base-url': 1, '--profile': 1, '--models-config': 1, '--config': 1,
        '-c': 1, '--arg': 1, '--edit-model': 1,
        '--channels-config': 1, '--channels': 1, '--channel': 1,
        '--channel-name': 1, '--access-token': 1, '--phone-number-id': 1,
        '--app-secret': 1, '--verify-token': 1, '--url': 1,
        '--default-recipient': 1, '--allowed-senders': 1, '--network-mode': 1,
        '--api-base': 1, '--type': 1, '--edit-channel': 1,
      };
      var positional = [];
      for (var ai = 0; ai < sofuu.args.length; ai++) {
        var arg = String(sofuu.args[ai]);
        if (arg === '--') {
          positional = positional.concat(sofuu.args.slice(ai + 1));
          break;
        }
        if (valFlags[arg]) { ai++; continue; }
        if (arg.startsWith('-')) continue;
        positional.push(arg);
      }
      if (positional.length > 0) {
        initialTask = positional.join(' ');
      }
    }

    var isTTY = (typeof process !== 'undefined' && process.stdin && process.stdin.isTTY) || false;
    if (initialTask || !isTTY || !promptFn) {
      var task = initialTask || 'Execute agent workflow';
      var res = await run(d, task, Object.assign({}, opts, {
        onStep: tui.onStep,
        onApproval: tui.onApproval,
      }));
      tui.renderAnswer(res.answer);
      tui.renderSummary(res);
      return res;
    }

    var c = tui.colors;
    console.log(c.bold + c.cyan + '╭────────────────────────────────────────────────────────────╮' + c.reset);
    var agentName = (d.name || 'anonymous');
    var padName = agentName.length > 43 ? agentName.slice(0, 40) + '...' : agentName;
    console.log(c.bold + c.cyan + '│' + c.reset + c.bold + ' 🤖 Sofuu Agent: ' + padName.padEnd(43) + c.reset + c.bold + c.cyan + '│' + c.reset);
    var toolCount = (d.tools || []).length;
    var metaLine = ' Tools: ' + toolCount + ' pack(s) · Type "exit" to quit';
    console.log(c.bold + c.cyan + '│' + c.reset + c.dim + metaLine.padEnd(60) + c.reset + c.bold + c.cyan + '│' + c.reset);
    console.log(c.bold + c.cyan + '╰────────────────────────────────────────────────────────────╯' + c.reset + '\n');

    var lastResult = null;
    var conversationHistory = [];

    while (true) {
      var input = promptFn(c.bold + c.magenta + 'Agent' + c.reset + ' ' + c.cyan + '❯' + c.reset + ' ');
      if (input === null) {
        console.log('\n' + c.dim + 'Session ended.' + c.reset);
        break;
      }
      input = input.trim();
      if (!input) continue;
      if (input === 'exit' || input === 'quit' || input === '/exit' || input === '/quit') {
        console.log(c.dim + 'Goodbye.' + c.reset);
        break;
      }

      conversationHistory.push({ role: 'user', content: input });
      var runOpts = Object.assign({}, opts, {
        resumeMessages: conversationHistory,
        onStep: tui.onStep,
        onApproval: tui.onApproval,
      });

      lastResult = await run(d, input, runOpts);
      if (lastResult && lastResult.answer) {
        conversationHistory.push({ role: 'assistant', content: lastResult.answer });
      }
      tui.renderAnswer(lastResult && lastResult.answer);
      tui.renderSummary(lastResult);
      console.log('');
    }

    return lastResult;
  }

  /* ═══════════════════════════════════════════════════════════════════
   * AGP-004 … AGP-012 — platform additions (PLAN-AGENT-PLATFORM-
   * COMPLETENESS-AND-RELIABILITY, 2026-11-30).
   *
   * Everything below is domain-neutral: no vendor names, no tool names from
   * a particular application, no defaults that assume one workload.
   * ═══════════════════════════════════════════════════════════════════ */

