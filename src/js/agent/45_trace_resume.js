  async function getTrace(runId, opts) {
    opts = opts || {};
    var store = resolveStorage(opts);
    if (!store) {
      var p = (opts && (opts.storagePath || opts.storageFile)) ||
              (typeof process !== 'undefined' && process.env && process.env.SOFUU_STORAGE) ||
              '.sofuu/storage';
      try {
        if (typeof sofuu !== 'undefined' && sofuu.storage && typeof sofuu.storage.open === 'function') {
          store = sofuu.storage.open(p).traces;
        }
      } catch (e) { /* no trace store: the run proceeds without trace replay. */ }
    }
    if (!store) return [];
    var q = {
      filterCol: 'session_id',
      filterVal: String(runId)
    };
    if (opts.order === 'desc') q.orderDesc = true;
    if (opts.limit) q.limit = opts.limit;
    if (opts.offset) q.offset = opts.offset;
    var rows = await store.query(q);
    if (!Array.isArray(rows)) return [];
    var resTrace = [];
    var startT = rows.length > 0 ? rows[0].timestamp : 0;
    for (var i = 0; i < rows.length; i++) {
      var row = rows[i];
      var inObj = row.input;
      if (typeof inObj === 'string') {
        try { inObj = JSON.parse(inObj); } catch (e) { /* a string input that is not JSON is kept verbatim. */ }
      }
      var kind = (inObj && inObj.kind) || row.tool_name || 'step';
      var payload = (inObj && inObj.payload !== undefined) ? inObj.payload : (inObj || null);
      resTrace.push({
        t: Math.max(0, row.timestamp - startT),
        kind: kind,
        payload: payload,
        step: row.step_index
      });
    }
    return resTrace;
  }

  /* P4: the effective R7 document, canonicalised for equality checks. Null
   * means "no policy surface", which is itself a snapshot value. */
  function policySnapshot() {
    try {
      if (typeof sofuu === 'undefined' || !sofuu.policy || typeof sofuu.policy.get !== 'function') return null;
      var raw = sofuu.policy.get();
      if (raw === undefined || raw === null) return null;
      var obj = (typeof raw === 'string') ? JSON.parse(raw) : raw;
      return JSON.stringify(obj);
    } catch (e) { return null; }
  }

  /* P4 resolution path. The token check is constant time, expiry is checked
   * before the single-use consume, and the originating policy document must
   * still match — a resume can never widen R7. */
  async function resumeParkedApproval(cp, runId, opts) {
    if (!cp || cp.schema !== 'sofuu-approval@1' || cp.status !== 'awaiting_approval' ||
        String(cp.runId || '') !== String(runId)) {
      throw makeError('E_APPROVAL_TOKEN_INVALID',
        'resume: no usable async approval checkpoint for run ' + runId);
    }
    var token = opts.approvalToken;
    if (!token) {
      throw makeError('E_APPROVAL_TOKEN_INVALID',
        'resume: approvalToken is required for an async approval');
    }
    if (opts.approvalId !== undefined && opts.approvalId !== null &&
        String(opts.approvalId) !== String(cp.approvalId)) {
      throw makeError('E_APPROVAL_TOKEN_INVALID',
        'resume: approvalId does not match the parked checkpoint');
    }
    if (!approvalTokenEq(token, cp.approvalToken)) {
      throw makeError('E_APPROVAL_TOKEN_INVALID',
        'resume: approvalToken is invalid for run ' + runId);
    }
    if (!Number.isFinite(Number(cp.expiresAt)) || Date.now() > Number(cp.expiresAt)) {
      throw makeError('E_APPROVAL_EXPIRED',
        'resume: the approval for run ' + runId + ' expired at ' +
        new Date(Number(cp.expiresAt) || 0).toISOString());
    }
    var decision = String(opts.decision || '').toLowerCase();
    if (!decision && opts.allow === true) decision = 'allow';
    if (!decision && opts.allow === false) decision = 'deny';
    if (decision !== 'allow' && decision !== 'deny') {
      throw makeError('E_INVALID_ARGS', 'resume: decision must be \'allow\' or \'deny\'');
    }
    /* R7 drift check BEFORE consuming: a policy that no longer matches the
     * originating run either narrows (safe but different) or widens (the
     * thing the plan forbids). Refuse to guess; start a new run instead. */
    var snap = policySnapshot();
    if (cp.policySnapshot !== undefined && cp.policySnapshot !== snap) {
      throw makeError('E_DENIED',
        'resume: policy changed since the approval was parked; refusing to resume under a different R7 document');
    }
    /* Single-use: a consumed token cannot be replayed, even if the resumed
     * run then fails. The checkpoint payload is already in memory. */
    if (!approvalMetadata('approval_consume', approvalKey(runId), cp, opts)) {
      throw makeError('E_APPROVAL_TOKEN_INVALID', 'approval was consumed, expired, or replaced');
    }

    var profile = stricterProfile(cp.permissionProfile, PERMISSION_PROFILE);
    /* An explicit resume profile is only ever allowed to narrow further;
     * it cannot lift the snapshot taken when the run parked. */
    if (opts.permissionProfile) profile = stricterProfile(profile, opts.permissionProfile);
    var ropts = Object.assign({}, opts, {
      resumeRunId: String(runId),
      resumeFrom: {
        step: cp.step, messages: cp.messages, task: cp.task,
        model: cp.model, provider: cp.provider, tokens: cp.tokens
      },
      resumeBaseMessages: cp.baseMessages,
      _resumeApproval: {
        decision: decision,
        pending: cp.pending,
        approvalId: cp.approvalId
      },
      _approvedToolCallId: decision === 'allow' ? String(cp.pending && cp.pending.id || '') : '',
      approvalMode: 'async',
      permissionProfile: profile
    });
    if (cp.budget && typeof cp.budget === 'object') ropts.budget = cp.budget;
    delete ropts.approvalId;
    delete ropts.approvalToken;
    delete ropts.decision;
    return run(cp.agentName, cp.task, ropts);
  }

  /* Phase 4: State reconstruction & execution replay */
  async function resume(runId, opts) {
    opts = opts || {};
    var parked = loadApprovalCheckpoint(runId, opts);
    if (parked) return resumeParkedApproval(parked, runId, opts);
    var trace = await getTrace(runId, opts);
    if (!trace || trace.length === 0) {
      throw makeError('E_TRACE_NOT_FOUND', 'No trace found for run: ' + runId);
    }
    var startEv = trace.find(function (e) { return e.kind === 'start'; });
    var startPayload = (startEv && startEv.payload) || {};
    var agentName = opts.agent || startPayload.agentName || startPayload.name;
    var task = (opts.task !== undefined) ? opts.task : (startPayload.fullTask || startPayload.task);
    if (!agentName) {
      throw makeError('E_TRACE_INVALID', 'Trace missing agentName for run: ' + runId);
    }

    var isDone = trace.some(function (e) { return e.kind === 'answer' || e.kind === 'done'; });
    if (isDone && !opts.force) {
      var ansEv = trace.slice().reverse().find(function (e) { return e.kind === 'answer' || e.kind === 'done'; });
      var ansText = (ansEv && ansEv.payload && (ansEv.payload.answer || ansEv.payload.text)) || '';
      return {
        runId: runId,
        name: agentName,
        answer: ansText,
        trace: trace,
        resumed: false,
        completed: true
      };
    }

    // Reconstruct loopMsgs from prior completed tool rounds
    var reconstructedTranscript = [];
    var maxStep = 0;
    var toolCallsPending = [];
    for (var i = 0; i < trace.length; i++) {
      var ev = trace[i];
      if (typeof ev.step === 'number' && ev.step > maxStep) maxStep = ev.step;
      if (ev.kind === 'tool' && ev.payload) {
        var callId = 'call_' + runId + '_' + (ev.step || 0) + '_' + (ev.payload.name || 'tool');
        var args = ev.payload.args;
        if (typeof args === 'string') {
          try { args = JSON.parse(args); } catch (e) { /* a string that is not JSON is passed through as the raw argument. */ }
        }
        toolCallsPending.push({
          id: callId,
          name: ev.payload.name,
          args: args || {}
        });
      } else if (ev.kind === 'tool_result' && ev.payload) {
        var tName = ev.payload.name;
        var pending = toolCallsPending.shift() || {
          id: 'call_' + runId + '_' + (ev.step || 0) + '_' + tName,
          name: tName,
          args: {}
        };
        reconstructedTranscript.push({
          role: 'assistant',
          content: null,
          tool_calls: [{
            id: pending.id,
            type: 'function',
            function: {
              name: pending.name,
              arguments: JSON.stringify(pending.args)
            }
          }]
        });
        reconstructedTranscript.push({
          role: 'tool',
          tool_call_id: pending.id,
          content: String(ev.payload.result == null ? (ev.payload.error || '') : ev.payload.result)
        });
      }
    }
    while (toolCallsPending.length > 0) {
      var rem = toolCallsPending.shift();
      reconstructedTranscript.push({
        role: 'assistant',
        content: null,
        tool_calls: [{
          id: rem.id,
          type: 'function',
          function: { name: rem.name, arguments: JSON.stringify(rem.args) }
        }]
      });
      reconstructedTranscript.push({
        role: 'tool',
        tool_call_id: rem.id,
        content: ''
      });
    }

    var resumeOpts = Object.assign({}, opts, {
      resumeRunId: runId,
      resumeTranscript: reconstructedTranscript,
      resumeSteps: maxStep + 1
    });

    return run(agentName, task, resumeOpts);
  }

  /* Wrap a promise so a cancel() between awaits rejects promptly (the
   * underlying provider call still lands in the void; usage from it is
   * simply not counted — the run is dead anyway). */
  function withCancelGuard(state, p) {
    if (state.cancelled) return Promise.reject(new Error('cancelled'));
    return new Promise(function (resolve, reject) {
      var settled = false;
      function stop() {
        var idx = state.aborts.indexOf(onCancel);
        if (idx >= 0) state.aborts.splice(idx, 1);
      }
      function onCancel() {
        if (settled) return;
        settled = true;
        stop();
        reject(new Error('cancelled'));
      }
      state.aborts.push(onCancel);
      p.then(function (v) {
        if (settled) return;
        settled = true;
        stop();
        resolve(v);
      }, function (e) {
        if (settled) return;
        settled = true;
        stop();
        reject(e);
      });
    });
  }

