// t88_agent_backpressure.js — AGP-005/T8.8: the live-event sink under a real
// run and a stalled consumer.
//
// REAL CHECK: a real-weight GGUF (SOFUU_CONTRACT_MODEL) is served by the
// in-process HTTP server and one real agent turn runs while a fleet listener
// refuses every event. The burst that follows is SYNTHETIC (10,000 events
// through the same bounded sink) — it exercises the queue, not the model.
// No answer quality is claimed.
//
// RESOURCE: real: real-weight GGUF over loopback HTTP plus a 10,000-event sink burst
//
// Run: SOFUU_ALLOW_LOOPBACK=1 SOFUU_CONTRACT_MODEL=/path/to/model.gguf \
//        ./sofuu run scripts/contract/harness/t88_agent_backpressure.js
'use strict';
setTimeout(function () { console.error("  WATCHDOG"); process.exit(1); }, 240000);

var R = { passed: 0, failed: 0 };
function ok(label, cond) {
  if (cond) { console.log("  PASS " + label); R.passed++; }
  else { console.error("  FAIL " + label); R.failed++; }
}
function blocked(message) {
  console.log("BLOCKED: " + message);
  process.exit(2);
}
function done() {
  if (R.failed) { console.error("T8.8 agent backpressure: FAILED " + R.failed + "/" + (R.passed + R.failed)); process.exit(1); }
  console.log("T8.8 agent backpressure: OK (" + R.passed + " checks)");
  process.exit(0);
}
function envTruthy(name) {
  var v = String((process.env && process.env[name]) || '').toLowerCase();
  return v === '1' || v === 'true' || v === 'yes' || v === 'on';
}

(async function () {
  var A = sofuu.agent;
  var modelPath = String((process.env && process.env.SOFUU_CONTRACT_MODEL) || '');
  if (!modelPath) blocked('SOFUU_CONTRACT_MODEL is not set; no weights were loaded and no run happened');
  if (!/\.gguf$/i.test(modelPath)) blocked('SOFUU_CONTRACT_MODEL must name a GGUF file with real weights');
  if (!sofuu.fs || typeof sofuu.fs.existsSync !== 'function' || !sofuu.fs.existsSync(modelPath)) {
    blocked('the model file does not exist or cannot be read: ' + modelPath);
  }
  if (!sofuu.serve || typeof sofuu.serve.start !== 'function' || typeof sofuu.fetch !== 'function') {
    blocked('this build does not expose sofuu.serve.start and sofuu.fetch');
  }
  if (!envTruthy('SOFUU_ALLOW_LOOPBACK')) {
    blocked('SOFUU_ALLOW_LOOPBACK=1 is required for the loopback model client');
  }

  var instance = Math.random().toString(36).slice(2) + Date.now().toString(36);
  var modelId = 't88-backpressure-' + instance;
  var token = 't88-token-' + instance;
  var port = 20000 + Math.floor(Math.random() * 30000);
  var base = 'http://127.0.0.1:' + port;
  var auth = { authorization: 'Bearer ' + token };

  try {
    sofuu.serve.start({
      modelPath: modelPath,
      models: [{ id: modelId, path: modelPath }],
      token: token,
      host: '127.0.0.1',
      port: port,
      version: 't88-backpressure',
      brainPath: '',
    });
  } catch (e) {
    blocked('the in-process model server did not start: ' + String((e && e.message) || e));
  }

  var ready = false;
  var deadline = Date.now() + 60000;
  while (Date.now() < deadline) {
    await new Promise(function (r) { setTimeout(r, 100); });
    try {
      var probe = await sofuu.fetch(base + '/v1/models', { headers: auth, timeoutMs: 2000, maxBodyBytes: 65536 });
      if (probe.status === 200) {
        var listing = await probe.json();
        if (listing && Array.isArray(listing.data) &&
            listing.data.some(function (m) { return m && m.id === modelId; })) { ready = true; break; }
      }
    } catch (e) { /* still loading weights */ }
  }
  if (!ready) blocked('the model server did not identify ' + modelId + ' within 60 s');

  A.define({
    name: 't88-backpressure',
    system: 'You answer tersely.',
    tools: [],
    memory: 'off',
    rlm: 'off',
    provider: 'openai',
    model: modelId,
    api_key: token,
    base_url: base + '/v1/chat/completions',
    max_tokens: 16,
    budget: { maxSteps: 2, maxDepth: 0, maxTokens: 200000, maxWallMs: 180000 },
  });

  /* A fleet listener that refuses every event: the queue must stay bounded
   * while the real run still completes and still records its terminal event. */
  var accept = false;
  var got = [];
  var off = A.onEvent('*', function (ev) {
    if (!accept) return false;
    got.push(String(ev.kind || ''));
    return true;
  });

  var res = await A.run('t88-backpressure', 'Say hello in one short sentence.');
  ok('the real run completed with a non-empty answer', String(res.answer || '').length > 0);
  var statsDuring = A.sinkStats('*');
  ok('the stalled fleet sink stayed within its cap', statsDuring &&
     statsDuring.queued <= statsDuring.cap + 1);
  ok('the stalled sink held events instead of delivering them',
     statsDuring.queued > 0 && got.length === 0);
  accept = true;
  A.drainEvents('*', 10000);
  ok('the terminal run_complete event survived the stall',
     got.indexOf('run_complete') >= 0 || got.indexOf('halt') >= 0);

  /* Deterministic burst: 10,000 non-priority events through the same sink
   * while the consumer is stalled again. */
  accept = false;
  got = [];
  var before = A.sinkStats('*');
  for (var i = 0; i < 10000; i++) A._sinkEmit('*', 'turn_start', { i: i });
  var after = A.sinkStats('*');
  ok('10,000 emits were accounted for', after.emitted - before.emitted >= 10000);
  ok('the queue never grew past the cap', after.queued <= after.cap);
  ok('the overflow is visible as full/dropped counters',
     after.full - before.full >= 9000 && after.dropped - before.dropped >= 9000);
  A._sinkEmit('*', 'run_complete', { ok: true });
  accept = true;
  A.drainEvents('*', 10000);
  ok('a terminal event replaces a dropped low-priority event even when full',
     got.length > 0 && got[got.length - 1] === 'run_complete');

  off();
  done();
})().catch(function (e) {
  console.error('T8.8 agent backpressure: FAILED — ' + String((e && e.stack) || e));
  process.exit(1);
});
