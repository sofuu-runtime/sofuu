// t824_eval_suite.js — AGP-016: a model-backed evaluation suite.
//
// REAL CHECK: the harness serves the real-weight GGUF named by
// SOFUU_CONTRACT_MODEL through the in-process HTTP server and scores THREE
// real inferences with sofuu.agent.evalSuite. No scripted answer is used,
// and the checks assert the scorer's real verdicts (one pass, one honest
// failure, one INVALID) rather than the tiny model's prose quality.
//
// RESOURCE: real: real-weight GGUF over loopback HTTP; three real inferences
//
// Run: SOFUU_ALLOW_LOOPBACK=1 SOFUU_CONTRACT_MODEL=/path/to/model.gguf \
//        ./sofuu run scripts/contract/harness/t824_eval_suite.js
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
  if (R.failed) { console.error("T8.24 model-backed eval: FAILED " + R.failed + "/" + (R.passed + R.failed)); process.exit(1); }
  console.log("T8.24 model-backed eval: OK (" + R.passed + " checks)");
  process.exit(0);
}
function envTruthy(name) {
  var v = String((process.env && process.env[name]) || '').toLowerCase();
  return v === '1' || v === 'true' || v === 'yes' || v === 'on';
}

(async function () {
  var modelPath = String((process.env && process.env.SOFUU_CONTRACT_MODEL) || '');
  if (!modelPath) blocked('SOFUU_CONTRACT_MODEL is not set; no weights were loaded and nothing was scored');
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
  var modelId = 't824-eval-' + instance;
  var token = 't824-token-' + instance;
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
      version: 't824-eval',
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
        var found = listing && Array.isArray(listing.data) &&
          listing.data.some(function (m) { return m && m.id === modelId; });
        if (found) { ready = true; break; }
      }
    } catch (e) { /* the server is still loading the weights; retry until the deadline */ }
  }
  if (!ready) blocked('the model server did not identify ' + modelId + ' within 60 s');

  sofuu.agent.define({
    name: 't824-eval',
    system: 'You are terse. Answer in one short sentence.',
    tools: [],
    memory: 'off',
    rlm: 'off',
    provider: 'openai',
    model: modelId,
    api_key: token,
    base_url: base + '/v1/chat/completions',
    max_tokens: 24,
    budget: { maxSteps: 1, maxDepth: 0, maxTokens: 200000, maxWallMs: 180000 },
  });

  var task = 'Say hello in one short sentence.';
  var report = await sofuu.agent.evalSuite([
    { id: 'word-present', task: task, expect: { regex: '\\w' } },
    { id: 'honest-miss', task: task, expect: { exact: 'T8-EVAL-NEVER-9271' } },
    { id: 'no-expectation', task: task, expect: {} },
  ], { agent: 't824-eval', model: modelId });

  ok('the report covers all three cases', report.total === 3 &&
     report.results.length === 3);
  ok('the non-empty-answer case passed on real output', report.passed === 1 &&
     report.results[0].status === 'passed');
  ok('the impossible exact match is an honest failure', report.failed === 1 &&
     report.results[1].status === 'failed');
  ok('a case without an expectation is INVALID, never passed', report.invalid === 1 &&
     report.results[2].status === 'invalid');
  ok('every case produced a real, non-empty answer',
     report.results.every(function (r) { return String(r.answer || '').length > 0; }));
  ok('the report names the model that was exercised', report.model === modelId);

  done();
})().catch(function (e) {
  console.error('T8.24 model-backed eval: FAILED — ' + String((e && e.stack) || e));
  process.exit(1);
});
