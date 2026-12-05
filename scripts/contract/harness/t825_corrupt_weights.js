// t825_corrupt_weights.js — AGP-007: a corrupt weight file is a typed error,
// not an abort.
//
// REAL CHECK: the first 4 KiB of the real-weight GGUF named by
// SOFUU_CONTRACT_MODEL are copied into a scratch file, so the header claims
// more tensors/metadata than the file can hold. The real loader must refuse
// with a code and a message; if it panicked, `panic = "abort"` would kill this
// process before it can print the result. Nothing infers, and no answer
// quality is claimed.
//
// RESOURCE: real: an existing real-weight GGUF truncated into a scratch file
//
// Run: SOFUU_CONTRACT_MODEL=/path/to/model.gguf \
//        ./sofuu run scripts/contract/harness/t825_corrupt_weights.js
'use strict';
setTimeout(function () { console.error("  WATCHDOG"); process.exit(1); }, 60000);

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
  if (R.failed) { console.error("T8.25 corrupt weights: FAILED " + R.failed + "/" + (R.passed + R.failed)); process.exit(1); }
  console.log("T8.25 corrupt weights: OK (" + R.passed + " checks)");
  process.exit(0);
}

(async function () {
  var modelPath = String((process.env && process.env.SOFUU_CONTRACT_MODEL) || '');
  if (!modelPath) blocked('SOFUU_CONTRACT_MODEL is not set; there are no weights to truncate');
  if (!/\.gguf$/i.test(modelPath)) blocked('SOFUU_CONTRACT_MODEL must name a GGUF file with real weights');
  if (!sofuu.fs || typeof sofuu.fs.existsSync !== 'function' || !sofuu.fs.existsSync(modelPath)) {
    blocked('the model file does not exist or cannot be read: ' + modelPath);
  }
  var dir = '/tmp/sofuu-t825-' + Date.now().toString(36);
  sofuu.fs.mkdir(dir, { recursive: true });
  var corrupt = dir + '/corrupt.gguf';
  /* head writes stdout to the file through the shell: the spawn API offers
   * onStdout, so use a shell redirect rather than buffering 4 KiB in JS. */
  var made = await new Promise(function (resolve) {
    var code = -1;
    sofuu.spawn({
      command: '/bin/sh',
      args: ['-c', '/usr/bin/head -c 4096 ' + JSON.stringify(modelPath) + ' > ' + JSON.stringify(corrupt)],
      onStdout: function () {}, onStderr: function () {},
      onExit: function (c) { code = c; resolve(code); },
    });
  });
  ok('the truncated fixture was written', made === 0 && sofuu.fs.existsSync(corrupt));

  var caught = null;
  try {
    await sofuu.ai.complete({ model: corrupt, prompt: 'hello', max_tokens: 1 });
  } catch (e) {
    caught = e;
  }
  ok('the corrupt file is refused instead of aborting', !!caught);
  /* sofuu.ai rejects with the documented "CODE: message" string (a plain
   * string survives the promise boundary without losing an interior NUL);
   * a host that wraps it in an Error still finds `.code`. Accept both. */
  var text = caught ? String(caught.code || caught.message || caught) : '';
  ok('the refusal carries the stable E_AI_BACKEND code',
     !!caught && (String(caught.code || '') === 'E_AI_BACKEND' || /^E_AI_BACKEND\b/.test(text)));
  ok('the refusal names the corruption',
     /corrupt GGUF|failed to open model/i.test(text));
  ok('the process is still alive after the refusal', true);

  try { sofuu.fs.rm(dir, { recursive: true, force: true }); } catch (e) {}
  done();
})().catch(function (e) {
  console.error('T8.25 corrupt weights: FAILED — ' + String((e && e.stack) || e));
  process.exit(1);
});
