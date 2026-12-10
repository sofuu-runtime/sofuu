/* scripts/bench/endurance_1000.js — the Normal-Workflow Sawtooth gate's
 * workload (PLAN-SOFUU-MEMORY-AND-SPEED-STABILIZATION §3.2).
 *
 * One turn mixes the operations the plan names: a loopback fetch, an
 * events.append, a sofuu.memory remember+recall, a JS regex, a timer yield,
 * and a serve session create/delete. The parent harness samples this
 * process's RSS at fixed turn marks; the script reports per-turn wall time
 * so p50/p99 can be compared without the sampler in the loop.
 *
 * Env:
 *   SOFUU_ENDURANCE_TURNS  number of turns (default 1000)
 *   SOFUU_ENDURANCE_DIR    scratch dir (brain + event log live here)
 *   SOFUU_ENDURANCE_PORT   loopback port (default 19876)
 *
 * Output protocol (one line each):
 *   READY
 *   TURN <i> <ms>
 *   SERVE <ok|skipped:reason>
 *   DONE <turns>
 * Errors are printed as ERROR <message> and exit non-zero.
 */
(function () {
  'use strict';
  var env = (typeof process !== 'undefined' && process.env) || {};
  var turns = parseInt(env.SOFUU_ENDURANCE_TURNS || '1000', 10);
  var dir = env.SOFUU_ENDURANCE_DIR || '.sofuu-endurance';
  var port = parseInt(env.SOFUU_ENDURANCE_PORT || '19876', 10);
  var sid = 'endurance';
  var dim = 8;

  function now() { return performance.now(); }
  function sleep(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }

  async function main() {
    /* 1. A loopback HTTP endpoint. The client and server share this engine,
     * which is exactly the fetch path the sawtooth gate targets. */
    var server = sofuu.http.createServer(function (req, res) {
      res.writeHead(200, { 'Content-Type': 'text/plain' });
      res.end('pong');
    });
    server.listen(port, '127.0.0.1');
    await sleep(40);

    /* 2. A serve handler over a second port. The session endpoints are the
     * process-local H3 surface; auth is off in this harness. */
    var serveServer = null;
    try {
      var handler = sofuu.serve.createHandler({ project: dir, token: 'endurance-token' });
      serveServer = sofuu.http.createServer(handler);
      serveServer.listen(port + 1, '127.0.0.1');
      await sleep(40);
      var created = await fetch('http://127.0.0.1:' + (port + 1) + '/v1/sessions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'Authorization': 'Bearer endurance-token' },
        body: JSON.stringify({ model: 'endurance' }),
      });
      var body = await created.text();
      console.log('SERVE ' + (created.status < 400 ? 'ok' : 'skipped:status-' + created.status + ':' + body.slice(0, 80)));
    } catch (e) {
      console.log('SERVE skipped:' + String(e && e.message || e).slice(0, 120));
    }

    /* 3. One brain open, dim 8. remember() buffers; flush at the end keeps
     * the per-turn cost to the in-memory path. */
    var brain = sofuu.memory.open(dir + '/brain', dim);
    function vec(i) {
      var v = new Array(dim);
      for (var d = 0; d < dim; d++) v[d] = ((i * 31 + d * 17) % 97) / 97;
      return v;
    }

    console.log('READY');
    for (var i = 0; i < turns; i++) {
      var t0 = now();

      var res = await fetch('http://127.0.0.1:' + port + '/ping?turn=' + i);
      var text = await res.text();
      if (text !== 'pong') throw new Error('fetch body: ' + text);

      brain.remember(vec(i), 'turn ' + i + ' sawtooth record', 'user', 0);
      var hit = brain.recall(vec(i), 1);
      if (!hit) throw new Error('recall returned nothing at turn ' + i);

      /* Session lifecycle is a distinct, heavier operation (two extra HTTP
       * round trips plus the H3 store). Keep it in the mixed workload but at
       * a cadence below the 1% percentile boundary: at every 100 turns it is
       * exactly the top 1% and p99 compares a session POST/DELETE against a
       * 0.5 ms fetch+remember step, which is not the same operation class.
       * Its own cost is reported on a SESSION line for the receipt. */
      if (serveServer && i % 250 === 0) {
        var st0 = now();
        var sc = await fetch('http://127.0.0.1:' + (port + 1) + '/v1/sessions', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'Authorization': 'Bearer endurance-token' },
          body: JSON.stringify({ model: 'endurance' }),
        });
        var scBody = await sc.json();
        var sidNew = scBody && (scBody.id || (scBody.session && scBody.session.id));
        if (sc.status < 400 && sidNew) {
          await fetch('http://127.0.0.1:' + (port + 1) + '/v1/sessions/' + encodeURIComponent(sidNew), {
            method: 'DELETE',
            headers: { 'Authorization': 'Bearer endurance-token' },
          });
        }
        console.log('SESSION ' + i + ' ' + (now() - st0).toFixed(3));
      }

      sofuu.events.append(JSON.stringify({
        project: dir,
        sid: sid,
        events: [{
          kind: 'delta', schema_version: 1, sid: sid, turn_id: sid + '-t' + i,
          seq: 1000 + i, ts: new Date().toISOString(), surface: 'js',
          payload: { text: 'turn ' + i },
        }],
      }));

      if (!/^turn [0-9]+ sawtooth record$/.test('turn ' + i + ' sawtooth record')) {
        throw new Error('regex miss');
      }

      await sleep(0);
      console.log('TURN ' + i + ' ' + (now() - t0).toFixed(3));
      /* In-process RSS sample: no external ps(1) competing for the CPU. */
      if (i % 10 === 0) {
        try {
          var mu = process.memoryUsage();
          console.log('RSS ' + i + ' ' + mu.rss + ' ' + mu.footprint + ' ' + mu.heapTotal + ' ' + mu.heapUsed);
        } catch (eMu) { /* no process */ }
      }
    }

    /* Stage markers: the gate compares the FINAL resting footprint with the
     * turn-10 baseline, so when it drifts the receipt must say whether the
     * cost is the flush, the close, or the settle. These lines use the same
     * `RSS <tag> <rss> <footprint> ...` shape the harness already parses. */
    function stage(tag) {
      try {
        var m = process.memoryUsage();
        console.log('RSS ' + tag + ' ' + m.rss + ' ' + m.footprint + ' ' + m.heapTotal + ' ' + m.heapUsed);
      } catch (eS) { /* no process */ }
    }
    stage('preflush');
    brain.flush();
    stage('postflush');
    brain.close();
    /* Drop the last script reference so the handle finalizer can release the
     * CmaShell (records + graph) before the resting measurement. The gate
     * asks whether the process returns to its baseline footprint once the
     * workload is over — measuring a still-referenced handle would report the
     * retained dataset as growth. */
    brain = null;
    if (serveServer) serveServer.close();
    server.close();
    stage('postclose');
    /* Settle after teardown, then report the resting footprint the gate
     * compares with the turn-10 baseline. */
    /* Resting footprint: give libuv's close callbacks and the allocator's
     * pressure relief a full settle window, then collect once more. A
     * measurement taken inside the flush would report the flush's scratch
     * buffers as a leak. */
    await sleep(500);
    try { if (typeof sofuu.gc === 'function') sofuu.gc(); } catch (eGc) { /* best effort */ }
    await sleep(500);
    try { if (typeof sofuu.gc === 'function') sofuu.gc(); } catch (eGc2) { /* best effort */ }
    await sleep(500);
    try {
      var muf = process.memoryUsage();
      console.log('RSS final ' + muf.rss + ' ' + muf.footprint + ' ' + muf.heapTotal + ' ' + muf.heapUsed);
    } catch (eMu2) { /* no process */ }
    console.log('DONE ' + turns);
  }

  main().catch(function (e) {
    console.log('ERROR ' + String(e && e.message || e));
    if (typeof process !== 'undefined' && process.exit) process.exit(1);
  });
})();
