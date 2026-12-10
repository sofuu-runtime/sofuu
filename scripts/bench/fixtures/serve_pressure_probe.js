// scripts/bench/fixtures/serve_pressure_probe.js — L5 serve.js scaling probe.
//
// Drives the real h3Evict()/hostEvictRings() code with a simulated governor
// row, so the gate can prove the Critical behavior (0 inactive sessions in
// RAM, snapshots written first) without pushing the host into real memory
// pressure. The production path reads the same row from
// __sofuu_budget_rule(name), backed by rt/budget_governor.rs.
let bad = 0;
function check(label, cond) {
  if (cond) console.log('PASS ' + label);
  else { bad++; console.log('FAIL ' + label); }
}

const H = sofuu.serve._testHooks;
check('hooks exposed', !!H);

const liveCap = H.sessionCap();
const liveTtl = H.idleTtlMs();
check('live session cap is a governor row', [128, 64, 32].indexOf(liveCap) >= 0);
check('live idle TTL is a governor row', [600000, 300000, 0].indexOf(liveTtl) >= 0);

/* Normal: sessions inside the 10-minute grace survive a sweep. */
H.seedSession('keep-a', 10 * 1000);
H.seedSession('keep-b', 20 * 1000);
check('two sessions seeded', H.sessionCount() === 2);
H.evict();
check('Normal keeps sessions inside the grace window', H.sessionCount() === 2);

/* Critical: every inactive session spills to disk and leaves RAM. */
H.setRules({ serve_session_cap: 128, serve_idle_ttl_secs: 0 });
H.seedSession('fresh', 0);
H.evict();
check('Critical spills every inactive session', H.sessionCount() === 0);
check('spill writes a snapshot first', H.snapshotExists('keep-a') && H.snapshotExists('keep-b'));
const doc = JSON.parse(String(sofuu.fs.readFileSync(H.snapshotPath('keep-a'), 'utf8')));
check('snapshot carries the turns', Array.isArray(doc.turns) && doc.turns.length === 1);
const restored = H.getSession('keep-a');
check('an evicted session rehydrates on demand', !!restored && restored.turns.length === 1 &&
      H.sessionCount() === 1);
H.setRules({ serve_session_cap: 128, serve_idle_ttl_secs: 0 });
H.evict();

/* Adaptive cap: over the cap, the oldest spill even inside the TTL. */
H.setRules({ serve_session_cap: 1, serve_idle_ttl_secs: 600 });
H.seedSession('cap-old', 120 * 1000);
H.seedSession('cap-new', 90 * 1000);
H.evict();
check('adaptive cap evicts the oldest over-cap session', H.sessionCount() === 1 &&
      !!H.getSession('cap-new'));

/* Host replay rings: an attached subscriber is never torn down. */
H.setRules({ serve_session_cap: 64, serve_idle_ttl_secs: 0 });
H.seedRing('ring-live', 5 * 1000, true);
H.seedRing('ring-idle', 5 * 1000, false);
H.evictRings();
check('Critical drops idle rings', H.ringCount() === 1);
check('a live ring subscription survives', H.hasRing('ring-live') && !H.hasRing('ring-idle'));

H.setRules(null);
check('rules restore to the live governor row', H.sessionCap() === liveCap && H.idleTtlMs() === liveTtl);
console.log('SERVE PRESSURE PROBE: ' + (bad ? 'FAILED' : 'PASS'));
process.exit(bad ? 1 : 0);
