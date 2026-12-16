/* scripts/bench/fixtures/lifecycle_spawn_probe.js — U0 process-tree gate app.
 *
 * A managed command (`sofuu ui snapshot`) installs the coordinator, so this
 * app can prove the whole registration seam: `sofuu.spawn` returns a real
 * PID, the coordinator must list it in `runtime status --json`, and the
 * spawner (this process) owns its lifetime. The child is deliberately long
 * lived so an out-of-process status query has a stable window.
 */
const target = process.env.SOFUU_GATE_SLEEP || '/bin/sleep';
const seconds = process.env.SOFUU_GATE_SLEEP_SECS || '8';
const holder = () => sofuu.spawn({ command: target, args: [seconds] });

if (process.env.SOFUU_GATE_REFUSE_SPAWN === '1') {
  /* A refused spawn must surface the admission code instead of a half-created
   * child. Exercised when the gate sets a tiny spendable budget. */
  try {
    const denied = holder();
    console.log('SPAWN PROBE: UNEXPECTED', denied.pid);
  } catch (e) {
    console.log('SPAWN PROBE: REFUSED', (e && (e.code || e.message)) || e);
  }
} else {
  const child = holder();
  console.log('SPAWN PROBE: PID', child.pid);
}

const busyMs = Number(process.env.SOFUU_GATE_BUSY_MS || 0);
if (busyMs > 0) {
  /* `sofuu ui snapshot` collects patches without awaiting a top-level await,
   * so a synchronous dwell is what keeps this managed host alive while an
   * out-of-process gate queries `runtime status`. */
  const until = Date.now() + busyMs;
  while (Date.now() < until) { /* dwell */ }
} else {
  await new Promise((resolve) =>
    setTimeout(resolve, Number(process.env.SOFUU_GATE_HOLD_MS || 2500)));
}
console.log('SPAWN PROBE: DONE');
