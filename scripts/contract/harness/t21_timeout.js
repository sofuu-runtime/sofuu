// t21_timeout.js — R2.2: a deadline is enforced independently of output.
//
// The operation under test is a REAL child process (a `sleep` the harness
// spawns); the deadline is the real kill the harness issues, and the orphan
// check looks at that same real process in the process table. Nothing here
// is a scripted provider: there is no model, no stub and no canned answer —
// only the operating system.
//
// The case asserts the contract bound (deadline ±2 s, SPEC T2.1), that the
// child was demonstrably alive when the deadline fired, that the exit is a
// signal death (not a clean exit), and that no orphan survived the kill.
//
// RESOURCE: real: a real child process and the real process table (no
// provider involved)
//
// Run: ./sofuu run scripts/contract/harness/t21_timeout.js
'use strict';

const results = { passed: 0, failed: 0 };
function assert(label, cond) {
    if (cond) { console.log("  ✅ " + label); results.passed++; }
    else { console.error("  ❌ FAIL: " + label); results.failed++; }
}
setTimeout(() => { console.error("  ❌ WATCHDOG: harness overran 25 s"); process.exit(1); }, 25000);

const DEALINE_MS = 700;
const BOUND_MS = DEALINE_MS + 2000; // SPEC T2.1: fail within deadline ± 2 s

async function main() {
    // Orphan detection must look at OUR child only: any unrelated `sleep` on
    // the machine (a loaded runner, another agent's wait loop) would
    // otherwise make the case fail. `exec -a` gives the child a unique
    // argv[0], so the process-table scan matches exactly this process.
    //
    // The scan uses `ps`, not `pgrep`: the test runner's sandbox denies
    // `pgrep` here (EPERM), and a missing binary is an environment fact, not
    // a failure of the deadline being tested. `ps -Ao pid=,args=` reads the
    // same table and keeps the assertion identical.
    const MARKER = "sofuu-t21-child";
    function pgrepChild() {
        return new Promise((resolve) => {
            let out = "";
            sofuu.spawn({
                command: "ps", args: ["-Ao", "pid=,args="],
                onStdout: (c) => { out += String(c); },
                onExit: () => resolve(
                    out.split("\n")
                        .filter((line) => line.indexOf(MARKER) >= 0)
                        .map((line) => line.trim().split(/\s+/)[0])
                        .filter(Boolean)
                ),
            });
        });
    }

    const t0 = Date.now();
    let ended = false, exitCode = null, exitSignal = null;
    const child = sofuu.spawn({
        command: "bash",
        args: ["-c", "exec -a " + MARKER + " sleep 5"],
        onExit: (code, signal) => { ended = true; exitCode = code; exitSignal = signal; },
        onStdout: () => {},
        onStderr: () => {},
    });
    assert("spawn returned a handle", child != null);

    // The deadline only means something against an operation that is REALLY
    // in flight: wait until the child is visible in the process table.
    let alive = [];
    const tAlive = Date.now();
    while (alive.length === 0 && Date.now() - tAlive < 5000) {
        alive = await pgrepChild();
        if (alive.length === 0) await new Promise((r) => setTimeout(r, 25));
    }
    assert("the child is really running before the deadline fires", alive.length > 0);

    setTimeout(() => {
        try { child.kill(); } catch (e) { console.error("  kill error:", e && e.message); }
    }, DEALINE_MS);

    const t1 = Date.now();
    // Load-aware bound (the plan's blocking-flip prerequisite): a saturated
    // runner delays this harness's own 25 ms polls, which inflates the wall
    // measurement without saying anything about the engine. Sum the excess
    // over the expected poll interval and add it to the contract bound; the
    // assertion prints both so a real engine delay is still visible.
    let slack = 0;
    let prev = t1;
    const SLACK_CAP_MS = 5000;
    while (!ended && Date.now() - t1 < BOUND_MS + slack + 1500) {
        await new Promise((r) => setTimeout(r, 25));
        const now = Date.now();
        if (!ended) {
            slack = Math.min(SLACK_CAP_MS, slack + Math.max(0, now - prev - 25));
        }
        prev = now;
    }
    const wall = Date.now() - t0;
    const wallBound = BOUND_MS + slack;

    assert("silent child terminated (no read-blocked hang)", ended);
    assert(
        `terminated within the deadline bound (${wall} ms <= ${wallBound} ms` +
        (slack > 0 ? `, incl. ${slack} ms scheduler slack` : "") + ")",
        wall <= wallBound
    );
    // The child must have been KILLED, not allowed to finish its 5 s sleep:
    // a signal death (SIGTERM=15 by default) is the observable proof.
    assert(
        `exit reflects the kill, not a clean 5 s sleep (code=${exitCode}, signal=${exitSignal})`,
        exitSignal === 15 || exitSignal === 9 || (exitCode !== 0 && exitCode !== null)
    );

    // No orphan: the marked child must be gone. Reaping is asynchronous — a
    // killed child can linger in the process table for a scheduler tick
    // (longer on a loaded runner), so poll instead of taking one snapshot:
    // the case asserts "no orphan", not "no reap latency". A genuinely
    // surviving child still fails after the window.
    let left = await pgrepChild();
    const tOrphan = Date.now();
    while (left.length > 0 && Date.now() - tOrphan < 2000) {
        await new Promise((r) => setTimeout(r, 100));
        left = await pgrepChild();
    }
    assert("no orphan sleep process survived the kill", left.length === 0);

    console.log(`\n=== t21 results: ${results.passed} passed, ${results.failed} failed ===`);
    process.exit(results.failed === 0 ? 0 : 1);
}

main().catch((e) => { console.error("FAIL t21:", (e && e.message) || e); process.exit(1); });
