// Migrated from tests/evaluators_test.js (Phase 3 acceptance for
// `sofuu.evaluators`).
//
// Hot-loads a directory of deterministic rules, proves one malformed or
// throwing rule is isolated, verifies the normalized envelope and the
// confidence-weighted composite threshold, and checks that R7 fs.read is
// enforced before the ESM loader ever touches a file.
//
//   ./sofuu test self-tests/evaluators.test.js

import { test, expect } from "sofuu:test";

const GOOD = `
export default {
  id: 'momentum',
  name: 'Momentum',
  weight: 1,
  evaluate(input) {
    return { signal: input.x > 0 ? 'TRIGGER' : 'NEUTRAL',
             score: input.x * 10, confidence: 1,
             metrics: { x: input.x }, reason: 'x times ten' };
  }
};
`;
const SECOND = `
export default {
  id: 'flat',
  weight: 1,
  evaluate() { return { signal: 'NEUTRAL', score: 0, confidence: 1, metrics: {} }; }
};
`;
const BROKEN = `export default { id: 'no-evaluate', name: 'broken' };`;
const THROWING = `export default { id: 'thrower', evaluate() { throw new Error('rule exploded'); } };`;
const SLOW = `export default { id: 'slow', evaluate() { return new Promise(function () { /* never settles */ }); } };`;

test("sofuu.evaluators: hot-load, isolation, scoring, validation, R7", async () => {
  const DIR = (globalThis.__sofuuTestTmpDir || ".") + "/evaluators-" + Date.now() + "-" + Math.floor(Math.random() * 1e6);
  async function codeOfAsync(fn) {
    try {
      await fn();
      return null;
    } catch (e) {
      return String((e && e.code) || "");
    }
  }
  function codeOf(fn) {
    try {
      fn();
      return null;
    } catch (e) {
      return String((e && e.code) || "");
    }
  }
  const prev = sofuu.policy.get();

  try {
    expect(sofuu.evaluators && typeof sofuu.evaluators.loadDir).toBe("function");
    await sofuu.fs.mkdir(DIR, { recursive: true });
    await sofuu.fs.writeFile(DIR + "/01-momentum.js", GOOD, "utf8");
    await sofuu.fs.writeFile(DIR + "/02-flat.js", SECOND, "utf8");
    await sofuu.fs.writeFile(DIR + "/03-broken.js", BROKEN, "utf8");
    await sofuu.fs.writeFile(DIR + "/04-thrower.js", THROWING, "utf8");
    await sofuu.fs.writeFile(DIR + "/05-slow.js", SLOW, "utf8");
    await sofuu.fs.writeFile(DIR + "/not-a-rule.txt", "ignored", "utf8");

    const loaded = await sofuu.evaluators.loadDir(DIR);
    const ids = loaded.evaluators.map((e) => e.id);
    expect(ids).toEqual(["momentum", "flat", "thrower", "slow"]);
    expect(loaded.errors.length).toBe(1);
    expect(loaded.errors[0].file.indexOf("03-broken.js") >= 0).toBe(true);
    expect(loaded.errors[0].error.code).toBe("E_EVALUATOR_CONTRACT");

    const sc = await sofuu.evaluators.score({ x: 5 }, loaded.evaluators.slice(0, 2), { threshold: 50 });
    expect(sc.signals.length).toBe(2);
    expect(sc.signals[0].id).toBe("momentum");
    expect(sc.signals[0].signal).toBe("TRIGGER");
    expect(sc.signals[0].score).toBe(50);
    expect(sc.signals[0].confidence).toBe(1);
    expect(sc.signals[0].reason).toBe("x times ten");
    expect(sc.compositeScore).toBe(25);
    expect(sc.maxAbsScore).toBe(50);
    expect(sc.triggered).toBe(true);
    expect((await sofuu.evaluators.score({ x: 5 }, loaded.evaluators.slice(0, 2), { threshold: 51 })).triggered).toBe(false);

    const iso = await sofuu.evaluators.score({ x: 5 }, loaded.evaluators.slice(2), { timeoutMs: 30, threshold: 10 });
    expect(iso.signals.length).toBe(2);
    expect(iso.signals[0].signal).toBe("ERROR");
    expect(iso.signals[0].confidence).toBe(0);
    expect(iso.errors.some((e) => e.id === "thrower")).toBe(true);
    expect(iso.signals[1].signal).toBe("ERROR");
    expect(iso.errors.some((e) => e.id === "slow" && String(e.error.message).indexOf("30ms") >= 0)).toBe(true);

    const norm = sofuu.evaluators.normalize({ score: 900, confidence: 4, signal: "X" }, { id: "n", name: "N" });
    expect(norm.score).toBe(100);
    expect(norm.confidence).toBe(1);
    expect(norm.signal).toBe("X");

    const valid = sofuu.evaluators.validate([{ id: "a", evaluate: function () { return {}; } }]);
    expect(valid.length).toBe(1);
    expect(valid[0].id).toBe("a");
    expect(codeOf(() => sofuu.evaluators.validate([{ id: "no-evaluate" }]))).toBe("E_EVALUATOR_CONTRACT");
    expect(await codeOfAsync(() => sofuu.evaluators.score({}, null))).toBe("E_EVALUATOR_CONTRACT");
    expect(await codeOfAsync(() => sofuu.evaluators.loadDir(""))).toBe("E_EVALUATOR_CONTRACT");

    // R7: with fs.read off, readdir itself is denied - the loader must fail
    // closed and never fall through to a direct ESM import.
    sofuu.policy.set({ fs: { read: "off" } });
    expect(await codeOfAsync(() => sofuu.evaluators.loadDir(DIR))).toBe("E_EVALUATOR_CONTRACT");
  } finally {
    if (prev) {
      try {
        sofuu.policy.set(JSON.parse(prev));
      } catch (e) {
        sofuu.policy.set({});
      }
    } else {
      sofuu.policy.set({});
    }
    try {
      const names = await sofuu.fs.readdir(DIR);
      for (const n of names) {
        try {
          await sofuu.fs.rm(DIR + "/" + n);
        } catch (e) {
          /* best-effort cleanup */
        }
      }
      await sofuu.fs.rm(DIR);
    } catch (e) {
      /* temp cleanup is best effort */
    }
  }
});
