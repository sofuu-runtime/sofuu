// Migrated from tests/state_test.js (Phase 1 acceptance for `sofuu.state`).
//
// Exercises the JS surface against the native store: exact values, TTL
// eviction (lazy + sweep-on-open), atomic cooldown stamping, rolling window
// caps, cross-process persistence, namespace validation, and corrupt-store
// refusal. The legacy store root was /tmp; this spec uses the worker temp dir
// and closes every handle in a finally.
//
//   ./sofuu test self-tests/state.test.js

import { test, expect } from "sofuu:test";

test("sofuu.state: values, TTL, cooldown, windows, persistence, validation", async () => {
  const ROOT = (globalThis.__sofuuTestTmpDir || ".") + "/state-" + Date.now() + "-" + Math.floor(Math.random() * 1e6);
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  async function codeOf(fn) {
    try {
      await fn();
      return null;
    } catch (e) {
      return String((e && e.code) || "");
    }
  }

  expect(sofuu.state && typeof sofuu.state.open).toBe("function");
  const opened = [];
  function open(ns) {
    const h = sofuu.state.open(ns, { root: ROOT });
    opened.push(h);
    return h;
  }

  try {
    const st = open("core");
    expect(st.set("cursor", { offset: 42, label: "x" })).toBe(true);
    const cursor = st.get("cursor");
    expect(cursor && cursor.offset).toBe(42);
    expect(cursor && cursor.label).toBe("x");
    expect(st.get("nope")).toBe(null);
    expect(st.keys("").indexOf("cursor") >= 0).toBe(true);
    expect(st.keys("cur").length).toBe(1);
    expect(st.keys("zzz").length).toBe(0);
    expect(st.delete("cursor")).toBe(true);
    expect(st.get("cursor")).toBe(null);

    // TTL: lazy eviction on read and a sweep when the namespace is reopened.
    st.set("ttl", "v", { ttlMs: 40 });
    expect(st.get("ttl")).toBe("v");
    await sleep(70);
    expect(st.get("ttl")).toBe(null);
    expect(st.keys("").indexOf("ttl") < 0).toBe(true);

    st.set("sweep", "v", { ttlMs: 20 });
    st.close();
    await sleep(50);
    const reopened = open("core");
    expect(reopened.get("sweep")).toBe(null);

    // Cooldown: first call stamps, second is refused, reset re-arms; dryRun
    // answers without stamping.
    const ck = "alert:key";
    expect(reopened.allowAfterCooldown(ck, 60000)).toBe(true);
    expect(reopened.allowAfterCooldown(ck, 60000)).toBe(false);
    expect(reopened.allowAfterCooldown(ck, 60000, { dryRun: true })).toBe(false);
    expect(reopened.resetCooldown(ck)).toBe(true);
    expect(reopened.allowAfterCooldown(ck, 60000)).toBe(true);

    // Rolling window: saturating counter, cap enforcement, window expiry.
    const w1 = reopened.incrementWindow("rate", 60000, 2);
    const w2 = reopened.incrementWindow("rate", 60000, 2);
    const w3 = reopened.incrementWindow("rate", 60000, 2);
    expect(w1.allowed === true && w1.count === 1).toBe(true);
    expect(w2.allowed === true && w2.count === 2).toBe(true);
    expect(w3.allowed === false && w3.count === 2).toBe(true);
    const we = reopened.incrementWindow("short", 30, 1);
    await sleep(120);
    const we2 = reopened.incrementWindow("short", 30, 1);
    expect(we.allowed).toBe(true);
    expect(we2.allowed).toBe(true);
    expect(we2.count).toBe(1);

    // Persistence is the whole point: a fresh handle sees committed values.
    reopened.set("persist", { n: 7 });
    reopened.close();
    const again = open("core");
    expect(again.get("persist")).toEqual({ n: 7 });

    // Validation and fail-closed storage errors.
    expect(await codeOf(() => sofuu.state.open("a/b", { root: ROOT }))).toBe("E_STATE_IO");
    expect(await codeOf(() => sofuu.state.open("..", { root: ROOT }))).toBe("E_STATE_IO");
    expect(await codeOf(() => {
      const cyclic = {};
      cyclic.self = cyclic;
      again.set("cyclic", cyclic);
    })).toBe("E_STATE_IO");
    expect(await codeOf(() => again.get(null))).toBe("E_STATE_IO");

    await sofuu.fs.mkdir(ROOT, { recursive: true });
    await sofuu.fs.writeFile(ROOT + "/corrupt.json", "{not json", "utf8");
    expect(await codeOf(() => sofuu.state.open("corrupt", { root: ROOT }))).toBe("E_STATE_IO");
  } finally {
    for (const h of opened) {
      try {
        h.close();
      } catch (e) {
        /* already closed: nothing left to release */
      }
    }
    try {
      const names = await sofuu.fs.readdir(ROOT);
      for (const n of names) {
        try {
          await sofuu.fs.rm(ROOT + "/" + n);
        } catch (e) {
          /* best-effort cleanup: the verdict is already decided */
        }
      }
      await sofuu.fs.rm(ROOT);
    } catch (e) {
      /* the temp root may not exist if the test failed early */
    }
  }
});
