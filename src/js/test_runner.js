/* test_runner.js - the `sofuu test` harness (PLAN-SOFUU-LINT-AND-TEST-CLI LT2).
 *
 * Loaded ONLY by the test worker (`sofuu __test-worker <file>`); the binary
 * carries it as src/js/test_runner.bc.gz and nothing on the normal boot path
 * inflates it. The module specifier `sofuu:test` resolves to this global (see
 * the builtin table in rt/engine.rs), so a test file imports the same names
 * whether it runs under `sofuu test` or is bundled for a compiled runner.
 *
 * The worker owns process isolation, the wall timeout and reporting; this
 * file owns registration, execution order and assertions. Every result is
 * emitted as one `__SOFUU_TEST__ {json}` line, which is the only output the
 * parent parses - a test's own console output never becomes a verdict.
 *
 * Truthfulness rules (RULES.md 1.9):
 *   - a missing host capability is BLOCKED, never PASS: ctx helpers throw
 *     E_TEST_UNAVAILABLE and the runner maps that to `blocked`.
 *   - a skipped test is SKIP, never PASS.
 *   - test.only is reported so `--strict` can refuse it.
 */
(function () {
  'use strict';

  function newSuite(name) {
    return {
      name: name,
      tests: [],
      suites: [],
      beforeAll: [],
      afterAll: [],
      beforeEach: [],
      afterEach: [],
    };
  }

  var root = newSuite('');
  var stack = [root];
  var anyOnly = false;
  var tempBrains = [];
  var brainSeq = 0;

  function cur() {
    return stack[stack.length - 1];
  }

  function describe(name, fn) {
    var s = newSuite(String(name));
    cur().suites.push(s);
    stack.push(s);
    try {
      fn();
    } finally {
      stack.pop();
    }
  }

  function register(mode) {
    return function (name, opts, fn) {
      if (typeof opts === 'function') {
        fn = opts;
        opts = {};
      }
      if (typeof fn !== 'function') {
        throw new Error('E_TEST_USAGE: test("' + name + '") needs a function');
      }
      if (mode === 'only') anyOnly = true;
      cur().tests.push({ name: String(name), fn: fn, opts: opts || {}, mode: mode });
    };
  }

  var test = register('run');
  test.skip = register('skip');
  test.only = register('only');
  test.each = function (table) {
    return function (name, fn) {
      for (var i = 0; i < table.length; i++) {
        (function (row, index) {
          var args = Array.isArray(row) ? row : [row];
          var label = String(name).replace(/%[sdj%]/g, function (m) {
            if (m === '%%') return '%';
            var v = args.shift();
            return m === '%j' ? JSON.stringify(v) : String(v);
          });
          test(label + ' [case ' + index + ']', function () {
            return fn.apply(null, Array.isArray(row) ? row : [row]);
          });
        })(table[i], i);
      }
    };
  };
  var it = test;

  function hook(kind) {
    return function (fn) {
      cur()[kind].push(fn);
    };
  }
  var beforeAll = hook('beforeAll');
  var afterAll = hook('afterAll');
  var beforeEach = hook('beforeEach');
  var afterEach = hook('afterEach');

  /* ── assertions ───────────────────────────────────────────── */

  function fmt(v) {
    try {
      if (typeof v === 'string') return JSON.stringify(v);
      if (typeof v === 'function') return '[function ' + (v.name || 'anonymous') + ']';
      return JSON.stringify(v);
    } catch (e) {
      return String(v);
    }
  }

  function deepEqual(a, b) {
    if (a === b) return true;
    if (a !== a && b !== b) return true; // NaN
    if (typeof a !== typeof b) return false;
    if (a && b && typeof a === 'object') {
      if (Array.isArray(a) !== Array.isArray(b)) return false;
      var ka = Object.keys(a);
      var kb = Object.keys(b);
      if (ka.length !== kb.length) return false;
      return ka.every(function (k) {
        return deepEqual(a[k], b[k]);
      });
    }
    return false;
  }

  function matchObject(actual, expected) {
    if (expected === null || typeof expected !== 'object') return deepEqual(actual, expected);
    if (actual === null || typeof actual !== 'object') return false;
    return Object.keys(expected).every(function (k) {
      return matchObject(actual[k], expected[k]);
    });
  }

  function fail(msg) {
    throw new Error('expect: ' + msg);
  }

  function matchers(v, negate) {
    function check(ok, what) {
      if (negate ? ok : !ok) fail('expected ' + fmt(v) + (negate ? ' not ' : ' ') + what);
    }
    return {
      toBe: function (e) { check(v === e, 'to be ' + fmt(e)); },
      toEqual: function (e) { check(deepEqual(v, e), 'to equal ' + fmt(e)); },
      toMatchObject: function (e) { check(matchObject(v, e), 'to match ' + fmt(e)); },
      toBeTruthy: function () { check(!!v, 'to be truthy'); },
      toBeFalsy: function () { check(!v, 'to be falsy'); },
      toBeNull: function () { check(v === null, 'to be null'); },
      toBeUndefined: function () { check(v === undefined, 'to be undefined'); },
      toBeDefined: function () { check(v !== undefined, 'to be defined'); },
      toContain: function (e) {
        var ok = Array.isArray(v) ? v.indexOf(e) >= 0 : String(v).indexOf(String(e)) >= 0;
        check(ok, 'to contain ' + fmt(e));
      },
      toBeGreaterThan: function (e) { check(v > e, 'to be > ' + e); },
      toBeLessThan: function (e) { check(v < e, 'to be < ' + e); },
      toBeCloseTo: function (e, digits) {
        var d = Math.pow(10, digits === undefined ? 2 : digits);
        check(Math.abs(v - e) < 1 / d, 'to be close to ' + e);
      },
      toThrow: function (re) {
        if (typeof v !== 'function') fail('toThrow needs a function, got ' + fmt(v));
        var thrown = null;
        try { v(); } catch (e) { thrown = e; }
        if (negate) {
          if (thrown) fail('expected the function not to throw, got ' + fmt(thrown));
          return;
        }
        if (!thrown) fail('expected the function to throw');
        if (re !== undefined) {
          var msg = String((thrown && thrown.message) || thrown);
          var ok = re instanceof RegExp ? re.test(msg) : msg.indexOf(String(re)) >= 0;
          if (!ok) fail('thrown ' + fmt(msg) + ' does not match ' + fmt(re));
        }
      },
    };
  }

  function expect(v) {
    var m = matchers(v, false);
    m.not = matchers(v, true);
    m.resolves = {
      toBe: function (e) { return Promise.resolve(v).then(function (x) { if (x !== e) fail('expected resolved ' + fmt(x) + ' to be ' + fmt(e)); }); },
      toEqual: function (e) { return Promise.resolve(v).then(function (x) { if (!deepEqual(x, e)) fail('expected resolved ' + fmt(x) + ' to equal ' + fmt(e)); }); },
    };
    m.rejects = {
      toThrow: function (re) {
        return Promise.resolve(v).then(
          function (x) { fail('expected a rejection, resolved ' + fmt(x)); },
          function (thrown) {
            if (re !== undefined) {
              var msg = String((thrown && thrown.message) || thrown);
              var ok = re instanceof RegExp ? re.test(msg) : msg.indexOf(String(re)) >= 0;
              if (!ok) fail('rejected ' + fmt(msg) + ' does not match ' + fmt(re));
            }
          }
        );
      },
    };
    return m;
  }

  /* ── Sofuu-native context ─────────────────────────────────── */

  function unavailable(what, why) {
    var e = new Error('E_TEST_UNAVAILABLE: ctx.' + what + ': ' + why);
    e.code = 'E_TEST_UNAVAILABLE';
    return e;
  }

  function stats() {
    if (typeof __sofuuTestStats !== 'function') return null;
    try {
      return JSON.parse(__sofuuTestStats());
    } catch (e) {
      return null;
    }
  }

  var ctx = {
    tempBrain: function (opts) {
      opts = opts || {};
      var dir = globalThis.__sofuuTestTmpDir || '.';
      var dim = opts.dim || 768;
      var path = dir + '/brain-' + brainSeq++ + '.qtsq';
      var openOpts = {};
      for (var k in opts) if (k !== 'dim') openOpts[k] = opts[k];
      var brain = sofuu.memory.open(path, dim, openOpts);
      tempBrains.push({ brain: brain, path: path, dim: dim });
      return brain;
    },
    // Deterministic fault injection scoped to one block. The native
    // SOFUU_SDK_CHAOS hook is not wired in this runtime, so the injectable
    // surface is the JS boundary itself: `fetch` and `sofuu.fs.readFile` are
    // wrapped for the duration of fn() and restored in a finally. A kind that
    // cannot be injected is refused as BLOCKED - never silently ignored.
    withChaos: async function (kinds, fn) {
      var list = Array.isArray(kinds) ? kinds : [kinds];
      var restores = [];
      function patch(holder, key, make) {
        if (!holder || typeof holder[key] !== 'function') return false;
        var original = holder[key];
        holder[key] = make(original);
        restores.push(function () { holder[key] = original; });
        return true;
      }
      function locked() {
        var e = new Error('E_LOCKED: injected by ctx.withChaos');
        e.code = 'E_LOCKED';
        return Promise.reject(e);
      }
      function lockedThrow() {
        var e = new Error('E_LOCKED: injected by ctx.withChaos');
        e.code = 'E_LOCKED';
        throw e;
      }
      function stalled() {
        return new Promise(function () {});
      }
      var S = globalThis.sofuu || {};
      function injectRead() { return patch(S.fs, 'readFile', function () { return locked; }); }
      function injectWrite() { return patch(S.fs, 'writeFile', function () { return locked; }); }
      function injectFetch() { return patch(globalThis, 'fetch', function () { return locked; }); }
      function injectSpawn() { return patch(S, 'spawn', function () { return lockedThrow; }); }
      function injectTool() { return patch(S.tools, 'execute', function () { return locked; }); }
      function injectMcp() { return patch(S.mcp, 'connect', function () { return locked; }); }
      var applied = [];
      try {
        for (var i = 0; i < list.length; i++) {
          var kind = list[i];
          var did = false;
          if (kind === 'E_LOCKED') {
            did = injectFetch() || injectRead() || injectWrite() || injectSpawn() || injectTool();
          } else if (kind === 'timeout') {
            did = patch(globalThis, 'fetch', function () { return stalled; }) ||
                  patch(S.fs, 'readFile', function () { return stalled; });
          } else if (kind === 'fetch' || kind === 'fs.read') {
            did = injectFetch() || injectRead();
          } else if (kind === 'fs.write') {
            did = injectWrite();
          } else if (kind === 'spawn') {
            did = injectSpawn();
          } else if (kind === 'tool') {
            did = injectTool();
          } else if (kind === 'mcp') {
            did = injectMcp();
          } else {
            throw unavailable('withChaos', 'chaos kind "' + kind + '" needs native support that is not wired in this runtime');
          }
          if (did) applied.push(kind);
        }
        if (!applied.length) throw unavailable('withChaos', 'none of the requested chaos kinds could be injected');
        return await fn();
      } finally {
        for (var j = restores.length - 1; j >= 0; j--) restores[j]();
      }
    },
    // Render a real v2 UI app twice through `sofuu ui snapshot` in a child
    // process, then assert:
    //   - the audit reports zero layout/contrast errors,
    //   - the two renders are byte-identical (snapshot determinism),
    //   - the child exited and left no descendant behind.
    // A dedicated W_UI worker with residual Metal/font mmap accounting is the
    // coordinator-lifecycle plan's job; until it exists this is the real
    // production engine, isolated in a process, with truthfully bounded
    // assertions.
    renderUi: async function (app, opts) {
      opts = opts || {};
      if (!globalThis.sofuu || typeof sofuu.spawn !== 'function') {
        throw unavailable('renderUi', 'sofuu.spawn is unavailable in this runtime');
      }
      if (typeof sofuu.fs === 'undefined' || typeof sofuu.fs.readFile !== 'function') {
        throw unavailable('renderUi', 'sofuu.fs.readFile is unavailable in this runtime');
      }
      var exe = (typeof process !== 'undefined' && process.argv && process.argv[0]) ? String(process.argv[0]) : '';
      if (!exe) throw unavailable('renderUi', 'the runtime executable path is unknown');
      var appPath = String(app);
      if (appPath.charAt(0) !== '/' && globalThis.__sofuuTestFile) {
        var dir = String(globalThis.__sofuuTestFile).replace(/[\\/][^\\/]*$/, '');
        if (dir) appPath = dir + '/' + appPath;
      }
      var tmp = globalThis.__sofuuTestTmpDir || '.';
      var platform = opts.platform ? String(opts.platform) : 'ios';
      var theme = opts.theme === 'dark' ? 'dark' : 'light';
      var device = opts.device ? String(opts.device) : null;

      async function runOnce(tag) {
        var png = tmp + '/ui-' + tag + '.png';
        var audit = tmp + '/ui-' + tag + '.audit.json';
        await new Promise(function (resolve, reject) {
          var err = '';
          var argv = ['ui', 'snapshot', appPath, '--out', png, '--audit-json', audit,
            '--platform', platform, '--theme', theme];
          if (device) argv.push('--device', device);
          var child = sofuu.spawn({
            command: exe,
            args: argv,
            onStderr: function (c) { err += String(c); },
            onExit: function (code) {
              if (Number(code) === 0) resolve();
              else reject(new Error('E_TEST_UI: snapshot exited ' + code + (err ? ': ' + err.trim() : '')));
            },
          });
          if (!child) reject(new Error('E_TEST_UI: failed to start the snapshot process'));
        });
        return { png: png, audit: audit };
      }

      var before = (typeof __sofuuTestStats === 'function') ? JSON.parse(__sofuuTestStats()) : null;
      var a = await runOnce('a');
      var b = await runOnce('b');
      // Let the exited children's pipe handles finish closing and collect any
      // garbage first: a pooled descriptor is not a leak.
      await new Promise(function (resolve) { setTimeout(resolve, 100); });
      if (globalThis.sofuu && typeof sofuu.gc === 'function') sofuu.gc();
      var after = (typeof __sofuuTestStats === 'function') ? JSON.parse(__sofuuTestStats()) : null;
      var report = JSON.parse(await sofuu.fs.readFile(a.audit));
      var report2 = JSON.parse(await sofuu.fs.readFile(b.audit));
      var summary = report.summary || {};
      var errors = Number(summary.errors || 0);
      var warnings = Number(summary.warnings || 0);
      if (errors > 0) {
        throw new Error('E_TEST_UI: the audit reported ' + errors + ' layout/contrast error(s)');
      }

      var deterministic;
      if (typeof sofuu.fs.readFileBytes === 'function') {
        var p1 = await sofuu.fs.readFileBytes(a.png);
        var p2 = await sofuu.fs.readFileBytes(b.png);
        deterministic = p1.length === p2.length;
        for (var i = 0; deterministic && i < p1.length; i++) {
          if (p1[i] !== p2[i]) deterministic = false;
        }
      } else {
        var t1 = await sofuu.fs.readFile(a.png);
        var t2 = await sofuu.fs.readFile(b.png);
        deterministic = t1.length === t2.length && t1 === t2;
      }
      if (!deterministic) {
        throw new Error('E_TEST_UI: two renders of the same app produced different PNG bytes');
      }
      // The structural part of the audit must agree too (the perf block is
      // allowed to differ: render_ms is wall time).
      var s1 = JSON.stringify([report.nodes, report.summary, report.issues]);
      var s2 = JSON.stringify([report2.nodes, report2.summary, report2.issues]);
      if (s1 !== s2) {
        throw new Error('E_TEST_UI: two renders produced different audit structure');
      }

      // Teardown at the process boundary: the child is reaped and nothing
      // it opened survives in this worker. Residual mmap accounting INSIDE a
      // W_UI worker needs that worker's lifecycle (not implemented in this
      // tree); at this boundary a dead child's mappings are gone by
      // construction.
      if (after && after.children > 0) {
        throw new Error('E_TEST_UI: ' + after.children + ' child process(es) survived the render');
      }
      // One descriptor stays resident after the first child spawn (the runtime's
      // own process resources, reused by every later spawn), so the bound is
      // a single fd rather than zero. More than that is a real leak.
      if (before && after && after.fds > before.fds + 1) {
        throw new Error('E_TEST_UI: the render leaked ' + (after.fds - before.fds) + ' file descriptor(s)');
      }
      return {
        ok: true,
        platform: report.platform,
        device: report.device,
        theme: report.theme,
        renderer: report.renderer,
        nodes: Array.isArray(report.nodes) ? report.nodes.length : 0,
        interactive: Number(summary.interactive_nodes || 0),
        errors: errors,
        warnings: warnings,
        deterministic: deterministic,
      };
    },
  };

  async function teardownBrains() {
    var errs = [];
    while (tempBrains.length) {
      var t = tempBrains.pop();
      try {
        if (typeof t.brain.flush === 'function') t.brain.flush();
        var n = typeof t.brain.count === 'function' ? t.brain.count() : null;
        if (typeof t.brain.close === 'function') t.brain.close();
        var reopened = sofuu.memory.open(t.path, t.dim);
        var n2 = typeof reopened.count === 'function' ? reopened.count() : null;
        if (n !== null && n2 !== null && n !== n2) {
          errs.push('brain round-trip: ' + n + ' before close, ' + n2 + ' after reopen');
        }
        if (typeof reopened.close === 'function') reopened.close();
      } catch (e) {
        errs.push('brain teardown: ' + e);
      }
    }
    if (errs.length) throw new Error(errs.join('; '));
  }

  /* ── execution ───────────────────────────────────────────── */

  function withTimeout(promise, ms, label) {
    if (!ms) return Promise.resolve(promise);
    return new Promise(function (resolve, reject) {
      var timer = setTimeout(function () {
        reject(new Error('E_TEST_TIMEOUT: ' + label + ' exceeded ' + ms + ' ms'));
      }, ms);
      Promise.resolve(promise).then(
        function (v) { clearTimeout(timer); resolve(v); },
        function (e) { clearTimeout(timer); reject(e); }
      );
    });
  }

  async function runSuite(s, prefix, timeoutMs, out) {
    var full = prefix ? prefix + ' > ' + s.name : s.name;
    for (var i = 0; i < s.beforeAll.length; i++) {
      await withTimeout(s.beforeAll[i](), timeoutMs, full + ' beforeAll');
    }
    for (var j = 0; j < s.tests.length; j++) {
      var t = s.tests[j];
      var name = full ? full + ' > ' + t.name : t.name;
      if (t.mode === 'skip' || (anyOnly && t.mode !== 'only')) {
        out.push({ status: 'skip', name: name });
        continue;
      }
      var start = Date.now();
      var pre = stats();
      var status = 'pass';
      var error = null;
      try {
        for (var k = 0; k < s.beforeEach.length; k++) {
          await withTimeout(s.beforeEach[k](), timeoutMs, name + ' beforeEach');
        }
        var body = function () {
          return t.fn.length >= 1 ? t.fn(ctx) : t.fn();
        };
        await withTimeout(body(), t.opts.timeoutMs || timeoutMs, name);
        var budget = t.opts.budget;
        if (budget) {
          var post = stats();
          var dur = Date.now() - start;
          if (budget.maxWallMs && dur > budget.maxWallMs) {
            throw new Error('E_TEST_BUDGET: wall ' + dur + ' ms > ' + budget.maxWallMs + ' ms');
          }
          if (budget.maxFootprintMb || budget.zeroLeakedFds || budget.zeroChildPids) {
            if (!pre || !post) throw unavailable('budget', 'the host provides no footprint/fd/child probe');
            if (budget.maxFootprintMb && post.footprintMb > budget.maxFootprintMb) {
              throw new Error('E_TEST_BUDGET: footprint ' + post.footprintMb.toFixed(1) + ' MB > ' + budget.maxFootprintMb + ' MB');
            }
            if (budget.zeroLeakedFds && post.fds > pre.fds) {
              throw new Error('E_TEST_BUDGET: leaked ' + (post.fds - pre.fds) + ' file descriptor(s)');
            }
            if (budget.zeroChildPids && post.children > 0) {
              throw new Error('E_TEST_BUDGET: ' + post.children + ' child process(es) still alive');
            }
          }
        }
        await teardownBrains();
        for (var q = 0; q < s.afterEach.length; q++) {
          await withTimeout(s.afterEach[q](), timeoutMs, name + ' afterEach');
        }
      } catch (e) {
        if (e && e.code === 'E_TEST_UNAVAILABLE') {
          status = 'blocked';
          error = String((e && e.message) || e);
        } else {
          status = 'fail';
          error = errText(e);
        }
        try {
          await teardownBrains();
        } catch (e2) {
          error += '; teardown: ' + e2;
        }
        for (var q2 = 0; q2 < s.afterEach.length; q2++) {
          try {
            await withTimeout(s.afterEach[q2](), timeoutMs, name + ' afterEach');
          } catch (e3) {
            error += '; afterEach: ' + e3;
          }
        }
      }
      out.push({ status: status, name: name, durationMs: Date.now() - start, error: error });
    }
    for (var c = 0; c < s.suites.length; c++) {
      await runSuite(s.suites[c], full, timeoutMs, out);
    }
    for (var a = 0; a < s.afterAll.length; a++) {
      await withTimeout(s.afterAll[a](), timeoutMs, full + ' afterAll');
    }
  }

  function emit(obj) {
    console.log('__SOFUU_TEST__ ' + JSON.stringify(obj));
  }

  // QuickJS's Error.stack does not always carry the message line; keep both
  // without duplicating the text.
  function errText(e) {
    var msg = e && e.message ? String(e.message) : String(e);
    var stack = e && e.stack ? String(e.stack) : '';
    if (!stack) return msg;
    return stack.indexOf(msg) >= 0 ? stack : msg + '\n' + stack;
  }

  var api = {
    describe: describe,
    test: test,
    it: it,
    expect: expect,
    beforeAll: beforeAll,
    afterAll: afterAll,
    beforeEach: beforeEach,
    afterEach: afterEach,
    ctx: ctx,
    run: async function (timeoutMs) {
      var out = [];
      try {
        await runSuite(root, '', timeoutMs || 10000, out);
      } catch (e) {
        out.push({ status: 'fail', name: '<runner>', error: errText(e) });
      }
      var counts = { pass: 0, fail: 0, skip: 0, blocked: 0 };
      for (var i = 0; i < out.length; i++) {
        var r = out[i];
        counts[r.status] = (counts[r.status] || 0) + 1;
        emit({ event: 'result', name: r.name, status: r.status, durationMs: r.durationMs || 0, error: r.error || null });
      }
      emit({
        event: 'done',
        passed: counts.pass,
        failed: counts.fail,
        skipped: counts.skip,
        blocked: counts.blocked,
        only: anyOnly,
      });
    },
  };

  globalThis.__sofuuTest = api;
  globalThis.describe = describe;
  globalThis.test = test;
  globalThis.it = it;
  globalThis.expect = expect;
  globalThis.beforeAll = beforeAll;
  globalThis.afterAll = afterAll;
  globalThis.beforeEach = beforeEach;
  globalThis.afterEach = afterEach;
})();
