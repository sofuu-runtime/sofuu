/*
 * v2_ui/bridge.js — the shared JS <-> native host channel.
 *
 * `__sofuu_host_invoke(action, argsJson)` is the canonical ABI. Two host
 * layouts speak the same envelope:
 *
 *   emulator  the native QuickJS function installed by
 *             `sofuu ui emu --host-bridge`; every action answers inline.
 *   native    a small JS queue (installed below when the host seeds
 *             `__v2.hostBridge === "queue"` or `__v2.host === "android"`);
 *             the host drains it once per pump tick, performs the real OS
 *             call, and resolves the entry through `__sofuu_host_resolve`.
 *             This is a host-function ABI implemented as a polled queue
 *             because the embedded QuickJS wrapper does not register
 *             per-object Java/Swift callbacks.
 *
 * `__sofuu_android_invoke` and `SofuuAndroid` remain backwards-compatible
 * aliases for the shipped Android bundle; new hosts should use
 * `__sofuu_host_invoke` / `SofuuHost`, which are the same object.
 *
 * When no host is present (desktop eval without a bridge) calls return a
 * typed `E_HOST_UNAVAILABLE` envelope. Nothing fabricates success
 * (RULES.md §1.9): an unwired OS action is an error the UI can render.
 */
(function () {
  'use strict';
  var g = globalThis;

  function hostFn() {
    if (typeof g.__sofuu_host_invoke === 'function') return g.__sofuu_host_invoke;
    if (typeof g.__sofuu_android_invoke === 'function') return g.__sofuu_android_invoke;
    return null;
  }

  var queueSeq = 0;

  /** True when this bundle is running inside the v2 Android host. */
  function androidHost() {
    return !!(g.__v2 && g.__v2.host === 'android');
  }

  /** Hosts that service the polled queue instead of a synchronous native
   *  function: Android sets `host: "android"`; Apple, desktop and any other
   *  native shell opt in with `hostBridge: "queue"` and drain it themselves. */
  function queuedHost() {
    return !!(g.__v2 && (g.__v2.host === 'android' || g.__v2.hostBridge === 'queue'));
  }

  /** Install the polled queue the native bridge drains (idempotent). */
  function installQueue() {
    if (typeof g.__sofuu_host_invoke === 'function' ||
        typeof g.__sofuu_android_invoke === 'function') return;
    if (!queuedHost()) return;
    if (!Array.isArray(g.__sofuu_host_queue)) g.__sofuu_host_queue = [];
    var invoke = function (action, argsJson) {
      var id = 'h' + (++queueSeq);
      g.__sofuu_host_queue.push({
        id: id,
        action: String(action),
        args: String(argsJson || '{}')
      });
      return JSON.stringify({
        ok: false,
        pending: true,
        id: id,
        code: 'E_HOST_PENDING',
        action: String(action)
      });
    };
    g.__sofuu_host_invoke = invoke;
    g.__sofuu_android_invoke = invoke;
    g.__sofuu_host_take = function () {
      var out = g.__sofuu_host_queue.splice(0, g.__sofuu_host_queue.length);
      return JSON.stringify(out);
    };
  }

  installQueue();

  /* A native host that only registered the legacy name still gets the
   * canonical entry point (and vice versa), so callers never guess. */
  if (typeof g.__sofuu_host_invoke !== 'function' &&
      typeof g.__sofuu_android_invoke === 'function') {
    g.__sofuu_host_invoke = g.__sofuu_android_invoke;
  }
  if (typeof g.__sofuu_android_invoke !== 'function' &&
      typeof g.__sofuu_host_invoke === 'function') {
    g.__sofuu_android_invoke = g.__sofuu_host_invoke;
  }

  /* Kotlin -> JS events: voice amplitude, host state, transcript chunks. */
  var listeners = {};

  g.__sofuu_host_event = function (name, payloadJson) {
    var list = listeners[String(name)];
    if (!list || !list.length) return;
    var payload;
    try {
      payload = (typeof payloadJson === 'string') ? JSON.parse(payloadJson) : payloadJson;
    } catch (e) {
      payload = { raw: String(payloadJson) };
    }
    for (var i = 0; i < list.length; i++) {
      try { list[i](payload || {}); } catch (e) { /* one subscriber must not break the rest */ }
    }
  };

  /* Async actions (file picker, mic permission, HTTP) return
   * `{ ok:true, pending:true, id }`; the Kotlin queue resolves them by
   * evaluating `__sofuu_host_resolve(id, envelope)` on the UI thread. The
   * emulator bridge answers synchronously and never enters this path. */
  var waiters = {};

  g.__sofuu_host_resolve = function (id, resultJson) {
    var cb = waiters[id];
    delete waiters[id];
    if (typeof cb !== 'function') return;
    var env;
    try {
      env = (typeof resultJson === 'string') ? JSON.parse(resultJson) : resultJson;
    } catch (e) {
      env = { ok: false, code: 'E_HOST_BRIDGE', message: String(e && e.message || e) };
    }
    try {
      cb(env || { ok: false, code: 'E_HOST_NO_RESULT', message: String(id) });
    } catch (e) {
      /* A screen handler must not break the queue. */
    }
  };

  var api = {
    get available() {
      return hostFn() !== null || queuedHost();
    },

    /** Subscribe to Kotlin-pushed events. Returns an unsubscribe function. */
    on: function (name, fn) {
      if (typeof fn !== 'function') return function () {};
      var key = String(name);
      if (!listeners[key]) listeners[key] = [];
      listeners[key].push(fn);
      return function () {
        var list = listeners[key] || [];
        var at = list.indexOf(fn);
        if (at >= 0) list.splice(at, 1);
      };
    },

    /**
     * Invoke a native action. Synchronous by design: JNI callbacks into JS
     * are not part of the ABI yet, so callers get an envelope now and async
     * results later arrive as `sofuu.ui` agent events.
     */
    invoke: function (action, args) {
      installQueue();
      var fn = hostFn();
      if (!fn) {
        return {
          ok: false,
          code: 'E_HOST_UNAVAILABLE',
          message: 'host bridge is not attached (' + String(action) + ')'
        };
      }
      try {
        var raw = fn(String(action), JSON.stringify(args || {}));
        if (raw === null || raw === undefined) {
          return { ok: false, code: 'E_HOST_NO_RESULT', message: String(action) };
        }
        return JSON.parse(String(raw));
      } catch (e) {
        return {
          ok: false,
          code: 'E_HOST_BRIDGE',
          message: String((e && e.message) || e)
        };
      }
    },

    /**
     * Invoke and, when the host answered `pending`, call `onDone` once the
     * queue resolves it. Returns the immediate envelope; callers that need
     * the final value use the callback (screens re-render from state).
     */
    request: function (action, args, onDone) {
      var env = api.invoke(action, args);
      if (env && env.pending === true && env.id !== undefined) {
        waiters[env.id] = onDone;
        return env;
      }
      if (typeof onDone === 'function') onDone(env);
      return env;
    }
  };

  g.SofuuHost = api;
  g.SofuuAndroid = api;
})();
