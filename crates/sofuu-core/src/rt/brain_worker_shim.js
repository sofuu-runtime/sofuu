// brain_worker_shim.js — the JS face of the coordinator-managed W_BRAIN.
//
// Compiled into the binary gzipped (`brain_worker_shim.js.gz`) and eval'd by
// `rt/brain_binding.rs` only when the worker backend is active: a codec-less
// Unix build, or `SOFUU_BRAIN_WORKER=1` in a QTSQ build. The native globals
// it calls are registered by that module.
(function () {
  'use strict';
  var S = globalThis.sofuu;
  if (!S || typeof __sofuu_brain_open !== 'function') return;
  var prevDesc = null;
  try { prevDesc = Object.getOwnPropertyDescriptor(S, 'memory'); } catch (e) {}
  if (prevDesc && prevDesc.value && prevDesc.value.__workerBacked) return;
  var FORCED = globalThis.__sofuu_brain_forced === true;
  var C = globalThis.Sofuu;
  if (FORCED && prevDesc && prevDesc.value && !prevDesc.get) {
    try { S.nativeMemory = prevDesc.value; } catch (e) {}
  }
  var M = {};
  try { S.memory = M; } catch (e) { M = S.memory; }
  var handles = Object.create(null);

  function loadNative() {
    if (S.nativeMemory) return S.nativeMemory;
    if (!FORCED || typeof __sofuu_native_load !== 'function') return null;
    try { delete S.memory; delete S.brain; } catch (e) {}
    if (C && C !== S) { try { delete C.memory; delete C.brain; } catch (e) {} }
    try { __sofuu_native_load('memory'); } catch (e) {}
    var nat = S.memory;
    if (nat && !nat.__workerBacked) {
      try { S.nativeMemory = nat; } catch (e) {}
    }
    try { S.memory = M; S.brain = M; } catch (e) {}
    if (C && C !== S) { try { C.memory = M; C.brain = M; } catch (e) {} }
    return S.nativeMemory || null;
  }

  function fail(code, message) {
    var e = new Error(message);
    e.code = code;
    return e;
  }
  function reply(raw, what) {
    var v;
    try { v = JSON.parse(raw); } catch (e) {
      throw fail('E_WORKER_PROTOCOL', 'brain worker ' + what + ' reply is not JSON');
    }
    if (!v || v.ok !== true) {
      throw fail((v && v.code) || 'E_WORKER_PROTOCOL',
                 (v && v.message) || ('brain worker ' + what + ' failed'));
    }
    return v.value;
  }
  function call(h, op, payload) {
    return reply(__sofuu_brain_call(h.__handle, op, JSON.stringify(payload || {})), op);
  }
  function vecOf(v) {
    return v ? Array.prototype.slice.call(v) : [];
  }
  function wrap(id, path, dim, space) {
    var h = { path: path, dim: dim, space: space };
    Object.defineProperty(h, '__handle', { value: id, enumerable: false });
    Object.defineProperty(h, '__adapter', { value: 'worker', enumerable: false });
    h.remember = function (vec, text, role, kvPageId, source) {
      return call(h, 'remember', {
        vec: vecOf(vec),
        text: text == null ? '' : String(text),
        role: role == null ? 'user' : String(role),
        kv_page_id: kvPageId | 0
      }).id;
    };
    h.recall = function (vec, k, queryText) {
      return call(h, 'recall', {
        vec: vecOf(vec),
        k: k | 0,
        query_text: typeof queryText === 'string' ? queryText : null
      }).hits || [];
    };
    h.rememberEntity = function (vec, text, name, etype) {
      return call(h, 'remember_entity', {
        vec: vecOf(vec),
        text: text == null ? '' : String(text),
        entity: name == null ? '' : String(name),
        entity_type: etype == null ? 'unknown' : String(etype)
      }).id;
    };
    h.rememberEntityTurn = function (vec, text, name, etype) {
      return call(h, 'remember_entity_turn', {
        vec: vecOf(vec),
        text: text == null ? '' : String(text),
        entity: name == null ? '' : String(name),
        entity_type: etype == null ? 'unknown' : String(etype)
      }).id;
    };
    h.forget = function (idx) { return !!call(h, 'forget', { id: idx | 0 }).ok; };
    h.pin = function (idx) { return !!call(h, 'pin', { id: idx | 0 }).ok; };
    h.unpin = function (idx) { return !!call(h, 'unpin', { id: idx | 0 }).ok; };
    h.markPositive = function (ids) {
      return call(h, 'mark_positive', Array.isArray(ids) ? { ids: ids } : { id: ids | 0 }).marked | 0;
    };
    h.decayTick = function (dt) {
      call(h, 'decay_tick', { dt_seconds: +dt });
      return true;
    };
    h.consolidate = function () { return call(h, 'consolidate', {}).consolidated | 0; };
    h.kvHints = function (vec, n) {
      return call(h, 'kv_hints', { vec: vecOf(vec), n: n === undefined ? 5 : (n | 0) }).hints || [];
    };
    h.list = function (opts) {
      var o = opts && typeof opts === 'object' ? opts : {};
      return JSON.stringify(call(h, 'list', {
        tier: o.tier,
        role: o.role,
        entity: o.entity,
        text: o.text,
        min_strength: o.minStrength !== undefined ? o.minStrength : o.min_strength,
        offset: o.offset | 0,
        limit: o.limit | 0
      }));
    };
    h.flush = function () {
      var v = call(h, 'flush', {});
      return !!(v && v.flushed);
    };
    h.stats = function () { return call(h, 'stats', {}); };
    h.count = function () { return call(h, 'stats', {}).count | 0; };
    h.inspect = function () { return JSON.stringify(call(h, 'stats', {})); };
    h.toJSON = function () { return { handle: id, dim: dim, adapter: 'worker' }; };
    h.close = function () {
      if (handles[id] !== h) return true;
      try { h.flush(); }
      finally {
        delete handles[id];
        __sofuu_brain_close(id);
      }
      return true;
    };
    handles[id] = h;
    return h;
  }

  M.open = function (path, dim, sid, opts) {
    var p = String(path == null ? '' : path);
    var space = sid == null ? '' : String(sid);
    var d = dim | 0;
    try {
      var nativeModes = !!(opts && (opts.readonly || opts.verify_full || opts.plaintext));
      var id = reply(__sofuu_brain_open(p, d, space, nativeModes), 'open');
      return handles[id] || wrap(id, p, d, space);
    } catch (e) {
      if (e && e.code === 'E_USE_NATIVE_QTSQ') {
        var nat = loadNative();
        if (nat && typeof nat.open === 'function') {
          return nat.open(path, dim, Object.assign({ space: sid }, opts));
        }
      }
      throw e;
    }
  };
  M.__workerBacked = true;
  if (typeof __sofuu_brain_info === 'function') {
    M.__workerInfo = function (handle) {
      if (handle && handle.__handle !== undefined) {
        return reply(__sofuu_brain_info(handle.__handle), 'info');
      }
      var keys = Object.keys(handles);
      return keys.length ? reply(__sofuu_brain_info(handles[keys[0]].__handle), 'info') : null;
    };
  }
  S.brain = M;
  if (C && C !== S) {
    try { C.memory = M; C.brain = M; } catch (e) {}
  }
})();
