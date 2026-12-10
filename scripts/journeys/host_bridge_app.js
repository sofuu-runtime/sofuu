// U4 host-bridge fixture (`sofuu ui emu --headless --host-bridge`).
//
// Uses the exact contract `v2_ui/bridge.js` exposes: `SofuuAndroid.available`
// and `invoke(action, args)` returning the typed envelope. Buttons re-probe
// one service after the journey has injected a deterministic fault.
(function () {
  'use strict';

  var g = globalThis;
  var ui = g.sofuu.ui;

  /* The v2 bundle loads `v2_ui/bridge.js`; this standalone fixture keeps the
   * same envelope contract and prefers the canonical host entry point, falling
   * back to the legacy Android alias. */
  function hostFn() {
    if (typeof g.__sofuu_host_invoke === 'function') return g.__sofuu_host_invoke;
    return typeof g.__sofuu_android_invoke === 'function'
      ? g.__sofuu_android_invoke
      : null;
  }

  function call(action, args) {
    var fn = hostFn();
    if (!fn) return { ok: false, code: 'E_HOST_UNAVAILABLE' };
    try {
      var raw = fn(String(action), JSON.stringify(args || {}));
      if (raw === null || raw === undefined) {
        return { ok: false, code: 'E_HOST_NO_RESULT' };
      }
      return JSON.parse(String(raw));
    } catch (e) {
      return { ok: false, code: 'E_HOST_BRIDGE', message: String(e) };
    }
  }

  var probe = ui.text('host_probe', 'boot', { size: 13, wrap: true });

  function show(text) {
    probe.set(text);
  }

  function code(result) {
    return result.ok ? 'ok' : String(result.code || 'E_HOST');
  }

  function probeAll() {
    var out = [];
    out.push('available:' + (hostFn() ? 'yes' : 'no'));
    out.push('write:' + code(call('clipboard.write', { text: 'hello' })));
    out.push('read:' + (call('clipboard.read').text || ''));
    out.push('file:' + code(call('file.pick', { suggestedName: 'note.txt' })));
    out.push('mic:' + code(call('mic.start')));
    out.push('notify:' + code(call('notify', { title: 'probe' })));
    out.push('http:' + code(call('http.request', { url: 'https://example.test/state' })));
    show(out.join(' '));
  }

  function probeOne(action, args, label) {
    var r = call(action, args);
    var extra = '';
    if (r.height !== undefined) extra += '(h=' + r.height + ')';
    if (r.lowMemory !== undefined) extra += '(low=' + r.lowMemory + ')';
    if (r.status !== undefined && r.status !== 200) extra += '(s=' + r.status + ')';
    show(label + ':' + code(r) + extra);
  }

  ui.app('Host bridge', { theme: 'light' }).add(
    ui.col('host_root', [
      probe,
      ui.button('probe_all', 'Probe all', { onClick: probeAll }),
      ui.button('probe_mic', 'Mic', {
        onClick: function () { probeOne('mic.start', {}, 'mic'); },
      }),
      ui.button('probe_file', 'File', {
        onClick: function () { probeOne('file.pick', {}, 'file'); },
      }),
      ui.button('probe_http', 'HTTP', {
        onClick: function () {
          probeOne('http.request', { url: 'https://example.test/state' }, 'http');
        },
      }),
      ui.button('probe_sse', 'SSE', {
        onClick: function () {
          probeOne('http.request', { url: 'https://example.test/sse', stream: true }, 'sse');
        },
      }),
      ui.button('probe_ime', 'IME', {
        onClick: function () { probeOne('ime.show', {}, 'ime'); },
      }),
      ui.button('probe_mem', 'Memory', {
        onClick: function () { probeOne('memory.status', {}, 'mem'); },
      }),
    ]),
  ).mount();

  probeAll();
})();
