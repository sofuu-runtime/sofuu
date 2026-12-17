/*
 * v2_ui/sessions.js — shared chat/session store for the GPU shell (V2-A3).
 *
 * The store is deliberately plain JS with no host dependency: the local and
 * remote backends both feed it through `append`/`stream`, and the emulator
 * journey can drive it without an Android runtime. Message kinds are:
 *
 *   text  { text }
 *   code  { lang, text }
 *   diff  { lines: [{ sign: ' '|'-'|'+', text }] }
 *   tool  { tool: { name, args, status: pending|approved|denied|always } }
 *
 * `sync()` only asks the shell to remount; rendering never mutates the store.
 */
(function () {
  'use strict';
  var g = globalThis;
  var V = (g.SofuuV2 = g.SofuuV2 || {});

  var seq = 0;
  var state = {
    list: [],
    active: null,
    stats: { tokens: 0, ms: 0, turns: 0 }
  };

  function sync() {
    if (typeof V.mount === 'function') V.mount();
  }

  function nextId() {
    seq += 1;
    return 's' + seq;
  }

  function sample() {
    return {
      id: nextId(),
      title: 'GPU parity review',
      remote: false,
      messages: [
        { role: 'user', kind: 'text', text: 'Show me the latest GPU parity run.' },
        {
          role: 'assistant',
          kind: 'text',
          text: 'Metal and desktop GL agree on every pipeline case. The component scene only differs on antialiased edges (mask_diff=0). 🌍'
        },
        {
          role: 'assistant',
          kind: 'code',
          lang: 'sh',
          text: 'make ui-gl-parity\n# 2 passed; max=0 on primitives'
        },
        {
          role: 'assistant',
          kind: 'diff',
          lines: [
            { sign: '-', text: 'let scale = cap.unwrap_or(1.0);' },
            { sign: '+', text: 'let scale = cap.unwrap_or(1.0).min(device.scale);' },
            { sign: ' ', text: '// physical pixels, not an upscale' }
          ]
        },
        {
          role: 'assistant',
          kind: 'tool',
          tool: {
            name: 'run_ui_goldens',
            args: '--platform android --device budget-small',
            status: 'pending'
          }
        }
      ]
    };
  }

  function ensure() {
    if (!state.list.length) {
      if (deviceAgent()) {
        /* A real device starts empty; fabricated history belongs to the
         * emulator fixture, not to someone's phone. */
        var fresh = { id: nextId(), title: 'New chat', remote: false, messages: [] };
        state.list.push(fresh);
        state.active = fresh.id;
      } else {
        state.list.push(sample());
        state.active = state.list[0].id;
      }
    }
    return current();
  }

  function current() {
    if (!state.list.length) return ensure();
    for (var i = 0; i < state.list.length; i++) {
      if (state.list[i].id === state.active) return state.list[i];
    }
    state.active = state.list[0].id;
    return state.list[0];
  }

  function newSession() {
    var s = { id: nextId(), title: 'New chat', remote: false, messages: [] };
    state.list.unshift(s);
    state.active = s.id;
    sync();
    return s;
  }

  function findTool() {
    var s = current();
    for (var i = s.messages.length - 1; i >= 0; i--) {
      var m = s.messages[i];
      if (m.kind === 'tool' && m.tool && m.tool.status === 'pending') {
        return { session: s, index: i, message: m };
      }
    }
    return null;
  }

  function append(message) {
    var s = current();
    s.messages.push(message);
    return s;
  }

  /** True on a real app host (Android, macOS, iOS, Linux, Windows), where the
   *  shared runtime agent can run. sofuu-emu keeps the deterministic store so
   *  journeys stay offline, and desktop/emulator bundles keep the sample history.
   *  `sofuu-desktop-shell` also fills `__sofuu_emu_device` for layout geometry
   *  (window size is a device), so the desktop-shell opt-in overrides that
   *  emulator guard; a pure emu run (no desktop-shell flag) stays offline. */
  function deviceAgent() {
    var host = g.__v2 && g.__v2.host;
    return !!((host === 'android' || host === 'macos' || host === 'ios' ||
      host === 'linux' || host === 'windows') &&
      (!g.__sofuu_emu_device || g.__sofuu_desktop_shell === true) &&
      g.sofuu && g.sofuu.agent && typeof g.sofuu.agent.run === 'function');
  }

  /** Real on-device turn through the shared runtime agent loop. Tools pause
   *  on the same `tool` messages the emulator store uses, so the HITL card
   *  is identical; a provider/config failure is rendered, never replaced by
   *  a fabricated answer. */
  function runAgent(session, text) {
    var pending = { role: 'assistant', kind: 'text', text: 'Thinking…' };
    session.messages.push(pending);
    sync();
    var opts = {
      permissionProfile: 'prompt',
      agentsMd: false,
      onApproval: function (name, args, id) {
        return new Promise(function (resolve) {
          session.messages.push({
            role: 'assistant',
            kind: 'tool',
            tool: {
              name: String(name),
              args: (typeof args === 'string') ? args : JSON.stringify(args || {}),
              status: 'pending',
              approvalId: id,
              _resolve: resolve
            }
          });
          sync();
        });
      }
    };
    var def = {
      name: 'chat',
      system: 'You are Sofuu, a concise on-device assistant. Answer in the user\'s language and keep replies short.'
    };
    try {
      g.sofuu.agent.run(def, text, opts).then(function (res) {
        var answer = (res && res.answer != null) ? String(res.answer) : '';
        pending.text = answer || '(no response)';
        if (res && res.usage) {
          var used = Number(res.usage.total_tokens || res.usage.output_tokens || 0) || 0;
          state.stats.tokens += used;
        }
        sync();
      }).catch(function (err) {
        var code = (err && (err.code || err.message)) || String(err);
        pending.text = 'Engine error: ' + code;
        sync();
      });
    } catch (e) {
      pending.text = 'Engine error: ' + String((e && (e.code || e.message)) || e);
      sync();
    }
  }

  function replyFor(text) {
    var lower = String(text || '').toLowerCase();
    if (lower.indexOf('diff') >= 0) {
      return {
        role: 'assistant',
        kind: 'text',
        text: 'The diff is one clamp: the capture scale now stops at the device scale instead of inventing 2x on a 1x panel.'
      };
    }
    if (lower.indexOf('parity') >= 0 || lower.indexOf('gpu') >= 0) {
      return {
        role: 'assistant',
        kind: 'text',
        text: 'Parity is green: 2/2 Metal↔GL cases, primitives at max=0, and the component scene differs only on AA edges.'
      };
    }
    return {
      role: 'assistant',
      kind: 'text',
      text: 'Recorded. This reply is local to the emulator session store; a paired Mac would stream the same envelope through /v1/sessions.'
    };
  }

  function send(text) {
    var body = String(text || '').trim();
    if (!body) return false;
    var s = current();
    s.messages.push({ role: 'user', kind: 'text', text: body });
    if (s.title === 'New chat') s.title = body.slice(0, 28);
    state.stats.tokens += Math.max(1, Math.round(body.length / 4));
    state.stats.turns += 1;
    state.stats.ms += 18;
    if (deviceAgent()) {
      runAgent(s, body);
      sync();
      return true;
    }
    var mine = ++seq;
    // A real backend would stream here; the emulator uses a bounded timer so
    // the journey can wait for the settled frame deterministically.
    setTimeout(function () {
      if (mine !== seq) return;
      var reply = replyFor(body);
      s.messages.push(reply);
      state.stats.tokens += Math.max(1, Math.round(reply.text.length / 4));
      sync();
    }, 320);
    sync();
    return true;
  }

  function approve(decision) {
    var found = findTool();
    if (!found) return false;
    var tool = found.message.tool;
    tool.status = decision;
    /* Settle the runtime agent's approval promise (Android path). */
    if (typeof tool._resolve === 'function') {
      var verdict = decision === 'denied'
        ? false
        : (decision === 'always' ? { allow: true, always: true } : true);
      try { tool._resolve(verdict); } catch (e) { /* already settled */ }
      delete tool._resolve;
    }
    found.session.messages.push({
      role: 'system',
      kind: 'text',
      text: decision === 'denied'
        ? 'Denied: ' + found.message.tool.name
        : 'Approved: ' + found.message.tool.name + ' (' + decision + ')'
    });
    state.stats.turns += 1;
    sync();
    return true;
  }

  /** 1,000-message virtualisation fixture for the A4 perf/audit gate. */
  function stress(count) {
    var s = current();
    var n = Math.max(1, Number(count) || 1000);
    for (var i = 0; i < n; i++) {
      s.messages.push({
        role: i % 2 ? 'assistant' : 'user',
        kind: 'text',
        text: 'Streamed message ' + (i + 1) + ': layout stays incremental at 120 Hz.'
      });
    }
    s.title = n.toLocaleString ? n.toLocaleString() + '-message stress' : n + '-message stress';
    sync();
    return s.messages.length;
  }

  function setRemote(remote) {
    current().remote = !!remote;
    sync();
  }

  V.sessions = {
    state: state,
    ensure: ensure,
    current: current,
    newSession: newSession,
    send: send,
    approve: approve,
    pending: findTool,
    stress: stress,
    setRemote: setRemote,
    sync: sync
  };
})();
