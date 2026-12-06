/*
 * v2_ui/composer.js — the floating frosted composer (V2-A4).
 *
 * The card owns the only editable field in the shell. Host actions are real:
 * `file.pick` and `mic.start` go through `SofuuAndroid` and render the typed
 * envelope the host returned. There is no fabricated success.
 */
(function () {
  'use strict';
  var g = globalThis;
  var ui = g.sofuu.ui;
  var T = g.SofuuTokens;
  var V = (g.SofuuV2 = g.SofuuV2 || {});
  var I = V.ui;

  var state = { draft: '', voice: false, voiceNotice: null, file: null, notice: null };

  /* Live mic amplitude signal. `fx.voiceOrb` subscribes to it and pushes a
   * `set_fx_amplitude` patch, so a 30 Hz host event never rebuilds the
   * scene. AndroidBridge emits `voice_amplitude`; the emulator's synthetic
   * mic simply never emits one (the orb settles at 0%). */
  var amplitude = {
    _value: 0,
    _subs: [],
    get: function () { return this._value; },
    set: function (v) {
      var next = Math.max(0, Math.min(1, Number(v) || 0));
      if (Math.abs(next - this._value) < 0.001) return;
      this._value = next;
      for (var i = 0; i < this._subs.length; i++) {
        try { this._subs[i](next); } catch (e) { /* one subscriber */ }
      }
    },
    subscribe: function (fn, immediate) {
      if (typeof fn !== 'function') return function () {};
      this._subs.push(fn);
      if (immediate) fn(this._value);
      var self = this;
      return function () {
        var at = self._subs.indexOf(fn);
        if (at >= 0) self._subs.splice(at, 1);
      };
    }
  };
  var amplitudeBound = false;

  function bindAmplitude() {
    if (amplitudeBound) return;
    if (!g.SofuuAndroid || typeof g.SofuuAndroid.on !== 'function') return;
    amplitudeBound = true;
    g.SofuuAndroid.on('voice_amplitude', function (payload) {
      amplitude.set(payload && payload.amplitude);
    });
  }

  function sync() {
    if (typeof V.mount === 'function') V.mount();
  }

  function host(action, args, onDone) {
    var B = g.SofuuAndroid;
    if (!B) {
      onDone({ ok: false, code: 'E_HOST_UNAVAILABLE', message: 'bridge.js is not loaded' });
      return;
    }
    B.request(action, args, onDone);
  }

  function send() {
    var body = String(state.draft || '').trim();
    if (!body) {
      state.notice = 'Type a message first.';
      sync();
      return;
    }
    state.notice = null;
    if (V.sessions.send(body)) {
      state.draft = '';
      state.file = null;
    }
    sync();
  }

  function attach() {
    state.notice = 'Opening file picker…';
    sync();
    host('file.pick', { types: ['*/*'] }, function (env) {
      if (env && env.ok) {
        var name = (env.name || env.path || 'file');
        state.file = String(name);
        state.notice = 'Attached: ' + state.file;
      } else {
        state.notice = (env && env.code) ? String(env.code) : 'E_FILE_PICK';
      }
      sync();
    });
  }

  function stopVoice() {
    host('mic.stop', { reason: 'user' }, function () {
      state.voice = false;
      state.voiceNotice = null;
      amplitude.set(0);
      sync();
    });
  }

  function startVoice() {
    if (state.voice) {
      stopVoice();
      return;
    }
    state.voiceNotice = 'Requesting microphone…';
    sync();
    host('mic.start', { sampleRate: 16000, channels: 1 }, function (env) {
      if (env && env.ok) {
        state.voice = true;
        state.voiceNotice = env.pending ? 'Listening…' : 'Listening · 16 kHz mono';
        bindAmplitude();
        amplitude.set(0);
      } else {
        state.voice = false;
        state.voiceNotice = (env && env.code) ? String(env.code) : 'E_MIC';
        if (env && env.pending) state.voiceNotice = 'Listening…';
      }
      sync();
    });
  }

  function orb(t) {
    var node = ui.col('voice_orb', [
      I.mic(t.onAccent)
    ], {
      width: 64,
      height: 64,
      align: 'center',
      gap: 0,
      style: { bg: t.accent, radius: I.radius4(32) }
    });
    if (g.sofuu.fx && g.sofuu.fx.voiceOrb) {
      g.sofuu.fx.voiceOrb(node, { amplitude: amplitude, color: t.accent, size: 64 });
    }
    return node;
  }

  function voiceSheet(t) {
    return ui.col('voice_sheet', [
      ui.row('voice_header', [
        ui.text('voice_title', state.voice ? 'Listening' : 'Microphone', {
          size: T.type.titleMedium, color: t.text, mono: true, weight: 700,
          width: { fill: 1 }
        }),
        ui.text('voice_stop_label', 'Stop', {
          size: T.type.labelMedium, color: t.err, mono: true, weight: 700
        })
      ], {
        width: { fill: 1 }, height: 48, gap: 0, align: 'center', foldBelow: 0,
        onClick: stopVoice
      }),
      ui.row('voice_body', [
        orb(t),
        ui.col(null, [
          ui.text('voice_status', state.voiceNotice || (state.voice ? 'Listening…' : 'Microphone is off'), {
            size: T.type.bodySmall, color: t.muted, mono: true, wrap: true
          }),
          ui.text('voice_hint', 'Amplitude streams while the mic is active; Stop returns to 0% idle.', {
            size: T.type.labelSmall, color: t.muted, mono: true, wrap: true,
            padding: { top: 6 }
          })
        ], { width: { fill: 1 }, gap: 0, align: 'stretch', padding: { left: 14 } })
      ], { width: { fill: 1 }, gap: 0, align: 'center', padding: { top: 12 }, foldBelow: 0 })
    ], {
      width: { fill: 1 },
      padding: 14,
      gap: 0,
      align: 'stretch',
      style: { bg: t.raised, border: t.border, border_width: 1, radius: I.radius4(18) }
    });
  }

  function chips(t) {
    var kids = [];
    if (state.file) {
      kids.push(ui.row('composer_file', [
        I.attach(t.muted),
        ui.text('composer_file_name', state.file, {
          size: T.type.labelSmall, color: t.muted, mono: true,
          width: { fill: 1 }, padding: { left: 4 }
        })
      ], {
        padding: { left: 10, right: 10, top: 5, bottom: 5 },
        gap: 0,
        align: 'center',
        foldBelow: 0,
        style: { bg: t.codeChip, radius: I.radius4(999) },
        onClick: function () { state.file = null; sync(); }
      }));
    }
    if (state.notice) {
      kids.push(ui.text('composer_notice', state.notice, {
        size: T.type.labelSmall,
        color: state.notice.indexOf('E_') === 0 ? t.err : t.muted,
        mono: true,
        width: { fill: 1 },
        wrap: true
      }));
    }
    if (!kids.length) return null;
    return ui.row('composer_chips', kids, {
      width: { fill: 1 },
      gap: 8,
      align: 'center',
      foldBelow: 0,
      padding: { left: 2, right: 2, bottom: 6 }
    });
  }

  function card(t) {
    var ink = t.dark ? t.muted : t.text;
    var kids = [];
    var chipRow = chips(t);
    if (chipRow) kids.push(chipRow);
    kids.push(ui.textArea('chat_input', 'Message Sofuu…  @files  /commands', {
      value: state.draft,
      rows: 1,
      height: 48,
      onChange: function (value) { state.draft = String(value || ''); },
      onSubmit: function (value) {
        state.draft = String(value || '');
        send();
      }
    }));
    kids.push(ui.row('chat_actions', [
      I.iconButton('chat_attach', I.attach(ink), { size: 48, onClick: attach }),
      I.iconButton('chat_mic', I.mic(state.voice ? t.err : ink), { size: 48, onClick: startVoice }),
      ui.spacer(null, { width: { fill: 1 }, height: 1 }),
      ui.text('chat_mode', 'agent · ask', {
        size: T.type.labelSmall, color: t.muted, mono: true, padding: { right: 8 }
      }),
      I.send('chat_send', t, send)
    ], { width: { fill: 1 }, gap: 2, align: 'center', foldBelow: 0, padding: { top: 4 } }));
    var node = ui.col('chat_composer', kids, {
      width: { fill: 1 },
      padding: { left: 12, right: 12, top: 8, bottom: 8 },
      gap: 0,
      align: 'stretch',
      style: { bg: t.card, border: t.border, border_width: 1, radius: I.radius4(16) }
    });
    if (g.sofuu.fx && g.sofuu.fx.backdropBlur) {
      g.sofuu.fx.backdropBlur(node, { blur: 18 });
    }
    return node;
  }

  function build(t) {
    var kids = [];
    if (state.voice || state.voiceNotice) kids.push(voiceSheet(t));
    kids.push(card(t));
    return ui.col('composer', kids, {
      width: { fill: 1 },
      padding: { left: 10, right: 10, top: 6, bottom: 6 },
      gap: 8,
      align: 'stretch'
    });
  }

  V.composer = {
    state: state,
    amplitude: amplitude,
    build: build,
    send: send,
    startVoice: startVoice,
    stopVoice: stopVoice
  };
})();
