/*
 * v2_ui/screens/settings.js — theme, usage ledger and secure host probes
 * (V2-A5). The API-key field is real but write-only: the value is never
 * copied into JS state or rendered, matching the Keystore contract.
 */
(function () {
  'use strict';
  var g = globalThis;
  var ui = g.sofuu.ui;
  var T = g.SofuuTokens;
  var V = (g.SofuuV2 = g.SofuuV2 || {});
  var I = V.ui;

  var state = { notice: null, keySet: false, lowMemory: null, loaded: false, probing: false, keyDraft: '' };

  function sync() {
    if (typeof V.mount === 'function') V.mount();
  }

  function isDark() {
    return !!(g.__v2 && g.__v2.dark);
  }

  function bridge() {
    return g.SofuuHost || g.SofuuAndroid;
  }

  function refresh() {
    if (state.loaded || state.probing) return;
    state.probing = true;
    var B = bridge();
    if (!B) {
      state.probing = false; state.loaded = true; state.notice = 'E_HOST_UNAVAILABLE';
      return;
    }
    B.request('settings.get', {}, function (env) {
      state.probing = false;
      state.loaded = true;
      if (env && env.ok) {
        var s = env.settings || {};
        var secrets = env.secrets || {};
        state.keySet = !!(secrets.apiKey || secrets.api_key || secrets.openaiApiKey);
        if (s.theme === 'dark' || s.theme === 'light') {
          if (g.__v2) g.__v2.dark = (s.theme === 'dark');
          if (g.__sofuu_emu_options) g.__sofuu_emu_options.theme = s.theme;
        }
      } else {
        state.notice = (env && env.code) ? String(env.code) : 'E_HOST_UNAVAILABLE';
      }
      sync();
    });
    B.request('memory.status', {}, function (env) {
      if (env && env.ok) state.lowMemory = !!env.lowMemory;
      sync();
    });
  }

  function saveKey() {
    var value = String(state.keyDraft || '').trim();
    if (!value) { state.notice = 'Enter an API key first.'; sync(); return; }
    var B = bridge();
    if (!B) { state.notice = 'E_HOST_UNAVAILABLE'; sync(); return; }
    B.request('settings.set', { key: 'apiKey', value: value }, function (env) {
      if (env && env.ok) {
        state.keySet = true;
        state.keyDraft = '';
        state.notice = 'API key stored in the secure store';
      } else {
        state.notice = 'Key not stored · ' + ((env && env.code) ? String(env.code) : 'E_HOST_UNAVAILABLE');
      }
      sync();
    });
  }

  function toggleTheme() {
    var dark = !isDark();
    if (g.__v2) g.__v2.dark = dark;
    if (g.__sofuu_emu_options) g.__sofuu_emu_options.theme = dark ? 'dark' : 'light';
    state.notice = dark ? 'Dark palette selected' : 'Light palette selected';
    var B = bridge();
    if (B) B.request('settings.set', { settings: { theme: dark ? 'dark' : 'light' } }, function (env) {
      if (!(env && env.ok)) state.notice = 'Theme not saved · ' + ((env && env.code) ? String(env.code) : 'E_HOST_UNAVAILABLE');
      sync();
    });
    sync();
  }

  function notify() {
    var B = bridge();
    if (!B) {
      state.notice = 'E_HOST_UNAVAILABLE';
      sync();
      return;
    }
    B.request('notify', { title: 'Sofuu', body: 'GPU shell notification probe' }, function (env) {
      state.notice = (env && env.ok)
        ? 'Notification delivered'
        : ((env && env.code) ? String(env.code) : 'E_NOTIFY');
      sync();
    });
  }

  function memory() {
    var B = bridge();
    if (!B) {
      state.notice = 'E_HOST_UNAVAILABLE';
      sync();
      return;
    }
    B.request('memory.status', {}, function (env) {
      if (env && env.ok) {
        state.lowMemory = !!env.lowMemory;
        state.notice = state.lowMemory ? 'Low memory reported by host' : 'Memory healthy';
      } else {
        state.notice = (env && env.code) ? String(env.code) : 'E_MEMORY';
      }
      sync();
    });
  }

  function stress() {
    var total = V.sessions.stress(1000);
    state.notice = 'Loaded ' + total + ' messages';
    V.shell.go('chat');
  }

  function row(id, title, detail, value, t, onClick, tone) {
    return ui.row(id, [
      ui.col(null, [
        ui.text(id + '_title', title, {
          size: T.type.bodyMedium, color: t.text, mono: true
        }),
        ui.text(id + '_detail', detail, {
          size: T.type.labelSmall, color: t.muted, mono: true, wrap: true
        })
      ], { width: { fill: 1 }, gap: 2, align: 'stretch' }),
      ui.text(id + '_value', value, {
        size: T.type.labelSmall,
        color: tone === 'err' ? t.errStrong : (tone === 'ok' ? t.okStrong : t.muted),
        mono: true,
        weight: 700
      })
    ], {
      width: { fill: 1 },
      padding: { left: 12, right: 12, top: 11, bottom: 11 },
      gap: 0,
      align: 'center',
      foldBelow: 0,
      onClick: onClick
    });
  }

  function tile(id, labelText, value, t) {
    return ui.col(id, [
      ui.text(id + '_label', labelText, {
        size: 9.5, color: t.muted, mono: true, weight: 700
      }),
      ui.text(id + '_value', value, {
        size: T.type.headlineMedium, color: t.text, mono: true, weight: 700,
        padding: { top: 3 }
      })
    ], {
      width: { fill: 1 },
      padding: 12,
      gap: 0,
      align: 'stretch',
      style: { bg: t.raised, border: t.border, border_width: 1, radius: I.radius4(12) }
    });
  }

  function build(env, t) {
    refresh();
    var stats = V.sessions.state.stats;
    var latency = stats.turns ? (stats.ms / stats.turns).toFixed(1) + ' ms' : '—';
    var cardStyle = { bg: t.card, border: t.border, border_width: 1, radius: I.radius4(14) };
    var remote = V.remote && V.remote.state ? V.remote.state : null;
    var backend = remote && remote.status === 'connected' ? (remote.host || 'Remote host') : 'On-device';
    return {
      title: 'Settings',
      theme: env.dark ? 'dark' : 'light',
      root: ui.col('settings', [
        V.shell.routeBar(t, 'Settings', { sub: 'Theme · ledger · secure host probes' }),
        ui.col('settings_body', [
          ui.col('settings_usage', [
            ui.text('settings_usage_title', 'Usage ledger', {
              size: T.type.titleSmall, color: t.text, mono: true, weight: 700,
              padding: { bottom: 10 }
            }),
            ui.row('settings_tiles', [
              tile('settings_tokens', 'TOKENS', String(stats.tokens), t),
              tile('settings_latency', 'AVG TURN', latency, t),
              tile('settings_turns', 'TURNS', String(stats.turns), t)
            ], { width: { fill: 1 }, gap: 8, align: 'stretch', foldBelow: 0 })
          ], { width: { fill: 1 }, padding: 14, gap: 0, align: 'stretch', style: cardStyle }),
          ui.col('settings_rows', [
            row('settings_theme', 'Appearance', 'Light and dark share the same token atlas',
              isDark() ? 'Dark' : 'Light', t, toggleTheme, 'ok'),
            row('settings_backend', 'Backend', 'Local store or paired Mac',
              backend, t, function () {
                state.notice = 'Switch backends from Remote Mac.';
                sync();
              }, 'ok'),
            row('settings_notify', 'Notification probe', 'Calls the host notify service',
              'Test', t, notify, 'muted'),
            row('settings_memory', 'Memory pressure', 'Asks the host for low-memory state',
              state.lowMemory === null ? 'Check' : (state.lowMemory ? 'LOW' : 'OK'), t, memory,
              state.lowMemory ? 'err' : 'muted'),
            row('settings_stress', 'Virtualized transcript', 'Load 1,000 messages into the chat list',
              'Load 1k', t, stress, 'muted')
          ], { width: { fill: 1 }, gap: 2, align: 'stretch', style: cardStyle }),
          ui.col('settings_key_card', [
            ui.text('settings_key_title', 'API key', {
              size: T.type.titleSmall, color: t.text, mono: true, weight: 700
            }),
            ui.text('settings_key_hint', 'Write-only: the value is sent to the host secure store and never rendered back.', {
              size: T.type.labelSmall, color: t.muted, mono: true, wrap: true,
              padding: { top: 3, bottom: 8 }
            }),
            ui.textArea('settings_key', 'sk-…', {
              rows: 1,
              height: 48,
              secure: true,
              onChange: function (v) { state.keyDraft = String(v || ''); }
            }),
            ui.row('settings_key_actions', [
              ui.button('settings_key_save', 'Save key', {
                tone: 'info', height: 44, width: 104,
                onClick: saveKey
              })
            ], { width: { fill: 1 }, gap: 8, align: 'center', foldBelow: 0, padding: { top: 8 } }),
            ui.text('settings_key_state', state.keySet ? 'Stored in the secure store' : 'Not configured', {
              size: T.type.labelSmall,
              color: state.keySet ? t.ok : t.muted,
              mono: true,
              padding: { top: 6 }
            })
          ], { width: { fill: 1 }, padding: 14, gap: 0, align: 'stretch', style: cardStyle }),
          ui.text('settings_notice', state.notice || 'Settings apply to the current shell.', {
            size: T.type.bodySmall,
            color: (state.notice && state.notice.indexOf('E_') === 0) ? t.err : t.muted,
            mono: true,
            wrap: true
          })
        ], {
          width: { fill: 1 },
          height: { fill: 1 },
          padding: { left: 18, right: 18, top: 6, bottom: 18 },
          gap: 12,
          align: 'stretch',
          scrollable: true
        })
      ], {
        width: { fill: 1 },
        height: { fill: 1 },
        gap: 0,
        align: 'stretch',
        padding: { top: env.top, bottom: env.bottom },
        style: { bg: t.bg }
      })
    };
  }

  V.settings = { state: state, build: build, toggleTheme: toggleTheme };
})();
