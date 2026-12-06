/*
 * v2_ui/screens/models.js — local GGUF catalog and API profiles (V2-A5).
 *
 * The rows are real selectable model entries. `models.listLocal` is attempted
 * through the host; when the host does not expose a filesystem listing the
 * screen says so and shows the sample catalog instead of pretending it read
 * the device.
 */
(function () {
  'use strict';
  var g = globalThis;
  var ui = g.sofuu.ui;
  var T = g.SofuuTokens;
  var V = (g.SofuuV2 = g.SofuuV2 || {});
  var I = V.ui;

  var state = {
    local: [
      { name: 'sofuu-1-30b-q4.gguf', size: '18.4 GB', ctx: '32k', active: true },
      { name: 'llama-3.2-1b-q8.gguf', size: '1.3 GB', ctx: '8k', active: false },
      { name: 'qwen3-8b-q4.gguf', size: '4.9 GB', ctx: '32k', active: false }
    ],
    profiles: [
      { name: 'Local llama.cpp', detail: '127.0.0.1:8080 · chatml', active: false },
      { name: 'OpenRouter', detail: 'cloud · encrypted key', active: false }
    ],
    source: 'sample catalog',
    notice: null,
    probed: false
  };

  function sync() {
    if (typeof V.mount === 'function') V.mount();
  }

  function probe() {
    if (state.probed) return;
    state.probed = true;
    var B = g.SofuuAndroid;
    if (!B) {
      state.source = 'sample catalog · bridge.js is not loaded';
      return;
    }
    B.request('models.listLocal', {}, function (env) {
      if (env && env.ok && Array.isArray(env.items) && env.items.length) {
        state.local = env.items.map(function (it, i) {
          return {
            name: String(it.name || ('model-' + i + '.gguf')),
            size: it.size ? String(it.size) : '—',
            ctx: it.ctx ? String(it.ctx) : '—',
            active: i === 0
          };
        });
        state.source = 'device listing';
      } else if (env && env.ok) {
        state.source = 'sample catalog · no local models found';
      } else {
        state.source = 'sample catalog · host has no filesystem listing';
      }
      sync();
    });
  }

  function selectLocal(index) {
    for (var i = 0; i < state.local.length; i++) state.local[i].active = (i === index);
    state.notice = 'Selected ' + state.local[index].name;
    sync();
  }

  function selectProfile(index) {
    for (var i = 0; i < state.profiles.length; i++) state.profiles[i].active = (i === index);
    state.notice = 'Profile: ' + state.profiles[index].name;
    sync();
  }

  function localRow(id, model, index, t) {
    return ui.row(id, [
      ui.col(null, [
        ui.text(id + '_name', model.name, {
          size: T.type.bodyMedium, color: model.active ? t.accent : t.text, mono: true,
          weight: model.active ? 700 : 400, width: { fill: 1 }
        }),
        ui.text(id + '_meta', model.size + ' · ' + model.ctx + ' context', {
          size: T.type.labelSmall, color: t.muted, mono: true
        })
      ], { width: { fill: 1 }, gap: 2, align: 'stretch' }),
      ui.text(id + '_tag', model.active ? 'ACTIVE' : 'SELECT', {
        size: 9.5, color: model.active ? t.okStrong : t.muted, mono: true, weight: 700
      })
    ], {
      width: { fill: 1 },
      padding: { left: 12, right: 12, top: 10, bottom: 10 },
      gap: 0,
      align: 'center',
      foldBelow: 0,
      onClick: function () { selectLocal(index); }
    });
  }

  function profileRow(id, profile, index, t) {
    return ui.row(id, [
      ui.col(null, [
        ui.text(id + '_name', profile.name, {
          size: T.type.bodyMedium, color: profile.active ? t.accent : t.text, mono: true,
          width: { fill: 1 }
        }),
        ui.text(id + '_detail', profile.detail, {
          size: T.type.labelSmall, color: t.muted, mono: true
        })
      ], { width: { fill: 1 }, gap: 2, align: 'stretch' }),
      ui.text(id + '_tag', profile.active ? 'ACTIVE' : 'USE', {
        size: 9.5, color: profile.active ? t.ok : t.muted, mono: true, weight: 700
      })
    ], {
      width: { fill: 1 },
      padding: { left: 12, right: 12, top: 10, bottom: 10 },
      gap: 0,
      align: 'center',
      foldBelow: 0,
      onClick: function () { selectProfile(index); }
    });
  }

  function bar(id, fraction, t, env) {
    var width = Math.max(120, env.w - 72);
    var fill = Math.max(0, Math.min(width, Math.round(width * fraction)));
    return ui.row(id, [
      ui.col(id + '_fill', [], {
        width: fill,
        height: 8,
        style: { bg: t.accent, radius: I.radius4(4) }
      }),
      ui.spacer(null, { width: { fill: 1 }, height: 8 })
    ], {
      width: width, height: 8, gap: 0, align: 'center', foldBelow: 0,
      style: { bg: t.toggleOff, radius: I.radius4(4) }
    });
  }

  function build(env, t) {
    var cardStyle = { bg: t.card, border: t.border, border_width: 1, radius: I.radius4(14) };
    var localRows = [];
    for (var i = 0; i < state.local.length; i++) {
      localRows.push(localRow('model_local_' + i, state.local[i], i, t));
    }
    var profileRows = [];
    for (var j = 0; j < state.profiles.length; j++) {
      profileRows.push(profileRow('model_api_' + j, state.profiles[j], j, t));
    }
    return {
      title: 'Models',
      theme: env.dark ? 'dark' : 'light',
      root: ui.col('models', [
        V.shell.routeBar(t, 'Models', { sub: 'Local GGUF · cloud API profiles' }),
        ui.col('models_body', [
          ui.col('models_local_card', [
            ui.text('models_local_title', 'Local models', {
              size: T.type.titleSmall, color: t.text, mono: true, weight: 700
            }),
            ui.text('models_local_source', state.source, {
              size: T.type.labelSmall, color: t.muted, mono: true, wrap: true,
              padding: { top: 3, bottom: 8 }
            }),
            ui.col('models_local_rows', localRows, {
              width: { fill: 1 }, gap: 2, align: 'stretch'
            }),
            ui.text('models_memory_label', 'Memory footprint · 3.8 GB / 16 GB', {
              size: T.type.labelSmall, color: t.muted, mono: true,
              padding: { top: 12, bottom: 5 }
            }),
            bar('models_memory_bar', 0.24, t, env)
          ], { width: { fill: 1 }, padding: 14, gap: 0, align: 'stretch', style: cardStyle }),
          ui.col('models_api_card', [
            ui.text('models_api_title', 'Cloud API profiles', {
              size: T.type.titleSmall, color: t.text, mono: true, weight: 700,
              padding: { bottom: 8 }
            }),
            ui.col('models_api_rows', profileRows, {
              width: { fill: 1 }, gap: 2, align: 'stretch'
            }),
            ui.text('models_api_hint', 'Keys live in the Android Keystore on device; the emulator never stores them.', {
              size: T.type.labelSmall, color: t.muted, mono: true, wrap: true,
              padding: { top: 10 }
            })
          ], { width: { fill: 1 }, padding: 14, gap: 0, align: 'stretch', style: cardStyle }),
          ui.text('models_notice', state.notice || 'Choose a local file or an API profile.', {
            size: T.type.bodySmall, color: t.muted, mono: true, wrap: true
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

  V.models = { state: state, probe: probe, build: build };
})();
