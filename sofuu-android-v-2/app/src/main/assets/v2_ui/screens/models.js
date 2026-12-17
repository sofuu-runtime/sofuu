/*
 * v2_ui/screens/models.js — local GGUF catalog and API profiles (V2-A5).
 *
 * The rows are real selectable model entries. `models.listLocal` is attempted
 * through the host; when the host does not expose a filesystem listing the
 * screen says so and shows no fabricated local models.
 */
(function () {
  'use strict';
  var g = globalThis;
  var ui = g.sofuu.ui;
  var T = g.SofuuTokens;
  var V = (g.SofuuV2 = g.SofuuV2 || {});
  var I = V.ui;

  var state = {
    local: [],
    profiles: [],
    source: 'not probed',
    notice: null,
    probed: false,
    profile: '',
    memory: null
  };

  function sync() {
    if (typeof V.mount === 'function') V.mount();
  }

  function humanSize(bytes) {
    if (typeof bytes !== 'number' || !isFinite(bytes) || bytes <= 0) return '—';
    if (bytes >= 1073741824) return (bytes / 1073741824).toFixed(1) + ' GB';
    if (bytes >= 1048576) return Math.round(bytes / 1048576) + ' MB';
    if (bytes >= 1024) return Math.round(bytes / 1024) + ' KB';
    return bytes + ' B';
  }

  function noteFailure(prefix, env) {
    state.source = prefix + ' · ' + ((env && env.code) ? String(env.code) : 'E_HOST_UNAVAILABLE');
  }

  function probe() {
    if (state.probed) return;
    state.probed = true;
    var B = g.SofuuHost || g.SofuuAndroid;
    if (!B) {
      state.source = 'host bridge unavailable';
      return;
    }
    B.request('models.listLocal', {}, function (env) {
      if (env && env.ok && Array.isArray(env.items)) {
        state.local = env.items.map(function (it) {
          var size = '—';
          if (it.sizeText) size = String(it.sizeText);
          else if (typeof it.size === 'number') size = humanSize(it.size);
          return {
            name: String(it.name || 'model'),
            size: size,
            ctx: it.ctx ? String(it.ctx) : '—',
            active: false
          };
        });
        state.source = env.items.length
          ? 'device listing · ' + env.items.length + ' file(s)'
          : 'no local models — copy a .gguf into the app models directory';
      } else {
        state.local = [];
        noteFailure('models.listLocal failed', env);
      }
      sync();
    });
    B.request('memory.status', {}, function (env) {
      if (env && env.ok) {
        state.memory = {
          lowMemory: !!env.lowMemory,
          availMem: Number(env.availMem) || 0,
          totalMem: Number(env.totalMem) || 0
        };
      }
      sync();
    });
    B.request('settings.get', {}, function (env) {
      var all = (env && env.ok && env.settings) || {};
      var parsed = [];
      if (all.modelProfiles) {
        try { parsed = JSON.parse(String(all.modelProfiles)); } catch (e) { parsed = []; }
      }
      if (!Array.isArray(parsed)) parsed = [];
      state.profile = String(all['models.profile'] || '');
      state.profiles = parsed.map(function (p) {
        return {
          id: String(p.id || p.name || ''),
          name: String(p.name || p.id || 'Profile'),
          detail: String(p.detail || p.provider || 'cloud API profile'),
          active: String(p.id || p.name || '') === state.profile
        };
      });
      sync();
    });
  }

  function selectLocal(index) {
    for (var i = 0; i < state.local.length; i++) state.local[i].active = (i === index);
    var picked = state.local[index];
    state.notice = 'Selected ' + picked.name;
    var B = g.SofuuHost || g.SofuuAndroid;
    if (B) {
      B.request('models.selectprofile', { profile: 'local:' + picked.name, model: picked.name }, function (env) {
        state.notice = (env && env.ok)
          ? ('Selected ' + picked.name)
          : ('Selection not persisted · ' + ((env && env.code) ? String(env.code) : 'E_HOST_UNAVAILABLE'));
        sync();
      });
    }
    sync();
  }

  function selectProfile(index) {
    for (var i = 0; i < state.profiles.length; i++) state.profiles[i].active = (i === index);
    var picked = state.profiles[index];
    state.notice = 'Profile: ' + picked.name;
    var B = g.SofuuHost || g.SofuuAndroid;
    if (B) {
      B.request('models.selectprofile', { profile: String(picked.id || picked.name) }, function (env) {
        state.notice = (env && env.ok)
          ? ('Profile: ' + picked.name)
          : ('Profile not saved · ' + ((env && env.code) ? String(env.code) : 'E_HOST_UNAVAILABLE'));
        sync();
      });
    }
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
    if (!state.profiles.length) {
      profileRows.push(ui.text('models_api_empty', 'No API profiles configured. Keys set in Settings stay in the secure store and are never rendered.', {
        size: T.type.labelSmall, color: t.muted, mono: true, wrap: true
      }));
    }
    if (!state.local.length && state.probed) {
      localRows.push(ui.text('models_local_empty', 'No local model files found.', {
        size: T.type.labelSmall, color: t.muted, mono: true, wrap: true
      }));
    }
    var memTotal = state.memory ? state.memory.totalMem : 0;
    var memUsed = state.memory ? Math.max(0, state.memory.totalMem - state.memory.availMem) : 0;
    var memLabel = (state.memory && memTotal)
      ? ('Memory footprint · ' + humanSize(memUsed) + ' / ' + humanSize(memTotal))
      : 'Memory footprint · unavailable';
    var memFraction = memTotal ? Math.min(1, memUsed / memTotal) : 0;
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
            ui.text('models_memory_label', memLabel, {
              size: T.type.labelSmall, color: t.muted, mono: true,
              padding: { top: 12, bottom: 5 }
            }),
            bar('models_memory_bar', memFraction, t, env)
          ], { width: { fill: 1 }, padding: 14, gap: 0, align: 'stretch', style: cardStyle }),
          ui.col('models_api_card', [
            ui.text('models_api_title', 'Cloud API profiles', {
              size: T.type.titleSmall, color: t.text, mono: true, weight: 700,
              padding: { bottom: 8 }
            }),
            ui.col('models_api_rows', profileRows, {
              width: { fill: 1 }, gap: 2, align: 'stretch'
            }),
            ui.text('models_api_hint', 'Keys live in the platform secure store; the emulator never stores them.', {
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
