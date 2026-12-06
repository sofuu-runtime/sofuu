/*
 * desktop.js — the native sofuu-desktop shell layout.
 *
 * Evaluated after the real `sofuu-android-v-2/app/src/main/assets/v2_ui`
 * bundle. On a wide (desktop) viewport it wraps the same v2 route scene in a
 * persistent sidebar, so the desktop app and the Android app are one
 * `sofuu.ui` tree rendered by `sofuu_ui_*` — there is no React/WebView layer
 * in this shell. Below 820 px it falls back to the phone layout unchanged.
 *
 * The Tauri/React app remains an optional companion (PLAN-DESKTOP features
 * such as the diff view and keychain-backed settings); this file is the
 * convergence surface that owns the primary render.
 */
(function () {
  'use strict';
  var g = globalThis;
  var ui = g.sofuu && g.sofuu.ui;
  var T = g.SofuuTokens;
  var V = g.SofuuV2;
  if (!ui || !T || !V || !V.shell || !V.home) return;

  var ROUTES = [
    ['home', 'Home', 'Starter prompts and the current thread'],
    ['chat', 'Chat', 'Transcript, diffs and tool approvals'],
    ['remote', 'Remote Mac', 'Pair, reconnect and replay telemetry'],
    ['models', 'Models', 'Local GGUF files and API profiles'],
    ['settings', 'Settings', 'Theme, usage ledger and secure keys']
  ];

  /* Capture the phone build before replacing the public hook. `app.js`'s
   * mount() reads V.build, so overriding it is the only layout seam. */
  var phoneBuild = V.build;

  function activeRoute() {
    var state = V.shell.state || {};
    return state.route === 'drawer' ? (state.returnTo || 'home') : (state.route || 'home');
  }

  function go(route) {
    V.shell.go(route);
  }

  function navRow(id, label, desc, route, t, active) {
    return ui.row('desktop_nav_' + id, [
      ui.col('desktop_nav_' + id + '_text', [
        ui.text('desktop_nav_' + id + '_label', label, {
          size: T.type.bodyLarge,
          color: active ? t.accentHover : t.text,
          mono: true,
          weight: active ? 700 : 400,
          width: { fill: 1 }
        }),
        ui.text('desktop_nav_' + id + '_desc', desc, {
          size: T.type.labelSmall,
          color: t.muted,
          mono: true,
          width: { fill: 1 },
          wrap: true
        })
      ], { width: { fill: 1 }, gap: 1, align: 'stretch' }),
      active ? ui.text('desktop_nav_' + id + '_dot', '•', {
        size: T.type.bodyLarge, color: t.accentHover, mono: true
      }) : ui.spacer(null, { width: 1, height: 1 })
    ], {
      width: { fill: 1 },
      padding: { left: 12, right: 12, top: 8, bottom: 8 },
      gap: 8,
      align: 'center',
      foldBelow: 0,
      onClick: function () { go(route); },
      style: active ? {
        bg: t.sidebarActive,
        radius: [8, 8, 8, 8]
      } : null
    });
  }

  function sidebar(t, e) {
    var active = activeRoute();
    var rows = [];
    for (var i = 0; i < ROUTES.length; i++) {
      var r = ROUTES[i];
      rows.push(navRow(r[0], r[1], r[2], r[0], t, active === r[0]));
    }
    var dark = !!(e && e.dark);
    return ui.col('desktop_sidebar', [
      ui.row('desktop_brand', [
        ui.text('desktop_brand_mark', '◆', {
          size: 19, color: t.accent, mono: true
        }),
        ui.text('desktop_brand_name', 'Sofuu', {
          size: 17, color: t.text, mono: true, weight: 700,
          width: { fill: 1 }, padding: { left: 6 }
        }),
        ui.text('desktop_brand_ver', 'v2', {
          size: 10, color: t.okStrong, mono: true, weight: 700,
          padding: { left: 8, right: 8, top: 3, bottom: 3 },
          style: { bg: t.raised, border: t.border, border_width: 1, radius: [999, 999, 999, 999] }
        })
      ], {
        width: { fill: 1 },
        padding: { left: 4, right: 4, top: 2, bottom: 2 },
        gap: 0,
        align: 'center',
        foldBelow: 0
      }),
      ui.text('desktop_workspace', (e && e.workspace) ? ('Workspace: ' + e.workspace) : 'Workspace: workspace', {
        size: T.type.labelSmall,
        color: t.muted,
        mono: true,
        width: { fill: 1 },
        padding: { left: 4, top: 10, bottom: 6 }
      }),
      ui.col('desktop_nav', rows, {
        width: { fill: 1 },
        gap: 2,
        align: 'stretch'
      }),
      ui.spacer(null, { width: { fill: 1 }, height: 1 }),
      ui.col('desktop_footer', [
        ui.row('desktop_theme', [
          ui.text('desktop_theme_label', dark ? 'Dark mode' : 'Light mode', {
            size: T.type.bodySmall, color: t.text, mono: true, width: { fill: 1 }
          }),
          ui.text('desktop_theme_value', dark ? 'ON' : 'OFF', {
            size: T.type.labelSmall,
            color: dark ? t.accent : t.muted,
            mono: true,
            weight: 700
          })
        ], {
          width: { fill: 1 },
          padding: { left: 10, right: 10, top: 8, bottom: 8 },
          gap: 0,
          align: 'center',
          foldBelow: 0,
          onClick: function () {
            if (g.__v2) g.__v2.dark = !g.__v2.dark;
            if (g.__sofuu_emu_options) {
              g.__sofuu_emu_options.theme = (g.__v2 && g.__v2.dark) ? 'dark' : 'light';
            }
            if (typeof V.mount === 'function') V.mount();
          },
          style: { bg: t.raised, border: t.border, border_width: 1, radius: [8, 8, 8, 8] }
        }),
        ui.text('desktop_footer_note', 'Native GPU canvas · sofuu-ui', {
          size: 10,
          color: t.muted,
          mono: true,
          width: { fill: 1 },
          padding: { left: 4, top: 8 }
        })
      ], {
        width: { fill: 1 },
        gap: 0,
        align: 'stretch'
      })
    ], {
      width: 232,
      height: { fill: 1 },
      /* `e.top` is the host's safe top inset (the macOS hidden titlebar's
       * traffic-light band). The route tree already pads by it; the sidebar
       * must too, or the brand mark sits under the traffic lights. */
      padding: { left: 10, right: 10, top: 14 + ((e && e.top) || 0), bottom: 10 },
      gap: 0,
      align: 'stretch',
      style: { bg: t.sidebar }
    });
  }

  V.build = function () {
    var e = V.env();
    /* Below the breakpoint the shared phone layout keeps its drawer. */
    if (!e || !(e.w >= 820)) return phoneBuild();
    /* On desktop the sidebar is always visible, so the phone drawer route is
     * not a screen: consume it as a no-op and keep the last real route. */
    if (V.shell.state && V.shell.state.route === 'drawer') {
      V.shell.state.route = V.shell.state.returnTo || 'home';
    }
    /* The v2 screens size text from `__v2.w`. Lay the route tree out for the
     * content pane (window minus the sidebar) so a 1280 px window does not
     * hand a 1188 px text column to a 1048 px pane. Restore the full width
     * before the sidebar resolves its own metrics. */
    var fullW = e.w;
    if (g.__v2) g.__v2.w = fullW - 232;
    var scene;
    try {
      scene = phoneBuild();
    } finally {
      if (g.__v2) g.__v2.w = fullW;
    }
    var t = V.tokens(e);
    return {
      title: scene.title,
      theme: scene.theme,
      root: ui.row('desktop_shell', [
        sidebar(t, e),
        ui.col('desktop_main', [scene.root], {
          width: { fill: 1 },
          height: { fill: 1 },
          gap: 0,
          align: 'stretch',
          style: { bg: t.bg }
        })
      ], {
        width: { fill: 1 },
        height: { fill: 1 },
        gap: 0,
        align: 'stretch',
        style: { bg: t.bg }
      })
    };
  };

  /* app.js mounted the phone tree at load; remount through the desktop hook. */
  if (typeof V.mount === 'function') V.mount();
})();
