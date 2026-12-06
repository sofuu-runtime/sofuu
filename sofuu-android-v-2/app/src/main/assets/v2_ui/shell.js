/*
 * v2_ui/shell.js — the adaptive shell and route stack (V2-A3).
 *
 * Home keeps its own top bar and composer (the v1 parity scene). Every other
 * route is a full screen built by its own module. The hamburger opens this
 * drawer; the ellipsis still opens home's local menu, so the checked-in
 * `v2_interactive` journey and the v1 parity captures are untouched.
 */
(function () {
  'use strict';
  var g = globalThis;
  var ui = g.sofuu.ui;
  var T = g.SofuuTokens;
  var V = (g.SofuuV2 = g.SofuuV2 || {});
  var I = V.ui;

  var ROUTES = ['home', 'chat', 'remote', 'models', 'settings'];
  var state = { route: 'home', returnTo: 'home' };

  function sync() {
    if (typeof V.mount === 'function') V.mount();
  }

  function go(route) {
    if (ROUTES.indexOf(route) < 0) route = 'home';
    state.route = route;
    sync();
  }

  function openDrawer() {
    if (state.route !== 'drawer') state.returnTo = state.route;
    state.route = 'drawer';
    sync();
  }

  /** @returns {boolean} true when the route stack consumed the back gesture. */
  function back() {
    if (state.route === 'drawer') {
      state.route = state.returnTo || 'home';
      sync();
      return true;
    }
    if (state.route !== 'home') {
      state.route = 'home';
      sync();
      return true;
    }
    if (V.home && V.home.state && (V.home.state.menu || V.home.state.thread)) {
      if (V.home.state.menu) {
        V.home.state.menu = false;
      } else {
        V.home.reset();
      }
      sync();
      return true;
    }
    return false;
  }

  function routeBar(t, title, options) {
    var o = options || {};
    var ink = t.dark ? t.muted : t.text;
    var kids = [
      I.iconButton('route_back', I.back(ink), { size: 48, onClick: back }),
      ui.col('route_heading', [
        ui.text('route_title', title, { size: 18.5, color: t.text, mono: true, weight: 700 }),
        ui.text('route_sub', o.sub || '', { size: T.type.bodySmall, color: t.muted, mono: true })
      ], { width: { fill: 1 }, gap: 1, align: 'stretch', padding: { left: 2 } }),
      I.iconButton('route_menu', I.more(ink), { size: 48, onClick: openDrawer })
    ];
    if (o.action) kids.splice(2, 0, o.action);
    return ui.row('route_bar', kids, {
      width: { fill: 1 },
      padding: { left: 6, right: 6, top: 4, bottom: 4 },
      gap: 0,
      align: 'center',
      foldBelow: 0
    });
  }

  function statusDot(t, tone) {
    var color = tone === 'ok' ? t.ok : (tone === 'warn' ? t.warn : (tone === 'err' ? t.err : t.muted));
    return ui.col('status_dot', [], {
      width: 8,
      height: 8,
      style: { bg: color, radius: I.radius4(4) }
    });
  }

  function statusPill(t, label, tone) {
    return ui.row('host_status_pill', [
      statusDot(t, tone),
      ui.text('host_status_text', label, {
        size: T.type.labelSmall,
        color: tone === 'muted' ? t.muted : t.text,
        mono: true,
        padding: { left: 6 }
      })
    ], {
      padding: { left: 9, right: 11, top: 5, bottom: 5 },
      gap: 0,
      align: 'center',
      foldBelow: 0,
      style: { bg: t.raised, border: t.border, border_width: 1, radius: I.radius4(999) }
    });
  }

  function drawerRow(id, title, desc, t, active, onClick) {
    return ui.row(id, [
      ui.col(null, [
        ui.text(id + '_title', title, {
          size: T.type.bodyLarge,
          color: active ? t.accent : t.text,
          mono: true,
          weight: active ? 700 : 400
        }),
        ui.text(id + '_desc', desc, {
          size: T.type.bodySmall,
          color: t.muted,
          mono: true,
          wrap: true
        })
      ], { width: { fill: 1 }, gap: 2, align: 'stretch' }),
      active ? ui.text(id + '_active', 'ACTIVE', {
        size: 10, color: t.accent, mono: true, weight: 700
      }) : I.chevron(t.muted)
    ], {
      width: { fill: 1 },
      padding: { left: 14, right: 14, top: 11, bottom: 11 },
      gap: 0,
      align: 'center',
      foldBelow: 0,
      onClick: onClick
    });
  }

  function drawer(t) {
    var remote = V.remote && V.remote.state ? V.remote.state : null;
    var tone = 'muted';
    var label = 'On-device · local session';
    if (remote) {
      if (remote.status === 'connected') { tone = 'ok'; label = 'Mac connected · seq #' + remote.seq; }
      else if (remote.status === 'reconnecting') { tone = 'warn'; label = 'Reconnecting to Mac…'; }
      else if (remote.status === 'offline') { tone = 'err'; label = 'Mac offline · local drafts kept'; }
      else if (remote.status === 'pairing') { tone = 'warn'; label = 'Pairing with Mac…'; }
    }
    var active = state.returnTo || 'home';
    return {
      title: 'Menu',
      theme: (g.__v2 && g.__v2.dark) ? 'dark' : 'light',
      root: ui.col('drawer', [
        ui.row('drawer_top', [
          I.iconButton('drawer_close', I.back(t.dark ? t.muted : t.text), { size: 48, onClick: back }),
          ui.text('drawer_title', 'Sofuu', {
            size: 18.5, color: t.text, mono: true, weight: 700,
            width: { fill: 1 }, padding: { left: 4 }
          }),
          statusPill(t, 'v2', 'ok')
        ], { width: { fill: 1 }, padding: { left: 6, right: 14, top: 4, bottom: 4 }, gap: 0, align: 'center', foldBelow: 0 }),
        ui.col('drawer_status', [
          statusPill(t, label, tone),
          ui.text('drawer_workspace', (g.__v2 && g.__v2.workspace) ? ('Workspace: ' + g.__v2.workspace) : 'Workspace: workspace', {
            size: T.type.bodySmall,
            color: t.muted,
            mono: true,
            padding: { top: 8 }
          })
        ], { width: { fill: 1 }, padding: { left: 18, right: 18, top: 10, bottom: 14 }, gap: 0, align: 'stretch' }),
        ui.col('drawer_items', [
          drawerRow('drawer_home', 'Home', 'Starter prompts and the current thread', t, active === 'home', function () { go('home'); }),
          drawerRow('drawer_chat', 'Chat', 'Virtualized transcript, diffs and tool approvals', t, active === 'chat', function () { go('chat'); }),
          drawerRow('drawer_remote', 'Remote Mac', 'Pair over LAN, reconnect and replay telemetry', t, active === 'remote', function () { go('remote'); }),
          drawerRow('drawer_models', 'Models', 'Local GGUF files and cloud API profiles', t, active === 'models', function () { go('models'); }),
          drawerRow('drawer_settings', 'Settings', 'Theme, usage ledger and secure keys', t, active === 'settings', function () { go('settings'); })
        ], { width: { fill: 1 }, gap: 10, align: 'stretch' })
      ], {
        width: { fill: 1 },
        height: { fill: 1 },
        padding: { left: 6, right: 6, top: (g.__v2 && g.__v2.top) || 0, bottom: 12 },
        gap: 0,
        align: 'stretch',
        style: { bg: t.bg }
      })
    };
  }

  V.shell = {
    state: state,
    routes: ROUTES,
    go: go,
    back: back,
    sync: sync,
    openDrawer: openDrawer,
    routeBar: routeBar,
    statusPill: statusPill,
    drawer: drawer
  };
})();
