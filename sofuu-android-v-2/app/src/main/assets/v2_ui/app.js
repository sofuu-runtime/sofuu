/*
 * v2_ui/app.js — entry point for the GPU shell.
 *
 * The host (MainActivity) evaluates this bundle once per process inside a
 * try/catch, then calls `sofuu.v2.mount()` on every viewport/inset change.
 * The bundle itself mounts once on load so a plain `sofuu eval` of these
 * assets (or sofuu-emu) shows the same scene without host help.
 *
 * Routes: home (v1 parity scene), chat, remote, models, settings and the
 * shell drawer. Every route is a plain Scene IR tree; there is no Compose
 * fallback and no fabricated host success.
 */
(function () {
  'use strict';
  var g = globalThis;
  var ui = g.sofuu.ui;
  var T = g.SofuuTokens;
  var V = (g.SofuuV2 = g.SofuuV2 || {});

  var surface = null;

  function env() {
    var e = g.__v2;
    if (!e) return { w: 360, h: 780, top: 0, bottom: 0, dark: false, keyboard: false, keyboardHeight: 0 };
    return {
      w: e.w,
      h: e.h,
      top: e.top,
      bottom: e.bottom,
      dark: e.dark,
      keyboard: !!e.keyboard,
      keyboardHeight: Number(e.keyboardHeight) || 0,
      workspace: e.workspace
    };
  }

  function tokens(e) {
    return e.dark ? T.dark : T.light;
  }

  function build() {
    var e = env();
    var t = tokens(e);
    var route = (V.shell && V.shell.state) ? V.shell.state.route : 'home';
    if (route === 'drawer') return V.shell.drawer(t);
    if (route === 'chat') return V.chat.build(e, t);
    if (route === 'remote') return V.remote.build(e, t);
    if (route === 'models') {
      V.models.probe();
      return V.models.build(e, t);
    }
    if (route === 'settings') return V.settings.build(e, t);
    return V.home.build(e, t);
  }

  function mount() {
    /* The native desktop shell overrides `V.build` with its sidebar layout;
     * Android leaves it as this function, so the route tree is identical. */
    var scene = (typeof V.build === 'function') ? V.build() : build();
    if (!surface) surface = ui.surface('main', { title: scene.title, theme: scene.theme });
    surface.mount(scene);
    return scene;
  }

  /** Back-navigation hook: let the shell consume route/drawer state first. */
  function back() {
    if (V.shell && typeof V.shell.back === 'function') return V.shell.back();
    return false;
  }

  V.env = env;
  V.tokens = tokens;
  V.build = build;
  V.mount = mount;
  V.back = back;

  /* The emulator strip toggles the shell theme at runtime; rebuild the app
   * scene in the matching palette instead of leaving the app light.
   * `SofuuV2` survives watch re-evaluation, so register only once. */
  if (ui.onThemeChange && !V._themeListener) {
    V._themeListener = function (mode) {
      if (g.__v2) g.__v2.dark = (mode === 'dark');
      mount();
    };
    ui.onThemeChange(V._themeListener);
  }

  V.shell.sync = mount;
  mount();
  0;
})();
