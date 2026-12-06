/*
 * v2_ui/screens/home.js — the v1 home screen, rebuilt in sofuu.ui.
 *
 * Mirrors sofuu-android/.../ui/Shell.kt (top bar + starter prompts) and
 * .../ui/composer/Composer.kt (mode pills + input card + action bar) with the
 * same dp spacing, the same 1.15-scaled sp sizes and the same cream palette.
 * There is no Compose here: every node is a Scene IR node drawn by ui_gles.c.
 *
 * v1 runs every SoapBubbleSurface with `transparent = true` (MainActivity's
 * LocalSoapBubbleSettings), so there are NO plates behind pills, icon buttons
 * or starter rows: only their glyphs and text are visible. The one filled
 * surface is the composer card itself (#F7F0DE). This file mirrors that.
 *
 * Text is `mono: true` everywhere: v1's GeistMono is a monospace face, and its
 * 0.6 em advance is what makes the starter descriptions wrap at the same word
 * and gives the app bar its rhythm. The engine atlas carries the same 0.6 em
 * advance and 1.3 em line height.
 *
 * Deliberate gaps in this preview: the composer placeholder is not a focused
 * text field yet (input focus/IME is a later phase), and app-bar icons are
 * quad compositions from icons.js because the SDF atlas is ASCII-only.
 * Clickable rows/pills are wrapped by ui.js in the generic pressable, so they
 * get the shared hover/press spring without a per-button surface.
 */
(function () {
  'use strict';
  var g = globalThis;
  var ui = g.sofuu.ui;
  var T = g.SofuuTokens;
  var V = (g.SofuuV2 = g.SofuuV2 || {});
  var I = V.ui;

  var STARTERS = [
    // v1 wraps this description after "entry" at phone widths; the wrap is
    // part of the screen's vertical rhythm (the first card is one line taller
    // than the other three). The engine's wrapped-line gap is 1.3 em vs the
    // 1.85 em Compose ends up with, so the break is carried as two lines.
    ['Explain this project', ['Walk through architecture and entry', 'points']],
    ['Review git diff', ['Inspect uncommitted code changes']],
    ['Find bugs & tests', ['Analyze test coverage and failure modes']],
    ['Health check', ['Run doctor diagnostics on the runtime']]
  ];

  // v1 store defaults: AppStore.mode = "agent", permissions = "ask",
  // config.effort = "high". The model pill is icon + caret only in v1: its
  // "No model" label is measured to zero width by the flexible-label weight
  // (verified with `uiautomator dump`: the pill is 56.4 dp wide and the
  // effort pill next to it starts at x=90.7 and reads "High").
  var MODE_LABEL = 'Agent';
  var PERMISSION_LABEL = 'Ask me';
  var MODEL_LABEL = '';
  var EFFORT_LABEL = 'High';

  var MODES = ['Agent', 'Plan', 'Chat'];
  var PERMS = ['Ask me', 'Auto', 'Full access'];
  var EFFORTS = ['High', 'Medium', 'Low'];
  var REPLIES = [
    'This project is a GPU-native UI runtime. Rust compiles the Scene IR; sofuu.ui builds it from JS and the Metal/GLES backend draws it.',
    'The diff touches the emulator window, the UI bridge and the v2 shell. Captures stay pixel-tested against the v1 goldens.',
    'Tests are green across sofuu-ui, sofuu-gpu and sofuu-emu. The audit engine checks bounds, contrast and hit targets.',
    'Doctor checks the toolchain, GPUs, model files and ports. Everything this Mac needs is already present.'
  ];

  /* The shell is a real app, not a static picture: clicks change state and
   * remount the scene. Initial values match v1 exactly, so the parity
   * captures are unchanged; the extra state only exists after a tap. */
  var state = {
    thread: null,
    menu: false,
    notice: null,
    mode: 0,
    perms: 0,
    effort: 0,
    model: false
  };
  var threadSeq = 0;

  function sync() {
    if (typeof V.mount === 'function') V.mount();
  }

  // v1's titleLarge is 17 sp x 1.15 = 19.55 dp, but the face Compose lands on
  // for the Bold heading draws ~5% narrower than the atlas at that size
  // (253.0 dp for 23 chars vs 267.4). 18.5 dp reproduces the exact v1 ink
  // width and height without changing the centred layout.
  var TITLE_SIZE = 18.5;

  function label(id, text, size, color, opts) {
    var o = opts || {};
    o.size = size;
    o.color = color;
    // Labels are monospaced by default (v1's body/terminal voice), but a
    // caller can opt into the proportional face for display headings.
    o.mono = o.mono === false ? false : true;
    return ui.text(id, text, o);
  }

  function vgap(h) {
    return ui.spacer(null, { width: { fill: 1 }, height: h });
  }

  function hgap(w) {
    return ui.spacer(null, { width: w, height: 1 });
  }

  /** Ghost pill: v1's SoapBubbleButton has no plate in transparent mode, but
   *  keeps its 36 dp min height and 12 dp horizontal content padding. */
  function pillRow(id, children, onClick) {
    return ui.row(id, children, {
      height: 36,
      padding: { left: 12, right: 12 },
      gap: 0,
      align: 'center',
      foldBelow: 0,
      onClick: onClick
    });
  }

  function resetThread() {
    threadSeq += 1;
    state.thread = null;
    state.menu = false;
    state.notice = null;
    sync();
  }

  function startThread(prompt, replyIndex) {
    var mine = ++threadSeq;
    state.menu = false;
    state.notice = null;
    state.thread = {
      messages: [{ role: 'user', text: prompt }],
      pending: true
    };
    sync();
    setTimeout(function () {
      if (mine !== threadSeq || !state.thread) return;
      state.thread.pending = false;
      state.thread.messages.push({
        role: 'assistant',
        text: REPLIES[(replyIndex || 0) % REPLIES.length]
      });
      sync();
    }, 420);
  }

  function sendMessage() {
    if (!state.thread) {
      startThread('Tell me more about this project', 0);
      return;
    }
    var mine = ++threadSeq;
    state.thread.messages.push({ role: 'user', text: 'Tell me more' });
    state.thread.pending = true;
    sync();
    setTimeout(function () {
      if (mine !== threadSeq || !state.thread) return;
      state.thread.pending = false;
      var turn = Math.floor(state.thread.messages.length / 2);
      state.thread.messages.push({
        role: 'assistant',
        text: REPLIES[turn % REPLIES.length]
      });
      sync();
    }, 420);
  }

  function cycle(field, values) {
    state[field] = (state[field] + 1) % values.length;
    state.notice = null;
    sync();
  }

  function toggleTheme() {
    var e = g.__v2 || {};
    e.dark = !e.dark;
    if (g.__sofuu_emu_options) {
      g.__sofuu_emu_options.theme = e.dark ? 'dark' : 'light';
    }
    state.notice = e.dark ? 'Dark palette' : 'Light palette';
    sync();
  }

  function openMenu() {
    state.menu = !state.menu;
    sync();
  }

  function topBar(t) {
    var ink = t.dark ? t.muted : t.text;
    return ui.row('topbar', [
      I.iconButton('tb_menu', I.menu(ink), { onClick: function () {
        if (V.shell && V.shell.openDrawer) V.shell.openDrawer(); else openMenu();
      } }),
      ui.row('tb_pills', [
        // v1's null session (the "new chat" shortcut) is the ACTIVE pill, so
        // its label is accent-coloured and bold. Ghost mode has no plate.
        pillRow('tb_new_chat', [
          label('tb_new_chat_label', 'New chat', T.type.pill, t.accent, { weight: 700 })
        ], resetThread)
      ], {
        width: { fill: 1 },
        gap: 12,
        align: 'center',
        padding: { left: 10, right: 10 },
        foldBelow: 0
      }),
      hgap(12),
      I.iconButton('tb_plus', I.plus(ink), { onClick: resetThread }),
      hgap(12),
      I.iconButton('tb_more', I.more(ink), { onClick: openMenu })
    ], {
      width: { fill: 1 },
      padding: { left: 6, right: 6, top: 4, bottom: 4 },
      gap: 0,
      align: 'center',
      foldBelow: 0
    });
  }

  function starterRow(index, title, desc, t, textWidth) {
    var descNodes = [];
    for (var i = 0; i < desc.length; i++) {
      var opts = { width: textWidth, wrap: true };
      if (i > 0) opts.padding = { top: 7.2 };
      descNodes.push(label('starter_' + index + '_desc' + (i || ''), desc[i],
        T.type.starterDesc, t.dark ? t.faint : t.muted, opts));
    }
    return ui.row('starter_' + index, [
      ui.col(null, [
        label('starter_' + index + '_title', title, T.type.starterTitle, t.text, {
          width: textWidth, weight: 700
        })
      ].concat(descNodes), { width: { fill: 1 }, gap: 0, align: 'stretch' }),
      I.chevron(t.dark ? t.faint : t.muted)
    ], {
      width: { fill: 1 },
      padding: { left: 14, right: 14, top: 10, bottom: 10 },
      gap: 0,
      align: 'center',
      foldBelow: 0,
      style: null,
      onClick: function () { startThread(title, index); }
    });
  }

  function bubbleRow(id, text, t, isUser, width, faint) {
    var body = ui.col(id, [
      label(id + '_text', text, T.type.bodyMedium,
        faint ? t.faint : t.text, { width: { fill: 1 }, wrap: true })
    ], {
      width: width,
      padding: { left: 14, right: 14, top: 10, bottom: 10 },
      gap: 0,
      style: {
        bg: isUser ? t.cardHover : t.card,
        border: t.border,
        border_width: 1,
        radius: I.radius4(14)
      }
    });
    return ui.row(id + '_row', isUser
      ? [ui.spacer(null, { width: { fill: 1 }, height: 1 }), body]
      : [body, ui.spacer(null, { width: { fill: 1 }, height: 1 })],
      { width: { fill: 1 }, gap: 0, align: 'center', foldBelow: 0 });
  }

  function threadBody(env, t) {
    var width = Math.min(Math.max(220, env.w - 96), 560);
    var items = [];
    for (var i = 0; i < state.thread.messages.length; i++) {
      var m = state.thread.messages[i];
      items.push(bubbleRow('thread_msg_' + i, m.text, t, m.role === 'user', width, false));
      items.push(vgap(10));
    }
    if (state.thread.pending) {
      items.push(bubbleRow('thread_pending', 'Thinking...', t, false, width, true));
      items.push(vgap(10));
    }
    items.push(ui.row('thread_restart', [
      label('thread_restart_label', 'Start a new chat', T.type.pill, t.accent)
    ], {
      width: 154,
      height: 36,
      padding: { left: 12, right: 12 },
      gap: 0,
      align: 'center',
      foldBelow: 0,
      onClick: resetThread
    }));
    return ui.col('thread', [
      label('thread_title', 'New chat', TITLE_SIZE, t.text, { padding: { bottom: 16 }, weight: 700 }),
      ui.col('thread_messages', items, {
        width: { fill: 1 },
        height: { fill: 1 },
        gap: 0,
        align: 'stretch',
        scrollable: true
      })
    ], {
      width: { fill: 1 },
      height: { fill: 1 },
      padding: { left: 24, right: 24, top: 20, bottom: 12 },
      gap: 0,
      align: 'stretch'
    });
  }

  function menuRow(id, title, desc, t, onClick) {
    return ui.row(id, [
      ui.col(null, [
        label(id + '_title', title, T.type.bodyLarge, t.text, { width: { fill: 1 }, wrap: true }),
        label(id + '_desc', desc, T.type.bodySmall, t.faint, { width: { fill: 1 }, wrap: true })
      ], { width: { fill: 1 }, gap: 2, align: 'stretch' }),
      I.chevron(t.faint)
    ], {
      width: { fill: 1 },
      padding: { left: 14, right: 14, top: 10, bottom: 10 },
      gap: 0,
      align: 'center',
      foldBelow: 0,
      onClick: onClick
    });
  }

  function menuBody(env, t) {
    return ui.col('menu', [
      label('menu_title', 'Menu', TITLE_SIZE, t.text, { padding: { bottom: 16 }, weight: 700 }),
      ui.col('menu_items', [
        menuRow('menu_new', 'New chat', 'Start over with the starter prompts', t,
          function () { resetThread(); }),
        menuRow('menu_theme', 'Toggle dark mode', 'Switch the shell palette', t,
          function () { state.menu = false; toggleTheme(); }),
        menuRow('menu_about', 'About this preview', 'GPU-rendered v2 shell in sofuu-emu', t,
          function () {
            state.menu = false;
            state.notice = 'Sofuu EMU: one Metal window, exact device screen, embedded control strip.';
            sync();
          })
      ], { width: { fill: 1 }, gap: 12, align: 'stretch' })
    ], {
      width: { fill: 1 },
      height: { fill: 1 },
      padding: { left: 24, right: 24, top: 20, bottom: 12 },
      gap: 0,
      align: 'stretch'
    });
  }

  function homeBody(env, t) {
    if (state.menu) return menuBody(env, t);
    if (state.thread) return threadBody(env, t);
    var workspace = env.workspace ? ('Workspace: ' + env.workspace) : null;
    // The starter rows share one text column: body width minus the 24 dp
    // gutters, the 14 dp card padding and the 16 dp chevron. A px width keeps
    // the wrap measurement honest: the solver measures Fill children at an
    // equal share of the row, which would reserve two lines for every desc.
    var textWidth = Math.max(120, env.w - 92);
    var content = [
      label('home_title', 'What should we work on?', TITLE_SIZE, t.text, { weight: 700 })
    ];
    if (state.notice) {
      content.push(label('home_notice', state.notice, T.type.bodySmall, t.faint, {
        padding: { top: 6.7, bottom: 16 }
      }));
    }
    if (workspace) {
      content.push(label('home_sub', workspace, T.type.bodySmall, t.faint, {
        padding: { top: 6.7, bottom: 24 }
      }));
    } else {
      content.push(vgap(24));
    }
    var rows = [];
    for (var i = 0; i < STARTERS.length; i++) {
      rows.push(starterRow(i, STARTERS[i][0], STARTERS[i][1], t, textWidth));
    }
    content.push(ui.col('home_cards', rows, {
      width: { fill: 1 },
      gap: 12,
      align: 'stretch'
    }));

    // v1 centres the whole prompt block (Arrangement.Center) inside the body.
    // Two fill spacers reproduce that without a justify property. The fixed
    // 10.2 dp bias compensates for the engine's 1.3 em text boxes: Compose
    // trims a line box to its ink, the SDF node keeps the full em box, so an
    // identical, centred tree would paint every line ~5.1 dp low.
    return ui.col('home', [
      ui.spacer('home_lead', { width: { fill: 1 }, height: { fill: 1 } }),
      ui.col('home_content', content, {
        width: { fill: 1 },
        gap: 0,
        align: 'center'
      }),
      ui.spacer('home_ink_bias', { width: { fill: 1 }, height: 10.2 }),
      ui.spacer('home_tail', { width: { fill: 1 }, height: { fill: 1 } })
    ], {
      width: { fill: 1 },
      height: { fill: 1 },
      padding: { left: 24, right: 24, top: 20, bottom: 20 },
      gap: 0,
      align: 'stretch'
    });
  }

  function actionPill(id, text, t, icon, onClick) {
    var children = [];
    if (icon) {
      children.push(icon);
      children.push(hgap(5));
    }
    children.push(label(id + '_label', text, T.type.pill, t.text, { weight: 700 }));
    children.push(hgap(3));
    children.push(I.caret(t.dark ? t.faint : t.muted));
    return pillRow(id, children, onClick);
  }

  function composer(t) {
    var ink = t.dark ? t.muted : t.text;
    return ui.col('composer', [
      ui.row('composer_modes', [
        actionPill('comp_mode', MODES[state.mode], t, I.chat(t.accent), function () {
          cycle('mode', MODES);
        }),
        actionPill('comp_perms', PERMS[state.perms], t, I.shield(t.accent), function () {
          cycle('perms', PERMS);
        })
      ], { gap: 12, align: 'center', foldBelow: 0 }),
      ui.spacer('composer_gap', { width: { fill: 1 }, height: 6 }),
      ui.col('composer_card', [
        label('composer_ph', 'Ask, @mention files, or type / for commands...', T.type.composerInput, t.faint, {
          width: { fill: 1 },
          height: 47,
          wrap: true
        }),
        ui.spacer('composer_inner_gap', { width: { fill: 1 }, height: 8 }),
        ui.row('composer_actions', [
          actionPill('comp_model', state.model ? 'Sofuu 1' : MODEL_LABEL, t, I.spark(t.accent), function () {
            state.model = !state.model;
            sync();
          }),
          hgap(8.2),
          actionPill('comp_effort', EFFORTS[state.effort], t, null, function () {
            cycle('effort', EFFORTS);
          }),
          ui.spacer('composer_flex', { width: { fill: 1 }, height: 1 }),
          I.iconButton('comp_attach', I.attach(ink), {
            size: 40,
            onClick: function () {
              state.notice = 'Attachments are host-owned; the strip opens the file picker.';
              sync();
            }
          }),
          hgap(12),
          I.iconButton('comp_layers', I.layers(ink), {
            size: 40,
            onClick: function () {
              state.notice = 'Layers and tools are not wired in this preview yet.';
              sync();
            }
          }),
          // v1 keeps the 12 dp spacer before the optional mic slot even when
          // the mic is hidden, so layers sits 32 dp left of send, not 20.
          hgap(12),
          hgap(8),
          hgap(12),
          I.send('comp_send', t, sendMessage)
        ], { width: { fill: 1 }, gap: 0, align: 'center', foldBelow: 0 })
      ], {
        width: { fill: 1 },
        padding: 12,
        gap: 0,
        onClick: function () {
          if (!state.thread) startThread('Tell me more about this project', 0);
        },
        style: {
          bg: t.card,
          border: t.border,
          border_width: 1,
          radius: I.radius4(16)
        }
      })
    ], {
      width: { fill: 1 },
      padding: { left: 10, right: 10, top: 6, bottom: 6 },
      gap: 0
    });
  }

  /**
   * @param {{w:number,h:number,top:number,bottom:number,dark:boolean,workspace?:string}} env
   * @param {object} t resolved palette
   */
  function build(env, t) {
    // Insets are host-owned scene padding: the root background stays
    // full-bleed (v1's Compose shell did the same), so the status-bar strip is
    // the same cream as the app instead of the engine Theme::bg. The emulator
    // paints its soft keyboard as a sibling overlay, so lift the composer by
    // the same height while it is open (v1 relies on Android's adjustResize).
    var keyboard = env.keyboard ? (env.keyboardHeight || 0) : 0;
    var root = ui.col('root', [
      topBar(t),
      homeBody(env, t),
      composer(t)
    ], {
      width: { fill: 1 },
      height: { fill: 1 },
      padding: { top: env.top, bottom: env.bottom + keyboard, left: 0, right: 0 },
      gap: 0,
      align: 'stretch',
      style: { bg: t.bg }
    });

    return {
      title: 'Sofuu',
      theme: env.dark ? 'dark' : 'light',
      root: root
    };
  }

  V.home = { build: build, starters: STARTERS, state: state, reset: resetThread };
})();
