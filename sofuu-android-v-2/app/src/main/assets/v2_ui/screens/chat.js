/*
 * v2_ui/screens/chat.js — GPU transcript, effects and HITL approvals (V2-A4).
 *
 * The transcript is a `ui.listView`, so only the visible window is laid out;
 * the 1,000-message stress fixture in Settings exercises that path. Code and
 * diff blocks stay plain Scene IR nodes (mono text on token surfaces) rather
 * than HTML/WebView content.
 */
(function () {
  'use strict';
  var g = globalThis;
  var ui = g.sofuu.ui;
  var T = g.SofuuTokens;
  var V = (g.SofuuV2 = g.SofuuV2 || {});
  var I = V.ui;

  function sync() {
    if (typeof V.mount === 'function') V.mount();
  }

  function bubble(id, text, t, user) {
    return ui.row(id + '_row', user
      ? [ui.spacer(null, { width: { fill: 1 }, height: 1 }), ui.col(id, [
        ui.text(id + '_text', text, {
          size: T.type.bodyMedium,
          color: t.text,
          mono: true,
          width: { fill: 1 },
          wrap: true
        })
      ], {
        width: 284,
        padding: { left: 14, right: 14, top: 10, bottom: 10 },
        gap: 0,
        style: { bg: t.cardHover, border: t.border, border_width: 1, radius: I.radius4(14) }
      })]
      : [ui.col(id, [
        ui.text(id + '_text', text, {
          size: T.type.bodyMedium,
          color: t.text,
          mono: true,
          width: { fill: 1 },
          wrap: true
        })
      ], {
        width: 300,
        padding: { left: 14, right: 14, top: 10, bottom: 10 },
        gap: 0,
        style: { bg: t.card, border: t.border, border_width: 1, radius: I.radius4(14) }
      }), ui.spacer(null, { width: { fill: 1 }, height: 1 })],
      { width: { fill: 1 }, gap: 0, align: 'center', foldBelow: 0 });
  }

  function codeBlock(id, lang, code, t) {
    var lines = String(code).split('\n');
    var kids = [ui.text(id + '_lang', String(lang || 'text').toUpperCase(), {
      size: 9.5, color: t.muted, mono: true, weight: 700
    })];
    for (var i = 0; i < lines.length; i++) {
      kids.push(ui.text(id + '_line' + i, lines[i] || ' ', {
        size: 11.5, color: t.monoFieldText, mono: true, width: { fill: 1 }
      }));
    }
    return ui.col(id, kids, {
      width: { fill: 1 },
      padding: 12,
      gap: 3,
      align: 'stretch',
      style: { bg: t.codeBlock, border: t.border, border_width: 1, radius: I.radius4(10) }
    });
  }

  function diffBlock(id, lines, t) {
    var kids = [ui.text(id + '_lang', 'DIFF', {
      size: 9.5, color: t.muted, mono: true, weight: 700
    })];
    for (var i = 0; i < lines.length; i++) {
      var line = lines[i] || { sign: ' ', text: '' };
      var color = line.sign === '+' ? t.diffAdd : (line.sign === '-' ? t.diffDel : t.muted);
      kids.push(ui.text(id + '_line' + i, line.sign + ' ' + line.text, {
        size: 11.5, color: color, mono: true, width: { fill: 1 }, wrap: true
      }));
    }
    return ui.col(id, kids, {
      width: { fill: 1 },
      padding: 12,
      gap: 3,
      align: 'stretch',
      style: { bg: t.codeBlock, border: t.border, border_width: 1, radius: I.radius4(10) }
    });
  }

  function toolCard(id, tool, t) {
    var status = tool.status || 'pending';
    var color = status === 'approved' || status === 'always'
      ? t.okStrong
      : (status === 'denied' ? t.errStrong : t.warnStrong);
    return ui.col(id, [
      ui.row(id + '_head', [
        ui.text(id + '_name', tool.name, {
          size: T.type.labelLarge, color: t.text, mono: true, weight: 700,
          width: { fill: 1 }
        }),
        ui.text(id + '_status', status.toUpperCase(), {
          size: 9.5, color: color, mono: true, weight: 700
        })
      ], { width: { fill: 1 }, gap: 0, align: 'center', foldBelow: 0 }),
      ui.text(id + '_args', tool.args, {
        size: 11.5, color: t.muted, mono: true, width: { fill: 1 }, wrap: true,
        padding: { top: 5 }
      }),
      ui.text(id + '_hint', 'Tool execution card · approval settles the call', {
        size: T.type.labelSmall, color: t.muted, mono: true, padding: { top: 6 }
      })
    ], {
      width: { fill: 1 },
      padding: 12,
      gap: 0,
      align: 'stretch',
      style: { bg: t.card, border: status === 'pending' ? t.warn : t.border, border_width: 1, radius: I.radius4(12) }
    });
  }

  function messageNode(id, message, t) {
    if (message.kind === 'code') return codeBlock(id, message.lang, message.text, t);
    if (message.kind === 'diff') return diffBlock(id, message.lines || [], t);
    if (message.kind === 'tool') return toolCard(id, message.tool || {}, t);
    var user = message.role === 'user';
    if (message.role === 'system') {
      return ui.text(id + '_text', message.text, {
        size: T.type.labelSmall,
        color: t.muted,
        mono: true,
        width: { fill: 1 },
        wrap: true,
        padding: { left: 8, right: 8 }
      });
    }
    return bubble(id, message.text, t, user);
  }

  function approval(t) {
    var found = V.sessions.pending();
    if (!found) return null;
    var tool = found.message.tool;
    return ui.col('chat_approval', [
      ui.text('chat_approval_title', 'Tool approval requested', {
        size: T.type.labelLarge, color: t.text, mono: true, weight: 700
      }),
      ui.text('chat_approval_detail', tool.name + ' · ' + tool.args, {
        size: T.type.labelSmall, color: t.muted, mono: true, wrap: true,
        padding: { top: 3 }
      }),
      ui.row('chat_approval_actions', [
        ui.button('chat_tool_deny', 'Deny', {
          tone: 'danger', height: 48, width: 80,
          onClick: function () { V.sessions.approve('denied'); }
        }),
        ui.button('chat_tool_always', 'Always', {
          tone: 'info', height: 48, width: 88,
          onClick: function () { V.sessions.approve('always'); }
        }),
        ui.button('chat_tool_approve', 'Approve', {
          tone: 'ok', height: 48, width: 96,
          onClick: function () { V.sessions.approve('approved'); }
        })
      ], { width: { fill: 1 }, gap: 8, align: 'center', foldBelow: 0, padding: { top: 10 } })
    ], {
      width: { fill: 1 },
      padding: 12,
      gap: 0,
      align: 'stretch',
      style: { bg: t.raised, border: t.warn, border_width: 1, radius: I.radius4(12) }
    });
  }

  function build(env, t) {
    var session = V.sessions.ensure();
    var items = [];
    for (var i = 0; i < session.messages.length; i++) {
      items.push({ id: 'chat_row_' + i, child: messageNode('chat_msg_' + i, session.messages[i], t) });
    }
    var ink = t.dark ? t.muted : t.text;
    var kids = [
      V.shell.routeBar(t, session.title, {
        sub: session.remote ? 'Remote Mac · streaming' : 'Local session · emulator store',
        action: I.iconButton('chat_new', I.plus(ink), {
          size: 48,
          onClick: function () { V.sessions.newSession(); }
        })
      }),
      ui.listView('chat_list', items, {
        width: { fill: 1 },
        height: { fill: 1 },
        estimatedHeight: 92,
        spacing: 8,
        overscan: 2
      })
    ];
    var approve = approval(t);
    if (approve) kids.push(approve);
    kids.push(V.composer.build(t));
    var root = ui.col('chat', kids, {
      width: { fill: 1 },
      height: { fill: 1 },
      gap: 0,
      align: 'stretch',
      padding: { top: env.top, bottom: 0 },
      style: { bg: t.bg }
    });
    return { title: 'Chat', theme: env.dark ? 'dark' : 'light', root: root };
  }

  V.chat = { build: build, messageNode: messageNode };
})();
