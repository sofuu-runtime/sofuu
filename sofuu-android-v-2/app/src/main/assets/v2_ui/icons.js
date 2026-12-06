/*
 * v2_ui/icons.js — icon builders for the GPU shell.
 *
 * Every mark now comes from `ui.icon`, the canonical SDF icon atlas in
 * sofuu-ui (`icons.rs`). That renders through the same analytic-coverage path
 * as text, so Material-shaped icons stay crisp at any DPI instead of being
 * approximated with rounded quads. The atlas covers the v1 set used here:
 * menu, more-vertical, plus, chevron-right/down, message, shield, sparkles,
 * paperclip, layers, mic, circle and arrow-up.
 *
 * Sizing contract: every builder returns a box whose intrinsic size matches
 * the slot it is used in (44dp app-bar targets, 40dp composer actions), with
 * the painted mark centred inside. Icons are never scaled, so v1's 20dp glyph
 * / 16dp chevron sizes are preserved exactly.
 */
(function () {
  'use strict';
  var g = globalThis;
  var ui = g.sofuu.ui;
  var V = (g.SofuuV2 = g.SofuuV2 || {});

  function radius4(r) {
    return [r, r, r, r];
  }

  /** A bare filled/outlined rounded rectangle. */
  function box(w, h, opts) {
    var o = opts || {};
    var style = { radius: radius4(o.radius !== undefined ? o.radius : 0) };
    if (o.bg !== undefined && o.bg !== null) style.bg = o.bg;
    if (o.border !== undefined && o.border !== null) {
      style.border = o.border;
      style.border_width = o.borderWidth !== undefined ? o.borderWidth : 1;
    }
    return ui.col(null, [], { width: w, height: h, style: style });
  }

  /** A text glyph inside a fixed box. */
  function glyph(ch, size, color, w, h) {
    var padLeft = Math.max(0, (w - size * 0.6) / 2);
    return ui.text(ch, {
      size: size,
      color: color,
      mono: true,
      width: w,
      height: h,
      padding: { left: padLeft }
    });
  }

  /** Fixed-size slot with its content vertically centred (column main axis).
   *  `contentH` is the painted mark's height: v1's 20 dp paperclip and 18 dp
   *  attachment stand-in need a different lead than the 14 dp shield. */
  function slot(w, h, child, contentH) {
    var ch = contentH === undefined ? 14 : contentH;
    var pad = { top: Math.max(0, (h - ch) / 2) };
    return ui.col(null, [child], { width: w, height: h, padding: pad, gap: 0, align: 'center' });
  }

  /** Three-bar hamburger, matching v1's Menu vector. */
  function menu(color) {
    return slot(44, 44, ui.icon('menu', { size: 24.8, color: color }), 24.8);
  }

  /** Vertical ellipsis, matching v1's MoreVert vector. */
  function more(color) {
    return slot(44, 44, ui.icon('more-vertical', { size: 21, color: color }), 21);
  }

  function plus(color) {
    return slot(44, 44, ui.icon('plus', { size: 21.8, color: color }), 21.8);
  }

  /** v1's 16dp ChevronRight. The 26dp-tall slot centres ink on the row. */
  function chevron(color) {
    return slot(16, 26, ui.icon('chevron-right', { size: 16, color: color }), 16);
  }

  /** 13dp ArrowDropDown (the composer pills' disclosure caret). */
  function caret(color) {
    return slot(13, 20, ui.icon('caret-down', { size: 8.5, color: color }), 8.5);
  }

  /** ChatBubbleOutline, from the canonical icon atlas instead of quad stand-ins. */
  function chat(color) {
    return slot(14, 14, ui.icon('message', { size: 14, color: color }), 14);
  }

  /** Shield outline, matching v1's Shield vector. */
  function shield(color) {
    return slot(14, 14, ui.icon('shield', { size: 14, color: color }), 14);
  }

  /** AutoAwesome sparkle, matching v1's Sparkles vector. */
  function spark(color) {
    return slot(16, 20, ui.icon('sparkles', { size: 16, color: color }), 16);
  }

  /** Paperclip, matching v1's Attach vector ink (9.1 x 18.3 dp). */
  function attach(color) {
    return slot(40, 40, ui.icon('paperclip', { size: 26.5, color: color }), 26.5);
  }

  /** Stacked layers, matching v1's Layers vector. */
  function layers(color) {
    return slot(40, 40, ui.icon('layers', { size: 22, color: color }), 22);
  }

  /** Microphone capsule + stand. */
  function mic(color) {
    return slot(44, 44, ui.icon('mic', { size: 16, color: color }), 16);
  }

  /** Context-usage ring (16 x 16 inside a 40 box). */
  function ring(color) {
    return slot(40, 40, ui.icon('circle', { size: 16, color: color }), 16);
  }

  /** Icon button container: one square touch target, one pre-sized icon. */
  function iconButton(id, icon, opts) {
    var o = opts || {};
    var size = o.size || 44;
    return ui.col(id, [icon], {
      width: size,
      height: size,
      align: 'center',
      gap: 0,
      onClick: o.onClick,
      style: o.style || null
    });
  }

  /** ArrowUpward: v1's 13 x 13 accent arrow inside the 42 dp send slot. */
  function arrowUp(color) {
    return slot(42, 42, ui.icon('arrow-up', { size: 22.5, color: color }), 22.5);
  }

  /** Compact back chevron for route bars (atlas has no chevron-left). */
  function back(color) {
    return slot(44, 44, glyph('<', 24, color, 44, 44), 24);
  }

  /** The composer send target: 48dp hit box (Android minimum), no disc. */
  function send(id, t, onClick) {
    return ui.col(id, [arrowUp(t.accent)], {
      width: 48,
      height: 48,
      align: 'center',
      gap: 0,
      onClick: onClick
    });
  }

  V.ui = {
    box: box,
    glyph: glyph,
    slot: slot,
    menu: menu,
    more: more,
    plus: plus,
    chevron: chevron,
    caret: caret,
    chat: chat,
    shield: shield,
    spark: spark,
    attach: attach,
    layers: layers,
    mic: mic,
    ring: ring,
    iconButton: iconButton,
    arrowUp: arrowUp,
    back: back,
    send: send,
    radius4: radius4
  };
})();
