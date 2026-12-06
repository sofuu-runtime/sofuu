#!/usr/bin/env node
/*
 * scripts/v2_ui_bundle.js — concatenate the real sofuu-android-v-2 assets into
 * one script so `sofuu ui snapshot` / `sofuu ui emu` can run them unchanged.
 *
 * The Android host evaluates the same files in the same order
 * (MainActivity.loadUiScripts), with one difference: the emulator inserts
 * `emu_env.js` before `app.js` to map `__sofuu_emu_device` to `__v2`.
 *
 * Usage:
 *   node scripts/v2_ui_bundle.js [--out build/v2_ui.bundle.js]
 *                              [--design <exported-design.js>]
 *                              [--desktop <desktop-shell.js>]
 *
 * `--design` inserts the D4 export after `emu_env.js` and before `app.js`, the
 * same order the Android host must use when it ships a `design.js` asset.
 * `--desktop` appends the native desktop shell layout after `app.js`; the
 * host is the same `sofuu_ui_*` contract, so the bundle stays one app.
 */
'use strict';

const fs = require('fs');
const path = require('path');

const root = path.resolve(__dirname, '..');
const assets = path.join(root, 'sofuu-android-v-2/app/src/main/assets/v2_ui');
const files = [
  'theme.js',
  'icons.js',
  'bridge.js',
  'sessions.js',
  'shell.js',
  'screens/home.js',
  'screens/chat.js',
  'screens/composer.js',
  'screens/remote_host.js',
  'screens/models.js',
  'screens/settings.js',
  'emu_env.js',
  'app.js'
];

const args = process.argv.slice(2);
let out = path.join(root, 'build/v2_ui.bundle.js');
let design = null;
let desktop = null;
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--out' || args[i] === '-o') {
    out = path.resolve(args[++i] || out);
  } else if (args[i] === '--design') {
    design = path.resolve(args[++i] || '');
    if (!design || !fs.existsSync(design)) {
      console.error('missing design export: ' + (design || '<empty>'));
      process.exit(1);
    }
  } else if (args[i] === '--desktop') {
    desktop = path.resolve(args[++i] || '');
    if (!desktop || !fs.existsSync(desktop)) {
      console.error('missing desktop shell: ' + (desktop || '<empty>'));
      process.exit(1);
    }
  } else if (args[i] === '--help' || args[i] === '-h') {
    console.log('usage: node scripts/v2_ui_bundle.js [--out <path>] [--design <exported-design.js>] [--desktop <desktop-shell.js>]');
    process.exit(0);
  } else {
    console.error('unknown flag: ' + args[i]);
    process.exit(2);
  }
}

const parts = files.map((file) => {
  const full = path.join(assets, file);
  if (!fs.existsSync(full)) {
    console.error('missing v2 asset: ' + full);
    process.exit(1);
  }
  return '/* ---- v2_ui/' + file + ' ---- */\n' + fs.readFileSync(full, 'utf8');
});

if (design) {
  parts.splice(parts.length - 1, 0,
    '/* ---- design export: ' + design + ' ---- */\n' +
    fs.readFileSync(design, 'utf8'));
}

if (desktop) {
  /* Record a repo-relative label, not the absolute build path, so the same
   * source tree produces a byte-identical bundle on every machine. */
  parts.push('/* ---- native desktop shell: ' + path.relative(root, desktop) + ' ---- */\n' +
    fs.readFileSync(desktop, 'utf8'));
}

fs.mkdirSync(path.dirname(out), { recursive: true });
fs.writeFileSync(out, parts.join('\n'));
console.log(out);
