'use strict';
// prepack.js — copy files that live at the repo root into the npm package.
//
// LICENSE/NOTICE/sofuu.d.ts were already copied inline here. The @builtin/collab
// plugin source is added for the same reason: the CLI resolves
// builtin-plugins/collab/collab.ts from ancestors of the executable, so this
// package root (two levels above bin/runtime/sofuu) makes the plugin available
// on an npm install without a source checkout.
const fs = require('fs');
const path = require('path');

const pkg = __dirname;
const root = path.join(pkg, '..');
for (const name of ['LICENSE', 'NOTICE', 'sofuu.d.ts']) {
  fs.copyFileSync(path.join(root, name), path.join(pkg, name));
}

fs.rmSync(path.join(pkg, 'builtin-plugins'), { recursive: true, force: true });
for (const rel of ['README.md', 'collab/collab.ts', 'collab/README.md']) {
  const dst = path.join(pkg, 'builtin-plugins', rel);
  fs.mkdirSync(path.dirname(dst), { recursive: true });
  fs.copyFileSync(path.join(root, 'builtin-plugins', rel), dst);
}
