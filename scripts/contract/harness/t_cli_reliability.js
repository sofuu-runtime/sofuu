// t_cli_reliability.js — End-to-end verification for PLAN-CLI-RELIABILITY-UX-AND-TOKEN-EFFICIENCY
// Covers CLI-3 (wire/quirks/truncation/Retry-After), CLI-4 (stale-file, /rewind,
// syntax hook, scoped command rules), and CLI-5 (read dedup, Rust outline,
// output distiller + spill, compact trigger, working-set manifest).
'use strict';

const fs = require('fs');
const os = require('os');
const path = require('path');

let passed = 0;
let failed = 0;
function check(label, cond, extra) {
  if (cond) { passed++; console.log('  ✅ ' + label); }
  else { failed++; console.error('  ❌ FAIL: ' + label + (extra ? ' -> ' + extra : '')); }
}

function main() {
  const A = sofuu.agent;
  const T = sofuu.tools;
  const origCwd = process.cwd();
  const tmp = path.join(origCwd, '.sofuu', 'tmp', 'cli-plan-' + process.pid + '-' + Date.now());
  fs.mkdirSync(tmp, { recursive: true });
  process.chdir(tmp);

  try {
    // CLI-3: joinEndpoint
    check('joinEndpoint OpenAI base', A.joinEndpoint('https://api.example.com/v1', 'openai') === 'https://api.example.com/v1/chat/completions');
    check('joinEndpoint OpenAI full', A.joinEndpoint('https://api.example.com/v1/chat/completions', 'openai') === 'https://api.example.com/v1/chat/completions');
    check('joinEndpoint Anthropic base', A.joinEndpoint('https://api.anthropic.com', 'anthropic') === 'https://api.anthropic.com/v1/messages');
    check('joinEndpoint Ollama default', A.joinEndpoint('', 'ollama') === 'http://127.0.0.1:11434/api/chat');

    // CLI-3: validateWireResponse
    check('wire rejects empty 200', A.validateWireResponse('application/json', '   ').code === 'E_WIRE_INVALID_ENDPOINT');
    check('wire rejects HTML 200', A.validateWireResponse('text/html', '<html><body>err</body></html>').code === 'E_WIRE_INVALID_ENDPOINT');
    check('wire accepts JSON', A.validateWireResponse('application/json', '{"ok":true}').ok === true);

    // CLI-3: parseRetryAfter
    check('Retry-After numeric seconds', A.parseRetryAfter({ 'Retry-After': '4' }) === 4000);
    check('x-ratelimit-reset fallback', A.parseRetryAfter({ 'x-ratelimit-reset-requests': '2.5' }) === 2500);

    // CLI-3: recoverTruncatedToolArgs
    const rep = A.recoverTruncatedToolArgs('{"path":"a.js","text":"hi');
    check('truncation repairs unclosed string/brace', rep.ok && rep.repaired && rep.value.path === 'a.js' && rep.value.text === 'hi', JSON.stringify(rep));
    const unrec = A.recoverTruncatedToolArgs('not json at all');
    check('truncation returns E_TOOL_ARGS_TRUNCATED', !unrec.ok && unrec.code === 'E_TOOL_ARGS_TRUNCATED');

    // CLI-3: provider-quirks cache
    A.recordProviderQuirk('https://gw.test', 'm1', 'cache_control', false);
    const q = A.getProviderQuirks('https://gw.test/', 'M1');
    check('provider quirks persisted and case-normalized', q.cache_control === false, JSON.stringify(q));

    // CLI-4: read-before-edit staleness guard + read dedup
    const f1 = path.join(tmp, 'sample.js');
    fs.writeFileSync(f1, 'export function alpha() { return 1; }\n', 'utf8');
    const r1 = T.readDedup(f1, 1, 1, fs.readFileSync(f1, 'utf8'));
    check('first read returns full content', !r1.dedup && r1.content.indexOf('alpha') >= 0);
    const r2 = T.readDedup(f1, 1, 1, fs.readFileSync(f1, 'utf8'));
    check('unchanged second read returns dedup pointer', r2.dedup && r2.content.indexOf('unchanged in active context') >= 0);
    const r3 = T.readDedup(f1, 1, 1, fs.readFileSync(f1, 'utf8'), { force: true });
    check('force:true bypasses dedup', !r3.dedup);

    // External modification triggers E_FILE_STALE
    fs.writeFileSync(f1, 'export function alpha() { return 99; }\n', 'utf8');
    const stale = T.checkFileFresh(f1);
    check('external edit triggers E_FILE_STALE', !stale.ok && stale.code === 'E_FILE_STALE', JSON.stringify(stale));

    // CLI-4: /rewind snapshots
    const fNew = path.join(tmp, 'created.js');
    T.snapshotTurn('s1', 1, [f1, fNew]);
    fs.writeFileSync(f1, 'MUTATED\n', 'utf8');
    fs.writeFileSync(fNew, 'TEMP\n', 'utf8');
    check('listSnapshots sees turn_1', T.listSnapshots('s1').indexOf('turn_1') >= 0);
    const rew = T.rewindTurn('s1', 1);
    check('rewind restores original bytes and removes new file',
      rew.ok && fs.readFileSync(f1, 'utf8').indexOf('return 99') >= 0 && !fs.existsSync(fNew),
      JSON.stringify(rew));

    // CLI-4: inline syntax check
    check('syntaxCheck passes valid JS', T.syntaxCheck('ok.js', 'const x = 1;').ok === true);
    check('syntaxCheck catches invalid JS', T.syntaxCheck('bad.js', 'const x = {').ok === false);
    check('syntaxCheck catches invalid JSON', T.syntaxCheck('bad.json', '{nope}').ok === false);

    // CLI-4: scoped command rules reject shell chaining
    check('scoped rule allows prefix match', T.matchCommandRule('Bash(cargo test *)', 'cargo test --lib') === true);
    check('scoped rule rejects && chaining', T.matchCommandRule('Bash(cargo test *)', 'cargo test && rm -rf /') === false);
    check('scoped rule rejects subshell $(...)', T.matchCommandRule('Bash(cargo test *)', 'cargo test $(id)') === false);
    check('scoped rule rejects pipe', T.matchCommandRule('Bash(cargo test *)', 'cargo test | cat') === false);

    // CLI-5: pure-Rust outline
    const ol = T.outline(f1);
    check('pure-Rust outline extracts alpha', Array.isArray(ol) && ol.length === 1 && ol[0].name === 'alpha', JSON.stringify(ol));

    // CLI-5: output distiller strips ANSI, collapses repeats, spills >12 KiB
    const noisy = ['\x1b[32mbuild ok\x1b[0m'].concat(Array(300).fill('compiling dep')).concat(['ERROR: boom', 'done']).join('\n');
    const dist = T.distillOutput(noisy, { maxBytes: 1024, maxLines: 50 });
    check('distiller compacts and spills raw log', dist.compacted && dist.spillPath && fs.existsSync(dist.spillPath) && dist.text.indexOf('ERROR: boom') >= 0, JSON.stringify({ compacted: dist.compacted, spillPath: dist.spillPath }));

    // CLI-5: token-calibrated compaction trigger & manifest
    const ct = A.computeCompactTrigger(70000, 10000, 100000, 0.78);
    check('compact trigger fires at 0.80 >= 0.78', ct.trigger === true && ct.utilization === 0.8, JSON.stringify(ct));
    const mf = A.buildWorkingSetManifest({ goal: 'ship cli', files: [{ path: 'a.js', sha256: '1234567890' }], constraints: ['<6MiB'] });
    check('working-set manifest contains goal and file hash', mf.indexOf('ship cli') >= 0 && mf.indexOf('a.js@12345678') >= 0);

    // LIVE tool bodies: read_file dedup, edit_file E_FILE_STALE, bash distiller
    globalThis.__sofuu_read_dedup = true;
    globalThis.__sofuu_session_id = 'live_s1';
    globalThis.__sofuu_turn_num = 1;
    const relLf = 'live.js';
    const lf = path.join(tmp, 'live.js');
    fs.writeFileSync(lf, 'export const v = 1;\n', 'utf8');
    T.TOOLS.read_file.execute({ path: relLf }).then((lr1) => {
      check('live read_file first read has content', lr1.indexOf('const v = 1') >= 0, lr1);
      return T.TOOLS.read_file.execute({ path: relLf });
    }).then((lr2) => {
      check('live read_file second read dedups', lr2.indexOf('unchanged in active context') >= 0, lr2);
      // External write triggers E_FILE_STALE inside edit_file
      fs.writeFileSync(lf, 'export const v = 2;\n', 'utf8');
      return T.TOOLS.edit_file.execute({ path: relLf, old_string: 'v = 1', new_string: 'v = 3' }).then(
        () => check('live edit_file rejects stale file', false, 'did not throw'),
        (err) => check('live edit_file rejects stale file', String(err.code || err.message).indexOf('E_FILE_STALE') >= 0, String(err))
      );
    }).then(() => {
      // Live chat helpers (trigger lazy load if needed)
      if (sofuu.chat && typeof sofuu.chat.collapsePaste === 'function') {
        const big = Array(10).fill('line').join('\n');
        const cp = sofuu.chat.collapsePaste(big);
        check('chat collapsePaste collapses >6 lines', cp.collapsed && cp.token.indexOf('10 lines') >= 0);
        check('chat expandPastes restores exact text', sofuu.chat.expandPastes(cp.token) === big);
        check('chat suggestCommand fuzzy matches /rewin', sofuu.chat.suggestCommand('/rewin') === 'rewind');
        check('chat cacheHitRate computes ratio', sofuu.chat.cacheHitRate(1000, 750) === 0.75);
        check('chat resolveMention handles @git:diff', sofuu.chat.resolveMention('@git:diff').ok === true);
      }
      globalThis.__sofuu_read_dedup = false;
      process.chdir(origCwd);
      try { fs.rmSync(tmp, { recursive: true, force: true }); } catch (e) { /* cleanup */ }
      console.log(`\n=== t_cli_reliability: ${passed} passed, ${failed} failed ===`);
      process.exit(failed === 0 ? 0 : 1);
    }).catch((e) => {
      globalThis.__sofuu_read_dedup = false;
      process.chdir(origCwd);
      try { fs.rmSync(tmp, { recursive: true, force: true }); } catch (eC) { /* cleanup */ }
      console.error('  ❌ FAIL async:', e);
      process.exit(1);
    });
    return;
  } finally {
    // Cleanup happens after async branch exits in live mode; sync fallback below.
  }
}

main();
