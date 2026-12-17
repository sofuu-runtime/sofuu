'use strict';
// W1 agent workflow (compiled separately; deterministic, no provider).
const W1_DIM = 768;
const W1_FACTS = [
  'workspace fact alpha: the build directory is dist/',
  'workspace fact beta: the test command is make check',
  'workspace fact gamma: the release tag is v1.4.0',
  'workspace fact delta: the owner is the platform team',
  'workspace fact epsilon: the runtime is sofuu',
];

function w1Vec(seed) {
  const v = new Float32Array(W1_DIM);
  for (let i = 0; i < W1_DIM; i++) v[i] = Math.sin(i * seed + seed) * 0.1;
  let n = 0; for (let i = 0; i < W1_DIM; i++) n += v[i] * v[i]; n = Math.sqrt(n);
  if (n > 0) for (let i = 0; i < W1_DIM; i++) v[i] /= n;
  return v;
}

function w1Read(p) { return String(sofuu.fs.readFileSync(p, 'utf8')); }
function w1Result(o) { console.log('W1_RESULT ' + JSON.stringify(o)); }

async function main() {
  const env = process.env;
  const phase = env.W1_PHASE || 'run';
  const ws = env.W1_WORKSPACE;
  const brainPath = env.W1_BRAIN;
  const mcpBin = env.W1_MCP_BIN;
  const project = env.W1_PROJECT;
  const sid = env.W1_SID || 'w1-workflow';

  if (phase === 'run') {
    const task = w1Read(ws + '/task.md');
    if (task.indexOf('W1-TASK') < 0) throw new Error('task.md did not carry the W1 task');

    const client = await sofuu.mcp.connect(mcpBin);
    let names = [];
    try {
      const tl = await client.listTools();
      const arr = Array.isArray(tl) ? tl : (tl.tools || []);
      names = arr.map((t) => t.name);
      if (names.indexOf('replace_in_file') < 0 || names.indexOf('read_text_file') < 0)
        throw new Error('compiled micro MCP server did not advertise its tools: ' + JSON.stringify(names));
      const er = await client.call('tools/call', { name: 'replace_in_file', arguments: {
        path: ws + '/draft.md', find: 'STATUS: TODO', replace: 'STATUS: DONE' } });
      const erText = JSON.stringify(er);
      if (erText.indexOf('changed') < 0) throw new Error('replace_in_file returned no result: ' + erText.slice(0, 300));
      const rr = await client.call('tools/call', { name: 'read_text_file', arguments: { path: ws + '/task.md' } });
      if (JSON.stringify(rr).indexOf('W1-TASK') < 0) throw new Error('read_text_file did not return the task');
    } finally {
      try { client.disconnect(); } catch (eDisc) {}
    }
    const after = w1Read(ws + '/draft.md');
    const edited = after.indexOf('STATUS: DONE') >= 0 && after.indexOf('STATUS: TODO') < 0;

    const h = sofuu.memory.open(brainPath, W1_DIM);
    for (let i = 0; i < W1_FACTS.length; i++) h.remember(w1Vec(i + 1), W1_FACTS[i], 'user', 0);
    h.flush();
    sofuu.memory.close(h);

    // cross-turn: reopen the same .qtsq store and recall what was flushed
    const h2 = sofuu.memory.open(brainPath, W1_DIM);
    let good = 0;
    const got = [];
    for (let i = 0; i < W1_FACTS.length; i++) {
      const hits = h2.recall(w1Vec(i + 1), 3);
      const top = hits && hits.length ? String(hits[0].text || '') : '';
      got.push(top);
      if (top === W1_FACTS[i]) good++;
    }
    const memCount = (typeof h2.count === 'function') ? h2.count() : -1;
    sofuu.memory.close(h2);

    const ts = new Date().toISOString();
    const evs = [
      { kind: 'run_start', schema_version: 1, sid: sid, turn_id: 't1', seq: 1, ts: ts, surface: 'js', payload: {} },
      { kind: 'tool', schema_version: 1, sid: sid, turn_id: 't1', seq: 2, ts: ts, surface: 'js', payload: { id: 'c1', name: 'replace_in_file' } },
      { kind: 'tool_result', schema_version: 1, sid: sid, turn_id: 't1', seq: 3, ts: ts, surface: 'js', payload: { id: 'c1', name: 'replace_in_file', ok: true } },
      { kind: 'memory_store', schema_version: 1, sid: sid, turn_id: 't1', seq: 4, ts: ts, surface: 'js', payload: { count: W1_FACTS.length } },
      { kind: 'stop', schema_version: 1, sid: sid, turn_id: 't1', seq: 5, ts: ts, surface: 'js', payload: { reason: 'done' } },
    ];
    const ap = JSON.parse(sofuu.events.append(JSON.stringify({ project: project, sid: sid, events: evs })));
    const rd = JSON.parse(sofuu.events.read(JSON.stringify({ project: project, sid: sid })));

    w1Result({ ok: true, phase: 'run', tools: names, edited: edited, precision: good / W1_FACTS.length,
      good: good, total: W1_FACTS.length, memCount: memCount, eventsWritten: ap.written | 0,
      eventsRead: rd.count | 0, eventsOk: rd.ok === true });
    return;
  }

  if (phase === 'crash') {
    const h = sofuu.memory.open(brainPath, W1_DIM);
    h.remember(w1Vec(101), 'crash-durable fact: the codename is cedar-42', 'user', 0);
    h.flush();
    sofuu.memory.close(h);
    const client = await sofuu.mcp.connect(mcpBin);
    await client.listTools();
    console.log('W1_CRASH_READY ' + JSON.stringify({ pid: process.pid }));
    await new Promise(function () { setInterval(function () {}, 500); });
    return;
  }

  if (phase === 'verify') {
    const h = sofuu.memory.open(brainPath, W1_DIM);
    let good = 0;
    for (let i = 0; i < W1_FACTS.length; i++) {
      const hits = h.recall(w1Vec(i + 1), 3);
      if (hits && hits.length && String(hits[0].text || '') === W1_FACTS[i]) good++;
    }
    const ch = h.recall(w1Vec(101), 3);
    const crashTop = ch && ch.length ? String(ch[0].text || '') : '';
    const crashFound = crashTop === 'crash-durable fact: the codename is cedar-42';
    sofuu.memory.close(h);
    w1Result({ ok: crashFound && good === W1_FACTS.length, phase: 'verify', precision: good / W1_FACTS.length,
      good: good, total: W1_FACTS.length, crashFound: crashFound, crashTop: crashTop });
    if (!(crashFound && good === W1_FACTS.length)) process.exit(1);
    return;
  }

  throw new Error('unknown W1_PHASE ' + phase);
}

main().then(function () { process.exit(0); }).catch(function (e) {
  console.error('W1_AGENT_ERROR ' + (e && e.stack || e));
  process.exit(1);
});
