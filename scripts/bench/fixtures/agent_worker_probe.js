// scripts/bench/fixtures/agent_worker_probe.js — W_AGENT lifecycle probe.
//
// Run by gate_agent_worker with cwd = a throwaway project dir and a local
// OpenAI-compatible mock provider. It proves the two task-scoped paths:
//
//   1. a 2-item runMany fan-out crosses into one `sofuu __worker agent`
//      child (the results carry that child's pid), and
//   2. a >4 KiB stateless code_eval crosses into a second child.
//
// The gate owns the worker log and asserts both pids are dead after the run.
//
// Env:
//   AGENT_WORKER_MOCK_URL  http://127.0.0.1:<port> (OpenAI-compatible mock)
//   AGENT_WORKER_LOG       worker log path (the Rust child appends to it)

const MOCK = process.env.AGENT_WORKER_MOCK_URL || '';
const LOG = process.env.SOFUU_AGENT_WORKER_LOG || process.env.AGENT_WORKER_LOG || '';
let bad = 0;

function check(label, cond, detail) {
  if (cond) console.log('PASS ' + label);
  else {
    bad++;
    console.log('FAIL ' + label + (detail === undefined ? '' : ' :: ' + JSON.stringify(detail)));
  }
}

function mockCount(answer) {
  const m = /^mock:(\d+):/.exec(String(answer || ''));
  return m ? parseInt(m[1], 10) : 0;
}

function logEvents() {
  try {
    const text = String(sofuu.fs.readFileSync(LOG, 'utf8'));
    const rows = [];
    for (const line of text.split('\n')) {
      if (!line) continue;
      try { rows.push(JSON.parse(line)); } catch (e) { /* a torn tail is ignored */ }
    }
    return rows;
  } catch (e) { return []; }
}

async function main() {
  check('mock endpoint configured', !!MOCK, MOCK);
  check('worker log configured', !!LOG, LOG);

  const def = {
    name: 'worker_probe',
    system: 'You are a gate probe. Answer with the task text.',
    provider: 'custom',
    model: 'mock-1',
    base_url: MOCK,
    api_key: 'gate-key',
    memory: 'off',
    tools: [],
  };
  sofuu.agent.define(def);
  check('agent worker hook exposed', !!(sofuu.agent && sofuu.agent._worker));

  const hostPid = process.pid;
  const before = logEvents().filter((e) => e.ev === 'spawn').length;

  let steps = 0;
  const many = await sofuu.agent.runMany([
    { agent: 'worker_probe', task: 'alpha', opts: { onStep: function () { steps++; } } },
    { agent: 'worker_probe', task: 'beta' },
  ], { concurrency: 2 });
  const manyTiming = sofuu.agent._worker.last || {};
  const manySpawns = logEvents().filter((e) => e.ev === 'spawn').length - before;

  check('runMany returns two results', Array.isArray(many) && many.length === 2, many && many.length);
  check('runMany answers come from the mock', many[0] && String(many[0].answer).indexOf('alpha') >= 0 &&
        many[1] && String(many[1].answer).indexOf('beta') >= 0,
        [many[0] && many[0].answer, many[1] && many[1].answer]);
  check('runMany spawned exactly one W_AGENT', manySpawns === 1, manySpawns);
  check('runMany results carry the child pid', many[0] && many[0].worker_pid &&
        many[0].worker_pid === many[1].worker_pid, [many[0] && many[0].worker_pid, many[1] && many[1].worker_pid]);
  check('runMany executed outside the host', many[0] && many[0].worker_pid !== hostPid,
        { host: hostPid, child: many[0] && many[0].worker_pid });
  check('onStep is replayed from the child', steps > 0, steps);
  check('Rule A: result then exit', manyTiming.result_ms > 0 && manyTiming.exit_ms >= manyTiming.result_ms &&
        manyTiming.exit_ms - manyTiming.result_ms <= 1000, manyTiming);

  const pad = 'x'.repeat(5000);
  const code = 'var pad = ' + JSON.stringify(pad) + ';\n' +
               'var total = 0;\nfor (var i = 0; i < 42; i++) total += 1;\ntotal;';
  const evalOut = await sofuu.tools.execute('code_eval', { code });
  const evalTiming = sofuu.agent._worker.last || {};
  const evalSpawns = logEvents().filter((e) => e.ev === 'spawn').length - before - manySpawns;
  check('heavy code_eval returns 42', String(evalOut).indexOf('42') >= 0, evalOut);
  check('code_eval spawned one W_AGENT', evalSpawns === 1, evalSpawns);
  check('code_eval child is not the host', evalTiming.pid && evalTiming.pid !== hostPid,
        { host: hostPid, child: evalTiming.pid });
  check('code_eval Rule A: result then exit', evalTiming.result_ms > 0 &&
        evalTiming.exit_ms >= evalTiming.result_ms &&
        evalTiming.exit_ms - evalTiming.result_ms <= 1000, evalTiming);

  /* A definition carrying an inline tool is not portable: the worker must
   * refuse it and the batch must still run in-process. No spawn, no lost
   * closure, no silent tool behavior change. */
  const fallbackDef = {
    name: 'worker_fallback',
    system: 'You are a gate probe. Answer with the task text.',
    provider: 'custom',
    model: 'mock-1',
    base_url: MOCK,
    api_key: 'gate-key',
    memory: 'off',
    tools: [{
      name: 'inline_echo',
      description: 'Echo a fixed marker',
      parameters: { type: 'object', properties: {} },
      execute: function () { return 'inline-ok'; },
    }],
  };
  sofuu.agent.define(fallbackDef);
  const beforeFallback = logEvents().filter((e) => e.ev === 'spawn').length;
  const fb = await sofuu.agent.runMany([
    { agent: 'worker_fallback', task: 'gamma' },
    { agent: 'worker_fallback', task: 'delta' },
  ], { concurrency: 2 });
  const fallbackSpawns = logEvents().filter((e) => e.ev === 'spawn').length - beforeFallback;
  check('non-portable runMany falls back in-process', Array.isArray(fb) && fb.length === 2 &&
        fallbackSpawns === 0 && fb[0] && fb[0].worker_pid === undefined,
        { results: fb && fb.length, spawns: fallbackSpawns, pid: fb[0] && fb[0].worker_pid });

  /* The documented operator opt-out must keep the batch correct and quiet:
   * no child, same answers. */
  const beforeOptOut = logEvents().filter((e) => e.ev === 'spawn').length;
  process.env.SOFUU_AGENT_WORKER = '0';
  const off = await sofuu.agent.runMany([
    { agent: 'worker_probe', task: 'epsilon' },
    { agent: 'worker_probe', task: 'zeta' },
  ], { concurrency: 2 });
  delete process.env.SOFUU_AGENT_WORKER;
  const optOutSpawns = logEvents().filter((e) => e.ev === 'spawn').length - beforeOptOut;
  check('SOFUU_AGENT_WORKER=0 keeps the batch in-process', Array.isArray(off) && off.length === 2 &&
        optOutSpawns === 0 && off[0] && off[0].worker_pid === undefined,
        { results: off && off.length, spawns: optOutSpawns, pid: off[0] && off[0].worker_pid });

  /* §5.2 AgentWarmContext: a checkpoint captured in one child becomes the
   * bounded history of a FRESH child for the same explicitly named thread.
   * Storage is the host's continuity L1 ring; no plaintext reaches disk. */
  const beforeWarm = logEvents().filter((e) => e.ev === 'spawn').length;
  const warm = await sofuu.agent.runMany([
    { agent: 'worker_probe', task: 'warm-one', opts: { warmKey: 'gate-thread' } },
    { agent: 'worker_probe', task: 'warm-two', opts: { warmKey: 'gate-thread' } },
  ], { concurrency: 2 });
  const warmSpawns = logEvents().filter((e) => e.ev === 'spawn').length - beforeWarm;
  const warmPid = warm[0] && warm[0].worker_pid;
  const captured = sofuu.agent._worker.warmContext('gate-thread', 'worker_probe');
  const warmStats = sofuu.agent._worker.warmStats();
  const coldCount = Math.max(mockCount(warm[0] && warm[0].answer), mockCount(warm[1] && warm[1].answer));
  check('AgentWarmContext captured from the child', !!captured &&
        captured.agent === 'worker_probe' && captured.run_id &&
        (captured.run_id === (warm[0] && warm[0].runId) || captured.run_id === (warm[1] && warm[1].runId)),
        captured && { agent: captured.agent, run: captured.run_id,
                      runs: [warm[0] && warm[0].runId, warm[1] && warm[1].runId] });
  check('AgentWarmContext carries the bounded checkpoint window',
        !!captured && Array.isArray(captured.messages) && captured.messages.length >= 2 &&
        Array.isArray(captured.tool_ledger) && captured.cwd && captured.model === 'mock-1',
        captured && { messages: captured.messages && captured.messages.length,
                      ledger: captured.tool_ledger, cwd: captured.cwd, model: captured.model });
  check('AgentWarmContext stays in L1 (fail closed, no plaintext disk)',
        warmStats && warmStats.l1_entries >= 1 && warmStats.l2_entries === 0,
        warmStats);

  const beforeResume = logEvents().filter((e) => e.ev === 'spawn').length;
  const cont = await sofuu.agent.runMany([
    { agent: 'worker_probe', task: 'continue-one', opts: { warmKey: 'gate-thread', resume: true } },
    { agent: 'worker_probe', task: 'continue-two', opts: { warmKey: 'gate-thread', resume: true } },
  ], { concurrency: 2 });
  const resumeSpawns = logEvents().filter((e) => e.ev === 'spawn').length - beforeResume;
  const resumePid = cont[0] && cont[0].worker_pid;
  const resumedCount = Math.max(mockCount(cont[0] && cont[0].answer), mockCount(cont[1] && cont[1].answer));
  check('warm resume answers the new task', cont[0] && String(cont[0].answer).indexOf('continue-one') >= 0 &&
        cont[1] && String(cont[1].answer).indexOf('continue-two') >= 0,
        [cont[0] && cont[0].answer, cont[1] && cont[1].answer]);
  check('warm resume runs in a fresh child', resumeSpawns === 1 && resumePid && resumePid !== warmPid,
        { spawns: resumeSpawns, warm_pid: warmPid, resume_pid: resumePid });
  check('warm resume reaches the provider with prior history', resumedCount > coldCount &&
        coldCount > 0, { cold: coldCount, resumed: resumedCount });
  const warmStatsAfter = sofuu.agent._worker.warmStats();
  check('warm resume still never hits disk',
        warmStatsAfter && warmStatsAfter.l2_entries === 0, warmStatsAfter);

  const summary = {
    host_pid: hostPid,
    run_many_pid: many[0] && many[0].worker_pid,
    eval_pid: evalTiming.pid || 0,
    run_many_ms: manyTiming.exit_ms - manyTiming.result_ms,
    eval_ms: evalTiming.exit_ms - evalTiming.result_ms,
    spawns: manySpawns + evalSpawns + warmSpawns + resumeSpawns,
    fallback_spawns: fallbackSpawns,
    optout_spawns: optOutSpawns,
    on_step_events: steps,
    warm_pid: warmPid || 0,
    warm_resume_pid: resumePid || 0,
    warm_spawns: warmSpawns,
    warm_resume_spawns: resumeSpawns,
    warm_l1: warmStats && warmStats.l1_entries,
    warm_l2: warmStats && warmStats.l2_entries,
    warm_messages: captured && captured.messages ? captured.messages.length : 0,
    warm_cold_msgs: coldCount,
    warm_resumed_msgs: resumedCount,
  };
  console.log('AGENT WORKER PROBE: ' + (bad ? 'FAILED' : 'PASS'));
  console.log('AGENT WORKER SUMMARY: ' + JSON.stringify(summary));
  process.exit(bad ? 1 : 0);
}

main().catch((e) => {
  console.log('ERROR ' + ((e && e.message) || e));
  process.exit(1);
});
