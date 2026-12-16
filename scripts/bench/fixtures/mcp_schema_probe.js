// scripts/bench/fixtures/mcp_schema_probe.js — L5 lifecycle probe.
//
// Drives the same helpers the agent planner uses (resolveTools, mcpInventory,
// the idle-TTL scheduler, the persisted schema cache) against a real stdio
// MCP server. Run by gate_mcp_worker with cwd = a throwaway project dir.
//
// Env:
//   MCP_PROBE_SERVER  absolute path to mcp_probe_server.py
//   MCP_SPAWN_LOG     file the child appends one "start <pid>" line to
//   MCP_PROBE_SECRET  value that must be hashed, never persisted

const SERVER = process.env.MCP_PROBE_SERVER || '';
const LOG = process.env.MCP_SPAWN_LOG || '';
const SECRET = process.env.MCP_PROBE_SECRET || '';
let bad = 0;

function check(label, cond) {
  if (cond) console.log('PASS ' + label);
  else { bad++; console.log('FAIL ' + label); }
}

function spawnCount() {
  try {
    const text = String(sofuu.fs.readFileSync(LOG, 'utf8'));
    return text.split('\n').filter((l) => l.indexOf('start ') === 0).length;
  } catch (e) { return -1; }
}

async function main() {
  /* The agent driver is lazy: touch a deferred method so the accessors in
   * install_lazy_drivers() force the bytecode load before reading the hooks. */
  void sofuu.agent.run;
  const H = sofuu.agent._mcpTestHooks;
  check('hooks exposed', !!H);

  const set = {
    name: 'ttl', command: 'python3', args: [SERVER],
    env: { MCP_SPAWN_LOG: LOG, MCP_PROBE_SECRET: SECRET },
  };
  H.clear(set);
  H.setIdleTtl(null);
  /* Pin the tier for the TTL checks: production reads the Rust governor,
   * which legitimately reports Warn/Critical on a busy host. The governor's
   * 45/15/0 table is asserted by the rt::budget_governor tests; this probe
   * is about the scheduler honoring the tier. */
  H.setPressure('normal');
  check('Normal tier TTL is 45 s', H.idleTtlMs() === 45000);
  H.setPressure('warn');
  check('Warn drops the TTL to 15 s', H.idleTtlMs() === 15000);
  H.setPressure('critical');
  check('Critical collapses the TTL to 0', H.idleTtlMs() === 0);
  H.setPressure('normal');
  check('Normal restores 45 s', H.idleTtlMs() === 45000);

  const def = {
    name: 'probe', mcpSets: [set], inlineTools: [], webTools: [], codeTools: [],
    pluginTools: [], hostTools: [], systemTools: [], memoryTools: [], memory: 'off',
  };

  const first = await H.resolve(def, () => {});
  check('first resolve advertises echo', first.specs.some((s) => s.name === 'echo' && s.parameters));
  const path = H.cachePath(set);
  check('cache file exists', !!path && sofuu.fs.existsSync(path));
  const before = spawnCount();
  check('one server spawned for the first resolve', before === 1);

  H.flushIdle();
  const second = await H.resolve(def, () => {});
  check('cached resolve advertises echo', second.specs.some((s) => s.name === 'echo'));
  check('cached resolve spawns nothing', spawnCount() === before);

  const out = await second.exec.echo({ text: 'after-cache' });
  check('lazy call returns the server answer', JSON.stringify(out).indexOf('after-cache') >= 0);
  check('lazy call spawns exactly one server', spawnCount() === before + 1);
  check('lazy call leaves one pooled client', H.poolSize() === 1);

  const cached = H.cached(set);
  check('cache stores the tool schema', !!cached && cached.tools.some((t) => t.name === 'echo'));
  check('cache stores the protocol version', !!cached && /^\d{4}-\d{2}-\d{2}$/.test(cached.protocolVersion));
  check('cache stores the resource URI', !!cached && cached.resources.some((r) => r.uri === 'file:///tmp/lifecycle-probe.txt'));
  const raw = String(sofuu.fs.readFileSync(path, 'utf8'));
  check('cache never persists env values', !SECRET || raw.indexOf(SECRET) < 0);

  H.setIdleTtl(80);
  H.scheduleIdle();
  await new Promise((r) => setTimeout(r, 250));
  check('short grace disconnects after the TTL', H.poolSize() === 0);
  H.setIdleTtl(null);

  sofuu.fs.writeFileSync(path, '{torn');
  check('torn cache is ignored', H.cached(set) === null);
  const third = await H.resolve(def, () => {});
  check('torn cache reconnects and refreshes', third.specs.some((s) => s.name === 'echo') &&
        spawnCount() === before + 2);
  check('refresh rewrote a valid cache', !!H.cached(set));
  H.flushIdle();

  console.log('MCP CACHE PROBE: ' + (bad ? 'FAILED' : 'PASS'));
  process.exit(bad ? 1 : 0);
}

main().catch((e) => { console.log('ERROR ' + ((e && e.message) || e)); process.exit(1); });
