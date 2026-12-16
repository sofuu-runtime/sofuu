// scripts/bench/fixtures/mcp_kill_probe.js — W_MCP mid-call fault probe.
//
// Connects to the real stdio probe server, starts a side-effecting
// `tools/call`, publishes the child pid, and waits. The Python gate SIGKILLs
// that pid once the body has recorded its effect. The call must reject with
// E_MCP_OUTCOME_UNKNOWN, and the reconnect must not replay it: the effect log
// stays at exactly one line.
//
// Env:
//   MCP_KILL_SERVER  absolute path to mcp_probe_server.py
//   MCP_PID_FILE     file this probe writes the server pid to
//   MCP_EFFECT_LOG   file the server appends one "effect <pid>" line to
//   MCP_SPAWN_LOG    file the server appends one "start <pid>" line to

const SERVER = process.env.MCP_KILL_SERVER || '';
const PID_FILE = process.env.MCP_PID_FILE || '';
const EFFECT_LOG = process.env.MCP_EFFECT_LOG || '';
const SPAWN_LOG = process.env.MCP_SPAWN_LOG || '';

function read(path) {
  try { return String(sofuu.fs.readFileSync(path, 'utf8')); } catch (e) { return ''; }
}

function effectLines() {
  return read(EFFECT_LOG).split('\n').filter(function (l) { return l.trim() !== ''; });
}

function waitForEffect() {
  return new Promise(function (resolve, reject) {
    const started = Date.now();
    (function poll() {
      if (effectLines().length > 0) return resolve();
      if (Date.now() - started > 20000) return reject(new Error('tool body never ran'));
      setTimeout(poll, 25);
    })();
  });
}

(async function main() {
  if (!SERVER || !PID_FILE || !EFFECT_LOG) {
    throw new Error('MCP_KILL_SERVER, MCP_PID_FILE and MCP_EFFECT_LOG are required');
  }
  const client = await sofuu.mcp.connect({
    command: 'python3',
    args: [SERVER],
    env: { MCP_EFFECT_LOG: EFFECT_LOG, MCP_SPAWN_LOG: SPAWN_LOG },
    reconnect: { enabled: true, maxRetries: 3, initialBackoffMs: 50, maxBackoffMs: 200 },
  });

  const pid = client.pid();
  if (!(pid > 0)) throw new Error('connect returned no child pid');
  sofuu.fs.writeFileSync(PID_FILE, String(pid) + '\n');

  let failure = null;
  const call = client.call('slow_effect', {}).then(
    function () { throw new Error('the killed tool call resolved'); },
    function (e) { failure = e; }
  );

  // Publish readiness only after the server's body has actually run, so the
  // gate cannot kill the child before the side effect it must count.
  await waitForEffect();
  sofuu.fs.writeFileSync(PID_FILE + '.ready', String(pid) + '\n');
  await call;

  const code = failure && failure.code;
  const msg = String((failure && failure.message) || failure || '');
  if (code !== 'E_MCP_OUTCOME_UNKNOWN' && msg.indexOf('completion is unknown') < 0) {
    throw new Error('expected E_MCP_OUTCOME_UNKNOWN, got ' + code + ': ' + msg);
  }

  // Give the reconnect/respawn path time to (wrongly) replay the call. An
  // effectful request must not be re-run, so the log stays at one line.
  await new Promise(function (r) { setTimeout(r, 600); });
  const lines = effectLines();
  if (lines.length !== 1) {
    throw new Error('tool body ran ' + lines.length + ' times, expected exactly 1');
  }

  client.disconnect();
  console.log('MCP KILL PROBE: PASS');
  process.exit(0);
})().catch(function (e) {
  console.log('MCP KILL PROBE: FAIL ' + ((e && e.message) || e));
  process.exit(1);
});
