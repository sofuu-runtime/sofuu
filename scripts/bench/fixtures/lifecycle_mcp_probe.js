/* scripts/bench/fixtures/lifecycle_mcp_probe.js — LC1 W_MCP lifecycle probe.
 *
 * A managed command (`sofuu ui snapshot`) installs the coordinator, so this
 * app proves a real stdio MCP child is admitted through BudgetGovernor,
 * registered in Supervisor (visible in `runtime status --json` as kind=mcp),
 * and removed when the client disconnects. Under a tiny spendable budget the
 * connect promise must reject with E_MEM_BUDGET before uv_spawn, leaving the
 * spawn log absent.
 */
const SERVER = process.env.MCP_PROBE_SERVER || '';
const SPAWN_LOG = process.env.MCP_SPAWN_LOG || '';
const REFUSE = process.env.SOFUU_GATE_REFUSE_MCP === '1';

if (!SERVER) {
  console.log('MCP PROBE: ERROR MCP_PROBE_SERVER is required');
} else {
  sofuu.mcp.connect({
    command: 'python3',
    args: [SERVER],
    env: { MCP_SPAWN_LOG: SPAWN_LOG },
  }).then(function (client) {
    const pid = client.pid();
    if (REFUSE) {
      console.log('MCP PROBE: UNEXPECTED', pid);
      client.disconnect();
      return;
    }
    console.log('MCP PROBE: PID', pid);
    const until = Date.now() + Number(process.env.SOFUU_GATE_BUSY_MS || 0);
    while (Date.now() < until) { /* dwell: keep the child visible to status */ }
    client.disconnect();
    console.log('MCP PROBE: DONE');
  }, function (e) {
    const code = (e && (e.code || e.message)) || e;
    if (REFUSE) {
      console.log('MCP PROBE: REFUSED', String(code));
    } else {
      console.log('MCP PROBE: ERROR', String(code));
    }
  });
}
