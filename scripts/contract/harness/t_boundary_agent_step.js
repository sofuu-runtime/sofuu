// t_boundary_agent_step.js — P4: replay the 12 normalized AGP-008 golden traces
// against the pure sofuu.agent.step(state, event) transition kernel.
'use strict';

const fs = require('fs');
const path = require('path');

function main() {
  const fixturePath = path.join('scripts', 'contract', 'fixtures', 'boundary_agent_traces.json');
  const fixture = JSON.parse(fs.readFileSync(fixturePath, 'utf8'));
  let passed = 0;
  let failed = 0;

  for (const t of fixture.traces) {
    const out = sofuu.agent.step(t.state, t.event);
    const eff0 = out.effects && out.effects[0];
    const dec0 = out.decisions && out.decisions[0];
    const ok =
      out.nextState.phase === t.expect_phase &&
      eff0 && eff0.kind === t.expect_effect &&
      dec0 && dec0.recovery === t.expect_recovery &&
      (t.expect_degraded === undefined || out.nextState.degraded === t.expect_degraded) &&
      (t.expect_deadline_ms === undefined || eff0.deadline_ms === t.expect_deadline_ms);
    if (ok) {
      passed++;
      console.log('  ✅ ' + t.id);
    } else {
      failed++;
      console.error('  ❌ FAIL: ' + t.id + ' -> ' + JSON.stringify(out));
    }
  }

  console.log(`\n=== t_boundary_agent_step: ${passed} passed, ${failed} failed ===`);
  process.exit(failed === 0 ? 0 : 1);
}

main();
