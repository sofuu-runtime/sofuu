// Live-agent streaming golden app (PLAN-UI-COMPONENT-EFFECT-CATALOG P4 exit:
// "live agent stream binding and its golden set"). Deterministic by design:
// the token stream comes from the emulator mock route
// (scripts/journeys/agent_stream.mock.json), never from a real model, so
// the golden is reproducible in CI:
//
//   ./sofuu ui emu scripts/journeys/agent_stream_app.js --headless \
//     --journey scripts/journeys/agent_stream.json \
//     --mock-config scripts/journeys/agent_stream.mock.json \
//     --report target/agent-stream/report.json
const ui = sofuu.ui;
const kit = sofuu.uiKit;

const body = ui.col(
  'root',
  [
    kit.AgentMessage('agent_msg', {
      role: 'agent',
      title: 'Streaming reply',
      text: 'Tokens append below as they arrive:',
    }),
    ui.text('stream_text', '', { size: 13 }),
    kit.Composer('composer', { placeholder: 'Ask…', rows: 1 }),
  ],
  { gap: 8 },
);

const view = ui.app('Agent stream', { theme: 'light' }).add(body).mount();

(async () => {
  const res = await fetch('/agent-stream');
  const data = await res.json();
  let acc = '';
  for (const tok of data.tokens || []) {
    acc += tok;
    view.setText('stream_text', acc);
    await new Promise((resolve) => setTimeout(resolve, 40));
  }
})();
