// mcp_native_self_server.js — M4.6 AGP-035 native stdio MCP server fixture.
// Asks the connected client for sampling / roots when its tools are called.
'use strict';
const srv = sofuu.mcp.serve({ name: 'native-self-server', version: '1.0' });

srv.tool('ask', {
  description: 'Ask the client to sample',
  schema: { type: 'object', properties: {}, required: [] },
}, async function () {
  try {
    const r = await srv.requestSampling({
      messages: [{ role: 'user', content: { type: 'text', text: 'ping' } }],
      maxTokens: 8,
    });
    return 'GOT:' + JSON.stringify(r);
  } catch (e) {
    return 'ERR:' + String((e && e.code) || '') + ':' + String((e && e.message) || e);
  }
});

srv.tool('roots', {
  description: 'Ask the client for roots',
  schema: { type: 'object', properties: {}, required: [] },
}, async function () {
  try {
    const r = await srv.listRoots();
    return 'ROOTS:' + JSON.stringify(r);
  } catch (e) {
    return 'ERR:' + String((e && e.code) || '') + ':' + String((e && e.message) || e);
  }
});

srv.start();
