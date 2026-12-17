'use strict';
// W1 compiled micro MCP tool server: two real tools over stdio.
const s = sofuu.mcp.serve();
const read = (p) => sofuu.fs.readFileSync(String(p), 'utf8');

s.tool('read_text_file', {
  description: 'Read a UTF-8 text file from disk',
  schema: { type: 'object', properties: { path: { type: 'string' } }, required: ['path'] }
}, (args) => read(args.path));

s.tool('replace_in_file', {
  description: 'Replace literal text in a UTF-8 file',
  schema: { type: 'object', properties: { path: { type: 'string' }, find: { type: 'string' }, replace: { type: 'string' } }, required: ['path', 'find', 'replace'] }
}, (args) => {
  const p = String(args.path);
  const before = read(p);
  const find = String(args.find);
  const next = before.split(find).join(String(args.replace));
  if (next !== before) sofuu.fs.writeFileSync(p, next);
  return JSON.stringify({ changed: next !== before, length: next.length });
});

s.start();
