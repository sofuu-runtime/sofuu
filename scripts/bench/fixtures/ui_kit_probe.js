/* scripts/bench/fixtures/ui_kit_probe.js — L4 W_UI gate, no-mount path.
 *
 * A kit build is a real renderer operation but it is not a mount. This script
 * proves the child transport still serves it, and that the host returns
 * cleanly afterwards (Rule A) without ever asking for a window.
 */
const raw = globalThis.__sofuu_ui_kit_build(
  'checkbox',
  JSON.stringify({ id: 'gate-check', label: 'Continue', checked: true }),
  'light'
);
const out = JSON.parse(raw);

if (out && out.error) {
  throw new Error('kit build failed: ' + JSON.stringify(out.error));
}
if (!out || !out.node || out.node.id !== 'gate-check' || out.node.kind === undefined) {
  throw new Error('kit build returned no node: ' + raw);
}
if (!globalThis.__sofuu_ui_headless()) {
  throw new Error('UI surface is not windowless');
}

// Let the host sample/publish the warm context when the script returns.
await new Promise((resolve) => setTimeout(resolve, 150));

console.log('UI KIT PROBE: PASS', out.node.kind.type || out.node.kind, out.node.id);
