/* scripts/bench/fixtures/ui_warm_probe.js — L4 W_UI gate app.
 *
 * Mounts a real `sofuu.ui` scene with a scrollable list and an input, then
 * drives the engine through the same host functions an app uses. The gate
 * runs this with SOFUU_UI_HEADLESS=1 so no display is required; the renderer
 * is still the real `sofuu __worker ui` child.
 */
const ui = sofuu.ui;

const rows = [];
for (let i = 0; i < 30; i++) {
  rows.push(ui.text('row' + i, 'row ' + i, { height: 40 }));
}

const draft = ui.input('draft', 'draft', { value: '' });
const list = ui.col('list', rows, { scrollable: true, flex: 1 });
const app = ui.app('UI Warm Probe', { theme: 'light' })
  .add(ui.col('main', [draft, list], { padding: 12, gap: 8 }))
  .mount();

draft.setValue('hello-warm');

/* Focus the field through the real pointer route so the warm context has a
 * focus range to restore, not just a draft string. */
const g = globalThis;
g.__sofuu_ui_send_input(JSON.stringify({
  type: 'pointer_down', x: 100, y: 30, button: 0, modifiers: 0, pointer_id: 0,
}));
g.__sofuu_ui_send_input(JSON.stringify({
  type: 'pointer_up', x: 100, y: 30, button: 0, pointer_id: 0,
}));

/* Scroll the list exactly as a pointer wheel would. The list rect starts at
 * x=12,y~68 and spans the window, so (400, 400) is inside it. */
g.__sofuu_ui_send_input(JSON.stringify({
  type: 'scroll', x: 400, y: 400, delta_x: 0, delta_y: -240,
}));
g.__sofuu_ui_send_input(JSON.stringify({
  type: 'scroll', x: 400, y: 400, delta_x: 0, delta_y: 0,
}));

// Let the renderer apply the input and the text patch before the host
// samples the warm context when this script returns. 400 ms leaves room for
// one kinetic-settle frame on a loaded CI host (250 ms occasionally sampled
// mid-fling at ~262 px instead of the requested 240).
await new Promise((resolve) => setTimeout(resolve, 400));

console.log('UI WARM PROBE: MOUNTED', !!app, 'rows', rows.length);
