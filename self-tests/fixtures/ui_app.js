// A minimal but real v2 UI app used by self-tests/ui.test.js (ctx.renderUi).
// It goes through the production engine: sofuu.ui.surface -> UiEngine ->
// DrawList, exactly like the emulator's own fixtures.
(function () {
  'use strict';
  var ui = globalThis.sofuu.ui;
  var view = ui.surface('main', { title: 'Sofuu Self Test', theme: 'light' });
  view.mount({
    title: 'Sofuu Self Test',
    theme: 'light',
    root: ui.col('root', [
      ui.title('Sofuu UI self test'),
      ui.text('body', 'rendered in-process for the test runner'),
      ui.row('actions', [
        ui.button('primary', 'Primary'),
        ui.button('secondary', 'Secondary'),
      ], { gap: 8 }),
    ], { padding: 16, gap: 12 }),
  });
})();
