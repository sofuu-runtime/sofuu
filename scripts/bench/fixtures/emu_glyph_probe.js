/* scripts/bench/fixtures/emu_glyph_probe.js — U1/U5 fallback-glyph app.
 *
 * The 2026-12-11 incident was a font fallback blow-up: a scene with CJK and
 * colour emoji made the rasteriser mmap gigabytes. This fixture is the shape
 * that used to hurt — many fallback runs, mixed families, colour emoji — so
 * the gate can bound the companion's peak RSS and prove the atlas caps hold.
 */
const ui = sofuu.ui;

const rows = [];
const samples = [
  'The quick brown fox jumps over the lazy dog',
  'Composer fallback glyph probe — 0123456789',
  '日本語のテキスト かな カナ 漢字',
  '한국어 텍스트 조합',
  'العربية نص تجريبي',
  'हिन्दी पाठ परीक्षण',
  'Ελληνικά δοκιμαστικό κείμενο',
  '🌍🌏🌎 🚀🧪🎛️ ✅❌⚠️',
];
for (let i = 0; i < 24; i++) {
  const line = samples[i % samples.length] + ' #' + i;
  rows.push(ui.text('g' + i, line, { height: 28 }));
}

const app = ui.app('Fallback Glyph Probe', { theme: 'dark' })
  .add(ui.col('main', rows, { padding: 16, gap: 4 }))
  .mount();

await new Promise((resolve) => setTimeout(resolve, 300));
console.log('GLYPH PROBE: MOUNTED', !!app, 'rows', rows.length);
