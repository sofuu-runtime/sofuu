// t818_docs.js — AGP-019: document ingestion (read, strip, chunk, jail).
//
// PURE CHECK: local fixtures only; no network.
//
// RESOURCE: pure: local files in a scratch directory
//
// Run: ./sofuu run scripts/contract/harness/t818_docs.js
'use strict';
setTimeout(function () { console.error("  WATCHDOG"); process.exit(1); }, 20000);
const R = { passed: 0, failed: 0, blocked: 0 };
function ok(label, cond) {
  if (cond) { console.log("  PASS " + label); R.passed++; }
  else { console.error("  FAIL " + label); R.failed++; }
}
function blocked(label, why) {
  console.log("BLOCKED: " + label + " — " + why);
  R.blocked++;
}
async function code(fn, want, label) {
  try { await fn(); ok(label + " (no throw)", false); }
  catch (e) { ok(label, String(e && e.code) === want); }
}
function done(name) {
  if (R.failed) { console.error(name + ": FAILED " + R.failed + "/" + (R.passed + R.failed)); process.exit(1); }
  if (R.blocked) {
    console.error(name + ": BLOCKED (" + R.passed + " checks, " + R.blocked + " blocked)");
    process.exit(2);
  }
  console.log(name + ": OK (" + R.passed + " checks)");
  process.exit(0);
}

(async function () {
  const dir = ".sofuu/contract-t818";
  try { await sofuu.fs.mkdir(dir, { recursive: true }); } catch (_) {}

  // ── real fixtures, three formats ────────────────────────────────
  await sofuu.fs.writeFile(dir + "/notes.md", "# Title\n\nFirst paragraph.\nSecond line.\n");
  await sofuu.fs.writeFile(dir + "/page.html",
    "<html><head><style>body{color:red}</style><script>alert('no')</script></head>" +
    "<body><h1>Heading</h1><p>Hello &amp; welcome.</p><p>Second&nbsp;para.</p></body></html>");
  await sofuu.fs.writeFile(dir + "/data.json", '{"b":2,"a":[1,2,3]}');

  const md = await sofuu.tools.docRead(dir + "/notes.md");
  ok("a markdown document reads as text", md.kind === "text" && md.text.indexOf("First paragraph.") >= 0);
  ok("the byte count is reported", md.bytes > 0);
  const html = await sofuu.tools.docRead(dir + "/page.html");
  ok("html tags are stripped", html.text.indexOf("<p>") < 0 && html.text.indexOf("Hello") >= 0);
  ok("entities are decoded", html.text.indexOf("Hello & welcome.") >= 0);
  ok("script and style bodies are dropped", html.text.indexOf("alert") < 0 && html.text.indexOf("color:red") < 0);
  const json = await sofuu.tools.docRead(dir + "/data.json");
  ok("json is validated and pretty-printed", json.text.indexOf('\n  "b": 2') >= 0);

  // ── constraints ─────────────────────────────────────────────────
  await code(() => sofuu.tools.docRead("/etc/hosts"), "E_PATH_OUTSIDE", "an absolute path outside the project is refused");
  await code(() => sofuu.tools.docRead(dir + "/notes.md", { maxBytes: 4 }), "E_TOO_LARGE", "an over-cap document is refused");
  await code(() => sofuu.tools.docRead(dir + "/nope.xyz"), "E_CAP_MISSING", "an unsupported extension is refused");
  await code(() => sofuu.tools.docRead(dir + "/absent.md"), "E_FS_ERROR", "a missing file is a typed error");

  // ── chunker ─────────────────────────────────────────────────────
  const text = Array.from({ length: 200 }, (_, i) => "line " + i + " of the document").join("\n");
  const a = sofuu.tools.docChunk(text, { size: 200, overlap: 40 });
  const b = sofuu.tools.docChunk(text, { size: 200, overlap: 40 });
  ok("chunking is deterministic", JSON.stringify(a) === JSON.stringify(b));
  ok("the first chunk starts at 0", a[0].start === 0);
  ok("the last chunk ends at the text length", a[a.length - 1].end === text.length);
  ok("chunks cover the whole text without gaps",
     a.every((c, i) => i === 0 || c.start < a[i - 1].end));
  ok("every chunk is within the size bound", a.every((c) => c.text.length <= 200));
  ok("overlap is real", a[1].start < a[0].end);
  ok("offsets reconstruct the text exactly",
     a.every((c) => text.slice(c.start, c.end) === c.text));
  const small = sofuu.tools.docChunk("short", { size: 1200, overlap: 200 });
  ok("a short document is one chunk", small.length === 1 && small[0].text === "short");
  ok("empty text has no chunks", sofuu.tools.docChunk("", {}).length === 0);
  const clamped = sofuu.tools.docChunk(text, { size: 1, overlap: 999 });
  ok("size and overlap are clamped, never inverted", clamped.every((c) => c.text.length >= 1));

  // ── the docs pack ───────────────────────────────────────────────
  const pack = sofuu.tools.PACKS.docs;
  ok("the docs pack is declared", Array.isArray(pack) && pack.indexOf("doc_read") >= 0 && pack.indexOf("doc_chunk") >= 0);
  const listed = sofuu.tools.list({ pack: "docs" }).map((t) => t.name);
  ok("both document tools are listable", listed.indexOf("doc_read") >= 0 && listed.indexOf("doc_chunk") >= 0);

  // ── PDF: a real parser over a real PDF, or a visible block ──────
  /* A hand-built single-page PDF (correct xref offsets, ASCII only) so the
   * extraction path is exercised by a real `pdftotext`, not by a stub. */
  function buildPdf(text) {
    const content = "BT /F1 24 Tf 72 72 Td (" + text + ") Tj ET";
    const objs = [
      "<< /Type /Catalog /Pages 2 0 R >>",
      "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
      "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 144] /Contents 4 0 R " +
        "/Resources << /Font << /F1 5 0 R >> >> >>",
      "<< /Length " + content.length + " >>\nstream\n" + content + "\nendstream",
      "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ];
    let body = "%PDF-1.4\n";
    const offsets = [0];
    for (let i = 0; i < objs.length; i++) {
      offsets.push(body.length);
      body += (i + 1) + " 0 obj\n" + objs[i] + "\nendobj\n";
    }
    const xrefAt = body.length;
    body += "xref\n0 " + (objs.length + 1) + "\n0000000000 65535 f \n";
    for (let i = 1; i <= objs.length; i++) {
      body += String(offsets[i]).padStart(10, "0") + " 00000 n \n";
    }
    body += "trailer\n<< /Size " + (objs.length + 1) + " /Root 1 0 R >>\n";
    body += "startxref\n" + xrefAt + "\n%%EOF\n";
    return body;
  }
  const pdfFixture = dir + "/fixture.pdf";
  await sofuu.fs.writeFile(pdfFixture, buildPdf("Hello PDF Fixture"));
  let havePdf = false;
  await new Promise(function (resolve) {
    try {
      sofuu.spawn({
        command: "sh", args: ["-c", "command -v pdftotext >/dev/null 2>&1"],
        onStdout: function () {}, onStderr: function () {},
        onExit: function (c) { havePdf = c === 0; resolve(); },
      });
    } catch (_) { resolve(); }
  });
  if (!havePdf) {
    blocked("PDF text extraction", "pdftotext is not installed (poppler)");
  } else {
    const pdf = await sofuu.tools.docRead(pdfFixture);
    ok("a real PDF is extracted by pdftotext", pdf.text.indexOf("Hello PDF Fixture") >= 0);
    ok("the PDF byte count is reported", pdf.bytes > 0);
  }

  done("T8.18 documents");
})().catch(function (e) {
  console.error("T8.18 documents: FAILED — " + String((e && e.stack) || e));
  process.exit(1);
});
