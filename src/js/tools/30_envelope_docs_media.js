  /* ── T2 (2026-10-23): one MCP tools/call → result mapping ────────
   * The old adapters read content[0].text only, which silently dropped
   * later blocks, images, resource links and structuredContent — and,
   * worse, turned an isError:true tool failure into a chatty success.
   * This is the single mapper both the agent and chat drivers use; the
   * returned shape matches the T1 tool contract. */
  sofuu.tools.mcpResult = function (res, opts) {
    opts = opts || {};
    /* M4.6 (D04): maxChars: 0 explicitly requests the full result with no
     * cap; an absent maxChars keeps the historical 12000-char context cap. */
    var cap = (opts.maxChars === 0) ? 0 : ((opts.maxChars | 0) || 12000);
    var blocks = (res && res.content) || [];
    var parts = [];
    var images = 0;
    for (var i = 0; i < blocks.length; i++) {
      var b = blocks[i] || {};
      var t = String(b.type || '');
      if (t === 'text') {
        parts.push(String(b.text == null ? '' : b.text));
      } else if (t === 'image' || t === 'audio') {
        var bytes = 0;
        try { bytes = Math.floor(String(b.data || '').length * 3 / 4); } catch (eB) { /* a byte count of 0 is reported for an unreadable payload. */ }
        parts.push('[' + t + ': ' + (b.mimeType || 'unknown') + ', ~' + bytes + ' bytes]');
        images++;
      } else if (t === 'resource') {
        var r = b.resource || {};
        var line = '[resource: ' + (r.uri || '') + (r.mimeType ? ' (' + r.mimeType + ')' : '') + ']';
        if (typeof r.text === 'string' && r.text) line += '\n' + r.text;
        parts.push(line);
      } else if (t === 'resource_link') {
        parts.push('[resource: ' + (b.uri || '') + (b.name ? ' (' + b.name + ')' : '') + ']');
      } else {
        try { parts.push(JSON.stringify(b)); } catch (eJ) { parts.push('[' + t + ']'); }
      }
    }
    var text = parts.join('\n');
    if (res && res.structuredContent && typeof res.structuredContent === 'object') {
      var sj = '';
      try { sj = JSON.stringify(res.structuredContent); } catch (eS) { sj = ''; }
      if (sj) text += (text ? '\n' : '') + '[structuredContent] ' + sj;
    }
    if (!text) text = '(empty tool result)';
    var truncated = false;
    var streamed = false;
    var spillPath = '';
    var fullChars = text.length;
    if (cap > 0 && text.length > cap) {
      /* M4.6 (D04): multi-MB results are streamed to a spill file instead of
       * silently truncated — the context gets a head + the file path, never
       * a dead end. Opt-in via opts.stream / opts.spillPath for smaller
       * over-cap results; automatic past 1 MiB. */
      var shouldSpill = opts.stream === true || typeof opts.spillPath === 'string' ||
        text.length > 1024 * 1024;
      if (shouldSpill) {
        var sink = (typeof opts.spillPath === 'string' && opts.spillPath) ? opts.spillPath : '';
        if (!sink) {
          try { if (sofuu.fs && typeof sofuu.fs.mkdirSync === 'function') sofuu.fs.mkdirSync('.sofuu/tmp', { recursive: true }); }
          catch (eMk) { /* the write below reports a real failure */ }
          sink = '.sofuu/tmp/mcp-result-' + Date.now() + '-' +
            Math.floor(Math.random() * 1000000) + '.txt';
        }
        var wrote = false;
        try {
          if (sofuu.fs && typeof sofuu.fs.writeFileSync === 'function') {
            sofuu.fs.writeFileSync(sink, text);
            wrote = true;
          }
        } catch (eSpill) { wrote = false; }
        if (wrote) {
          streamed = true;
          spillPath = sink;
          text = text.slice(0, Math.min(cap, 1024)) +
            '\n…[MCP result ' + fullChars + ' chars streamed to ' + sink + ']';
          truncated = true;
        }
      }
      if (!streamed) {
        text = text.slice(0, cap) + '\n…[MCP result truncated at ' + cap + ' chars]';
        truncated = true;
      }
    }
    var ok = !(res && res.isError === true);
    var metaOut = {
      contentBlocks: blocks.length,
      images: images,
      truncated: truncated,
      streamed: streamed ? true : undefined,
      spillPath: spillPath || undefined,
      fullChars: truncated ? fullChars : undefined,
    };
    return {
      ok: ok,
      text: text,
      data: res ? res.structuredContent : undefined,
      error: ok ? undefined : { code: 'E_TOOL', message: 'MCP tool reported isError' },
      meta: metaOut,
    };
  };

  /* Streaming MCP response pipe: materialize a raw MCP result's full text to
   * a sink file (chunk-friendly for multi-MB payloads) without a context cap. */
  sofuu.mcp.streamResult = function (res, opts) {
    opts = opts || {};
    var sink = String(opts.sinkPath || opts.path || '');
    if (!sink) throw makeError('E_INVALID_ARGS', 'streamResult: sinkPath is required');
    if (!sofuu.fs || typeof sofuu.fs.writeFileSync !== 'function') {
      throw makeError('E_CAPABILITY', 'streamResult: this host cannot write files');
    }
    var mapped = sofuu.tools.mcpResult(res, { maxChars: 0 });
    sofuu.fs.writeFileSync(sink, mapped.text);
    return {
      ok: mapped.ok,
      path: sink,
      chars: mapped.text.length,
      contentBlocks: mapped.meta.contentBlocks,
    };
  };

  /* ── AGP-015: one result envelope for every dispatcher ─────────────
   * Built-ins return a string (legacy), MCP returns content blocks, plugins
   * and WASM return { ok, text } or { ok, data }. That is four shapes for one
   * concept and every consumer re-guessed. envelope() is the single
   * normalizer:
   *
   *   { ok, text, data?, error?: { code, message, details? },
   *     meta: { tool?, durationMs?, truncated?, ... } }
   *
   * A plain string is {ok:true, text}. `.text` is always a string, so legacy
   * callers that read `.text` keep working. Nothing is swallowed: a typed
   * failure keeps its code. */
  sofuu.tools.envelope = function (result, meta) {
    meta = (meta && typeof meta === 'object') ? meta : {};
    var out = { ok: true, text: '', meta: meta };
    if (result && typeof result === 'object' &&
        (Array.isArray(result.content) || typeof result.isError === 'boolean')) {
      /* A raw MCP payload: content blocks, not an envelope. */
      var m = sofuu.tools.mcpResult(result);
      out.ok = meta.failed === true ? false : m.ok;
      out.text = m.text;
      if (m.data !== undefined) out.data = m.data;
      if (m.error) out.error = m.error;
      out.meta = (function () {
        var merged = {};
        for (var k in m.meta) { if (Object.prototype.hasOwnProperty.call(m.meta, k)) merged[k] = m.meta[k]; }
        for (var k2 in meta) { if (Object.prototype.hasOwnProperty.call(meta, k2)) merged[k2] = meta[k2]; }
        return merged;
      })();
      return out;
    }
    if (result && typeof result === 'object' && typeof result.ok === 'boolean') {
      out.ok = result.ok;
      out.text = (typeof result.text === 'string') ? result.text
        : (result.text === undefined || result.text === null ? '' : String(result.text));
      if (result.data !== undefined) out.data = result.data;
      if (result.error !== undefined && result.error !== null) {
        out.error = (typeof result.error === 'object')
          ? { code: String(result.error.code || 'E_TOOL'),
              message: String(result.error.message || result.error.code || 'tool failed'),
              details: result.error.details }
          : { code: 'E_TOOL', message: String(result.error) };
      }
      if (result.meta && typeof result.meta === 'object') {
        var merged2 = {};
        var kk;
        for (kk in result.meta) { if (Object.prototype.hasOwnProperty.call(result.meta, kk)) merged2[kk] = result.meta[kk]; }
        for (kk in meta) { if (Object.prototype.hasOwnProperty.call(meta, kk)) merged2[kk] = meta[kk]; }
        out.meta = merged2;
      }
      if (out.ok === false && !out.error) out.error = { code: 'E_TOOL', message: out.text || 'tool failed' };
      return out;
    }
    if (result && typeof result === 'object') {
      /* A structured value with no envelope: keep it as data and give the
       * model a JSON rendering (never "[object Object]"). */
      var j = '';
      try { j = JSON.stringify(result); } catch (eJ) { j = String(result); }
      out.text = j;
      out.data = result;
      return out;
    }
    if (result === undefined || result === null) return out;
    out.text = String(result);
    return out;
  };

  /* The public normalized entry. `execute` keeps its raw return for legacy
   * callers; this is the one to use from new code, and it preserves a typed
   * thrown error instead of turning it into an untyped string. */
  sofuu.tools.executeEnvelope = async function (name, params, ctx) {
    var t0 = Date.now();
    try {
      var r = await sofuu.tools.execute(name, params, ctx);
      return sofuu.tools.envelope(r, { tool: name, durationMs: Date.now() - t0 });
    } catch (e) {
      return {
        ok: false,
        text: String((e && e.message) || e),
        error: { code: String((e && e.code) || 'E_TOOL'), message: String((e && e.message) || e) },
        meta: { tool: name, durationMs: Date.now() - t0 },
      };
    }
  };

  /* S4: install the user/project policy when present. Missing files are a
   * no-op; a malformed one leaves the policy in place and is reported by an
   * explicit load() caller (we must not take a driver down over it). */
  try {
    if (sofuu.policy && typeof sofuu.policy.load === 'function') sofuu.policy.load();
  } catch (ePol) { /* no policy file: the binary's default posture applies. */ }

  /* ── AGP-019: document ingestion ─────────────────────────────────
   * Reading a PDF or an HTML page used to be "hope web_open strips it" or
   * nothing. This pack reads local documents with a path jail, a byte cap and
   * UTF-8 validation, and chunks deterministically. PDF text comes from
   * `pdftotext` when it is installed; when it is not, the call fails with
   * E_CAP_MISSING and install guidance — it never returns simulated text.
   * No network access anywhere in this pack. */
  var DOC_MAX_BYTES = 8 * 1024 * 1024;
  var DOC_KINDS = {
    txt: 'text', text: 'text', md: 'text', markdown: 'text', csv: 'text',
    log: 'text', rst: 'text', yaml: 'text', yml: 'text', toml: 'text',
    html: 'html', htm: 'html', xhtml: 'html',
    json: 'json', jsonl: 'json',
    pdf: 'pdf',
  };
  var DOC_HTML_ENTITIES = {
    amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ',
    copy: '©', reg: '®', hellip: '…', mdash: '—', ndash: '–',
  };
  function docExtOf(p) {
    var m = /\.([A-Za-z0-9]+)\s*$/.exec(String(p || ''));
    return m ? m[1].toLowerCase() : '';
  }
  function docStripHtml(html) {
    var s = String(html || '');
    s = s.replace(/<!--[\s\S]*?-->/g, ' ');
    s = s.replace(/<script\b[\s\S]*?<\/script\s*>/gi, ' ');
    s = s.replace(/<style\b[\s\S]*?<\/style\s*>/gi, ' ');
    s = s.replace(/<noscript\b[\s\S]*?<\/noscript\s*>/gi, ' ');
    s = s.replace(/<br\s*\/?>/gi, '\n');
    s = s.replace(/<\/(p|div|li|ul|ol|h[1-6]|tr|table|section|article|header|footer|pre|blockquote)\s*>/gi, '\n');
    s = s.replace(/<[^>]+>/g, ' ');
    s = s.replace(/&#(\d+);/g, function (_m, d) {
      var n = parseInt(d, 10);
      return (n > 0 && n <= 0x10ffff) ? String.fromCodePoint(n) : '';
    });
    s = s.replace(/&#x([0-9a-fA-F]+);/g, function (_m, h) {
      var n = parseInt(h, 16);
      return (n > 0 && n <= 0x10ffff) ? String.fromCodePoint(n) : '';
    });
    s = s.replace(/&([A-Za-z]+);/g, function (m, name) {
      var k = String(name).toLowerCase();
      return Object.prototype.hasOwnProperty.call(DOC_HTML_ENTITIES, k) ? DOC_HTML_ENTITIES[k] : m;
    });
    s = s.replace(/[ \t]+/g, ' ');
    s = s.replace(/ *\n */g, '\n');
    s = s.replace(/\n{3,}/g, '\n\n');
    return s.trim();
  }
  function docAssertUtf8(text, p) {
    if (String(text).indexOf('\uFFFD') >= 0) {
      throw makeError('E_ENCODING',
        'doc_read: ' + String(p) + ' is not valid UTF-8 (convert it first, e.g. `iconv -f latin1 -t utf8`)');
    }
  }
  function docPdfText(p, cap) {
    return new Promise(function (resolve, reject) {
      var out = '';
      var err = '';
      var settled = false;
      var proc = null;
      function finish(code) {
        if (settled) return;
        settled = true;
        if (code === 0 && out.length) { resolve(out.slice(0, cap)); return; }
        var msg = err.trim();
        if (code === 127 || /not found|No such file/i.test(msg)) {
          reject(makeError('E_CAP_MISSING',
            'doc_read: PDF text needs `pdftotext` (install poppler: `brew install poppler` on macOS, ' +
            '`apt-get install poppler-utils` on Debian). No text was extracted.'));
          return;
        }
        reject(makeError('E_TOOL', 'doc_read: pdftotext failed (exit ' + code + ')' +
          (msg ? ': ' + msg.slice(0, 200) : '')));
      }
      try {
        proc = sofuu.spawn({
          command: 'pdftotext',
          args: ['-layout', '-enc', 'UTF-8', p, '-'],
          onStdout: function (c) { if (out.length < cap + 4096) out += String(c); },
          onStderr: function (c) { if (err.length < 2048) err += String(c); },
          onExit: function (code) { finish(code); },
        });
      } catch (eSpawn) {
        settled = true;
        reject(makeError('E_CAP_MISSING',
          'doc_read: PDF text needs `pdftotext` (install poppler). No text was extracted.'));
        return;
      }
      setTimeout(function () {
        if (settled) return;
        try { if (proc && proc.kill) proc.kill('SIGKILL'); } catch (eK) { /* already gone */ }
        settled = true;
        reject(makeError('E_TIMEOUT', 'doc_read: pdftotext timed out after 60s'));
      }, 60000);
    });
  }
  async function docRead(path, opts) {
    opts = opts || {};
    var cap = (opts.maxBytes | 0) > 0 ? (opts.maxBytes | 0) : DOC_MAX_BYTES;
    var p = await readInRoot(path, 'doc_read');
    assertNotSensitive(p);
    var ext = docExtOf(p);
    var kind = DOC_KINDS[ext];
    if (!kind) {
      throw makeError('E_CAP_MISSING',
        'doc_read: unsupported document type ".' + ext + '" (supported: ' +
        Object.keys(DOC_KINDS).sort().join(', ') + ')');
    }
    var size = -1;
    try {
      if (sofuu.fs && typeof sofuu.fs.statSync === 'function') {
        var st = sofuu.fs.statSync(p);
        size = (st && (st.size | 0)) || 0;
        if (size > cap) {
          throw makeError('E_TOO_LARGE',
            'doc_read: ' + p + ' is ' + size + ' bytes (cap ' + cap + '); raise maxBytes explicitly');
        }
      }
    } catch (eStat) {
      if (eStat && eStat.code === 'E_TOO_LARGE') throw eStat;
      /* No statSync: fall through to the read + length check. */
    }
    var text;
    var pages = null;
    if (kind === 'pdf') {
      text = await docPdfText(p, cap);
      pages = (String(text).match(/\f/g) || []).length + 1;
    } else {
      try {
        text = await sofuu.fs.readFile(p, 'utf8');
      } catch (eFs) {
        /* The native reader rejects with a plain Error for a missing or
         * unreadable path; give it the typed code the other readers use so a
         * caller can branch on the code, not on the message text. */
        var fsMsg = String((eFs && eFs.message) || eFs);
        var fsCode = String((eFs && eFs.code) || '');
        if (!fsCode || fsCode === 'ENOENT') {
          throw makeError('E_FS_ERROR', 'doc_read: cannot read ' + p + ' (' +
            (fsMsg || 'unknown filesystem error') + ')');
        }
        throw eFs;
      }
      if (String(text).length > cap) {
        throw makeError('E_TOO_LARGE',
          'doc_read: ' + p + ' exceeds the ' + cap + '-byte cap; raise maxBytes explicitly');
      }
      if (kind === 'html') text = docStripHtml(text);
      else if (kind === 'json') {
        try {
          text = JSON.stringify(JSON.parse(text), null, 2);
        } catch (eJson) {
          throw makeError('E_INVALID_ARGS', 'doc_read: ' + p + ' is not valid JSON (' +
            String((eJson && eJson.message) || eJson) + ')');
        }
      }
      docAssertUtf8(text, p);
    }
    return { path: p, kind: kind, bytes: size >= 0 ? size : String(text).length, text: String(text),
             pages: pages };
  }
  /* Deterministic chunker. Break preference: paragraph, then line, inside the
   * last quarter of the window; otherwise the hard boundary. Offsets are
   * character offsets into the ORIGINAL text, so provenance is exact. */
  function docChunk(text, opts) {
    opts = opts || {};
    var s = String(text == null ? '' : text);
    var size = (opts.size | 0) > 0 ? (opts.size | 0) : 1200;
    if (size < 64) size = 64;
    if (size > 8000) size = 8000;
    var overlap = (opts.overlap === undefined) ? 200 : (opts.overlap | 0);
    if (overlap < 0) overlap = 0;
    if (overlap >= size) overlap = Math.floor(size / 4);
    var out = [];
    var i = 0;
    var hardCeiling = 100000;
    while (i < s.length && out.length < hardCeiling) {
      var end = Math.min(s.length, i + size);
      if (end < s.length) {
        var floor = i + Math.floor(size * 0.75);
        var para = s.lastIndexOf('\n\n', end);
        if (para >= floor) end = para + 2;
        else {
          var nl = s.lastIndexOf('\n', end);
          if (nl >= floor) end = nl + 1;
        }
      }
      if (end <= i) end = Math.min(s.length, i + size);
      out.push({ i: out.length, start: i, end: end, text: s.slice(i, end) });
      if (end >= s.length) break;
      var next = end - overlap;
      if (next <= i) next = i + 1;
      i = next;
    }
    return out;
  }
  TOOLS.doc_read = {
    name: 'doc_read',
    description: 'Read a local document as plain text: .txt, .md, .csv, .json, .html (tags stripped) and .pdf (via pdftotext). Jailed to the project directory, 8 MB cap, UTF-8 only. A missing pdftotext is a typed error, never a guess.',
    parameters: {
      type: 'object',
      properties: {
        path: strField('Document path (relative to cwd or absolute, inside the project)'),
        maxBytes: numField('Override the 8 MB cap (bytes)'),
      },
      required: ['path'],
    },
    execute: async function (a) {
      var r = await docRead(a && a.path, { maxBytes: a && a.maxBytes });
      var head = r.path + ' (' + r.kind + ', ' + r.bytes + ' bytes' +
                 (r.pages ? ', ~' + r.pages + ' pages' : '') + ')';
      if (r.text.length > READ_CAP_CHARS) {
        var cut = r.text.slice(0, READ_CAP_CHARS);
        return head + '\n' + cut + '\n…[document truncated at ' + READ_CAP_CHARS +
               ' chars — use doc_chunk for the rest]';
      }
      return head + '\n' + r.text;
    },
  };
  TOOLS.doc_chunk = {
    name: 'doc_chunk',
    description: 'Split text into deterministic overlapping chunks for embedding or summarisation. Returns chunk index, character range and text.',
    parameters: {
      type: 'object',
      properties: {
        text: strField('Text to split'),
        size: numField('Target chunk size in characters (default 1200, max 8000)'),
        overlap: numField('Overlap in characters (default 200, must be < size)'),
      },
      required: ['text'],
    },
    execute: async function (a) {
      var chunks = docChunk(a && a.text, { size: a && a.size, overlap: a && a.overlap });
      return JSON.stringify({
        count: chunks.length,
        size: (a && a.size) | 0 || 1200,
        overlap: (a && a.overlap === undefined) ? 200 : (a.overlap | 0),
        chunks: chunks.map(function (c) {
          return { i: c.i, start: c.start, end: c.end, chars: c.text.length };
        }),
      });
    },
  };
  sofuu.tools.docRead = docRead;
  sofuu.tools.docChunk = docChunk;

  /* Domain toolpacks:
   *   - coding (alias code): file, shell, and patch tools
   *   - web: web search and reader
   *   - memory: semantic recall and durable learning
   *   - system: runtime and hardware diagnostics */
  /* ── AGP-030: media tools ──────────────────────────────────────────
   * The native APIs exist (sofuu.ai.embedImage / transcribe / speak) but
   * the model could not reach them. Each tool is a thin, jailed wrapper:
   * bytes never leave the project, outputs are capped, and a missing host
   * capability is E_CAP_MISSING instead of a fabricated answer. */
  var MEDIA_MAX_INPUT = 32 * 1024 * 1024;
  function mediaHost() {
    if (typeof sofuu === 'undefined' || !sofuu.ai) {
      throw makeError('E_CAP_MISSING',
        'media tools need the ai host (sofuu.ai is unavailable in this build)');
    }
  }
  async function readMediaBytes(p, tool) {
    var abs = await readInRoot(p, tool);
    assertNotSensitive(abs);
    var st = null;
    try { st = sofuu.fs.statSync(abs); } catch (eSt) { st = null; }
    if (st && st.size > MEDIA_MAX_INPUT) {
      throw makeError('E_TOO_LARGE', tool + ': ' + st.size + ' bytes exceeds the ' +
        MEDIA_MAX_INPUT + '-byte media input cap');
    }
    var bytes = await sofuu.fs.readFileBytes(abs);
    if (!bytes || !bytes.byteLength) throw makeError('E_FS_ERROR', tool + ': empty file ' + p);
    return { path: abs, bytes: bytes };
  }

  TOOLS.image_embed = {
    name: 'image_embed',
    description: 'Embed a local image with the offline IMG1 model. Returns a JSON object with the embedding dimension and the vector. Use it to compare or index images; no network call is made.',
    parameters: {
      type: 'object',
      properties: { path: strField('Image path (jailed to the project directory)') },
      required: ['path'],
    },
    execute: async function (a) {
      mediaHost();
      var got = await readMediaBytes(a && a.path, 'image_embed');
      var vec;
      try { vec = sofuu.ai.embedImage(got.bytes); }
      catch (e) {
        if (e && e.code) throw e;
        throw makeError('E_CAP_MISSING', 'image_embed: ' + String((e && e.message) || e));
      }
      var arr = Array.prototype.slice.call(vec || []);
      return JSON.stringify({ path: rel(got.path), bytes: got.bytes.byteLength,
                              dim: arr.length, vector: arr });
    },
  };

  TOOLS.audio_transcribe = {
    name: 'audio_transcribe',
    description: 'Transcribe a local audio file through the configured provider (OpenAI-compatible /audio/transcriptions). Requires provider, model and api_key; without them this fails with a typed error instead of guessing.',
    parameters: {
      type: 'object',
      properties: {
        path: strField('Audio path (jailed to the project directory)'),
        language: strField('Optional ISO-639-1 language hint'),
        model: strField('Transcription model (provider default when omitted)'),
        provider: strField('Provider id (openai, local, …)'),
        base_url: strField('Override the provider endpoint'),
      },
      required: ['path'],
    },
    execute: async function (a) {
      mediaHost();
      var got = await readMediaBytes(a && a.path, 'audio_transcribe');
      var opts = {};
      for (var k of ['language', 'model', 'provider', 'base_url']) {
        if (a && a[k]) opts[k] = a[k];
      }
      opts.filename = got.path.split('/').pop();
      var res;
      try { res = await sofuu.ai.transcribe(got.bytes, opts); }
      catch (e) {
        if (e && e.code) throw e;
        throw makeError('E_CAP_MISSING', 'audio_transcribe: ' + String((e && e.message) || e));
      }
      var text = (res && (res.text !== undefined ? res.text : res)) || '';
      return JSON.stringify({ path: rel(got.path), text: String(text) });
    },
  };

  TOOLS.speech = {
    name: 'speech',
    description: 'Synthesize speech from text through the configured provider (/audio/speech) and write the audio file into the project. Returns the written path, format and byte count.',
    parameters: {
      type: 'object',
      properties: {
        text: strField('Text to speak'),
        out: strField('Output path (default .sofuu/audio/speech-<n>.<format>)'),
        voice: strField('Provider voice (e.g. alloy)'),
        format: strField('mp3|opus|aac|flac|wav|pcm (default mp3)'),
        model: strField('Speech model'),
        provider: strField('Provider id'),
      },
      required: ['text'],
    },
    execute: async function (a) {
      mediaHost();
      if (!a || typeof a.text !== 'string' || !a.text.trim()) {
        throw makeError('E_INVALID_ARGS', 'speech: text must be a non-empty string');
      }
      var fmt = String((a && a.format) || 'mp3');
      if (['mp3', 'opus', 'aac', 'flac', 'wav', 'pcm'].indexOf(fmt) < 0) {
        throw makeError('E_INVALID_ARGS', 'speech: format must be mp3|opus|aac|flac|wav|pcm');
      }
      var opts = { format: fmt };
      for (var k of ['voice', 'model', 'provider']) {
        if (a && a[k]) opts[k] = a[k];
      }
      var bytes;
      try { bytes = await sofuu.ai.speak(a.text, opts); }
      catch (e) {
        if (e && e.code) throw e;
        throw makeError('E_CAP_MISSING', 'speech: ' + String((e && e.message) || e));
      }
      if (!bytes || typeof bytes.byteLength !== 'number') {
        throw makeError('E_AI_PROTOCOL', 'speech: provider returned no audio bytes');
      }
      var out = (a && a.out) ? await mustBeInRoot(a.out)
        : await mustBeInRoot('.sofuu/audio/speech-' + Date.now() + '.' + fmt);
      await mkdirp(parentDir(out));
      await sofuu.fs.writeFile(out, bytes);
      return JSON.stringify({ path: rel(out), bytes: bytes.byteLength, format: fmt });
    },
  };

  var CODING_TOOLS = ['read_file', 'write_file', 'edit_file', 'apply_patch', 'grep', 'glob',
                      'list_dir', 'bash', 'code_eval', 'todo_write']
    .filter(function (n) { return !(SHELL_DISABLED && n === 'bash'); });

  sofuu.tools.PACKS = {
    coding: CODING_TOOLS,
    code: CODING_TOOLS,
    web: ['web_search', 'web_open'],
    memory: ['memory_search', 'memory_remember'],
    system: ['system_info'],
    /* AGP-019: document ingestion. `doc_ingest` is injected by the agent loop
     * for a memory-enabled agent (it needs that run's brain handle). */
    docs: ['doc_read', 'doc_chunk'],
    doc: ['doc_read', 'doc_chunk'],
    /* AGP-030: local multimodal tools. */
    media: ['image_embed', 'audio_transcribe', 'speech'],
  };

  sofuu.tools.GROUP = CODING_TOOLS;
  sofuu.tools.ENABLED = { bash: !SHELL_DISABLED };

