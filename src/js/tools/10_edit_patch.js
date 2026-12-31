  /* ── TUI edit/write diff (2026-10-03) ──────────────────────────
   * edit_file/write_file stash a bounded unified diff here for agent.js
   * to forward on the tool_result EVENT. The execute() return strings
   * below are UNCHANGED (the model reads them; existing tests parse
   * them) — this is display-only data for the TUI driver, whose event
   * results are clipped to 200 chars and could otherwise never show WHAT
   * changed. Single-slot: agent.js consumes + clears it per call, so a
   * stale diff can never attach to the wrong event. */
  function setLastDiff(name, diff) {
    try { globalThis.__sofuu_last_diff = { name: name, diff: String(diff || '') }; }
    catch (e) { /* a frozen global loses the diff preview; the tool result itself is unaffected. */ }
  }
  /* Bounded unified diff of one replacement. first = byte offset of the
   * (first) match in text. Context lines come from the ORIGINAL text;
   * removed/added lines from oldS/newS. Capped so a huge replacement
   * cannot flood the TUI (or the event payload): callers pass the limits.
   *
   * Row shape is `NNNN mark content` (4-wide right-aligned gutter, mark
   * in {'-','+',' '}, one space, the line): the TUI driver paints the
   * gutter dim and tints +/- rows full-width like a difftool. The payload
   * itself stays ANSI-free — it also travels to the model. Gutter numbers
   * are old-file lines for context/removed rows and new-file lines for
   * added rows (the @@ header carries both starts). */
  var DIFF_MAX_BODY_LINES = 40;
  function diffNum(n) {
    var s = String(n);
    while (s.length < 4) s = ' ' + s;
    return s;
  }
  function buildEditDiff(rel, text, first, oldS, newS, totalCount) {
    function lineOf(off) {
      var n = 0;
      for (var i = 0; i < off; i++) if (text[i] === '\n') n++;
      return n; /* 0-based */
    }
    var startLine0 = lineOf(first);
    /* Lines spanned by the match, expanded to whole lines: a mid-line
     * replacement of "alpha" shows "-one alpha two" / "+one beta two",
     * not the bare "-alpha" / "+beta" the raw strings would give. */
    var endLine0 = lineOf(first + String(oldS).length - 1);
    if (endLine0 < startLine0) endLine0 = startLine0;
    var allOld = text.split('\n');
    var lineStartOff = first;
    while (lineStartOff > 0 && text[lineStartOff - 1] !== '\n') lineStartOff--;
    var oldBlockText = allOld.slice(startLine0, endLine0 + 1).join('\n');
    var newBlockText = oldBlockText.slice(0, first - lineStartOff) + String(newS) +
      oldBlockText.slice(first - lineStartOff + String(oldS).length);
    var oldBlock = oldBlockText.split('\n');
    var newBlock = newBlockText.split('\n');
    var startLine = startLine0 + 1; /* 1-based for the header */
    var CTX = 3;
    var from = Math.max(0, startLine0 - CTX);
    var to = Math.min(allOld.length, startLine0 + oldBlock.length + CTX);
    var merged = [];
    var oldLn = from + 1, newLn = from + 1;
    for (var l = from; l < to; l++) {
      if (l === startLine0) {
        /* The replaced block: old lines out, new lines in. */
        for (var o = 0; o < oldBlock.length; o++) {
          merged.push({ ln: oldLn++, mark: '-', text: oldBlock[o] });
        }
        for (var nI = 0; nI < newBlock.length; nI++) {
          merged.push({ ln: newLn++, mark: '+', text: newBlock[nI] });
        }
        l += oldBlock.length - 1; /* skip the replaced originals */
        continue;
      }
      merged.push({ ln: oldLn, mark: ' ', text: allOld[l] });
      oldLn++; newLn++;
    }
    var rows = [];
    for (var r = 0; r < merged.length && rows.length < DIFF_MAX_BODY_LINES; r++) {
      rows.push(diffNum(merged[r].ln) + ' ' + merged[r].mark + ' ' + merged[r].text);
    }
    var truncated = merged.length > rows.length;
    var out = ['--- a/' + rel + ' (line ' + startLine + ')',
               '+++ b/' + rel,
               '@@ -' + (from + 1) + ',' + (to - from) +
               ' +' + (from + 1) + ',' + (to - from + (newBlock.length - oldBlock.length)) + ' @@']
      .concat(rows);
    if (truncated) out.push('... (diff truncated — file has the rest)');
    if (totalCount > 1) out.push('... (' + totalCount + ' total replacements; showing the first)');
    return out.join('\n');
  }
  /* Bounded preview of written content: every line is new, so there is no
   * old side. Capped — the model already holds the full content (it sent
   * it); duplicating a whole file into the result would bill context for
   * zero information. */
  var WRITE_PREVIEW_LINES = 25;
  function buildWritePreview(rel, content) {
    var lines = String(content).split('\n');
    var out = ['+++ b/' + rel + ' (' + lines.length + ' lines)'];
    var shown = Math.min(lines.length, WRITE_PREVIEW_LINES);
    for (var i = 0; i < shown; i++) out.push(diffNum(i + 1) + ' + ' + lines[i]);
    if (lines.length > shown) out.push('... (' + (lines.length - shown) + ' more lines)');
    return out.join('\n');
  }

  /* P3.1 edit anchors (2026-10-16): write_file/edit_file RESULTS carry a
   * few numbered lines of the post-change file — mirroring read_file's
   * cat -n format (5-wide number, tab), ≤120 chars/line, ≤5 lines — so
   * the model sees the ACTUAL on-disk result around the change instead
   * of trusting its own splice arithmetic (the catch: a "successful"
   * edit result string proves nothing about line numbers or neighbors,
   * which is exactly what the next edit needs). Freshly re-read from
   * disk, best-effort: any failure keeps the plain result string. */
  function anchorRider(text, midIdx, sideLines) {
    try {
      var lines = String(text).split('\n');
      if (midIdx > text.length) midIdx = text.length;
      var mid = text.slice(0, midIdx).split('\n').length - 1; /* 0-based */
      var lo = Math.max(0, mid - sideLines);
      var hi = Math.min(lines.length, mid + sideLines + 1);
      var out = [];
      for (var i = lo; i < hi; i++) {
        var row = lines[i];
        if (row.length > 120) row = row.slice(0, 119) + '…';
        out.push(('     ' + (i + 1)).slice(-5) + '\t' + row);
      }
      return out.length ? '\npost-edit context:\n' + out.join('\n') : '';
    } catch (e) {
      return '';
    }
  }

  TOOLS.write_file = {
    name: 'write_file',
    description: 'Create or overwrite a file with the full given content (jailed to the project directory; parent dirs are created). For targeted changes prefer edit_file.',
    parameters: {
      type: 'object',
      properties: {
        path: strField('File path relative to cwd'),
        content: strField('The complete file content'),
      },
      required: ['path', 'content'],
    },
    execute: async function (a) {
      if (!a || typeof a.content !== 'string') throw makeError('E_INVALID_ARGS', 'write_file: content must be a string');
      var p = await mustBeInRoot(a.path);
      assertNotSensitive(p);
      await mkdirp(parentDir(p));
      var existed = await sofuu.fs.exists(p);
      if (existed) {
        var fresh = checkFileFresh(p);
        if (!fresh.ok) throw makeError(fresh.code || 'E_FILE_STALE', fresh.message);
      }
      if (globalThis.__sofuu_session_id) {
        try { snapshotTurn(globalThis.__sofuu_session_id, globalThis.__sofuu_turn_num | 0, [p]); }
        catch (eSnap) { /* snapshot best-effort; never block write */ }
      }
      await sofuu.fs.writeFile(p, a.content);
      recordFileRead(p, a.content, 1, a.content.split('\n').length);
      setLastDiff('write_file', buildWritePreview(rel(p), a.content));
      var res = (existed ? 'overwrote ' : 'created ') + rel(p) + ' (' + a.content.length + ' chars)';
      var syn = syntaxCheck(p, a.content);
      if (syn && syn.ok === false) {
        res += ' [syntax error: ' + oneLine(syn.error || 'parse failed') + (syn.line ? ' line ' + syn.line : '') + ']';
      }
      try {
        res += anchorRider(await sofuu.fs.readFile(p, 'utf8'), 0, 2);
      } catch (eW) { /* the write above already succeeded; the anchor rider is
         decorative context for the result line, so a read-back failure must not
         turn a completed write into an error. */ }
      return res;
    },
  };

  /* -- Phase 5: resilient edits (whitespace-tolerant match + syntax dry-run) --
   * Two failure modes used to cost a whole round-trip each: the model
   * restates a block with indentation the file does not use (the literal
   * match misses), or it emits code that does not parse (the garbage lands
   * on disk and the NEXT step discovers it). Both are cheap to catch here.
   *
   * 1. Whitespace-tolerant fallback. When the literal search finds nothing,
   *    lines are compared with leading/trailing whitespace ignored, and the
   *    match must still be UNIQUE - guessing which of two identical blocks
   *    to rewrite is how edits corrupt files. The new block inherits the
   *    matched block's indentation; relative indentation inside it is kept.
   *
   * 2. Syntax dry-run. For .js/.mjs/.cjs/.ts/.json the candidate is PARSED
   *    before it reaches disk (sofuu.parse compiles, never executes). An
   *    edit that would break a file that currently parses is rejected and
   *    nothing is written. A file that is ALREADY broken stays editable -
   *    fixing it is usually why the agent is editing - and the remaining
   *    error comes back as a warning on the result instead.
   *
   * Both paths are additive: literal matching, replace_all and every result
   * string keep their exact old shape, and the gated extension list is
   * deliberately short (md/txt/py/... edits are never blocked). */

  var SYNTAX_GATED = { js: 1, mjs: 1, cjs: 1, ts: 1, json: 1 };

  function extOf(p) {
    var m = /\.([A-Za-z0-9]+)$/.exec(String(p == null ? '' : p));
    return m ? m[1].toLowerCase() : '';
  }

  function oneLine(s) {
    return String(s == null ? '' : s).replace(/\s+/g, ' ').trim().slice(0, 240);
  }

  /* Verdict for one complete candidate body: { ok, error, line } or null.
   * null means the gate does not apply here (free-form extension, or a host
   * runtime without sofuu.parse) - it NEVER means "clean". */
  function syntaxVerdict(text, p) {
    var ext = extOf(p);
    if (!Object.prototype.hasOwnProperty.call(SYNTAX_GATED, ext)) return null;
    if (ext === 'json') {
      try {
        JSON.parse(text);
        return { ok: true };
      } catch (e) {
        var msg = String((e && e.message) || e);
        var lm = /line (\d+)/i.exec(msg);
        return { ok: false, error: 'JSON.parse: ' + oneLine(msg), line: lm ? (parseInt(lm[1], 10) | 0) : 0 };
      }
    }
    var parse = (typeof sofuu !== 'undefined' && sofuu) ? sofuu.parse : null;
    if (typeof parse !== 'function') return null;
    var isTs = ext === 'ts';
    var asModule = ext === 'mjs' || (isTs && /(^|\n)[ \t]*(import|export)\b/.test(text));
    var r = null;
    try { r = parse(text, { filename: rel(p), module: asModule, ts: isTs }); }
    catch (eP) { return null; }
    if (!r || typeof r.ok !== 'boolean') return null;
    if (r.ok) return { ok: true };
    if (!asModule) {
      /* Classic-script mode rejects legal ESM, so retry as a module before
       * calling the file broken. A module that parses but cannot resolve an
       * import reports a non-SyntaxError type - that is a dependency
       * problem, not a syntax one: no verdict (null), never a rejection. */
      var r2 = null;
      try { r2 = parse(text, { filename: rel(p), module: true, ts: isTs }); } catch (eP2) { r2 = null; }
      if (r2 && r2.ok === true) return { ok: true };
      if (r2 && r2.ok === false && r2.type && r2.type !== 'SyntaxError') return null;
    }
    return { ok: false, line: (r.line | 0), error: oneLine(r.error || 'syntax error') };
  }

  /* Gate a candidate before it is written. Returns '' when the edit may
   * proceed (no verdict, or clean); throws when it would introduce a syntax
   * error into a file that parses today; returns a warning rider when the
   * file was already broken and still is. */
  function syntaxGate(before, after, p) {
    var cand = syntaxVerdict(after, p);
    if (!cand || cand.ok) return '';
    var orig = syntaxVerdict(before, p);
    var where = rel(p) + (cand.line > 0 ? ':' + cand.line : '');
    if (orig && orig.ok === false) {
      return '\n[warning] ' + where + ' still does not parse (' + cand.error +
        ') - the file was already broken before this edit.';
    }
    if (!orig) return '';
    throw makeError('E_SYNTAX_REJECTED', 'edit_file: syntax dry-run rejected the edit in ' + where + ': ' +
      cand.error + ' - nothing was written to disk; fix the syntax and retry.');
  }

  function normLine(s) {
    return String(s).replace(/[ \t\r]+$/, '').replace(/^[ \t]+/, '');
  }

  /* Line-block matcher that ignores indentation. Returns one entry per
   * candidate region: { start, end, line, indent }, where [start, end) is
   * the byte span of the matched lines WITHOUT the final newline. */
  function tolerantMatches(text, oldS) {
    var fileLines = String(text).split('\n');
    var starts = [], off = 0, i;
    for (i = 0; i < fileLines.length; i++) { starts.push(off); off += fileLines[i].length + 1; }
    var want = String(oldS == null ? '' : oldS).replace(/\r\n/g, '\n').split('\n');
    while (want.length && !want[0].trim()) want.shift();
    while (want.length && !want[want.length - 1].trim()) want.pop();
    if (!want.length) return [];
    var wantN = [];
    for (i = 0; i < want.length; i++) wantN.push(normLine(want[i]));
    var hits = [];
    for (var s = 0; s + wantN.length <= fileLines.length; s++) {
      var ok = true;
      for (var k = 0; k < wantN.length; k++) {
        if (normLine(fileLines[s + k]) !== wantN[k]) { ok = false; break; }
      }
      if (!ok) continue;
      var last = s + wantN.length - 1;
      var lead = /^[ \t]*/.exec(fileLines[s]);
      var tail = fileLines[last].replace(/[ \t\r]+$/, '');
      hits.push({ start: starts[s], end: starts[last] + tail.length,
                  line: s + 1, indent: lead ? lead[0] : '' });
    }
    return hits;
  }

  /* Re-base a candidate block onto the file's own indentation. base is the
   * candidate's first-line indent (where the model thought the block sat),
   * want is the matched block's real indent. A line that does not start with
   * base keeps its own prefix, so deliberate outdents survive. */
  function reindent(block, base, want) {
    var ls = String(block == null ? '' : block).split('\n');
    if (base === want) return ls.join('\n');
    for (var i = 0; i < ls.length; i++) {
      if (!ls[i].trim()) { ls[i] = ''; continue; }
      ls[i] = want + (ls[i].indexOf(base) === 0 ? ls[i].slice(base.length) : ls[i]);
    }
    return ls.join('\n');
  }

  TOOLS.edit_file = {
    name: 'edit_file',
    description: 'Replace a string in a file. old_string must match exactly ONE place (quote it from read_file); add surrounding context if it is ambiguous, or set replace_all. If the text is not found, a whitespace-tolerant line match is tried (it too must be unique) and the block is re-indented to the file. .js/.mjs/.cjs/.ts/.json edits are syntax-checked before writing: an edit that would break a file that parses today is rejected and nothing is written. Jailed to the project directory.',
    parameters: {
      type: 'object',
      properties: {
        path: strField('File path relative to cwd'),
        old_string: strField('The exact text to replace (must be unique unless replace_all)'),
        new_string: strField('The replacement text'),
        replace_all: boolField('Replace every occurrence instead of requiring a unique match'),
      },
      required: ['path', 'old_string', 'new_string'],
    },
    execute: async function (a) {
      var p = await mustBeInRoot(a && a.path);
      assertNotSensitive(p);
      var oldS = String((a && a.old_string) == null ? '' : a.old_string);
      if (!oldS) throw makeError('E_INVALID_ARGS', 'edit_file: old_string is required (quote it exactly from read_file)');
      var newS = String((a && a.new_string) == null ? '' : a.new_string);
      var replaceAll = !!(a && a.replace_all);
      var freshE = checkFileFresh(p);
      if (!freshE.ok) throw makeError(freshE.code || 'E_FILE_STALE', freshE.message);
      if (globalThis.__sofuu_session_id) {
        try { snapshotTurn(globalThis.__sofuu_session_id, globalThis.__sofuu_turn_num | 0, [p]); }
        catch (eSnapE) { /* snapshot best-effort; never block edit */ }
      }
      var text = await sofuu.fs.readFile(p, 'utf8');
      var count = 0, idx = 0, first = -1;
      while ((idx = text.indexOf(oldS, idx)) >= 0) { count++; if (first < 0) first = idx; idx += oldS.length; }
      if (count > 1 && !replaceAll) {
        throw makeError('E_NOT_UNIQUE', 'edit_file: old_string matches ' + count + ' places in ' + rel(p) +
          ' - include more surrounding context to make it unique, or pass replace_all:true');
      }
      /* removed is what the diff shows as the OLD side: oldS on the literal
       * path, the file's real bytes on the tolerant path (they differ there
       * by indentation - a diff built from oldS would show lines that are
       * not in the file). */
      var removed = oldS;
      var nRep = 1;
      var how = '';
      /* applied is what the file actually receives (the tolerant path
       * re-indents the model's block); the diff must show THESE bytes, not
       * the raw candidate, or the TUI paints lines the file never had. */
      var applied = newS;
      var updated;
      if (count > 0) {
      /* js-6 (AUDIT-2026-09-07): splice literally — String.replace (the old
       * single-match branch) interprets $&, $$, $` and $' in new_string as
       * replacement patterns, silently corrupting the file when the new
       * text contains those two-char sequences. split/join (replace_all)
       * was already literal; the single-match branch now is too. */
        updated = replaceAll ? text.split(oldS).join(newS)
                             : text.slice(0, first) + newS + text.slice(first + oldS.length);
        nRep = replaceAll ? count : 1;
      } else {
        var hits = tolerantMatches(text, oldS);
        if (!hits.length) {
          throw makeError('E_NOT_FOUND', 'edit_file: old_string not found in ' + rel(p) +
            ' - read_file it and copy the exact text (no line block matched either, ignoring indentation)');
        }
        if (hits.length > 1 && !replaceAll) {
          throw makeError('E_NOT_UNIQUE', 'edit_file: old_string matches ' + hits.length + ' places in ' + rel(p) +
            ' ignoring indentation (lines ' + hits.map(function (h) { return h.line; }).join(', ') +
            ') - include more surrounding context to make it unique, or pass replace_all:true');
        }
        var base = (/^[ \t]*/.exec(newS) || [''])[0];
        var crlf = text.indexOf('\r\n') >= 0;
        var spans = hits.slice().sort(function (x, y) { return y.start - x.start; });
        updated = text;
        for (var si = 0; si < spans.length; si++) {
          var sp = spans[si];
          var repl = reindent(newS, base, sp.indent);
          /* The span stops before its line terminator, so the file keeps
           * its own break after the block: a replacement that brings a
           * trailing newline would leave a blank line behind, so drop it. */
          while (repl.length && (repl.charAt(repl.length - 1) === '\n' ||
                                 repl.charAt(repl.length - 1) === '\r')) {
            repl = repl.slice(0, repl.length - 1);
          }
          if (crlf && repl.indexOf('\r') < 0) repl = repl.split('\n').join('\r\n');
          updated = updated.slice(0, sp.start) + repl + updated.slice(sp.end);
        }
        first = hits[0].start;
        removed = text.slice(hits[0].start, hits[0].end).replace(/\r/g, '');
        nRep = hits.length;
        how = ' [whitespace-tolerant match]';
        applied = reindent(newS, base, hits[0].indent);
      }
      /* Dry run BEFORE the write: a rejected edit leaves the file
       * byte-identical on disk. */
      var gateWarn = syntaxGate(text, updated, p);
      await sofuu.fs.writeFile(p, updated);
      recordFileRead(p, updated, 1, updated.split('\n').length);
      setLastDiff('edit_file', buildEditDiff(rel(p), text, first, removed, applied, nRep));
      var res = 'edited ' + rel(p) + ': ' + (nRep === 1 ? '1 replacement' : nRep + ' replacements') +
        ' (' + (updated.length - text.length >= 0 ? '+' : '') + (updated.length - text.length) + ' chars)' + how;
      try {
        /* Anchor against the FRESH on-disk bytes, not the in-memory splice
         * - the rider's whole point is independent proof of what happened. */
        res += anchorRider(await sofuu.fs.readFile(p, 'utf8'), Math.min(first, updated.length), 2);
      } catch (eE) { /* the file may have been deleted between write and read; the rider is optional context. */ }
      return res + gateWarn;
    },
  };
  TOOLS.grep = {
    name: 'grep',
    description: 'Search file contents with a regular expression across the project (skips .git/node_modules/target/dist). Returns path:line: text matches, capped.',
    parameters: {
      type: 'object',
      properties: {
        pattern: strField('JavaScript regular expression source (e.g. "TODO|FIXME")'),
        path: strField('Directory or file to search (default: cwd)'),
        glob: strField('Only search files whose name matches this glob (e.g. "*.js")'),
      },
      required: ['pattern'],
    },
    execute: async function (a) {
      var re;
      try { re = new RegExp(a && a.pattern); } catch (e) { throw makeError('E_INVALID_PATTERN', 'grep: invalid pattern: ' + String(e.message || e)); }
      var root = await readInRoot((a && a.path) || '.', 'grep');
      var gfilter = a && a.glob ? globToRe(a.glob) : null;
      var state = { files: 0, done: false };
      var hits = [];
      await walk(root, async function (file) {
        if (state.done) return;
        if (sensitiveReason(file)) return; /* js-5: credential stores never enter the transcript */
        if (gfilter && !gfilter.test(basename(file))) return;
        var text;
        try { text = await sofuu.fs.readFile(file, 'utf8'); } catch (e) { return; }
        if (text.indexOf('\u0000') >= 0) return; /* binary */
        var ls = text.split('\n');
        for (var i = 0; i < ls.length; i++) {
          if (re.test(ls[i])) {
            hits.push(rel(file) + ':' + (i + 1) + ': ' + ls[i].trim().slice(0, 200));
            if (hits.length >= GREP_MAX_MATCHES) { state.done = true; return; }
          }
        }
      }, state);
      if (!hits.length) return 'no matches for /' + (a && a.pattern) + '/';
      return hits.join('\n') + (state.done ? '\n…(capped at ' + GREP_MAX_MATCHES + ' matches)' : '');
    },
  };

  TOOLS.glob = {
    name: 'glob',
    description: 'Find files by glob pattern across the project (** matches across directories, * within one). Returns paths, capped at ' + GLOB_MAX + '.',
    parameters: {
      type: 'object',
      properties: {
        pattern: strField('Glob pattern, e.g. "src/**/*.rs" or "*.md"'),
        path: strField('Directory to search (default: cwd)'),
      },
      required: ['pattern'],
    },
    execute: async function (a) {
      var re;
      try { re = globToRe((a && a.pattern) || ''); } catch (e) { throw makeError('E_INVALID_PATTERN', 'glob: invalid pattern'); }
      var root = await readInRoot((a && a.path) || '.', 'glob');
      var state = { files: 0, done: false };
      var found = [];
      await walk(root, async function (file) {
        if (found.length >= GLOB_MAX) { state.done = true; return; }
        if (sensitiveReason(file)) return; /* js-5: credential paths never enter the transcript */
        if (re.test(rel(file)) || re.test(basename(file))) found.push(rel(file));
      }, state);
      if (!found.length) return 'no files match ' + (a && a.pattern);
      return found.join('\n') + (found.length >= GLOB_MAX ? '\n…(capped at ' + GLOB_MAX + ')' : '');
    },
  };

  TOOLS.list_dir = {
    name: 'list_dir',
    description: 'List one directory (non-recursive), directories marked with a trailing "/".',
    parameters: {
      type: 'object',
      properties: { path: strField('Directory path (default: cwd)') },
      required: [],
    },
    execute: async function (a) {
      var p = await readInRoot((a && a.path) || '.', 'list_dir');
      var entries = await sofuu.fs.readdir(p);
      var out = [];
      for (var i = 0; i < entries.length && out.length < 500; i++) {
        var full = (p === '/' ? '' : p) + '/' + entries[i];
        out.push((await isDir(full) ? 'd ' : '  ') + entries[i]);
      }
      (out.sort(function (x, y) { return x.slice(2).localeCompare(y.slice(2)); }));
      return rel(p) + '/ (' + entries.length + ' entries)\n' + out.join('\n');
    },
  };

  TOOLS.bash = {
    name: 'bash',
    /* selfTimed: the agent's outer withTimeout must NOT wrap bash —
     * bash polices its OWN timeout below (per-call timeout_ms, up to
     * 10 minutes); an outer 30s default would strangle every long
     * build the agent runs. */
    selfTimed: true,
    description: 'Run a shell command (/bin/sh -c) in the project directory and return stdout+stderr+exit code. Killed at the timeout (default 60s, max 600s). Prefer specific tools for reading/editing files.',
    parameters: {
      type: 'object',
      properties: {
        command: strField('The shell command to run'),
        timeout_ms: numField('Kill after this many ms (10-600000, default 60000)'),
        timeoutMs: numField('Kill after this many ms (alias)'),
        timeout: numField('Kill after this many ms (alias)'),
      },
      required: ['command'],
    },
    execute: async function (a) {
      if (process.env.SOFUU_NO_SHELL) {
        /* Same typed refusal the native spawn gate returns (H-02a), so the
         * tool and sofuu.spawn cannot disagree about the operator's kill
         * switch — and "disabled" stays in the text for the inventory
         * harness. */
        var eNoShell = new Error('E_PERMISSION_DENIED: Process execution disabled by policy');
        eNoShell.code = 'E_PERMISSION_DENIED';
        eNoShell.rule = 'R7.6/shell.enabled';
        eNoShell.tool = 'bash';
        throw eNoShell;
      }
      var cmd = String((a && a.command) || '');
      if (!cmd.trim()) throw makeError('E_INVALID_ARGS', 'bash: command required');
      /* S4/H-01: the policy check for this call now runs in the wrapper
       * (executeWithPolicy) that every executor sits behind, with the same
       * request `{op:'tool.run', tool:'bash', command}`. Keeping a second
       * copy here would evaluate the same pure decision twice per call for
       * no extra safety — the wrapper cannot be bypassed. */
      /* P3 deny-list: a small set of unambiguously catastrophic patterns is
       * refused EVEN when the user approves — a mistyped approval on `rm -rf /`
       * should not need a post-mortem. Matched against the raw command; the
       * tool is not a security boundary (the permission gate is), this only
       * catches the classics before they run. */
      for (var d = 0; d < BASH_DENY.length; d++) {
        if (BASH_DENY[d].test(cmd)) {
          throw makeError('E_SECURITY', 'bash: refused — the command matches a catastrophic ' +
            'pattern (deny-list ' + d + '). If you truly need this, run it yourself in a terminal.');
        }
      }
      var rawTimeout = (a && (a.timeout_ms !== undefined ? a.timeout_ms : (a.timeoutMs !== undefined ? a.timeoutMs : a.timeout)));
      var timeoutVal = typeof rawTimeout === 'number' ? Math.floor(rawTimeout) : parseInt(rawTimeout, 10);
      var timeout = (!isNaN(timeoutVal) && timeoutVal > 0)
        ? Math.min(BASH_MAX_TIMEOUT_MS, Math.max(10, timeoutVal))
        : BASH_DEFAULT_TIMEOUT_MS;
      return await new Promise(function (resolve, rejectP) {
        var out = '', errOut = '', done = false, code = -1, tid = null;
        function capAdd(s) { if (out.length < BASH_OUT_CAP) out += s.slice(0, BASH_OUT_CAP - out.length); }
        function capErr(s) { if (errOut.length < BASH_ERR_CAP) errOut += s.slice(0, BASH_ERR_CAP - errOut.length); }
        function finish(tag) {
          if (done) return;
          done = true;
          if (tid !== null) clearTimeout(tid);
          var s = '$ ' + cmd + '\n' + (tag || '');
          if (out) {
            var dOut = distillOutput(out);
            s += dOut.text;
          }
          if (errOut) {
            var dErr = distillOutput(errOut, { maxBytes: 4096, maxLines: 80 });
            s += '\n[stderr]\n' + dErr.text;
          }
          if (!tag) s += '\n[exit ' + code + ']';
          resolve(s);
        }
        var shArgs = ['-c', cmd];
        var shCmd = '/bin/sh';
        try {
          if (typeof sofuu !== 'undefined' && sofuu.fs && !sofuu.fs.exists('/bin/sh') && sofuu.fs.exists('/system/bin/sh')) {
            shCmd = '/system/bin/sh';
          }
        } catch (_) { /* no /system/bin/sh probe: the caller keeps the default shell. */ }
        var proc;
        try {
          proc = trackProc(sofuu.spawn({
            command: shCmd,
            args: shArgs,
            onStdout: function (chunk) { capAdd(String(chunk)); },
            onStderr: function (chunk) { capErr(String(chunk)); },
            onExit: function (c) { untrackProc(proc); code = c; finish(''); },
          }));
        } catch (e) {
          /* H-01/H-02(a): a policy refusal must not be reported as a normal
           * shell result. The wrapper already refuses the common cases; the
           * native spawn gate can still refuse here (shell.allow at the spawn
           * layer, the SOFUU_NO_SHELL kill switch), and that has to surface
           * as a tool ERROR — a model must not read a denial as `[exit 0]`. */
          var emsg = String((e && e.message) || e);
          if (emsg.indexOf('E_PERMISSION_DENIED') >= 0 || emsg.indexOf('denied by policy') >= 0) {
            done = true;
            if (tid !== null) clearTimeout(tid);
            rejectP(e);
            return;
          }
          resolve('$ ' + cmd + '\nbash: spawn failed: ' + emsg);
          return;
        }
        tid = setTimeout(function () {
          try {
            proc.kill('SIGTERM');
          } catch (e) { /* the process may have exited on its own between the check and the kill. */ }
          setTimeout(function () {
            try {
              proc.kill('SIGKILL');
            } catch (eK) { /* already terminated by SIGTERM; ignore */ }
          }, 200);
          finish('\n[killed: timed out after ' + timeout + 'ms]\n');
        }, timeout);
      });
    },
  };

  /* ── T4 (2026-10-23): apply_patch — Codex-style multi-file patch ──
   * *** Begin Patch / Add File / Update File (@@ hunks) / Delete File /
   * *** End Patch. Every operation is parsed and applied IN MEMORY first;
   * any bad hunk or syntax rejection aborts before the first write, so a
   * multi-file patch is atomic on the filesystem. Context lines must match
   * exactly one place per hunk (whitespace-insensitive, same matcher as
   * edit_file). One diff summary rides the tool event. */
  function parseApplyPatch(text) {
    var lines = String(text).replace(/\r\n/g, '\n').split('\n');
    var i = 0;
    while (i < lines.length && lines[i].trim() === '') i++;
    if (!/^\*\*\* Begin Patch\s*$/.test(lines[i] || '')) {
      throw makeError('E_PATCH_FORMAT', 'apply_patch: missing "*** Begin Patch"');
    }
    i++;
    var ops = [];
    while (i < lines.length) {
      var l = lines[i];
      if (/^\*\*\* End Patch\s*$/.test(l)) return ops;
      var mAdd = /^\*\*\* Add File: (.+)$/.exec(l);
      var mDel = /^\*\*\* Delete File: (.+)$/.exec(l);
      var mUpd = /^\*\*\* Update File: (.+)$/.exec(l);
      if (mAdd) {
        i++;
        var content = [];
        while (i < lines.length && !/^\*\*\* /.test(lines[i])) {
          if (lines[i].charAt(0) !== '+') {
            throw makeError('E_PATCH_FORMAT', 'apply_patch: add-file lines must start with "+" (got "' + lines[i].slice(0, 40) + '")');
          }
          content.push(lines[i].slice(1));
          i++;
        }
        ops.push({ kind: 'add', path: mAdd[1].trim(),
                   content: content.join('\n') + (content.length ? '\n' : '') });
        continue;
      }
      if (mDel) { i++; ops.push({ kind: 'delete', path: mDel[1].trim() }); continue; }
      if (mUpd) {
        i++;
        var hunks = [], h = null;
        while (i < lines.length && !/^\*\*\* /.test(lines[i])) {
          var ln = lines[i];
          if (/^@@/.test(ln)) {
            if (h && (h.old.length || h.new.length)) hunks.push(h);
            h = { header: ln, old: [], new: [] };
            i++;
            continue;
          }
          if (!h) { i++; continue; } /* preamble between the header and @@ */
          var c = ln.charAt(0);
          if (c === '-') h.old.push(ln.slice(1));
          else if (c === '+') h.new.push(ln.slice(1));
          else if (c === ' ' || ln === '') { h.old.push(ln.slice(1)); h.new.push(ln.slice(1)); }
          else throw makeError('E_PATCH_FORMAT', 'apply_patch: unexpected hunk line "' + ln.slice(0, 40) + '"');
          i++;
        }
        if (h && (h.old.length || h.new.length)) hunks.push(h);
        if (!hunks.length) throw makeError('E_PATCH_FORMAT', 'apply_patch: update for ' + mUpd[1].trim() + ' has no hunks');
        ops.push({ kind: 'update', path: mUpd[1].trim(), hunks: hunks });
        continue;
      }
      if (l.trim() === '') { i++; continue; }
      throw makeError('E_PATCH_FORMAT', 'apply_patch: unexpected line "' + l.slice(0, 60) + '"');
    }
    throw makeError('E_PATCH_FORMAT', 'apply_patch: missing "*** End Patch"');
  }
  function applyPatchHunks(text, hunks) {
    var lines = String(text).split('\n');
    for (var h = 0; h < hunks.length; h++) {
      var want = hunks[h].old;
      if (!want.length) {
        throw makeError('E_PATCH_CONTEXT', 'apply_patch: hunk ' + (h + 1) + ' has no context; include surrounding lines');
      }
      var hits = [];
      for (var st = 0; st + want.length <= lines.length; st++) {
        var ok = true;
        for (var k = 0; k < want.length; k++) {
          if (normLine(lines[st + k]) !== normLine(want[k])) { ok = false; break; }
        }
        if (ok) hits.push(st);
      }
      if (hits.length !== 1) {
        throw makeError('E_NOT_UNIQUE', 'apply_patch: hunk ' + (h + 1) + ' context matched ' + hits.length +
                        ' place' + (hits.length === 1 ? '' : 's') + ' (must be unique)');
      }
      lines.splice.apply(lines, [hits[0], want.length].concat(hunks[h].new));
    }
    return lines.join('\n');
  }

  TOOLS.apply_patch = {
    name: 'apply_patch',
    description: 'Apply a multi-file patch atomically. Format: "*** Begin Patch" then "*** Add File: path" (+lines), "*** Update File: path" with @@ hunks (context lines start with a space, removed with "-", added with "+"), or "*** Delete File: path", then "*** End Patch". Hunk context must be unique (quote enough lines). .js/.ts/.json results are syntax-checked; any failure rejects the WHOLE patch and nothing is written. Jailed to the project directory.',
    parameters: {
      type: 'object',
      properties: {
        patch: strField('The complete *** Begin Patch … *** End Patch text'),
      },
      required: ['patch'],
    },
    execute: async function (a) {
      var text = (a && typeof a.patch === 'string') ? a.patch : '';
      if (!text.trim()) throw makeError('E_INVALID_ARGS', 'apply_patch: patch text required');
      var ops = parseApplyPatch(text);
      if (!ops.length) throw makeError('E_PATCH_FORMAT', 'apply_patch: no file operations in the patch');
      var planned = [], i;
      /* Plan phase: resolve every path, apply every hunk in memory, gate the
       * syntax. Nothing touches disk until the whole patch is valid. */
      for (i = 0; i < ops.length; i++) {
        var op = ops[i];
        var p = await mustBeInRoot(op.path);
        assertNotSensitive(p);
        if (op.kind === 'add') {
          if (await sofuu.fs.exists(p)) {
            throw makeError('E_FILE_EXISTS', 'apply_patch: add file already exists: ' + op.path);
          }
          var gateA = syntaxVerdict(op.content, p);
          if (gateA && gateA.ok === false) {
            throw makeError('E_SYNTAX_REJECTED', 'apply_patch: syntax rejected ' + rel(p) +
              (gateA.line > 0 ? ':' + gateA.line : '') + ': ' + gateA.error + ' — nothing was written');
          }
          planned.push({ kind: 'add', path: p, content: op.content });
        } else if (op.kind === 'delete') {
          var beforeD = await sofuu.fs.readFile(p, 'utf8');
          planned.push({ kind: 'delete', path: p, before: beforeD });
        } else {
          var beforeU = await sofuu.fs.readFile(p, 'utf8');
          var afterU = applyPatchHunks(beforeU, op.hunks);
          try { syntaxGate(beforeU, afterU, p); } catch (eG) {
            throw makeError('E_SYNTAX_REJECTED', String(eG.message || eG).replace(/^edit_file:/, 'apply_patch:') + ' (nothing was written)');
          }
          planned.push({ kind: 'update', path: p, after: afterU, hunks: op.hunks.length });
        }
      }
      /* Commit phase. */
      var out = [], diffParts = [];
      for (i = 0; i < planned.length; i++) {
        var pl = planned[i];
        if (pl.kind === 'add') {
          await mkdirp(parentDir(pl.path));
          await sofuu.fs.writeFile(pl.path, pl.content);
          diffParts.push('+++ ' + rel(pl.path) + ' (new file, ' + pl.content.split('\n').length + ' lines)');
          out.push('added ' + rel(pl.path));
        } else if (pl.kind === 'update') {
          await sofuu.fs.writeFile(pl.path, pl.after);
          diffParts.push(buildWritePreview(rel(pl.path), pl.after));
          out.push('updated ' + rel(pl.path) + ' (' + pl.hunks + ' hunk' + (pl.hunks === 1 ? '' : 's') + ')');
        } else {
          await sofuu.fs.rm(pl.path);
          diffParts.push('--- ' + rel(pl.path) + ' (deleted)');
          out.push('deleted ' + rel(pl.path));
        }
      }
      setLastDiff('apply_patch', diffParts.join('\n\n'));
      var res = 'apply_patch: ' + out.join('; ');
      /* Post-edit context for the first updated/added file (T3.1 rider). */
      for (i = 0; i < planned.length; i++) {
        if (planned[i].kind === 'update') {
          try { res += anchorRider(planned[i].after, 0, 2); } catch (eR) { /* rider context is optional in the diff summary. */ }
          break;
        }
      }
      return res;
    },
  };

  /* code_eval — In-process deterministic JavaScript/TypeScript sandboxed execution.
   * Powered by sofuu.sandbox. Has zero-subprocess overhead (< 1ms startup),
   * strict instruction fuel limit (500k ops), 2000ms wall-clock deadline,
   * 16MB memory ceiling, captured console logs, and hermetic host isolation. */
  /* T4 (2026-10-23): persistent sandbox realms for code_eval. Keyed by an
   * explicit session_id or by the run scope, so two concurrent runs never
   * share helpers. endRunScope() closes everything a run left behind. */
  var CODE_SESSIONS = {};
  function codeSessionKey(a) {
    if (a && typeof a.session_id === 'string' && a.session_id) return 'id:' + a.session_id;
    if (a && a.persist === true) {
      var sc = (typeof a.__scope === 'string' && a.__scope) ? a.__scope : 'default';
      return 'run:' + sc.replace(/[^A-Za-z0-9_-]/g, '');
    }
    return '';
  }
  sofuu.tools.endRunScope = function (scope) {
    var sc = String(scope || '');
    var prefix = 'run:' + sc.replace(/[^A-Za-z0-9_-]/g, '');
    Object.keys(CODE_SESSIONS).forEach(function (k) {
      if (k === prefix) {
        try { CODE_SESSIONS[k].close(); } catch (e) { /* an already-closed session is not an error here. */ }
        delete CODE_SESSIONS[k];
      }
    });
    try {
      delete globalThis['__sofuu_todos:' + sc.replace(/[^A-Za-z0-9_-]/g, '')];
    } catch (e2) { /* deleting a key a frozen global never had is a no-op. */ }
  };

  TOOLS.code_eval = {
    name: 'code_eval',
    description: 'Execute JavaScript or TypeScript code in a secure, deterministic in-process sandbox. Use this for math, data manipulation, algorithm verification, parsing, or testing logic. Code runs in < 1ms with captured console.log output. Host OS/filesystem/network APIs are completely disabled for safety.',
    parameters: {
      type: 'object',
      properties: {
        code: {
          type: 'string',
          description: 'The JavaScript/TypeScript code or expression to evaluate. The result of the last expression or return statement is returned.',
        },
        timeout_ms: {
          type: 'number',
          description: 'Optional wall-clock timeout in milliseconds (default 2000, max 10000).',
        },
        fuel_limit: {
          type: 'number',
          description: 'Optional instruction fuel limit (default 500000, max 5000000). Traps infinite loops deterministically.',
        },
        session_id: {
          type: 'string',
          description: 'Optional session name. Calls with the same id share one sandbox realm (helpers and globals persist).',
        },
        persist: {
          type: 'boolean',
          description: 'Keep one realm for this run even without a session_id (the default is a fresh realm per call).',
        },
        reset: {
          type: 'boolean',
          description: 'Drop the session realm before running this call.',
        },
      },
      required: ['code'],
    },
    execute: async function (args) {
      var code = (args && typeof args.code === 'string') ? args.code : '';
      if (!code.trim()) throw makeError('E_INVALID_ARGS', 'code_eval: code string required');
      var timeout = 2000;
      if (args && typeof args.timeout_ms === 'number' && args.timeout_ms > 0) {
        timeout = Math.min(10000, Math.floor(args.timeout_ms));
      }
      var fuel = 500000;
      if (args && typeof args.fuel_limit === 'number' && args.fuel_limit > 0) {
        fuel = Math.min(5000000, Math.floor(args.fuel_limit));
      }

      if (typeof sofuu === 'undefined' || !sofuu.sandbox || typeof sofuu.sandbox.run !== 'function') {
        throw makeError('E_SUBSTRATE_UNAVAILABLE', 'code_eval: sofuu.sandbox runtime substrate not available');
      }

      var key = codeSessionKey(args);
      /* W_AGENT (PLAN-ADAPTIVE-COORDINATOR L5): a large, stateless eval runs
       * in the task-scoped `sofuu __worker agent` child, so the sandbox burst
       * never lands in the host heap. Small evals and named/persistent
       * session realms stay in-process: they beat a child boot and a session
       * cannot cross a process boundary. */
      if (!key) {
        var aw = (typeof globalThis !== 'undefined') ? globalThis.__sofuu_agent_worker : null;
        if (aw && typeof aw.runEval === 'function') {
          var viaWorker = await aw.runEval(args, code);
          if (viaWorker !== null && viaWorker !== undefined) return viaWorker;
        }
      }
      var res;
      if (key) {
        if (args && args.reset === true && CODE_SESSIONS[key]) {
          try { CODE_SESSIONS[key].close(); } catch (eRst) { /* same: closing a session twice is harmless. */ }
          delete CODE_SESSIONS[key];
        }
        var sess = CODE_SESSIONS[key];
        if (!sess) {
          sess = sofuu.sandbox.create({
            fuel: fuel, timeoutMs: timeout, maxMemoryMB: 16,
            captureConsole: true, throwOnError: false,
          });
          CODE_SESSIONS[key] = sess;
        }
        /* `await`: a run only returns a promise when it parks on an async
         * host bridge; code_eval installs none, so this is the sync path. */
        res = await sess.run(code, { fuel: fuel, timeoutMs: timeout, captureConsole: true, throwOnError: false });
      } else {
        res = await sofuu.sandbox.run(code, {
          fuel: fuel,
          timeoutMs: timeout,
          maxMemoryMB: 16,
          captureConsole: true,
          throwOnError: false,
        });
      }

      var out = [];
      if (res.logs && res.logs.length > 0) {
        out.push('=== Console Output ===\n' + res.logs.join('\n'));
      }

      if (res.success) {
        var rStr = '';
        if (typeof res.result === 'undefined') {
          rStr = '(undefined)';
        } else if (typeof res.result === 'string') {
          rStr = res.result;
        } else {
          try {
            rStr = JSON.stringify(res.result, null, 2);
          } catch (eJ) {
            rStr = String(res.result);
          }
        }
        out.push('=== Result ===\n' + rStr);
        out.push('(fuel: ' + (res.fuelUsed || 0) + ' ops, ' + (res.elapsedMs ? res.elapsedMs.toFixed(2) : 0) + 'ms)');
        return out.join('\n\n');
      } else {
        var errType = res.errorType || (res.interrupted ? 'interrupted' : 'error');
        var errDesc = res.error || 'Evaluation failed';
        var eCode = 'ERR_TOOL_ERROR';
        if (errType === 'fuel' || /fuel/i.test(errDesc)) {
          eCode = 'ERR_FUEL_EXHAUSTED';
        } else if (errType === 'timeout' || res.timedOut || /timed? ?out/i.test(errDesc)) {
          eCode = 'ERR_TIMEOUT';
        } else if (errType === 'oom' || /memory|out of memory/i.test(errDesc)) {
          eCode = 'ERR_OOM';
        } else if (errType === 'interrupted') {
          eCode = 'ERR_INTERRUPTED';
        }
        var msg = '=== Execution Failed [' + errType + '] ===\n' + errDesc +
          '\n(fuel consumed: ' + (res.fuelUsed || 0) + ' ops, ' + (res.elapsedMs ? res.elapsedMs.toFixed(2) : 0) + 'ms)';
        var cErr = new Error(msg);
        cErr.name = 'SofuuError';
        cErr.code = eCode;
        cErr.rule = 'RULES.md §3.5';
        cErr.fuelUsed = res.fuelUsed || 0;
        cErr.elapsedMs = res.elapsedMs || 0;
        throw cErr;
      }
    },
  };

  sofuu.tools._loaded = true;
  sofuu.tools.VERSION = '1';
  sofuu.tools.TOOLS = TOOLS;
  /* todo_write — a living checklist the model maintains across a multi-step
   * task (P2, claude-code parity). The steps ride the chat's event stream
   * so hosts render progress; state is one JSON string on a global. */
  TOOLS.todo_write = {
    name: 'todo_write',
    description: 'Maintain the task checklist. Pass the FULL list every time (created/updated in order, status: todo | doing | done). Rewrite it whenever the plan or progress changes — the user watches it live.',
    parameters: {
      type: 'object',
      properties: {
        todos: {
          type: 'array',
          description: 'The complete checklist, in order',
          items: {
            type: 'object',
            properties: {
              content: strField('The step, imperative'),
              status: { type: 'string', enum: ['todo', 'doing', 'done'], description: 'todo = not started, doing = in progress (exactly one), done = finished' },
            },
            required: ['content', 'status'],
          },
        },
      },
      required: ['todos'],
    },
    execute: async function (a) {
      var list = (a && Array.isArray(a.todos)) ? a.todos : null;
      if (!list) throw makeError('E_INVALID_ARGS', 'todo_write: todos array required');
      if (list.length > 50) throw makeError('E_INVALID_ARGS', 'todo_write: max 50 items');
      var clean = [];
      for (var i = 0; i < list.length; i++) {
        var it = list[i] || {};
        var st = String(it.status || 'todo');
        if (st !== 'todo' && st !== 'doing' && st !== 'done') st = 'todo';
        var c = String(it.content || '').trim();
        if (c) clean.push({ content: c.slice(0, 200), status: st });
      }
      if (!clean.length) throw makeError('E_INVALID_ARGS', 'todo_write: at least one non-empty item');
      /* T4: state is per run (the shared loop injects __scope), so a run
       * that never writes a checklist cannot inherit the previous one. */
      var scope = (a && typeof a.__scope === 'string' && a.__scope)
        ? ':' + a.__scope.replace(/[^A-Za-z0-9_-]/g, '') : '';
      try { globalThis['__sofuu_todos' + scope] = JSON.stringify(clean); } catch (eG) { /* a frozen global loses the TUI mirror; the tool result still carries the list. */ }
      return 'checklist updated (' + clean.length + ' step' + (clean.length === 1 ? '' : 's') + ')';
    },
  };

  /* General-purpose system & hardware info tool. */
  TOOLS.system_info = {
    name: 'system_info',
    description: 'Get information about the runtime system, OS platform, hardware architecture, capabilities, and engine status.',
    parameters: {
      type: 'object',
      properties: {},
    },
    execute: async function () {
      var caps = {};
      try {
        if (typeof sofuu.capabilities === 'function') {
          caps = JSON.parse(sofuu.capabilities());
        }
      } catch (eCaps) { /* no capabilities report: the platform probes below answer instead. */ }
      var plat = 'unknown';
      try {
        plat = (typeof process !== 'undefined' && process.platform) || 'unknown';
      } catch (ePlat) { /* platform stays 'unknown', which the report already distinguishes. */ }
      var memInfo = null;
      try {
        if (typeof process !== 'undefined' && typeof process.memoryUsage === 'function') {
          var mu = process.memoryUsage();
          memInfo = { rss_mb: Math.round(mu.rss / 1048576) };
        }
      } catch (eMem) { /* memory stats are best effort; the report omits the field. */ }
      var scouterStatus = null;
      try {
        if (typeof sofuu !== 'undefined' && sofuu.scouter) {
          scouterStatus = JSON.parse(sofuu.scouter.status());
        }
      } catch (eScouter) { /* advisory */ }
      var info = {
        runtime: 'sofuu',
        version: (sofuu.VERSION || '0.3.0-beta'),
        platform: plat,
        capabilities: caps,
        memory: memInfo,
        scouter: scouterStatus,
      };
      return JSON.stringify(info, null, 2);
    },
  };

  /* General-purpose vector memory retrieval tool (backed by QTSQ Cognitive Vector Memory). */
  TOOLS.memory_search = {
    name: 'memory_search',
    description: 'Search long-term semantic memory and knowledge base for stored facts, preferences, or past interactions.',
    parameters: {
      type: 'object',
      properties: {
        query: strField('The search query to match in semantic memory'),
        count: numField('Maximum number of memories to return (1-20, default 5)'),
      },
      required: ['query'],
    },
    execute: async function (args) {
      var q = String((args && args.query) || '').trim();
      if (!q) return 'error: empty query';
      var topK = Math.max(1, Math.min(20, (args && args.count) || 5));
      if (!sofuu.memory || typeof sofuu.memory.search !== 'function') {
        return '(no vector memory subsystem available)';
      }
      try {
        var hits = sofuu.memory.search({ query: q, top_k: topK });
        if (!hits || !hits.length) return '(no matching memories found)';
        return hits.map(function (h, i) {
          return (i + 1) + '. ' + (h.text || h.fact || JSON.stringify(h));
        }).join('\n');
      } catch (e) {
        return 'memory search error: ' + (e.message || String(e));
      }
    },
  };

  /* General-purpose vector memory storage tool. */
  TOOLS.memory_remember = {
    name: 'memory_remember',
    description: 'Store a durable fact, preference, or piece of information in long-term vector memory for future recall.',
    parameters: {
      type: 'object',
      properties: {
        fact: strField('The durable fact, preference, or information to remember'),
      },
      required: ['fact'],
    },
    execute: async function (args) {
      var fact = String((args && args.fact) || '').trim();
      if (!fact) return 'error: empty fact';
      if (!sofuu.memory || typeof sofuu.memory.learn !== 'function') {
        return '(no vector memory subsystem available)';
      }
      try {
        var id = sofuu.memory.learn(fact);
        return 'saved to long-term memory (id: ' + id + ')';
      } catch (e) {
        return 'memory remember error: ' + (e.message || String(e));
      }
    },
  };

