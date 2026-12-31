  /* ── T3 (2026-10-23): one lightweight schema validator ───────────
   * No external dependency. Covers type (incl. unions and integer),
   * required, properties (recursive), items (recursive) and enum.
   * `sofuu.tools.validateArgs` also backs the agent's responseSchema
   * check, so tool arguments and structured answers share one semantics. */
  function schemaTypeOk(v, t) {
    if (t === 'string') return typeof v === 'string';
    if (t === 'number') return typeof v === 'number' && isFinite(v);
    if (t === 'integer') return typeof v === 'number' && isFinite(v) && Math.floor(v) === v;
    if (t === 'boolean') return typeof v === 'boolean';
    if (t === 'array') return Array.isArray(v);
    if (t === 'object') return !!v && typeof v === 'object' && !Array.isArray(v);
    if (t === 'null') return v === null;
    return true;
  }
  /* AGP-020: the validator is a BOUNDED JSON Schema subset, not a general
   * implementation. oneOf/anyOf/const/pattern/format are supported with hard
   * limits so a hostile schema cannot burn the event loop: 64 levels of
   * nesting, 200 chars of pattern, no nested quantifiers. Anything outside
   * the subset is ignored, never silently treated as "valid". */
  var SCHEMA_MAX_DEPTH = 64;
  var SCHEMA_MAX_PATTERN = 200;
  var SCHEMA_FORMATS = {
    email: /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/,
    date: /^\d{4}-\d{2}-\d{2}$/,
    'date-time': /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$/,
    uuid: /^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$/,
    uri: /^[a-z][a-z0-9+.-]*:\/\/\S+$/i,
  };
  function compileBoundedPattern(src) {
    var s = String(src);
    if (s.length > SCHEMA_MAX_PATTERN) {
      var tooLong = makeError('E_SCHEMA_REGEX', 'pattern is ' + s.length + ' chars (cap ' + SCHEMA_MAX_PATTERN + ')');
      tooLong.pattern = s.slice(0, 40) + '...';
      throw tooLong;
    }
    /* Nested quantifiers like (a+)+ backtrack exponentially. Refuse the
     * shape rather than hope the input stays short. */
    if (/\([^)]*[+*]\)[+*]/.test(s) || /(\+|\*|\{\d+,\d*\})\s*(\+|\*)/.test(s)) {
      var nested = makeError('E_SCHEMA_REGEX', 'pattern has a nested quantifier');
      nested.pattern = s.slice(0, 40);
      throw nested;
    }
    try { return new RegExp(s); }
    catch (e) {
      var bad = makeError('E_SCHEMA_REGEX', 'pattern does not compile: ' + String((e && e.message) || e));
      bad.pattern = s.slice(0, 40);
      throw bad;
    }
  }
  function schemaWalk(v, schema, path, depth) {
    if (!schema || typeof schema !== 'object') return null;
    depth = depth | 0;
    if (depth > SCHEMA_MAX_DEPTH) {
      return { path: path || '$', error: 'schema nesting exceeds ' + SCHEMA_MAX_DEPTH };
    }
    if (Object.prototype.hasOwnProperty.call(schema, 'const') && schema.const !== v) {
      return { path: path || '$', error: 'must equal ' + JSON.stringify(schema.const) };
    }
    if (Array.isArray(schema.oneOf) && schema.oneOf.length) {
      var one = 0;
      for (var oi = 0; oi < schema.oneOf.length; oi++) {
        if (!schemaWalk(v, schema.oneOf[oi], path, depth + 1)) one++;
      }
      if (one !== 1) {
        return { path: path || '$', error: 'must match exactly one of ' + schema.oneOf.length + ' schemas (matched ' + one + ')' };
      }
    }
    if (Array.isArray(schema.anyOf) && schema.anyOf.length) {
      var any = false;
      for (var ai2 = 0; ai2 < schema.anyOf.length; ai2++) {
        if (!schemaWalk(v, schema.anyOf[ai2], path, depth + 1)) { any = true; break; }
      }
      if (!any) return { path: path || '$', error: 'must match at least one of ' + schema.anyOf.length + ' schemas' };
    }
    if (schema.not && typeof schema.not === 'object') {
      if (!schemaWalk(v, schema.not, path, depth + 1)) {
        return { path: path || '$', error: 'must not match the excluded schema' };
      }
    }
    if (Array.isArray(schema.enum) && schema.enum.length) {
      var found = false;
      for (var i = 0; i < schema.enum.length; i++) {
        if (schema.enum[i] === v) { found = true; break; }
      }
      if (!found) {
        return { path: path || '$', error: 'must be one of ' + JSON.stringify(schema.enum) };
      }
    }
    if (schema.type) {
      var types = Array.isArray(schema.type) ? schema.type : [schema.type];
      var okT = false;
      for (var ti = 0; ti < types.length; ti++) {
        if (schemaTypeOk(v, types[ti])) { okT = true; break; }
      }
      if (!okT) return { path: path || '$', error: 'must be ' + types.join('|') };
    }
    if (typeof schema.minimum === 'number' && typeof v === 'number' && v < schema.minimum) {
      return { path: path || '$', error: 'must be >= ' + schema.minimum };
    }
    if (typeof schema.maximum === 'number' && typeof v === 'number' && v > schema.maximum) {
      return { path: path || '$', error: 'must be <= ' + schema.maximum };
    }
    if (typeof schema.minLength === 'number' && typeof v === 'string' && v.length < schema.minLength) {
      return { path: path || '$', error: 'must have at least ' + schema.minLength + ' characters' };
    }
    if (typeof schema.maxLength === 'number' && typeof v === 'string' && v.length > schema.maxLength) {
      return { path: path || '$', error: 'must have at most ' + schema.maxLength + ' characters' };
    }
    if (typeof v === 'string') {
      if (typeof schema.pattern === 'string' && schema.pattern) {
        var reP = compileBoundedPattern(schema.pattern);
        if (!reP.test(v)) return { path: path || '$', error: 'must match /' + schema.pattern + '/' };
      }
      if (typeof schema.format === 'string' && SCHEMA_FORMATS[schema.format]) {
        if (!SCHEMA_FORMATS[schema.format].test(v)) {
          return { path: path || '$', error: 'must be a valid ' + schema.format };
        }
      }
    }
    if (typeof schema.minItems === 'number' && Array.isArray(v) && v.length < schema.minItems) {
      return { path: path || '$', error: 'must have at least ' + schema.minItems + ' items' };
    }
    if (typeof schema.maxItems === 'number' && Array.isArray(v) && v.length > schema.maxItems) {
      return { path: path || '$', error: 'must have at most ' + schema.maxItems + ' items' };
    }
    if (v && typeof v === 'object' && !Array.isArray(v)) {
      var req = Array.isArray(schema.required) ? schema.required : [];
      for (var r = 0; r < req.length; r++) {
        if (!(req[r] in v)) {
          return { path: (path ? path + '.' : '') + req[r], error: 'is required' };
        }
      }
      var props = (schema.properties && typeof schema.properties === 'object')
        ? schema.properties : null;
      if (props) {
        for (var k in props) {
          if (!Object.prototype.hasOwnProperty.call(v, k) || v[k] === undefined) continue;
          var sub = schemaWalk(v[k], props[k], (path ? path + '.' : '') + k, depth + 1);
          if (sub) return sub;
        }
      }
    }
    if (Array.isArray(v) && schema.items) {
      var lim = Math.min(v.length, 200);
      for (var ai = 0; ai < lim; ai++) {
        var subI = schemaWalk(v[ai], schema.items, (path || '$') + '[' + ai + ']', depth + 1);
        if (subI) return subI;
      }
    }
    return null;
  }
  sofuu.tools.validateArgs = function (schema, value) {
    if (!schema || typeof schema !== 'object') return { ok: true };
    var bad = schemaWalk(value, schema, '$');
    return bad ? { ok: false, path: bad.path, error: bad.error } : { ok: true };
  };

  /* T3: tool inventory. Builtin (coding/system/memory) + web + host tools; MCP/inline tools are
   * per-run (they only exist after a def connects), so they are not in the
   * global list. `allowed`/`requiresApproval` are the ACTIVE policy's
   * verdicts, so a picker and the loop cannot disagree. Supports filtering
   * by category/pack via opts.category or opts.pack. */
  sofuu.tools.list = function (opts) {
    opts = opts || {};
    var enabledOnly = opts.enabledOnly !== false;
    var filterCat = opts.category || opts.pack || null;
    var out = [];
    function push(name, source, category, spec) {
      if (filterCat && filterCat !== category && filterCat !== source) return;
      if (enabledOnly && sofuu.tools.ENABLED && sofuu.tools.ENABLED[name] === false) return;
      /* H-01: the SAME request builder and evaluator the executor wrapper
       * uses (toolPolicyDecision → toolPolicyRequest), so an inventory row and
       * an execution cannot disagree. `conditional` marks a tool whose verdict
       * depends on call parameters (bash + shell.allow): it is not "denied",
       * it is "denied unless the command matches" — the per-call check in
       * executeWithPolicy is authoritative. */
      var d = toolPolicyDecision(name, null);
      var allowed = !(d && d.decision === 'deny');
      var requiresApproval = !!(d && d.decision === 'ask');
      out.push({
        name: name,
        source: source,
        category: category,
        description: String((spec && (spec.description || spec.summary)) || ''),
        schema: (spec && (spec.parameters || spec.schema)) || null,
        policy: {
          allowed: allowed,
          requiresApproval: requiresApproval,
          rule: (d && d.rule) || '',
          conditional: !!(d && d.conditional),
        },
      });
    }
    var i, keys, n;
    /* AGP-019: document tools are their own pack and must be filterable as
     * such; the coding loop would otherwise file them under 'coding'. */
    var TOOL_CATEGORY = { doc_read: 'docs', doc_chunk: 'docs' };
    for (i = 0; i < sofuu.tools.GROUP.length; i++) {
      n = sofuu.tools.GROUP[i];
      if (sofuu.tools.TOOLS[n]) push(n, 'builtin', TOOL_CATEGORY[n] || 'coding', sofuu.tools.TOOLS[n]);
    }
    for (n in TOOL_CATEGORY) {
      if (!Object.prototype.hasOwnProperty.call(TOOL_CATEGORY, n)) continue;
      if (sofuu.tools.TOOLS[n]) push(n, 'builtin', TOOL_CATEGORY[n], sofuu.tools.TOOLS[n]);
    }
    if (sofuu.tools.TOOLS.system_info) {
      push('system_info', 'builtin', 'system', sofuu.tools.TOOLS.system_info);
    }
    if (sofuu.tools.TOOLS.memory_search) {
      push('memory_search', 'builtin', 'memory', sofuu.tools.TOOLS.memory_search);
    }
    if (sofuu.tools.TOOLS.memory_remember) {
      push('memory_remember', 'builtin', 'memory', sofuu.tools.TOOLS.memory_remember);
    }
    if (sofuu.web && sofuu.web.TOOLS) {
      keys = Object.keys(sofuu.web.TOOLS);
      for (i = 0; i < keys.length; i++) push(keys[i], 'web', 'web', sofuu.web.TOOLS[keys[i]]);
    }
    var host = globalThis.__sofuu_host_tools;
    if (host && typeof host === 'object') {
      keys = Object.keys(host);
      for (i = 0; i < keys.length; i++) push(keys[i], 'host', 'host', host[keys[i]]);
    }
    return out;
  };
  sofuu.tools.describe = function (name) {
    var wanted = String(name || '');
    var all = sofuu.tools.list({ enabledOnly: false });
    for (var i = 0; i < all.length; i++) {
      if (all[i].name === wanted) return all[i];
    }
    return null;
  };

  /* R2.3: kill every live tool subprocess (the cancel path calls this so a
   * cancelled run leaves no orphan child behind). Returns the kill count. */
  sofuu.tools.killActive = function () {
    var n = 0;
    while (LIVE_PROCS.length) {
      var h = LIVE_PROCS.pop();
      try { h.kill(); n++; } catch (eK) { /* the process already exited; it is still removed from the list. */ }
    }
    return n;
  };

  /* ══ Pillar 1: Tool RAG — Semantic Tool Retrieval via CMA ══════════════ */
  var _toolsCatalog = {};

  function toolDescriptorText(tool) {
    if (!tool) return '';
    var name = String(tool.name || '');
    var desc = String(tool.description || tool.summary || '');
    var params = '';
    var schema = tool.parameters || tool.schema;
    if (schema && typeof schema === 'object' && schema.properties) {
      params = Object.keys(schema.properties).join(' ');
    }
    return (name + ' ' + desc + ' ' + params).trim();
  }

  function computeToolVector(text) {
    if (sofuu.ai && typeof sofuu.ai.embedLocal === 'function') {
      try {
        var v = sofuu.ai.embedLocal(text, 64);
        if (v && v.length) return v;
      } catch (eEmb) { /* fallback below */ }
    }
    var dim = 64;
    var vec = new Float32Array(dim);
    var str = text.toLowerCase();
    for (var i = 0; i < str.length - 2; i++) {
      var h = (str.charCodeAt(i) * 31 + str.charCodeAt(i + 1)) * 31 + str.charCodeAt(i + 2);
      var idx = Math.abs(h % dim);
      vec[idx] += 1.0;
    }
    var norm = 0;
    for (var k = 0; k < dim; k++) norm += vec[k] * vec[k];
    if (norm > 0) {
      norm = Math.sqrt(norm);
      for (var j = 0; j < dim; j++) vec[j] /= norm;
    }
    return vec;
  }

  function vectorCosine(a, b) {
    if (!a || !b || a.length !== b.length) return 0;
    if (sofuu.ai && typeof sofuu.ai.similarity === 'function') {
      try { return sofuu.ai.similarity(a, b); } catch (eSim) { /* fallback to manual dot product */ }
    }
    var dot = 0, nA = 0, nB = 0;
    for (var i = 0; i < a.length; i++) {
      dot += a[i] * b[i];
      nA += a[i] * a[i];
      nB += b[i] * b[i];
    }
    if (nA === 0 || nB === 0) return 0;
    return dot / (Math.sqrt(nA) * Math.sqrt(nB));
  }

  sofuu.tools.indexCatalog = function (toolsList) {
    if (!Array.isArray(toolsList)) return 0;
    var indexed = 0;
    for (var i = 0; i < toolsList.length; i++) {
      var t = toolsList[i];
      if (!t || !t.name) continue;
      var txt = toolDescriptorText(t);
      var vec = computeToolVector(txt);
      _toolsCatalog[t.name] = { tool: t, vec: vec, text: txt };
      indexed++;
    }
    return indexed;
  };

  sofuu.tools.semanticSelect = function (query, tools, opts) {
    opts = opts || {};
    var topK = typeof opts.topK === 'number' && opts.topK > 0 ? opts.topK : 8;
    var minScore = typeof opts.minScore === 'number' ? opts.minScore : 0.15;
    var alwaysInclude = Array.isArray(opts.alwaysInclude) ? opts.alwaysInclude : [];
    var alwaysMap = {};
    for (var a = 0; a < alwaysInclude.length; a++) alwaysMap[alwaysInclude[a]] = 1;

    var candidateList = Array.isArray(tools) ? tools : [];
    if (candidateList.length <= topK) {
      return candidateList.slice();
    }

    var qText = String(query || '').trim();
    if (!qText) {
      return candidateList.slice(0, topK);
    }
    var qVec = computeToolVector(qText);

    var scored = [];
    var pinned = [];
    var seenNames = {};

    for (var i = 0; i < candidateList.length; i++) {
      var tool = candidateList[i];
      var name = String(tool.name || '');
      if (seenNames[name]) continue;
      seenNames[name] = 1;

      if (alwaysMap[name] || tool.alwaysInclude === true || tool.pinned === true) {
        pinned.push(tool);
        continue;
      }

      var cached = _toolsCatalog[name];
      var tVec = (cached && cached.vec) || computeToolVector(toolDescriptorText(tool));
      var score = vectorCosine(qVec, tVec);
      scored.push({ tool: tool, score: score });
    }

    scored.sort(function (x, y) { return y.score - x.score; });

    var selected = pinned.slice();
    for (var s = 0; s < scored.length && selected.length < topK; s++) {
      if (scored[s].score >= minScore || selected.length < Math.min(topK, 4)) {
        selected.push(scored[s].tool);
      }
    }

    if (candidateList.length > selected.length) {
      var hasDiscover = selected.some(function (t) { return t.name === 'tools_discover'; });
      if (!hasDiscover) {
        selected.push({
          name: 'tools_discover',
          description: 'Search available tools in the catalog by query or capability keyword to discover and load additional specialized tools mid-turn.',
          parameters: {
            type: 'object',
            properties: {
              query: strField('The tool capability or domain keyword to discover')
            },
            required: ['query']
          },
          execute: async function (args) {
            var subQuery = (args && args.query) || '';
            var matches = sofuu.tools.semanticSelect(subQuery, candidateList, { topK: 5, minScore: 0.1 });
            var report = [];
            for (var m = 0; m < matches.length; m++) {
              if (matches[m].name === 'tools_discover') continue;
              report.push('- ' + matches[m].name + ': ' + (matches[m].description || 'no description'));
            }
            return report.length ? ('Discovered tools:\n' + report.join('\n')) : 'No additional matching tools found.';
          }
        });
      }
    }

    return selected;
  };

  /* CLI-4 & CLI-5: Read-before-edit staleness ledger, turn /rewind snapshots,
   * post-edit syntax check, scoped command matcher, read dedup pointer,
   * pure-Rust symbol outline bridge, and domain-agnostic output distiller. */
  var fileStateCache = Object.create(null);
  var distillSeq = 0;

  function sha256Of(text) {
    if (typeof sofuu !== 'undefined' && sofuu.crypto && typeof sofuu.crypto.sha256 === 'function') {
      return sofuu.crypto.sha256(String(text));
    }
    var h = 2166136261;
    var s = String(text);
    for (var i = 0; i < s.length; i++) {
      h ^= s.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return ('00000000' + (h >>> 0).toString(16)).slice(-8);
  }

  function recordFileRead(absPath, content, startLine, endLine) {
    var hash = sha256Of(content);
    var mtimeMs = 0;
    var size = String(content).length;
    try {
      var fsMod = require('fs');
      var st = fsMod.statSync(absPath);
      mtimeMs = st.mtimeMs || 0;
      size = st.size != null ? st.size : size;
    } catch (e) { /* stat optional */ }
    fileStateCache[absPath] = {
      mtimeMs: mtimeMs,
      size: size,
      sha256: hash,
      startLine: startLine || 1,
      endLine: endLine || String(content).split('\n').length,
    };
    return fileStateCache[absPath];
  }

  function checkFileFresh(absPath) {
    var prev = fileStateCache[absPath];
    if (!prev) return { ok: true, tracked: false };
    try {
      var fsMod = require('fs');
      if (!fsMod.existsSync(absPath)) {
        return { ok: false, code: 'E_FILE_STALE', message: 'E_FILE_STALE: ' + absPath + ' was deleted externally; re-read before editing' };
      }
      var cur = fsMod.readFileSync(absPath, 'utf8');
      var curHash = sha256Of(cur);
      if (curHash !== prev.sha256) {
        return {
          ok: false,
          code: 'E_FILE_STALE',
          expected_sha256: prev.sha256.slice(0, 12),
          actual_sha256: curHash.slice(0, 12),
          message: 'E_FILE_STALE: ' + absPath + ' changed on disk (expected ' + prev.sha256.slice(0, 8) + ', got ' + curHash.slice(0, 8) + '); re-read before editing',
        };
      }
      return { ok: true, tracked: true, sha256: curHash };
    } catch (e) {
      return { ok: false, code: 'E_FILE_STALE', message: 'E_FILE_STALE: could not verify ' + absPath + ': ' + e.message };
    }
  }

  function readDedup(absPath, startLine, endLine, content, opts) {
    if (opts && opts.force) {
      recordFileRead(absPath, content, startLine, endLine);
      return { dedup: false, content: content };
    }
    var prev = fileStateCache[absPath];
    var curHash = sha256Of(content);
    var sL = startLine || 1;
    var eL = endLine || String(content).split('\n').length;
    if (prev && prev.sha256 === curHash && prev.startLine === sL && prev.endLine === eL) {
      return {
        dedup: true,
        sha256: curHash.slice(0, 12),
        content: '[unchanged in active context (sha256:' + curHash.slice(0, 8) + ', lines ' + sL + '..' + eL + '); pass force:true to re-read]',
      };
    }
    recordFileRead(absPath, content, sL, eL);
    return { dedup: false, content: content };
  }

  function undoRoot(sessionId) {
    var sid = String(sessionId || 'default').replace(/[^A-Za-z0-9._-]/g, '_');
    return '.sofuu/sessions/' + sid + '/undo';
  }

  function snapshotTurn(sessionId, turnNum, filePaths) {
    var fsMod = require('fs');
    var pathMod = require('path');
    var dir = pathMod.join(undoRoot(sessionId), 'turn_' + String(turnNum | 0));
    fsMod.mkdirSync(dir, { recursive: true });
    var mp = pathMod.join(dir, 'manifest.json');
    var manifest = fsMod.existsSync(mp)
      ? JSON.parse(fsMod.readFileSync(mp, 'utf8'))
      : { turn: turnNum | 0, ts: Date.now(), files: [] };
    var seen = Object.create(null);
    for (var s = 0; s < manifest.files.length; s++) seen[manifest.files[s].path] = true;
    var list = Array.isArray(filePaths) ? filePaths : [];
    for (var i = 0; i < list.length; i++) {
      var fp = String(list[i]);
      if (seen[fp]) continue; // preserve pre-turn baseline on repeat edits in same turn
      seen[fp] = true;
      var existed = fsMod.existsSync(fp);
      var backup = pathMod.join(dir, 'f_' + manifest.files.length + '.bak');
      var sha = null;
      if (existed) {
        var data = fsMod.readFileSync(fp, 'utf8');
        sha = sha256Of(data);
        fsMod.writeFileSync(backup, data, 'utf8');
      }
      manifest.files.push({ path: fp, existed: existed, backup: existed ? backup : null, sha256: sha });
    }
    fsMod.writeFileSync(mp, JSON.stringify(manifest, null, 2), 'utf8');
    return manifest;
  }

  function listSnapshots(sessionId) {
    var fsMod = require('fs');
    var root = undoRoot(sessionId);
    if (!fsMod.existsSync(root)) return [];
    return fsMod.readdirSync(root).filter(function (d) { return /^turn_\d+$/.test(d); }).sort();
  }

  function rewindTurn(sessionId, turnNum) {
    var fsMod = require('fs');
    var pathMod = require('path');
    var mp = pathMod.join(undoRoot(sessionId), 'turn_' + String(turnNum | 0), 'manifest.json');
    if (!fsMod.existsSync(mp)) {
      return { ok: false, code: 'E_NOT_FOUND', message: 'snapshot not found for turn ' + turnNum };
    }
    var manifest = JSON.parse(fsMod.readFileSync(mp, 'utf8'));
    var restored = [];
    for (var i = 0; i < manifest.files.length; i++) {
      var f = manifest.files[i];
      if (f.existed && f.backup && fsMod.existsSync(f.backup)) {
        var data = fsMod.readFileSync(f.backup, 'utf8');
        fsMod.mkdirSync(pathMod.dirname(f.path), { recursive: true });
        fsMod.writeFileSync(f.path, data, 'utf8');
        recordFileRead(f.path, data, 1, data.split('\n').length);
        restored.push(f.path);
      } else if (!f.existed && fsMod.existsSync(f.path)) {
        fsMod.unlinkSync(f.path);
        delete fileStateCache[f.path];
        restored.push(f.path);
      }
    }
    return { ok: true, turn: manifest.turn, restored: restored };
  }

  function syntaxCheck(filePath, content) {
    var fp = String(filePath || '');
    if (/\.json$/i.test(fp)) {
      try { JSON.parse(String(content)); return { ok: true }; }
      catch (e) { return { ok: false, error: String(e.message || e), line: 1 }; }
    }
    if (/\.(?:js|mjs|cjs)$/i.test(fp) && typeof sofuu !== 'undefined' && typeof sofuu.parse === 'function') {
      try { return sofuu.parse(String(content), fp); }
      catch (e) { return { ok: false, error: String(e.message || e) }; }
    }
    return { ok: true, skipped: true };
  }

  function matchCommandRule(pattern, command) {
    var pat = String(pattern || '').trim();
    var cmd = String(command || '').trim();
    // Reject unguarded shell chaining / command substitution so prefix rules cannot be bypassed.
    if (/[;&|`]|(\$\()|\r|\n/.test(cmd)) return false;
    var m = pat.match(/^Bash\((.+)\)$/i);
    var inner = (m ? m[1] : pat).trim();
    if (!inner) return false;
    if (inner.slice(-2) === ' *') {
      var prefix = inner.slice(0, -2);
      return cmd === prefix || cmd.indexOf(prefix + ' ') === 0;
    }
    return cmd === inner;
  }

  function distillOutput(text, opts) {
    var o = opts || {};
    var maxBytes = o.maxBytes > 0 ? o.maxBytes : 12288;
    var maxLines = o.maxLines > 0 ? o.maxLines : 200;
    var raw = String(text == null ? '' : text);
    // Strip ANSI CSI and collapse carriage-return spinner overwrites.
    var cleaned = raw.replace(/\x1b\[[0-9;?]*[ -/]*[@-~]/g, '').replace(/[^\n]*\r(?!\n)/g, '');
    var lines = cleaned.split('\n');
    var collapsed = [];
    for (var i = 0; i < lines.length; i++) {
      var ln = lines[i];
      var prev = collapsed.length ? collapsed[collapsed.length - 1] : null;
      if (prev && prev.text === ln) prev.count += 1;
      else collapsed.push({ text: ln, count: 1 });
    }
    var flat = collapsed.map(function (c) { return c.count > 1 ? (c.text + ' (×' + c.count + ' repeated)') : c.text; });
    if (raw.length <= maxBytes && flat.length <= maxLines) {
      return { compacted: false, text: flat.join('\n'), rawBytes: raw.length, rawLines: lines.length, outLines: flat.length };
    }
    var spillPath = null;
    if (!o.noSpill) {
      try {
        var fsMod = require('fs');
        fsMod.mkdirSync('.sofuu/tmp', { recursive: true });
        distillSeq += 1;
        spillPath = '.sofuu/tmp/out_' + process.pid + '_' + distillSeq + '.log';
        fsMod.writeFileSync(spillPath, raw, 'utf8');
      } catch (e) { spillPath = null; }
    }
    var head = flat.slice(0, 20);
    var tail = flat.slice(-20);
    var diag = [];
    for (var j = 20; j < flat.length - 20; j++) {
      if (/\b(?:error|fail(?:ed|ure)?|warn(?:ing)?|panic|exception)\b/i.test(flat[j])) {
        diag.push(flat[j]);
        if (diag.length >= 50) break;
      }
    }
    var merged = head.concat(diag.length ? ['--- diagnostics ---'].concat(diag) : []).concat(['--- tail ---']).concat(tail);
    var note = '[output compacted: ' + lines.length + ' -> ' + merged.length + ' lines' + (spillPath ? ('; full log in ' + spillPath) : '') + ']';
    return { compacted: true, text: note + '\n' + merged.join('\n'), spillPath: spillPath, rawBytes: raw.length, rawLines: lines.length, outLines: merged.length };
  }

  function toolOutline(filePath) {
    var fsMod = require('fs');
    var src = fsMod.readFileSync(String(filePath), 'utf8');
    if (typeof sofuu !== 'undefined' && sofuu.parse && typeof sofuu.parse.outline === 'function') {
      return JSON.parse(sofuu.parse.outline(src));
    }
    return [];
  }

  sofuu.tools.recordFileRead = recordFileRead;
  sofuu.tools.checkFileFresh = checkFileFresh;
  sofuu.tools.readDedup = readDedup;
  sofuu.tools.snapshotTurn = snapshotTurn;
  sofuu.tools.listSnapshots = listSnapshots;
  sofuu.tools.rewindTurn = rewindTurn;
  sofuu.tools.syntaxCheck = syntaxCheck;
  sofuu.tools.matchCommandRule = matchCommandRule;
  sofuu.tools.distillOutput = distillOutput;
  sofuu.tools.outline = toolOutline;

  /* ── H-01: install the one policy wrapper on EVERY executor ──────────
   * Runs last, after every TOOLS.* definition in this file (todo_write,
   * system_info and memory_* are added below the SOFUU_TOOLS section), so no
   * executor can escape it. Each implementation stays in the private closure;
   * the exposed specification contains only the policy-checked wrapper.
   *
   * sofuu.tools.execute(name, params) is the documented public entry — the
   * remediation plan's validation uses it — and it goes through exactly the
   * same gate as TOOLS[name].execute. */
  (function installPolicyWrappers() {
    var names = Object.keys(TOOLS);
    for (var i = 0; i < names.length; i++) {
      var n = names[i];
      var spec = TOOLS[n];
      if (!spec || typeof spec.execute !== 'function') continue;
      TOOL_IMPLEMENTATIONS[n] = spec.execute;
      spec.execute = (function (toolName) {
        return function (params, ctx) { return executeWithPolicy(toolName, params, ctx); };
      })(n);
    }
    sofuu.tools.sideEffect = sideEffectOf;
    sofuu.tools.execute = function (name, params, ctx) {
      return executeWithPolicy(name, params, ctx);
    };
  })();
})();
