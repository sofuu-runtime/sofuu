  /* ── Memory scopes (A3) ──────────────────────────────────────────
   * One physical brain file; scope decides what a run sees/writes:
   *   shared → session brain, current behavior (all memories)
   *   agent  → records under entity "agent:<name>" (private namespace,
   *            rememberEntity + recall filtered to that entity)
   *   off    → no recall, no store, provably no writes                */

  /* ── Memory embedding backends (PLAN-TINY-SEMANTIC-EMBEDDER §7) ──
   * One brain file holds vectors from exactly ONE vector space. The
   * backend is chosen before the brain opens and every query/store vector
   * for that brain comes from the same backend; a mismatch is refused,
   * never padded or truncated (padding a 64-dim vector into a 768-dim
   * index would silently corrupt recall).
   *
   * Backends:
   *   hash     — 768-dim deterministic trigram hash (sofuu.ai.embedLocal)
   *   semantic — 64-dim learned projector (sofuu.ai.embedLocalSemantic)
   *   remote   — explicit provider+model (sofuu.ai.embed), identity
   *              recorded as "remote:<provider>:<model>"
   * Selection: def.embedding > SOFUU_MEMORY_BACKEND env > hash default.
   * Dimensions come from sofuu.ai.embedInfo(), never from literals. */

  var HASH_BACKEND_ID = 'hash-v1';
  var SEM_BACKEND_ID = 'semantic-projector-v1';
  var REMOTE_DIMS = {}; // "provider\0model" → dim (probed once)

  function embedInfo() {
    try {
      if (sofuu.ai && typeof sofuu.ai.embedInfo === 'function') {
        return JSON.parse(sofuu.ai.embedInfo());
      }
    } catch (e) { /* no embedInfo from this build: the caller treats it as unknown and keeps its default dimension. */ }
    return null;
  }
  function hashDim() {
    // Probe, don't assume: the contract is "whatever embedLocal returns".
    if (sofuu.ai && typeof sofuu.ai.embedLocal === 'function') {
      try { var v = sofuu.ai.embedLocal(''); if (v && v.length) return v.length | 0; } catch (e) { /* the probe falls through to the documented 768 so a missing embedder cannot break hashing. */ }
    }
    return 768;
  }
  function semanticInfo() {
    var info = embedInfo();
    if (!info || info.id !== SEM_BACKEND_ID || !info.available) return null;
    var dim = info.dimension | 0;
    if (!(dim > 0)) return null;
    if (typeof sofuu.ai.embedLocalSemantic !== 'function') return null;
    return { id: SEM_BACKEND_ID, dim: dim, artifact: String(info.artifact || '') };
  }
  /* ── SEM2 fused channel (2026-09-08, owner-ordered) ────────────────────
   * The round-9 learned-table embedder (semantic-table-v2, offline fused
   * OVERALL 0.917) runs as a SECOND recall channel beside the canonical
   * hash store — never a replacement, and it never shares brain.qtsq's
   * vector space (§12: its vectors live only in brain-v2.qtsq; the
   * manifest enforces the split on both sides). This is a deployment
   * decision on the owner's call, NOT a §10 pass — G1/G3/G6 remain
   * FAILED on the record. Any v2 failure (probe, embed, open) keeps the
   * channel absent and recall stays hash-only: today's behavior, never
   * memory-off. */
  var SEM2_BACKEND_ID = 'semantic-table-v2';
  var SEM2_DIM = 64;
  var SEM2_FILE = 'brain-v2.qtsq';

  function embedInfoV2() {
    try {
      if (sofuu.ai && typeof sofuu.ai.embedInfoV2 === 'function') {
        return JSON.parse(sofuu.ai.embedInfoV2());
      }
    } catch (e) { /* same for the v2 probe. */ }
    return null;
  }
  function semanticInfoV2() {
    var info = embedInfoV2();
    if (!info || info.id !== SEM2_BACKEND_ID || !info.available) return null;
    if ((info.dimension | 0) !== SEM2_DIM) return null;
    if (!sofuu.ai || typeof sofuu.ai.embedLocalSemanticV2 !== 'function') return null;
    return { id: SEM2_BACKEND_ID, dim: SEM2_DIM, artifact: String(info.artifact || '') };
  }
  /* Escape hatch: an EXPLICIT SOFUU_MEMORY_BACKEND=hash forces hash-only
   * (no fused channel). Unset/unknown names keep the hash default WITH
   * fusion. 'semantic' (the old projector) selects its own space and does
   * not fuse. */
  function fusionEnabled() {
    var raw = String(env('SOFUU_MEMORY_BACKEND') || '').toLowerCase();
    if (raw === 'hash') return false;
    return !!semanticInfoV2();
  }
  /* SEM2 vector for the fused channel (tower forward + frozen anchor lens,
   * both on the Rust side). Null on any failure = skip the channel, never
   * throw the turn. */
  function embedSemV2(text) {
    try {
      var s = sofuu.ai.embedLocalSemanticV2(String(text));
      if (s && s.length) return mustF32(s, SEM2_DIM);
    } catch (e) { /* a backend that refuses this text falls through to the next embedding path. */ }
    return null;
  }
  /* Sibling path for the fused v2 store: extension-stripped base of the
   * canonical file + '-v2.qtsq', same directory. The default brain.qtsq
   * keeps the designed brain-v2.qtsq; any custom brainPath gets its OWN
   * v2 file — a bare directory join would make every brain in one dir
   * (and every test run) share one store, resurrecting the cross-agent
   * leak the scoped filter can't see. §12: one canonical file ↔ one v2
   * space; the cache/scope of the hash store transfers to its sibling. */
  function semPathFor(path) {
    var cut = Math.max(path.lastIndexOf('/'), path.lastIndexOf('\\')) + 1;
    var dir = path.slice(0, cut);
    var base = path.slice(cut).replace(/\.[^.]*$/, '');
    return dir + (base ? base + '-v2.qtsq' : SEM2_FILE);
  }

  /* ── AGENTS.md — the project context file (owner directive 2026-09-12) ──
   * sofuu owns the mechanics: the file's content is injected into the
   * ephemeral context message EVERY request (fresh from disk at run start,
   * so mid-session edits are picked up on the next turn), and pinned facts
   * are upserted into a marked section sofuu maintains. Content outside
   * the section is the user's — never rewritten. The model keeps
   * judgment: the `remember` tool and /remember merely make pinning
   * possible, they never decide what is true. */
  var AGENTS_FILE_TOKENS = 3072; /* ~12k chars; generous but bounded */
  function agentsMdPath() {
    try { return process.cwd() + '/AGENTS.md'; } catch (e) { /* no cwd in this host: agentsMdPath returns undefined and the caller skips the file. */ }
    return '';
  }
  /* Read side: fresh at every run() start (a per-run cache, not global —
   * the file is small and a mid-session edit must flow on the next turn). */
  async function readAgentsMd(d) {
    if (!sofuu.fs || !sofuu.fs.readFile) return '';
    var path = agentsMdPath();
    if (!path) return '';
    var txt = '';
    try { txt = String(await sofuu.fs.readFile(path)); } catch (e) { return ''; }
    /* missing file / read failure → no section. */
    if (!txt.trim()) return '';
    var budget = d.recallBudget > 0
      ? Math.min(d.recallBudget * 4, AGENTS_FILE_TOKENS)
      : AGENTS_FILE_TOKENS;
    var body = txt;
    var pre = 'Project standing context (AGENTS.md, maintained by sofuu; current on disk):\n';
    if (estTok(body) > budget) body = body.slice(0, budget * 4);
    return pre + body;
  }
  var AGENTS_SECTION_BEGIN = '<!-- sofuu:pinned begin -->';
  var AGENTS_SECTION_END = '<!-- sofuu:pinned end -->';
  /* Write side is SERIALIZED through this chain: concurrent pins used to
   * interleave their read-modify-write (bench S1: 8 fired together, 1
   * landed). No atomic-rename primitive is exposed to scripts, so
   * in-process serialization is the fix; cross-process races remain
   * possible. The chain-link catch keeps one rejection from poisoning
   * every later pin. */
  var PIN_MUTEX = Promise.resolve();
  function pinMutexLink() {}
  /* Write side: upsert a fact line into the pinned section. Dedup by a
   * normalized prefix (case/space-insensitive) so the same fact pinned
   * twice lands once. Creates the file + section when missing. Mangled
   * markers (duplicated/dangling/orphaned — the old racy writer could
   * splice two begins into one file) are consolidated into ONE
   * well-formed section on the next pin. Returns 'added' | 'exists' |
   * 'error: …'. */
  function pinProjectFact(fact) {
    fact = String(fact == null ? '' : fact).trim();
    if (!fact) return 'error: empty fact';
    if (!sofuu.fs || !sofuu.fs.readFile || !sofuu.fs.writeFile) return 'error: fs unavailable';
    var path = agentsMdPath();
    if (!path) return 'error: no cwd';
    var line = '- ' + fact.replace(/\s*\n\s*/g, ' ');
    if (line.length > 500) line = line.slice(0, 500) + '…';
    var run = PIN_MUTEX.then(function () { return pinProjectFactLocked(path, line); });
    PIN_MUTEX = run.then(pinMutexLink, pinMutexLink);
    return run;
  }
  async function pinProjectFactLocked(path, line) {
    var norm = function (s) {
      return String(s).toLowerCase().replace(/^[\s-]+/, '').replace(/\s+/g, ' ').trim();
    };
    var want = norm(line);
    var txt = '';
    try { txt = String(await sofuu.fs.readFile(path)); } catch (e) { txt = ''; }
    var bFirst = txt.indexOf(AGENTS_SECTION_BEGIN);
    var bLast = txt.lastIndexOf(AGENTS_SECTION_BEGIN);
    var eFirst = txt.indexOf(AGENTS_SECTION_END);
    var eLast = txt.lastIndexOf(AGENTS_SECTION_END);
    /* Fast path: exactly one begin + one end in order — classic append
     * before END, byte-exact outside the inserted line. */
    if (bFirst >= 0 && bFirst === bLast && eFirst >= 0 && eFirst === eLast && bFirst < eFirst) {
      var sec = txt.slice(bFirst, eFirst + AGENTS_SECTION_END.length);
      var secLines = sec.split('\n');
      for (var li = 0; li < secLines.length; li++) {
        if (norm(secLines[li]) === want) return 'exists';
      }
      var newSection = sec.replace(AGENTS_SECTION_END, line + '\n' + AGENTS_SECTION_END);
      if (norm(newSection) === norm(sec)) return 'exists';
      var updated = txt.slice(0, bFirst) + newSection + txt.slice(eFirst + AGENTS_SECTION_END.length);
      try { await sofuu.fs.writeFile(path, updated); return 'added'; }
      catch (e2) { return 'error: ' + clip(String((e2 && e2.message) || e2), 120); }
    }
    /* No markers at all: append one fresh section (user content above
     * stays byte-identical; orphan ENDs with no BEGIN are our marker
     * strings — dropped so the rebuilt file has exactly one end). */
    if (bFirst < 0) {
      if (eFirst >= 0) txt = txt.split(AGENTS_SECTION_END).join('');
      var add = (txt && !txt.endsWith('\n') ? '\n' : '') +
        '\n## Pinned by sofuu\n\n' + AGENTS_SECTION_BEGIN + '\n' + line + '\n' + AGENTS_SECTION_END + '\n';
      try { await sofuu.fs.writeFile(path, txt + add); return 'added'; }
      catch (e3) { return 'error: ' + clip(String((e3 && e3.message) || e3), 120); }
    }
    /* Repair path: markers exist but are mangled. Collect every
     * begin→end span (a dangling begin runs to EOF), dedup the pinned
     * lines by norm(), drop orphan markers outside spans, and rewrite
     * ONE well-formed section at the first span's position — non-span
     * content stays byte-exact. */
    var spans = [];
    var parts = [];
    var cursor = 0;
    for (;;) {
      var bAt = txt.indexOf(AGENTS_SECTION_BEGIN, cursor);
      if (bAt < 0) break;
      var eAt = txt.indexOf(AGENTS_SECTION_END, bAt + AGENTS_SECTION_BEGIN.length);
      var spanEnd = eAt >= 0 ? eAt + AGENTS_SECTION_END.length : txt.length;
      spans.push(txt.slice(bAt, spanEnd));
      parts.push(txt.slice(cursor, bAt));
      cursor = spanEnd;
    }
    parts.push(txt.slice(cursor));
    var seen = {};
    var ordered = [];
    function keepPinnedLine(ln) {
      var nv = norm(ln);
      if (!nv || seen[nv]) return;
      seen[nv] = true;
      ordered.push(ln);
    }
    for (var si = 0; si < spans.length; si++) {
      var body = spans[si].split(AGENTS_SECTION_BEGIN).join('').split(AGENTS_SECTION_END).join('');
      var bodyLines = body.split('\n');
      for (var bi = 0; bi < bodyLines.length; bi++) keepPinnedLine(bodyLines[bi]);
    }
    var existed = !!seen[want];
    if (!existed) ordered.push(line);
    var secText = AGENTS_SECTION_BEGIN + '\n' + ordered.join('\n') + '\n' + AGENTS_SECTION_END + '\n';
    for (var pi = 0; pi < parts.length; pi++) {
      parts[pi] = parts[pi].split(AGENTS_SECTION_END).join('');
    }
    var rebuilt = parts[0] + secText;
    for (var pj = 1; pj < parts.length; pj++) rebuilt += parts[pj];
    try { await sofuu.fs.writeFile(path, rebuilt); return existed ? 'exists' : 'added'; }
    catch (e4) { return 'error: ' + clip(String((e4 && e4.message) || e4), 120); }
  }

  /* The requested LOCAL backend name: explicit def wins, then env, then
   * the hash default. Unknown names fall back to hash (never to a
   * different space silently — the open still enforces the id). */
  function requestedLocalBackend(d) {
    var name = '';
    if (d && typeof d.embedding === 'string') name = d.embedding.toLowerCase();
    if (!name) name = String(env('SOFUU_MEMORY_BACKEND') || '').toLowerCase();
    if (name === 'semantic' || name === SEM_BACKEND_ID) return 'semantic';
    return 'hash';
  }
  /* Resolve the single backend for a def. Returns
   * {kind, id, dim} or null when the selected backend is unavailable —
   * null means memory is OFF for this run (declined, never substituted). */
  function resolveBackend(d) {
    // An explicit remote embedder bypasses local selection; its identity
    // (provider+model) IS the space id, probed once and cached.
    if (d && d.embedProvider && d.embedModel) {
      var key = d.embedProvider + '' + d.embedModel;
      if (REMOTE_DIMS[key] > 0) {
        return { kind: 'remote', id: 'remote:' + d.embedProvider + ':' + d.embedModel, dim: REMOTE_DIMS[key] };
      }
      return { kind: 'remote', id: 'remote:' + d.embedProvider + ':' + d.embedModel, dim: 0 };
    }
    if (requestedLocalBackend(d) === 'semantic') {
      var sem = semanticInfo();
      if (!sem) return null; // selected but unavailable → memory off
      return { kind: 'semantic', id: sem.id, dim: sem.dim };
    }
    return { kind: 'hash', id: HASH_BACKEND_ID, dim: hashDim() };
  }
  /* Strict Float32 coercion: a vector from the wrong space is refused —
   * padding/truncating would corrupt the index it lands in. */
  function mustF32(vec, dim) {
    var n = (vec && vec.length) ? vec.length : 0;
    if (n !== dim) throw makeError('E_DIM_MISMATCH', 'embedding space mismatch (got ' + n + ' dims, brain uses ' + dim + ')');
    if (vec instanceof Float32Array) return vec;
    return new Float32Array(vec);
  }
  /* Local-first embeddings with backend identity. Returns
   * {vec, backend} or null. Remote dim mismatches decline (null) rather
   * than corrupting the brain. */
  async function embedTextFor(d, backend, text) {
    text = String(text);
    if (backend.kind === 'remote' && sofuu.ai && typeof sofuu.ai.embed === 'function') {
      try {
        var e = await sofuu.ai.embed(text, { provider: d.embedProvider, model: d.embedModel });
        if (e) {
          var raw = (e[0] && typeof e[0] !== 'number') ? e[0] : e;
          var n = (raw && raw.length) ? raw.length : 0;
          if (n > 0) {
            var key = d.embedProvider + '' + d.embedModel;
            if (!REMOTE_DIMS[key]) REMOTE_DIMS[key] = n;
            if (backend.dim > 0 && n !== backend.dim) return null;
            return { vec: mustF32(raw, n), backend: { kind: 'remote', id: backend.id, dim: n } };
          }
        }
      } catch (e2) { /* this backend refused: the loop continues to the next one. */ }
      return null;
    }
    if (backend.kind === 'semantic' && sofuu.ai && typeof sofuu.ai.embedLocalSemantic === 'function') {
      try {
        var s = sofuu.ai.embedLocalSemantic(text);
        if (s) return { vec: mustF32(s, backend.dim), backend: backend };
      } catch (e3) { /* same, for the local-semantic probe. */ }
      return null;
    }
    if (sofuu.ai && typeof sofuu.ai.embedLocal === 'function') {
      try {
        var v = sofuu.ai.embedLocal(text);
        if (v) return { vec: mustF32(v, backend.dim), backend: backend };
      } catch (e4) { /* same, for the plain local embedder. */ }
    }
    return null;
  }
  function brainFor(d, backend) {
    if (d.memory === 'off' || !sofuu.memory || !sofuu.memory.open) return null;
    var ec = embedCfg();
    /* Project-LOCAL brain (no global): the default lives under the
     * current project's .sofuu/brain/ — each workspace carries its own
     * memories. An explicit def.brainPath / config brainPath still wins
     * (a host may point anywhere deliberately). */
    var cwdPath = '';
    try { cwdPath = process.cwd() + '/.sofuu/brain/brain.qtsq'; } catch (eC) { /* no cwd: no default brain path, which the caller already handles. */ }
    var path = d.brainPath || (ec && ec.brainPath) ||
      cwdPath || ((env('HOME') || env('USERPROFILE') || '.') + '/.sofuu/brain/brain.qtsq');
    /* PLAN-ADAPTIVE-COORDINATOR L3: when the memory surface is the
     * coordinator-managed W_BRAIN, the host already owns the store and keeps
     * at most a handful of worker handles alive under the supervisor's idle
     * TTL. Retaining up to 8 direct handles in this process would duplicate
     * that ownership (the "8 × 2" retention this plan removes) and pin a
     * worker the coordinator is trying to stop. `open` is idempotent per
     * (path, dim, space), so this stays one handle per store without BRAINS. */
    if (sofuu.memory.__workerBacked) {
      try {
        return { cma: sofuu.memory.open(path, backend.dim, backend.id),
                 backend: backend, lastDecay: Date.now(), lastConsolidate: 0 };
      } catch (eWorkerBrain) {
        return null;
      }
    }
    // One handle per (path, vector space): two backends over one file
    // would mix spaces, so the cache key carries the backend id.
    var cacheKey = path + '' + backend.id;
    if (BRAINS[cacheKey] !== undefined) return BRAINS[cacheKey];
    var entry = null;
    try {
      entry = { cma: sofuu.memory.open(path, backend.dim, backend.id),
                backend: backend, lastDecay: Date.now(), lastConsolidate: 0 };
    } catch (e) { entry = null; }
    if (entry && backend.kind === 'hash' && backend.id === HASH_BACKEND_ID && fusionEnabled()) {
      /* Fused SEM2 channel: per-brain sibling (semPathFor), so a custom
       * brainPath can never share this directory's v2 store. Any open
       * failure (missing dir, old build refusing the id) just leaves the
       * channel absent → hash-only. */
      try {
        var semPath = semPathFor(path);
        entry.sem = sofuu.memory.open(semPath, SEM2_DIM, SEM2_BACKEND_ID) || null;
      } catch (e2) { entry.sem = null; }
    }
    BRAINS[cacheKey] = entry;
    /* P2-7: one open CMA handle per distinct path for the PROCESS lifetime
     * leaked on every workspace switch in a long-lived host. Cap the cache
     * (LRU): past 8 brains, drop the least-recently-OPENED entry — its
     * finalizer does the Rust-side free when GC runs (memory.rs documents
     * the no-flush contract), and a still-referenced entry simply re-opens. */
    var keys = Object.keys(BRAINS);
    if (keys.length > 8) {
      /* insertion order IS recency in JS object semantics — the oldest
       * inserted key is the least recently used (re-hits do not reorder,
       * which is fine: 8 slots of hysteresis). */
      /* P1 (audit 2026-10-14): the finalizer never flushes, so a dirty
       * evicted handle lost its unreached changes (recall reinforcement,
       * a prune). Flush before dropping — a clean store's flush is a
       * no-op, and a failed one only delays to the next open. */
      try { if (BRAINS[keys[0]] && BRAINS[keys[0]].cma) BRAINS[keys[0]].cma.flush(); } catch (eV) { /* evicting a brain is best effort: an unflushed store reopens clean later. */ }
      try { if (BRAINS[keys[0]] && BRAINS[keys[0]].sem) BRAINS[keys[0]].sem.flush(); } catch (eV2) { /* a flush
         of a cache we are about to drop: the state is rebuilt from the store. */ }
      delete BRAINS[keys[0]];
    }
    return entry;
  }
  /* M3: apply elapsed-time Ebbinghaus decay since the last turn on this
   * brain, then physically prune dead records (retain is a no-op when the
   * binding is missing on older builds). Called at the turn boundary —
   * survivors renumber ids, which is safe because no caller holds ids
   * across turns. Returns the number of clusters consolidated this tick
   * (0 = nothing due). */
  function brainDecayTick(entry) {
    if (!entry || !entry.cma || typeof entry.cma.decayTick !== 'function') return 0;
    var consolidated = 0;
    var dropped = 0;
    try {
      var nowMs = Date.now();
      var dt = Math.floor((nowMs - entry.lastDecay) / 1000);
      if (dt > 0) entry.cma.decayTick(Math.min(dt, 7 * 86400));
      entry.lastDecay = nowMs;
      if (typeof entry.cma.retain === 'function') dropped = entry.cma.retain() || 0;
      consolidated = brainConsolidateIfDue(entry);
    } catch (e) { /* consolidate/retain are maintenance: a refusal leaves counts at their previous values. */ }
    /* P1 (audit 2026-10-14): the canonical prune must reach disk. Only
     * consolidation flushes itself, so a tick whose only change was the
     * retain() drop left the tombstones in the FILE — a fresh open
     * (doctor, another process, a test) still counted and listed the dead
     * records. When consolidation did not flush this tick, flush here; a
     * failed flush is safe (the prune stays in memory and the next
     * successful flush persists it). */
    if (dropped > 0 && consolidated === 0) {
      try { entry.cma.flush(); } catch (eF) { /* persistence is retried on the next open; the prune itself already happened. */ }
    }
    /* B3.5 (ROADMAP-BRAIN-CMA): the SEM2 channel is a DERIVED index over
     * the canonical records — it no longer runs its own decay or retain
     * (the double decay that let the two channels drift apart, one keeping
     * a memory the other had pruned). When the canonical store actually
     * dropped something — a prune, or a consolidation that tombstoned its
     * sources — the sibling is pruned to the same live set by text, the
     * cross-channel join key. A tick that pruned nothing costs one pass
     * and no flush. */
    if (entry.sem && typeof entry.sem.retainAgainst === 'function') {
      try {
        if (dropped > 0 || consolidated > 0) {
          var pruned = entry.sem.retainAgainst(entry.cma) || 0;
          if (pruned > 0) { try { entry.sem.flush(); } catch (e3) { /* a failed flush only delays durability to the next open. */ } }
        }
      } catch (e) { /* flush after pruning: the entries are already gone from the
         in-memory index, and a failed flush only costs a re-parse. */ }
    }
    return consolidated;
  }
  /* Consolidation cadence: cluster weak-old episodic memories into
   * semantic records (the README's "k-means consolidation" — previously
   * callable only from scripts). Conservative by design: rate-limited to
   * once per brain per interval, and thresholded so small brains never
   * pay a k-means pass. A run that consolidates flushes immediately so
   * the merge survives a crash. */
  var CONSOLIDATE_INTERVAL_MS = 6 * 3600 * 1000;
  var CONSOLIDATE_MIN_RECORDS = 24;
  function brainConsolidateIfDue(entry) {
    if (!entry || !entry.cma || typeof entry.cma.consolidate !== 'function') return 0;
    try {
      var now = Date.now();
      if (entry.lastConsolidate && (now - entry.lastConsolidate) < CONSOLIDATE_INTERVAL_MS) return 0;
      if (entry.cma.count() < CONSOLIDATE_MIN_RECORDS) return 0;
      entry.lastConsolidate = now;
      var n = entry.cma.consolidate() || 0;
      if (n > 0) { try { entry.cma.flush(); } catch (e2) { /* same: the consolidation is already in memory. */ } }
      return n;
    } catch (e) { return 0; }
  }
  function scopeRecall(d, cma, vec, topK, queryText) {
    if (!cma || !vec) return [];
    /* M1.3: when the caller has the query text, recall rides the token
     * re-rank (rarity-weighted, reflex-preserving, inert without
     * evidence). */
    var hits = (cma.recall(vec, topK || 15, typeof queryText === 'string' ? queryText : undefined) || []);
    if (d.memory === 'agent') {
      var want = 'agent:' + d.name;
      /* M0: the root name is the identity row; nested 'agent:<name>:<fp>'
       * keys are this agent's turn facts. Colon-delimited prefix, so
       * 'agent:memA' never leaks into 'agent:memA2'. */
      var wantPrefix = want + ':';
      hits = hits.filter(function (h) {
        return h && h.entity && (h.entity === want || String(h.entity).indexOf(wantPrefix) === 0);
      });
    }
    return hits;
  }
  /* Fused two-channel recall — mirrors the graded offline fusion rule
   * exactly (PLAN-TINY-SEMANTIC-EMBEDDER round 9): per-channel candidate
   * pool of FUSE_TOP_N, RRF score Σ 1/(FUSE_ALPHA + rank) over the
   * channels a text appears in (ranks are 1-based), ordered
   * (score desc, sem-rank asc, hash-rank asc, id asc), with sem-only hits
   * capped at FUSE_SEM_ONLY_MAX inside the first TOP_K slots — overflow
   * drops them to the tail. Texts are matched by the EXACT stored string:
   * both stores receive byte-identical clipped text at write time, so the
   * key is stable across channels. Each returned hit carries `_ch`
   * ('b' both, 'h' hash-only, 's' sem-only) for the markPositive split. */
  var FUSE_ALPHA = 10.0;
  var FUSE_TOP_N = 20;
  var FUSE_TOP_K = 5;
  var FUSE_SEM_ONLY_MAX = 2;
  function fuseRecall(d, entry, hashVec, semVec, topK, queryText) {
    var k = topK || 15;
    var hashHits = scopeRecall(d, entry.cma, hashVec, FUSE_TOP_N, queryText);
    var semHits = scopeRecall(d, entry.sem, semVec, FUSE_TOP_N, queryText);
    var byText = {};
    var cands = [];
    for (var i = 0; i < hashHits.length; i++) {
      var h = hashHits[i];
      if (!h) continue;
      var t = String(h.text == null ? '' : h.text);
      if (byText[t]) continue;
      var c = { hit: h, text: t, rankH: i + 1, rankS: Infinity, ch: 'h' };
      byText[t] = c;
      cands.push(c);
    }
    for (var j = 0; j < semHits.length; j++) {
      var s = semHits[j];
      if (!s) continue;
      var st = String(s.text == null ? '' : s.text);
      var sc = byText[st];
      if (sc) { sc.rankS = j + 1; sc.ch = 'b'; } // hash hit stays canonical
      else {
        sc = { hit: s, text: st, rankH: Infinity, rankS: j + 1, ch: 's' };
        byText[st] = sc;
        cands.push(sc);
      }
    }
    for (var m = 0; m < cands.length; m++) {
      var cc = cands[m];
      cc.f = (isFinite(cc.rankH) ? 1 / (FUSE_ALPHA + cc.rankH) : 0) +
             (isFinite(cc.rankS) ? 1 / (FUSE_ALPHA + cc.rankS) : 0);
    }
    cands.sort(function (a, b) {
      if (b.f !== a.f) return b.f - a.f;
      if (a.rankS !== b.rankS) return a.rankS - b.rankS;
      if (a.rankH !== b.rankH) return a.rankH - b.rankH;
      return (a.hit.id | 0) - (b.hit.id | 0);
    });
    var out = [], deferred = [], semIn = 0;
    for (var n = 0; n < cands.length; n++) {
      var cn = cands[n];
      if (out.length < FUSE_TOP_K && cn.ch === 's' && semIn >= FUSE_SEM_ONLY_MAX) {
        deferred.push(cn);
        continue;
      }
      if (cn.ch === 's' && out.length < FUSE_TOP_K) semIn++;
      out.push(cn);
    }
    var res = [];
    for (var p = 0; p < out.length && res.length < k; p++) {
      out[p].hit._ch = out[p].ch;
      res.push(out[p].hit);
    }
    for (var q = 0; q < deferred.length && res.length < k; q++) {
      deferred[q].hit._ch = deferred[q].ch;
      res.push(deferred[q].hit);
    }
    return res;
  }
  /* M0 (Brain Core II): per-fact namespace key. Agent-scoped turn facts
   * are entity rows named 'agent:<name>:<fp>' — a NESTED namespace — so
   * remember_entity's upsert-by-name can no longer collapse the agent's
   * whole history into one overwritten row (the soak measured 200 turns
   * → 1 surviving row). rememberEntityTurn keeps the nested name for
   * scoped recall while the row itself decays as episodic. */
  var NS_SEQ = 0;
  function nsTurnKey(ent) {
    NS_SEQ = (NS_SEQ + 1) | 0;
    return ent + ':' + Date.now().toString(36) + '-' + (NS_SEQ >>> 0).toString(36) +
           '-' + Math.floor(Math.random() * 1e9).toString(36);
  }
  /* P4: distilled writes — clip to STORE_CAP_CHARS (the head of an answer
   * carries the conclusion; recall can't use the elaboration tail). The
   * fused SEM2 channel mirrors the SAME clipped strings (the text is the
   * cross-channel join key at recall) with its own vectors; a sem-side
   * failure never affects the canonical write. */
  function scopeStore(d, entry, taskVec, ansVec, task, answer, usedHashIds, usedSemIds) {
    var cma = entry.cma;
    if (d.memory === 'agent') {
      var ent = 'agent:' + d.name;
      /* M0: task and answer each take their own nested key — two rows per
       * turn, both inside this agent's namespace, both decaying as
       * episodic. Older engines without rememberEntityTurn fall back to
       * rememberEntity (with the nested name, so accumulation still holds). */
      var entTask = nsTurnKey(ent);
      var entAns = nsTurnKey(ent);
      if (taskVec) {
        if (typeof cma.rememberEntityTurn === 'function') {
          cma.rememberEntityTurn(taskVec, clip(task, STORE_CAP_CHARS), entTask, 'agent');
        } else {
          cma.rememberEntity(taskVec, clip(task, STORE_CAP_CHARS), entTask, 'agent');
        }
      }
      if (ansVec) {
        if (typeof cma.rememberEntityTurn === 'function') {
          cma.rememberEntityTurn(ansVec, clip(answer, STORE_CAP_CHARS), entAns, 'agent');
        } else {
          cma.rememberEntity(ansVec, clip(answer, STORE_CAP_CHARS), entAns, 'agent');
        }
      }
      try { cma.flush(); } catch (e) { /* same: a failed flush only delays durability to the next open. */ }
      if (entry.sem) {
        try {
          var stu = taskVec ? embedSemV2(clip(task, STORE_CAP_CHARS)) : null;
          var sa = ansVec ? embedSemV2(clip(answer, STORE_CAP_CHARS)) : null;
          if (stu) entry.sem.rememberEntity(stu, clip(task, STORE_CAP_CHARS), entTask, 'agent');
          if (sa) entry.sem.rememberEntity(sa, clip(answer, STORE_CAP_CHARS), entAns, 'agent');
          entry.sem.flush();
        } catch (e2) { /* see the prune above: a cache flush that fails costs a
           re-parse, never data. */ }
      }
      return;
    }
    /* B6 (ROADMAP-BRAIN-CMA): turn facts land in the session WORKING set —
     * recallable immediately (the 0.5 working tier weight + recency boost),
     * never serialized. At this same commit, the working records THIS turn
     * actually used (this turn's recall-hit ids, channel-split exactly like
     * markPositive) are promoted into the persistent store as episodic; a
     * fact no turn ever recalled dies with the session. */
    var promotedHash = 0;
    var recalledHashIdsForStore = usedHashIds || [];
    var recalledSemIdsForStore = usedSemIds || [];
    if (recalledHashIdsForStore.length && typeof cma.promoteWorking === 'function') {
      try {
        var pr = JSON.parse(cma.promoteWorking(JSON.stringify(recalledHashIdsForStore)));
        promotedHash = ((pr && pr.promoted) | 0) + ((pr && pr.merged) | 0);
      } catch (eP) { /* promotion is an optimisation of the store; a refusal keeps the working set in place. */ }
    }
    /* B1.2 provenance: the source names the scope the memory came from. */
    if (taskVec && typeof cma.rememberWorking === 'function') {
      cma.rememberWorking(taskVec, clip(task, STORE_CAP_CHARS), 'user', 0, 'chat');
    } else if (taskVec) {
      cma.remember(taskVec, clip(task, STORE_CAP_CHARS), 'user', 0, 'chat');
    }
    if (ansVec && typeof cma.rememberWorking === 'function') {
      cma.rememberWorking(ansVec, clip(answer, STORE_CAP_CHARS), 'assistant', 0, 'chat');
    } else if (ansVec) {
      cma.remember(ansVec, clip(answer, STORE_CAP_CHARS), 'assistant', 0, 'chat');
    }
    if (promotedHash > 0) { try { cma.flush(); } catch (e) { /* the promotion stands; only its persistence is deferred. */ } }
    if (entry.sem) {
      try {
        var promotedSem = 0;
        if (recalledSemIdsForStore.length && typeof entry.sem.promoteWorking === 'function') {
          try {
            var spr = JSON.parse(entry.sem.promoteWorking(JSON.stringify(recalledSemIdsForStore)));
            promotedSem = ((spr && spr.promoted) | 0) + ((spr && spr.merged) | 0);
          } catch (e4) { /* same for the semantic store. */ }
        }
        var su = taskVec ? embedSemV2(clip(task, STORE_CAP_CHARS)) : null;
        var av = ansVec ? embedSemV2(clip(answer, STORE_CAP_CHARS)) : null;
        if (su && typeof entry.sem.rememberWorking === 'function') {
          entry.sem.rememberWorking(su, clip(task, STORE_CAP_CHARS), 'user', 0);
        } else if (su) {
          entry.sem.remember(su, clip(task, STORE_CAP_CHARS), 'user', 0);
        }
        if (av && typeof entry.sem.rememberWorking === 'function') {
          entry.sem.rememberWorking(av, clip(answer, STORE_CAP_CHARS), 'assistant', 0);
        } else if (av) {
          entry.sem.remember(av, clip(answer, STORE_CAP_CHARS), 'assistant', 0);
        }
        if (promotedSem > 0) entry.sem.flush();
      } catch (e3) { /* promotion flush: the promoted entries are already in the
         index; the next load re-derives them from the store. */ }
    }
  }
  async function rememberIdentity(d, backend, entry) {
    if (!d.identity || !entry || !entry.cma || !entry.cma.rememberEntity) return;
    try {
      var ident = d.name + ' ' + d.identity.role + ' ' + d.identity.expertise;
      var v = await embedTextFor(d, backend, ident);
      if (v) {
        var txt = 'agent identity — ' + d.name +
          (d.identity.role ? ' · role: ' + d.identity.role : '') +
          (d.identity.expertise ? ' · expertise: ' + d.identity.expertise : '');
        entry.cma.rememberEntity(v.vec, txt, 'agent:' + d.name, 'agent-identity');
        entry.cma.flush();
        if (entry.sem) {
          try {
            var sv = embedSemV2(txt);
            if (sv) {
              entry.sem.rememberEntity(sv, txt, 'agent:' + d.name, 'agent-identity');
              entry.sem.flush();
            }
          } catch (e2) { /* same cache-flush contract as the sites above. */ }
        }
      }
    } catch (e) { /* the whole memory-maintenance pass is opportunistic: nothing
       it does is required for correctness of the current turn. */ }
  }

