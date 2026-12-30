// tools.js — built-in coding tools for the agent runtime (read/write/edit/
// grep/glob/list_dir/bash over the native sofuu.fs / sofuu.spawn primitives).
//
// Same seam as web.js: pure JS, no host functions, exposes MCP-shaped tool
// specs under sofuu.tools.TOOLS. Agents opt in with tools: ["code"] (all)
// or by individual name; agent.js resolves them like web tools (inline
// tools still win name clashes).
//
// Safety rails (v1):
//   - write_file/edit_file are jailed to the process cwd (lexical resolve,
//     ".." and absolute escapes rejected).
//   - read_file/grep/glob/list_dir are read-only but jailed to cwd the same
//     way (2026-10-15: read_file was the odd one out — any absolute path
//     outside the project reached the provider transcript under every
//     permission profile).
//   - bash runs /bin/sh -c with a hard timeout (default 60s, max 600s) and
//     kills the child on expiry; stdout capped. A shell can still touch
//     anything the user can — set SOFUU_NO_SHELL=1 to strip bash entirely.
//   - All readers refuse credential stores — .sofuu/config.json, .ssh/*,
//     extensionless SSH keys (id_rsa/id_ed25519/id_ecdsa), .aws/credentials,
//     *.pem|.key|.p12|.pfx — and grep/glob skip them entirely (js-5: keys
//     never reach the provider transcript).
//   - Every result is additionally capped by the agent loop's P3
//     tool-result truncation.

(function () {
  if (typeof sofuu === 'undefined' || !sofuu) sofuu = {};
  sofuu.tools = sofuu.tools || {};
  if (sofuu.tools._loaded) return;

  /* Stabilization Freeze Pass 2.4: expose the engine's turn-boundary
   * reclamation as `sofuu.gc()` for hosts that want an explicit boundary
   * (a long-running serve loop, an embedded host between turns). The
   * driver-internal `__sofuu_gc` stays the fast path used by agent/chat. */
  if (typeof __sofuu_gc === 'function' && typeof sofuu.gc !== 'function') {
    sofuu.gc = function () { __sofuu_gc(); return { ok: true }; };
  }

  function makeError(code, msg, details) {
    var err = new Error(msg);
    err.name = 'SofuuError';
    err.code = code || 'ERR_TOOL_ERROR';
    err.rule = 'RULES.md §3.5';
    if (details) err.details = details;
    return err;
  }

  if (typeof sofuu.tools.define !== 'function') {
    sofuu.tools.define = function (spec) {
      if (sofuu.plugins && typeof sofuu.plugins.defineTool === 'function') {
        return sofuu.plugins.defineTool(spec);
      }
      if (typeof globalThis.defineTool === 'function') {
        return globalThis.defineTool(spec);
      }
      throw makeError('E_TOOL_DEFINE', 'defineTool is not available');
    };
  }

  var READ_CAP_CHARS = 60000;
  var GREP_MAX_FILES = 1500;
  var GREP_MAX_MATCHES = 50;
  var GLOB_MAX = 200;
  var BASH_OUT_CAP = 16000;
  var BASH_ERR_CAP = 4096;
  var BASH_DEFAULT_TIMEOUT_MS = 60000;
  /* LONG-HORIZON: real builds and test batteries legitimately run for
   * many minutes — the old 180s cap killed them at the agent's long
   * horizon. 10 minutes covers full cargo/maven/npm pipelines; the
   * caller (or the model via timeout_ms) can still go lower. */
  var BASH_MAX_TIMEOUT_MS = 600000;
  /* Catastrophic-command deny-list (P3). Deliberately SHORT and unambiguous:
   * root/wildcard destruction, disk imagery, fork bombs, host power. Not a
   * sandbox — the approval gate still runs first — this is the second look
   * for the commands that should never run no matter who approves them. */
  var BASH_DENY = [
    /\brm\s+(-[a-zA-Z]*[rf][a-zA-Z]*\s+)*(-[a-zA-Z]*[rf][a-zA-Z]*\s+)*\/(\s|$)/,       // rm -rf /
    /\brm\s+-[a-zA-Z]*r[a-zA-Z]*f?\s+\/\*/,                                             // rm -r /* (broad wildcard)
    /\brm\s+-[a-zA-Z]*r[a-zA-Z]*[^ ]*\s+\/[a-z]+(\s|$)/,                                // rm -rf /usr, /etc, /tmp …
    /\brm\s+(-[a-zA-Z]*[rf][a-zA-Z]*\s+)+(~|\$HOME)(\/|\s|$)/,                           // rm -rf ~ (P3-8: home destruction)
    /\brm\s+(-[a-zA-Z]*[rf][a-zA-Z]*\s+)+\.\.?(\/|\s|$)/,                                // rm -rf .. (parent of cwd)
    /\bgit\s+clean\s+-[a-zA-Z]*x[a-zA-Z]*[fd]/,                                          // git clean -xfd (P3-8: nukes ignored files incl. .env)
    /\bcurl\b[^|;]*\|\s*(ba)?sh\b/,                                                      // curl | sh (P3-8: remote code exec)
    /\bwget\b[^|;]*\|\s*(ba)?sh\b/,                                                      // wget | sh (P3-8)
    /mkfs(\.|\s)/,                                                                       // mkfs.*
    /\bdd\s+[^|;]*of=\/dev\/(disk|rdisk|[sh]d|nvme)/,                                    // dd of=<disk device>
    /:\(\)\s*\{\s*:\|\s*:\s*&\s*\}\s*;\s*:/,                                             // fork bomb
    /\b(shutdown|reboot|halt|poweroff)\b/,                                               // host power
    /\bchown\s+-R\s+\w+\s+\/(\s|$)/,                                                     // chown -R x /
    /\bchmod\s+-R\s+777\s+\/(\s|$)/,                                                      // chmod -R 777 /
    />\s*\/dev\/(disk|rdisk|[sh]d|nvme)/,                                                // truncate a disk
  ];
  var SKIP_DIRS = { '.git': 1, 'node_modules': 1, 'target': 1, 'dist': 1, '.sofuu': 1 };
  /* S3 (2026-10-23): SOFUU_NO_SHELL is an inventory decision, not just a
   * call-time throw. bash stays out of GROUP (therefore out of every
   * tools:["code"] resolution and every listing a host renders); the
   * execute() rail below still refuses a direct call, defence in depth. */
  var SHELL_DISABLED = false;
  try {
    SHELL_DISABLED = !!(typeof process !== 'undefined' && process.env && process.env.SOFUU_NO_SHELL);
  } catch (eSh) { /* no process object: shell tools stay enabled unless a host disables them explicitly. */ }

  /* R2.3 (SPEC T2.3): live tool subprocess registry. bash/code_eval register
   * their spawn handle here so a run cancel can kill an in-flight tool —
   * withCancelGuard stops the loop, this stops the child. */
  var LIVE_PROCS = [];
  function trackProc(handle) {
    if (!handle) return handle;
    LIVE_PROCS.push(handle);
    return handle;
  }
  function untrackProc(handle) {
    var i = LIVE_PROCS.indexOf(handle);
    if (i >= 0) LIVE_PROCS.splice(i, 1);
  }

  /* S4 (2026-10-23): the shared policy floor (SPEC R7). Every executor in
   * this driver consults the same evaluator the agent loop uses, so a host
   * calling a tool directly cannot bypass a project/user deny. */
  function policyDecision(op, fields) {
    try {
      if (typeof sofuu === 'undefined' || !sofuu.policy ||
          typeof sofuu.policy.evaluate !== 'function') return null;
      var req = { surface: 'js', op: op };
      if (fields) {
        for (var k in fields) {
          if (Object.prototype.hasOwnProperty.call(fields, k) && fields[k] !== undefined) {
            req[k] = fields[k];
          }
        }
      }
      var raw = sofuu.policy.evaluate(req);
      return raw ? JSON.parse(raw) : null;
    } catch (e) { return null; }
  }
  function policyCheck(op, fields) {
    var d = policyDecision(op, fields);
    if (d && d.decision === 'deny') {
      var err = makeError('E_POLICY_DENIED', op + ': denied by policy (' + d.rule + '): ' + (d.reason || ''));
      err.rule = d.rule || 'RULES.md §3.5';
      err.decision = 'deny';
      if (d.reason) err.policy_reason = d.reason;
      throw err;
    }
  }

  /* ── H-01 (AUDIT-2026-10-29): ONE enforcement point ──────────────────
   *
   * Before this, policyCheck('tool.run', …) ran in exactly ONE executor (the
   * bash tool above), so the other twelve ignored tools.deny entirely and a
   * caller that reached an executor directly — the agent loop builds its own
   * dispatch, host code can call TOOLS.read_file.execute(), inline/toolpack
   * tools run in the same table — bypassed the policy the inventory
   * (sofuu.tools.list) and the loop both reported. Tools are a policy surface
   * (R7.6), so the check belongs to the TABLE, not to each tool's body.
   *
   * executeWithPolicy is now the only way in: every spec.execute is replaced
   * at load (installPolicyWrappers, end of this file) with a wrapper that
   * asks the SAME evaluator list() asks, through the SAME request builder, so
   * "listed as denied" and "denied at run time" cannot diverge.
   *
   * Double-run, and why it is safe: agent.js evaluates the policy BEFORE
   * approval — it must, because an `ask` verdict is what decides whether the
   * host gets prompted. The wrapper evaluates again on the way in. That is
   * safe by construction rather than by caching: sofuu.policy.evaluate is a
   * PURE function of (request, policy) with no side effects, so the second
   * answer is the first answer; and a loop-level deny never reaches dispatch,
   * so the wrapper can only ever see allow/ask here. The loop was deliberately
   * NOT rewritten to call the wrapper: its check also runs before approval.mode
   * handling and lives in a file outside this change's scope.
   *
   * A caller's prompt does not by itself provide a verifiable receipt at this
   * boundary. An `ask` decision therefore fails closed until that handoff is
   * implemented; a direct call cannot silently bypass required approval. */
  var POLICY_ARG_KEYS = ['command', 'path', 'cwd', 'host', 'url', 'server'];
  var POLICY_ARG_MAX = 8192;

  /* The request shape, in ONE place so the listing and the executor cannot
   * disagree: `tool` at the top level (what tools.deny/tools.allow match) plus
   * the parameter projection both as `params` (the documented shape) and
   * flattened, because the evaluator's shell/net/fs rules read the top level
   * (`command`, `path`, `host`). Only scalars ride along, capped: serializing
   * a write_file body into an evaluator request would cost a JSON round-trip
   * per call and could not change the decision. */
  function toolPolicyRequest(name, params) {
    var req = { op: 'tool.run', tool: name };
    if (params && typeof params === 'object') {
      var proj = null;
      for (var i = 0; i < POLICY_ARG_KEYS.length; i++) {
        var k = POLICY_ARG_KEYS[i];
        var v = params[k];
        if (v === undefined || v === null) continue;
        if (typeof v !== 'string' && typeof v !== 'number') continue;
        if (proj === null) proj = {};
        proj[k] = String(v).slice(0, POLICY_ARG_MAX);
      }
      if (proj !== null) {
        req.params = proj;
        for (var pk in proj) {
          if (Object.prototype.hasOwnProperty.call(proj, pk)) req[pk] = proj[pk];
        }
      }
    }
    return req;
  }

  /* Returns the parsed decision, or null when there is no evaluator (a
   * stripped runtime) — null means "no opinion", never "allow". */
  function toolPolicyDecision(name, params) {
    try {
      if (typeof sofuu === 'undefined' || !sofuu.policy ||
          typeof sofuu.policy.evaluate !== 'function') return null;
      var raw = sofuu.policy.evaluate(toolPolicyRequest(name, params));
      return raw ? JSON.parse(raw) : null;
    } catch (e) { return null; }
  }

  // MCP connects and network setup have no interactive approval channel.
  // An unavailable or unreadable policy decision cannot authorize dispatch.
  function requireMcpPolicy(op, fields) {
    var d = policyDecision(op, fields);
    if (!d || (d.decision !== 'allow' && d.decision !== 'deny' && d.decision !== 'ask')) {
      throw makeError('E_POLICY_UNAVAILABLE', op + ': policy decision is unavailable');
    }
    if (d.decision !== 'allow') {
      var err = makeError(d.decision === 'ask' ? 'E_POLICY_APPROVAL_REQUIRED' : 'E_POLICY_DENIED',
        op + ': ' + (d.decision === 'ask' ? 'approval required' : 'denied by policy') + ' (' + (d.rule || 'R7') + ')');
      err.rule = d.rule || 'R7';
      err.decision = d.decision;
      throw err;
    }
  }

  /* AGP-004: the agent loop owns the receipt table (it mints one after a
   * real human decision). tools.js only asks. A build without the agent
   * driver has no receipts, so the answer is false — fail closed.
   *
   * AGP-004 dev #7: a clashed MCP tool is exposed to the model as
   * `server__tool` and the receipt is minted under that exposed name, while
   * the MCP wire call evaluates the server's raw tool name. `identity`
   * carries { exposedName, serverName, rawToolName }; any of those names
   * may hold the receipt for the SAME arguments (single-use, exact args). */
  function approvalReceiptAllows(name, args, identity) {
    try {
      if (typeof sofuu === 'undefined' || !sofuu.agent ||
          typeof sofuu.agent._approvalAllows !== 'function') return false;
      if (sofuu.agent._approvalAllows(name, args) === true) return true;
      if (identity && typeof identity === 'object') {
        var names = [identity.exposedName, identity.canonicalName, identity.rawToolName];
        for (var i = 0; i < names.length; i++) {
          var n = names[i];
          if (typeof n === 'string' && n && n !== name &&
              sofuu.agent._approvalAllows(n, args) === true) return true;
        }
      }
      return false;
    } catch (e) { return false; }
  }

  function checkMcpToolPolicy(method, params, identity) {
    var m = String(method);
    var name = m === 'tools/call' ? params && params.name :
      (m.indexOf('/') < 0 && m !== 'ping' ? m : null);
    if (name === null || name === undefined) {
      if (m === 'tools/call') throw makeError('E_SCHEMA', 'MCP tools/call requires a tool name');
      return;
    }
    if (typeof name !== 'string' || !name) throw makeError('E_SCHEMA', 'MCP tool name must be nonempty text');
    var args = m === 'tools/call' ? params && params.arguments : params;
    var d = toolPolicyDecision(name, args);
    if (!d || (d.decision !== 'allow' && d.decision !== 'deny' && d.decision !== 'ask')) {
      throw makeError('E_POLICY_UNAVAILABLE', 'MCP tool policy decision is unavailable');
    }
    if (d.decision === 'deny') throw policyDeniedError(name, d);
    if (d.decision === 'ask') {
      /* AGP-004: the agent loop mints a single-use receipt after a real
       * human decision. Without one this dispatch is refused, exactly as
       * before — an `ask` verdict never degrades to allow. */
      if (approvalReceiptAllows(name, args, identity)) return;
      var err = makeError('E_POLICY_APPROVAL_REQUIRED', 'MCP tool requires approval, but this dispatch has no verifiable approval receipt');
      err.rule = d.rule || 'R7';
      err.decision = 'ask';
      throw err;
    }
  }

  /* The typed denial H-01 asks for, carrying the R7.3 rule id in the message
   * AND as properties so a driver can branch without parsing text. The shape
   * keeps the pre-existing "denied by policy (<rule>)" substring the contract
   * harnesses assert on (t72/t75, tests/policy_test.js). */
  /* boundary-v1 §3.2: explicit side-effect classification for every built-in
   * tool. Missing/undeclared tools fail closed to 'irreversible_external'. */
  var TOOL_SIDE_EFFECTS = {
    read_file: 'read_only',
    grep: 'read_only',
    glob: 'read_only',
    list_dir: 'read_only',
    system_info: 'read_only',
    memory_search: 'read_only',
    doc_read: 'read_only',
    doc_chunk: 'pure',
    image_embed: 'pure',
    audio_transcribe: 'read_only',
    tools_discover: 'read_only',
    todo_write: 'idempotent_write',
    memory_remember: 'idempotent_write',
    write_file: 'idempotent_write',
    edit_file: 'non_idempotent_write',
    apply_patch: 'non_idempotent_write',
    speech: 'non_idempotent_write',
    bash: 'irreversible_external',
    code_eval: 'irreversible_external',
  };

  function sideEffectOf(name) {
    var k = String(name == null ? '' : name);
    var spec = (typeof TOOLS !== 'undefined' && TOOLS) ? TOOLS[k] : null;
    if (spec && typeof spec.side_effect === 'string' && spec.side_effect) {
      return spec.side_effect;
    }
    return Object.prototype.hasOwnProperty.call(TOOL_SIDE_EFFECTS, k)
      ? TOOL_SIDE_EFFECTS[k]
      : 'irreversible_external';
  }

  function policyDeniedError(name, d) {
    var rule = (d && d.rule) || 'R7/default';
    var reason = (d && d.reason) || '';
    var err = new Error('E_POLICY_DENIED: Tool \'' + name + '\' is denied by policy (' +
      rule + ')' + (reason ? ': ' + reason : ''));
    err.code = 'E_POLICY_DENIED';
    err.outcome = 'denied';
    err.side_effect = sideEffectOf(name);
    err.retryable = false;
    err.decision = 'deny';
    err.rule = rule;
    err.tool = name;
    if (reason) err.policy_reason = reason;
    return err;
  }

  /* H-02(a) bridge: while a policy-governed dispatch is in flight, the native
   * layers can tell "the runtime is acting for a model/remote caller" from "a
   * host script is doing its own plumbing" (process_spawn's gate reads this
   * depth). It is a depth, not a boolean, because a tool may dispatch another
   * (apply_patch → bash style); it is clamped at 0 so a stray decrement can
   * never leave the marker stuck on. */
  var TOOL_ACTIVE = 0;
  function toolDispatchBegin() {
    TOOL_ACTIVE++;
    try { globalThis.__sofuu_tool_active = TOOL_ACTIVE; } catch (e) { /* a frozen global only loses the TUI activity hint. */ }
  }
  function toolDispatchEnd() {
    TOOL_ACTIVE = TOOL_ACTIVE > 0 ? TOOL_ACTIVE - 1 : 0;
    try { globalThis.__sofuu_tool_active = TOOL_ACTIVE; } catch (e) { /* the counter is mirrored onto globalThis for embedders; a frozen global must not break dispatch accounting. */ }
  }

  // Keep the implementations in this closure, not on the publicly exposed
  // tool specifications: exposing a raw executor lets callers skip policy.
  var TOOL_IMPLEMENTATIONS = Object.create(null);

  /* The single enforcement point. Works when copied off the object and called
   * unbound (`const f = TOOLS.edit_file.execute; f(...)`), which a host is
   * allowed to do — no `this`. */
  function executeWithPolicy(toolName, params, ctx) {
    var name = String(toolName == null ? '' : toolName);
    var implementation = TOOL_IMPLEMENTATIONS[name];
    /* A tool registered AFTER the wrappers were installed — a plugin tool
     * published into sofuu.tools.TOOLS — has no entry in the private table.
     * Its own execute() already carries the plugin driver's policy check and
     * schema validation, so call that instead of reporting a registered tool
     * as unknown. */
    var lateRegistered = false;
    if (typeof implementation !== 'function') {
      var lateSpec = TOOLS[name];
      if (lateSpec && typeof lateSpec.execute === 'function') {
        implementation = lateSpec.execute;
        lateRegistered = true;
      }
    }
    if (typeof implementation !== 'function') {
      var e = new Error('E_TOOL: unknown tool \'' + name + '\'');
      e.code = 'E_TOOL';
      e.tool = name;
      throw e;
    }
    var d = toolPolicyDecision(name, params);
    if (!d || (d.decision !== 'allow' && d.decision !== 'deny' && d.decision !== 'ask')) {
      throw makeError('E_POLICY_UNAVAILABLE', 'Tool policy decision is unavailable');
    }
    if (d.decision === 'deny') throw policyDeniedError(name, d);
    if (d.decision === 'ask') {
      /* AGP-004: see checkMcpToolPolicy. A granted approval travels as a
       * receipt bound to this tool and these arguments. */
      if (approvalReceiptAllows(name, params)) return;
      var approval = makeError('E_POLICY_APPROVAL_REQUIRED', 'Tool requires approval, but this dispatch has no verifiable approval receipt');
      approval.outcome = 'denied';
      approval.side_effect = sideEffectOf(name);
      approval.retryable = false;
      approval.escalation_required = true;
      approval.rule = d.rule || 'R7';
      approval.decision = 'ask';
      throw approval;
    }
    if (!lateRegistered) {
      /* The tool's own declared schema IS its argument contract. Validating
       * it here — with the same validator and the same shape the agent loop
       * uses — keeps a missing or mistyped argument an error instead of a
       * successful-looking result (grep with no pattern used to answer "no
       * matches for /undefined/"), and keeps the listing, the agent and this
       * executor from disagreeing about what a call may look like. */
      var schema = TOOLS[name] && (TOOLS[name].parameters || TOOLS[name].schema);
      if (schema && typeof schema === 'object') {
        var bad = schemaWalk(params || {}, schema, '$');
        if (bad) {
          var argErr = makeError('E_SCHEMA', name + ': invalid arguments at ' + (bad.path || '$') +
            ': ' + (bad.error || 'invalid'));
          argErr.path = bad.path || '$';
          argErr.tool = name;
          throw argErr;
        }
      }
    }
    toolDispatchBegin();
    var out;
    try {
      out = implementation(params, ctx);
    } catch (err) {
      toolDispatchEnd();
      throw err;
    }
    if (out && typeof out.then === 'function') {
      return out.then(function (v) { toolDispatchEnd(); return v; },
                      function (err) { toolDispatchEnd(); throw err; });
    }
    toolDispatchEnd();
    return out;
  }

  function cwd() { try { return process.cwd() || '.'; } catch (e) { return '.'; } }

  /* Lexical normalization: collapses '.', '..' and duplicate separators.
   * Relative paths resolve against cwd. Never fails; '..' above the
   * filesystem root just stops climbing. */
  function lexNorm(p) {
    var abs = String(p == null ? '' : p).charAt(0) === '/';
    var parts = (abs ? '' : cwd() + '/') + String(p == null ? '' : p);
    var segs = parts.split('/');
    var out = [];
    for (var i = 0; i < segs.length; i++) {
      var s = segs[i];
      if (!s || s === '.') continue;
      if (s === '..') { if (out.length > 0) out.pop(); }
      else out.push(s);
    }
    return '/' + out.join('/');
  }

  /* S1 (2026-10-23): the canonical root, cached per cwd. On macOS /tmp is
   * /private/tmp, so a canonical target would otherwise print as an
   * absolute path in every result; rel() strips whichever root matches.
   * The cache is keyed by the LEXICAL cwd because a test/host may chdir
   * between runs (the battery does). */
  var ROOT_REAL_CACHE = null; /* { lex, real } */
  async function rootReal() {
    var lex = lexNorm('.');
    if (ROOT_REAL_CACHE && ROOT_REAL_CACHE.lex === lex) return ROOT_REAL_CACHE.real;
    if (!sofuu.fs || typeof sofuu.fs.realpath !== 'function') return null;
    var real = null;
    try { real = await sofuu.fs.realpath('.'); } catch (e) { return null; }
    if (real) ROOT_REAL_CACHE = { lex: lex, real: real };
    return real;
  }

  /* Read-side jail (S1). The four readers used to do a lexical prefix check
   * only, so a symlink planted INSIDE the project (cloned repo, node_modules,
   * or one minted by a prior bash call) passed it and the native read
   * followed the link outside the workspace — the same escape the write
   * jail closed in P1-4. Canonicalise the target (which must exist for a
   * read) and require canonical containment; return the canonical path so
   * the read cannot be redirected by a swapped symlink afterwards. */
  async function readInRoot(p, label) {
    var who = label || 'read';
    if (typeof p === 'string' && (p.indexOf('\0') !== -1 || p.indexOf('%00') !== -1)) {
      var errNull = new Error(who + ': null byte in path is rejected: ' + JSON.stringify(p));
      errNull.name = 'SofuuError';
      errNull.code = 'ERR_PATH_TRAVERSAL';
      errNull.rule = 'RULES.md §3.5';
      throw errNull;
    }
    var abs = lexNorm(p);
    var root = lexNorm('.');
    if (abs !== root && abs.indexOf(root + '/') !== 0) {
      var errEsc = new Error(who + ': path escapes the project directory (reads are jailed to cwd): ' + p);
      errEsc.name = 'SofuuError';
      errEsc.code = 'E_PATH_OUTSIDE';
      errEsc.rule = 'RULES.md §3.5';
      throw errEsc;
    }
    var rootRealPath = await rootReal();
    if (rootRealPath) {
      var targetReal = null;
      try { targetReal = await sofuu.fs.realpath(abs); } catch (e) {
        /* Target does not exist (or is unreadable): the lexical check above
         * already ran and the native read will report the real error. */
        policyCheck('fs.read', { path: abs });
        return abs;
      }
      if (targetReal !== rootRealPath && targetReal.indexOf(rootRealPath + '/') !== 0) {
        var errSym = new Error(who + ': path resolves (via symlink) outside the project directory: ' + p +
          ' → ' + targetReal);
        errSym.name = 'SofuuError';
        errSym.code = 'E_PATH_OUTSIDE';
        errSym.rule = 'RULES.md §3.5';
        throw errSym;
      }
      policyCheck('fs.read', { path: targetReal });
      return targetReal;
    }
    policyCheck('fs.read', { path: abs });
    return abs;
  }

  /* Jail for mutating tools: the resolved path must stay under cwd.
   * P1-4 (AUDIT-2026-09-01): used to be purely LEXICAL — a symlink inside
   * the project pointing outside it (cloned repo, node_modules, or one
   * minted by a prior `ln -s` bash call) passed the prefix check and the
   * write escaped the project. Now symlink-aware: canonicalize the target
   * (sofuu.fs.realpath, native std::fs::canonicalize) and the root, and
   * require the canonical containment. A target that does not exist yet
   * (new file) canonicalizes its NEAREST existing ancestor — a symlink
   * in the leading directories still resolves; a fresh path with no
   * symlinked ancestors falls back to the lexical check, which is exact
   * in that case. */
  async function mustBeInRoot(p) {
    if (typeof p === 'string' && (p.indexOf('\0') !== -1 || p.indexOf('%00') !== -1)) {
      var errNull = new Error('write: null byte in path is rejected: ' + JSON.stringify(p));
      errNull.name = 'SofuuError';
      errNull.code = 'ERR_PATH_TRAVERSAL';
      errNull.rule = 'RULES.md §3.5';
      throw errNull;
    }
    var abs = lexNorm(p);
    var root = lexNorm('.');
    if (abs !== root && abs.indexOf(root + '/') !== 0) {
      var errEsc = new Error('path escapes the project directory (writes are jailed to cwd): ' + p);
      errEsc.name = 'SofuuError';
      errEsc.code = 'E_PATH_OUTSIDE';
      errEsc.rule = 'RULES.md §3.5';
      throw errEsc;
    }
    if (sofuu.fs && typeof sofuu.fs.realpath === 'function') {
      var rootReal = null;
      try { rootReal = await sofuu.fs.realpath('.'); } catch (eR) { /* no realpath: containment checks fall back to the lexical path. */ }
      if (rootReal) {
        /* Canonicalize the deepest EXISTING ancestor of the target: walk
         * up until realpath succeeds, then re-attach the missing tail. */
        var probe = abs, tail = '';
        var targetReal = null;
        for (var i = 0; i < 32 && probe && probe !== '/'; i++) {
          try {
            targetReal = await sofuu.fs.realpath(probe);
            break;
          } catch (eP) {
            var slash = probe.lastIndexOf('/');
            if (slash <= 0) break;
            tail = probe.slice(slash + 1) + (tail ? '/' + tail : '');
            probe = probe.slice(0, slash);
          }
        }
        if (targetReal) {
          var canonical = tail ? (targetReal.replace(/\/+$/, '') + '/' + tail) : targetReal;
          if (canonical !== rootReal && canonical.indexOf(rootReal + '/') !== 0) {
            var errSym = new Error('path resolves (via symlink) outside the project directory: ' + p +
              ' → ' + canonical);
            errSym.name = 'SofuuError';
            errSym.code = 'E_PATH_OUTSIDE';
            errSym.rule = 'RULES.md §3.5';
            throw errSym;
          }
          /* P1-12 (AUDIT-2026-09-07): hand the write the CANONICAL path we
           * just vetted, not the lexical one — the native open adds
           * O_NOFOLLOW, so a symlink swapped into the final component after
           * this check now fails with ELOOP instead of being followed, and
           * a symlink that legitimately stays inside the project keeps
           * working because we open its already-vetted real target. */
          policyCheck('fs.write', { path: canonical });
          return canonical;
        }
        /* targetReal === null: no existing ancestor within reach — the
         * lexical check above already ran, nothing more to verify. */
      }
    }
    policyCheck('fs.write', { path: abs });
    return abs;
  }

  function rel(p) {
    var abs = lexNorm(p);
    var root = lexNorm('.');
    if (abs === root) return '.';
    if (abs.indexOf(root + '/') === 0) return abs.slice(root.length + 1);
    /* Canonical results from readInRoot/mustBeInRoot carry the realpath root
     * (e.g. /private/tmp vs /tmp on macOS); strip it too so results stay
     * project-relative. Only when the cache belongs to the current cwd. */
    if (ROOT_REAL_CACHE && ROOT_REAL_CACHE.lex === root) {
      var rr = ROOT_REAL_CACHE.real;
      if (abs === rr) return '.';
      if (abs.indexOf(rr + '/') === 0) return abs.slice(rr.length + 1);
    }
    return abs;
  }

  function parentDir(p) {
    var i = p.lastIndexOf('/');
    return i <= 0 ? '/' : p.slice(0, i);
  }

  async function mkdirp(p) {
    if (!p || p === '/') return;
    try { await sofuu.fs.mkdir(p, { recursive: true }); } catch (e) { /* EEXIST is fine */ }
  }

  /* Directory probe: readdir succeeds only on directories. */
  async function isDir(p) {
    try { await sofuu.fs.readdir(p); return true; } catch (e) { return false; }
  }

  /* Recursive walk with caps. visit(file) is awaited per file. S1: every
   * entry is canonical-checked before it is descended into or read, so a
   * symlink planted INSIDE the project (to /etc, to a home directory, to a
   * sibling repo) cannot smuggle outside content into grep/glob output.
   * Non-symlink entries keep their path — the parent is already canonical,
   * so the join cannot escape. Uses isSymlink when the runtime has it and
   * falls back to canonicalising every entry otherwise. */
  async function walk(root, visit, state) {
    state = state || { files: 0, done: false };
    var canonRoot = await rootReal();
    var queue = [lexNorm(root)];
    var depthGuard = 0;
    while (queue.length && !state.done && depthGuard < 20000) {
      depthGuard++;
      var dir = queue.shift();
      var entries;
      try { entries = await sofuu.fs.readdir(dir); } catch (e) { continue; }
      for (var i = 0; i < entries.length && !state.done; i++) {
        var name = entries[i];
        if (SKIP_DIRS[name]) continue;
        var full = (dir === '/' ? '' : dir) + '/' + name;
        var real = full;
        if (canonRoot) {
          var isLink = true;
          try {
            if (typeof sofuu.fs.isSymlink === 'function') isLink = await sofuu.fs.isSymlink(full);
          } catch (eL) { isLink = true; }
          if (isLink) {
            try { real = await sofuu.fs.realpath(full); } catch (eR) { continue; }
            if (real !== canonRoot && real.indexOf(canonRoot + '/') !== 0) continue;
          }
        }
        if (await isDir(real)) queue.push(real);
        else { state.files++; await visit(real); }
        if (state.files > GREP_MAX_FILES + GLOB_MAX) { state.done = true; }
      }
    }
  }

  function globToRe(g) {
    var re = '';
    g = String(g);
    for (var i = 0; i < g.length; i++) {
      var c = g[i];
      if (c === '*') {
        if (g[i + 1] === '*') { re += '.*'; i++; if (g[i + 1] === '/') i++; }
        else re += '[^/]*';
      } else if (c === '?') re += '[^/]';
      else if ('\\^$.|+()[]{}'.indexOf(c) >= 0) re += '\\' + c;
      else re += c;
    }
    return new RegExp('^' + re + '$');
  }

  function basename(p) { var i = p.lastIndexOf('/'); return i < 0 ? p : p.slice(i + 1); }

  /* Sensitive-file policy, one source of truth (js-5 AUDIT-2026-09-07):
   * returns a reason string when the path is a credential store the agent
   * must not read, null otherwise. read_file throws on it; grep/glob skip
   * the file (they used to walk and print it — both auto-approved — so a
   * routine scan exfiltrated keys into the provider transcript). The user
   * can still paste credentials manually if a task truly needs them.
   * 2026-10-15: extensionless SSH private keys outside .ssh/ and
   * .aws/credentials are unambiguous key material — added; `.env` and
   * similar app config deliberately stay readable (mixed content, often
   * task-necessary). */
  function sensitiveReason(p) {
    var abs = lexNorm(p);
    var base = basename(abs);
    if (/(^|\/)\.sofuu\/config\.json$/.test(abs)) {
      return 'holds API keys — ask the user to provide what you need';
    }
    if (/(^|\/)\.git(\/|$)/.test(abs)) {
      return 'git repository metadata and configuration are off-limits';
    }
    if (/^\.env(\.[a-zA-Z0-9_.-]+)?$/i.test(base) || /(^|\/)\.env(\.[a-zA-Z0-9_.-]+)?$/i.test(abs)) {
      return 'environment credential files are off-limits';
    }
    if (/(^|\/)\.ssh\//.test(abs + '/')) {
      return 'SSH keys are off-limits';
    }
    if (/^(id_rsa|id_ed25519|id_ecdsa|id_dsa)$/.test(base)) {
      return 'SSH private key material — ask the user';
    }
    if (/(^|\/)\.aws\/credentials$/.test(abs)) {
      return 'holds cloud credentials — ask the user';
    }
    if (/\.(pem|key|p12|pfx)$/i.test(base)) {
      return 'private key material — ask the user';
    }
    return null;
  }

  function assertNotSensitive(p) {
    var why = sensitiveReason(p);
    if (why) {
      var err = new Error('refusing to read ' + p + ' (' + why + ')');
      err.name = 'SofuuError';
      err.code = 'E_SECURITY';
      err.rule = 'RULES.md §3.5';
      err.path = p;
      throw err;
    }
  }

  /* M2.4: compact schema-literal constructors — one shared code path for the
   * many one-property JSON-Schema fields instead of repeating the literal
   * object shape in every tool descriptor. Descriptions are preserved
   * verbatim so tool catalogs and model prompts are unchanged. */
  function strField(description) { return { type: 'string', description: description }; }
  function numField(description) { return { type: 'number', description: description }; }
  function boolField(description) { return { type: 'boolean', description: description }; }
  function schemaObj(properties, required) { return { type: 'object', properties: properties, required: required || [] }; }

  var TOOLS = {};

  TOOLS.read_file = {
    name: 'read_file',
    description: 'Read a text file (jailed to the project directory, like the other readers). Returns cat -n style numbered lines so exact text can be quoted into edit_file. For large files pass start/end (1-based, inclusive).',
    parameters: {
      type: 'object',
      properties: {
        path: strField('File path (relative to cwd or absolute)'),
        start: numField('First line to return (1-based, default 1)'),
        end: numField('Last line to return (inclusive)'),
      },
      required: ['path'],
    },
    execute: async function (a) {
      /* Jailed to the project directory like grep/glob/list_dir (2026-10-15),
       * and symlink-checked like the writers (S1, 2026-10-23): an absolute
       * path outside cwd — /etc/passwd, a sibling repo's config — used to
       * stream straight into the provider transcript under every permission
       * profile, and an in-project symlink did the same after the lexical
       * guard landed. */
      var p = await readInRoot(a && a.path, 'read_file');
      assertNotSensitive(p);
      var text;
      try {
        text = await sofuu.fs.readFile(p, 'utf8');
      } catch (eFs) {
        if (!eFs.code) {
          if (String(eFs.message || eFs).indexOf('no such file') >= 0) {
            eFs.code = 'ENOENT';
          } else {
            eFs.code = 'E_FS_ERROR';
          }
        }
        eFs.name = 'SofuuError';
        eFs.rule = eFs.rule || 'RULES.md §3.5';
        throw eFs;
      }
      var lines = text.split('\n');
      if (lines.length && lines[lines.length - 1] === '') lines.pop();
      var s = Math.max(1, ((a && a.start) | 0) || 1);
      var e = Math.min(lines.length, ((a && a.end) | 0) || lines.length);
      var wantDedup = !!(a && a.dedup === true) || globalThis.__sofuu_read_dedup === true;
      if (wantDedup) {
        var dd = readDedup(p, s, e, text, { force: !!(a && a.force) });
        if (dd.dedup) return rel(p) + ' ' + dd.content;
      } else {
        recordFileRead(p, text, s, e);
      }
      var out = [];
      var total = 0;
      for (var i = s; i <= e; i++) {
        var row = ('     ' + i).slice(-5) + '\t' + lines[i - 1];
        if (total + row.length > READ_CAP_CHARS) {
          out.push('…(' + (e - i + 1) + ' more lines below the ' + READ_CAP_CHARS + ' char cap — re-call with start=' + i + ')');
          break;
        }
        out.push(row);
        total += row.length;
      }
      return rel(p) + ' (' + lines.length + ' lines)' + (out.length ? '\n' + out.join('\n') : ' (empty file)');
    },
  };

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

  /* ── S6 (2026-10-23): one MCP config loader ──────────────────────
   * v2 entry: {name, command, args?, env?, cwd?, enabled?, tools?{allow,deny}}
   * Backward compatible with {name, command}. SOFUU_MCP_CONFIG overrides the
   * path (tests, project-local configs); otherwise ~/.sofuu/mcp.json. A
   * missing file is "no servers", a corrupt one is {ok:false} and must be
   * surfaced — never silently rewritten. */
  sofuu.mcp.loadConfig = async function (opts) {
    opts = opts || {};
    var path = opts.path ? String(opts.path) : '';
    if (!path) {
      try {
        path = (typeof process !== 'undefined' && process.env && process.env.SOFUU_MCP_CONFIG) || '';
      } catch (e0) { /* no environment: no override, so the default MCP config path applies. */ }
    }
    var home = '';
    try { home = (typeof process !== 'undefined' && process.env && process.env.HOME) || ''; } catch (eH) { /* no environment: home is empty and the config search falls back to cwd. */ }
    if (!path && home) path = home + '/.sofuu/mcp.json';
    if (!path) return { ok: true, path: '', servers: [] };

    var raw = null;
    try { raw = await sofuu.fs.readFile(path, 'utf8'); }
    catch (e) {
      /* ENOENT and friends: no config is a normal state. */
      return { ok: true, path: path, servers: [] };
    }
    var list;
    try { list = JSON.parse(raw); }
    catch (eP) {
      return { ok: false, path: path, error: 'mcp config is corrupt (left in place)', servers: [] };
    }
    if (!Array.isArray(list)) {
      return { ok: false, path: path, error: 'mcp config must be a JSON array', servers: [] };
    }
    var servers = [];
    for (var i = 0; i < list.length; i++) {
      var s = list[i] || {};
      if (s.enabled === false) continue;
      var command = String(s.command || '');
      var url = (typeof s.url === 'string' && s.url) ? s.url : '';
      if (!command && !url) continue;
      var entry = { name: String(s.name || ('mcp' + (i + 1))), command: command };
      /* M3 (2026-10-29): a remote server is configured by URL. No transport
       * in the file means Streamable HTTP (the historical default); an
       * explicit "sse" selects the legacy HTTP+SSE transport. */
      if (url) {
        entry.url = url;
        entry.transport = (typeof s.transport === 'string' && s.transport) ? s.transport : 'http';
      }
      if (Array.isArray(s.args)) entry.args = s.args.map(String);
      if (s.env && typeof s.env === 'object') {
        var env = {};
        for (var k in s.env) {
          if (Object.prototype.hasOwnProperty.call(s.env, k)) {
            var v = s.env[k];
            if (v === null) {
              /* null removes an inherited allowlisted variable. */
              env[k] = null;
            } else if (v && typeof v === 'object' && typeof v.secret === 'string') {
              /* S6/R7.5: configs carry only the NAME; the value is resolved
               * at connect time by policy.secret() and never stored. */
              env[k] = '${secret:' + v.secret + '}';
            } else {
              env[k] = String(v);
            }
          }
        }
        entry.env = env;
      }
      if (typeof s.cwd === 'string' && s.cwd) entry.cwd = s.cwd;
      if (s.tools && typeof s.tools === 'object') {
        entry.tools = {
          allow: Array.isArray(s.tools.allow) ? s.tools.allow.map(String) : null,
          deny: Array.isArray(s.tools.deny) ? s.tools.deny.map(String) : null,
        };
      }
      servers.push(entry);
    }
    return { ok: true, path: path, servers: servers };
  };

  /* ── M1 (2026-10-23): paged MCP lists ─────────────────────────────
   * MCP list methods are cursor-based; the native client exposes one page
   * (`client.call`). Wrapping connect() gives every consumer (agent, chat,
   * plain scripts) the whole inventory without a native async state
   * machine. A repeated cursor or >32 pages stops, so a hostile server
   * cannot loop its caller forever. */
  (function () {
    if (!sofuu.mcp || typeof sofuu.mcp.connect !== 'function' || sofuu.mcp.__paged) return;

    /* Wrap sofuu.mcp.serve for In-Memory Direct and Network HTTP transports */
    if (typeof sofuu.mcp.serve === 'function' && !sofuu.mcp.__serveWrapped) {
      var realServe = sofuu.mcp.serve;
      sofuu.mcp.serve = function (opts) {
        opts = opts || {};
        var transport = (opts.transport && String(opts.transport).toLowerCase()) || 'stdio';
        var serverObj = realServe.call(this, opts);
        serverObj._name = String(opts.name || 'sofuu-mcp-server');
        serverObj._version = String(opts.version || '1.0.0');
        serverObj._transport = transport;
        serverObj._tools = {};
        serverObj._resources = {};
        serverObj._prompts = {};
        serverObj._middlewares = [];
        serverObj._isDirectServer = true;

        var realTool = serverObj.tool;
        serverObj.tool = function (name, schema, handler) {
          if (typeof schema === 'function' && handler === undefined) {
            handler = schema;
            schema = { type: 'object', properties: {} };
          }
          var desc = (schema && schema.description) || ('Tool ' + name);
          serverObj._tools[name] = {
            name: name,
            description: desc,
            schema: schema || {},
            handler: handler
          };
          var reg;
          try {
            reg = realTool.call(serverObj, name, schema || {}, handler);
          } catch (eTool) {
            /* non-fatal fallback if native C tool registration has format differences */
            reg = serverObj;
          }
          /* MC-066: a registration after start() is ANNOUNCED. The stdio
           * transport does this natively; the HTTP transport pushes it to the
           * open SSE streams through _notify. */
          if (serverObj._started && typeof serverObj._notify === 'function') {
            serverObj._notify('notifications/tools/list_changed');
          }
          return reg;
        };

        var realResource = serverObj.resource;
        serverObj.resource = function (uri, meta, handler) {
          serverObj._resources[uri] = {
            uri: uri,
            name: (meta && meta.name) || uri,
            mimeType: (meta && meta.mimeType) || 'text/plain',
            handler: handler
          };
          if (typeof realResource === 'function') {
            try { realResource.call(serverObj, uri, meta || {}, handler); }
            catch (eRes) { /* non-fatal fallback for native resource registration */ }
          }
          return serverObj;
        };

        var realPrompt = serverObj.prompt;
        serverObj.prompt = function (name, meta, handler) {
          serverObj._prompts[name] = {
            name: name,
            description: (meta && meta.description) || '',
            arguments: (meta && meta.arguments) || [],
            handler: handler
          };
          if (typeof realPrompt === 'function') {
            try { realPrompt.call(serverObj, name, meta || {}, handler); }
            catch (ePr) { /* non-fatal fallback for native prompt registration */ }
          }
          return serverObj;
        };

        serverObj.use = function (fn) {
          if (typeof fn === 'function') serverObj._middlewares.push(fn);
          return serverObj;
        };

        /* AGP-035: server-initiated requests over the native stdio transport.
         * The native server exposes _sendLine; responses arrive through
         * __onServerResponse. The HTTP transport defines its own request()
         * below (SSE-push based). Direct-server connect() installs its own. */
        if (transport !== 'http') {
          serverObj._srvPending = {};
          serverObj._srvReqSeq = 0;
          serverObj._srvReqTimeoutMs = (typeof opts.requestTimeoutMs === 'number' && opts.requestTimeoutMs > 0)
            ? opts.requestTimeoutMs : 30000;
          serverObj.__onServerResponse = function (idJson, resultJson, errorJson) {
            var idVal = idJson;
            try { idVal = JSON.parse(idJson); } catch (eId) { /* raw id */ }
            var key = String(idVal);
            var p = serverObj._srvPending[key];
            if (!p) return;
            delete serverObj._srvPending[key];
            if (p.timer) { try { clearTimeout(p.timer); } catch (eT) { /* already fired */ } }
            if (errorJson && errorJson !== 'null') {
              var err = null;
              try { err = JSON.parse(errorJson); } catch (eE) { err = { message: String(errorJson) }; }
              var re = makeError('E_MCP_SERVER_REQUEST', 'server request failed: ' + String((err && err.message) || err));
              if (err && typeof err.code === 'number') re.rpcCode = err.code;
              p.reject(re);
            } else {
              var out = null;
              try { out = JSON.parse(resultJson); } catch (eR) { out = resultJson; }
              p.resolve(out);
            }
          };
          serverObj.request = function (method, params) {
            return new Promise(function (resolve, reject) {
              if (!serverObj._started) {
                reject(makeError('E_MCP_NO_SESSION', 'mcp server is not started'));
                return;
              }
              if (typeof serverObj._sendLine !== 'function') {
                reject(makeError('E_MCP_NO_SESSION', 'this transport cannot initiate server requests'));
                return;
              }
              serverObj._srvReqSeq++;
              /* Numeric ids: the native MCP client parses server request ids
               * as int32 (RFC 8259 permits numbers; strings are dropped). */
              var id = 700000000 + serverObj._srvReqSeq;
              var timer = setTimeout(function () {
                if (serverObj._srvPending[id]) {
                  delete serverObj._srvPending[id];
                  reject(makeError('E_MCP_TIMEOUT', 'server request "' + String(method) + '" timed out'));
                }
              }, serverObj._srvReqTimeoutMs);
              serverObj._srvPending[id] = { timer: timer, resolve: resolve, reject: reject };
              try {
                var line = JSON.stringify({ jsonrpc: '2.0', id: id, method: String(method || ''), params: params || {} });
                if (serverObj._sendLine(line) === false) throw new Error('send failed');
              } catch (eSend) {
                delete serverObj._srvPending[id];
                clearTimeout(timer);
                reject(makeError('E_MCP_TRANSPORT', 'could not send server request: ' + String((eSend && eSend.message) || eSend)));
              }
            });
          };
          serverObj.requestSampling = function (params) { return serverObj.request('sampling/createMessage', params); };
          serverObj.requestElicitation = function (params) { return serverObj.request('elicitation/create', params); };
          serverObj.listRoots = function () { return serverObj.request('roots/list', {}); };
          var realStdioStart = serverObj.start;
          var realStdioStop = serverObj.stop;
          if (typeof realStdioStart === 'function') {
            serverObj.start = function (cb) {
              var r = realStdioStart.call(serverObj, cb);
              serverObj._started = true;
              return r;
            };
          }
          if (typeof realStdioStop === 'function') {
            serverObj.stop = function () {
              serverObj._started = false;
              return realStdioStop.call(serverObj);
            };
          }
        }

        if (transport === 'http') {
          var port = parseInt(opts.port || 8080, 10);
          var httpServer = null;
          /* MC-105 (AUDIT-2026-11-08): ONE mapped endpoint. It used to answer
           * tools/list on ANY path; every other path is now a 404. */
          var endpointPath = '/' + String(opts.path || '').replace(/^\/+/, '');
          if (endpointPath.length > 1) endpointPath = endpointPath.replace(/\/+$/, '');
          /* MC-063: initialize mints a session id; every other message must
           * carry a live one, or the answer is HTTP 400 (typed JSON-RPC
           * error). Before this, any request without the header got a 200. */
          var sessions = {};
          var sessionSeq = 0;
          var subscribers = [];

          function badRequest(res, id, message) {
            res.writeHead(400, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({
              jsonrpc: '2.0',
              id: (id === undefined ? null : id),
              error: { code: -32000, message: 'Bad Request: ' + message }
            }));
          }
          function sessionValid(sid) {
            return !!(sid && Object.prototype.hasOwnProperty.call(sessions, sid));
          }
          /* MC-066: server push over the GET SSE stream (streamable HTTP).
           * A registration after start() is announced to every open stream. */
          function writeSubscriber(sub, frame) {
            var res2 = sub && sub.res ? sub.res : sub;
            try {
              if (typeof res2.closed === 'function' && res2.closed()) return false;
              res2.write(frame);
              return true;
            } catch (eSub) { return false; }
          }
          function notifyListeners(method, params) {
            var frame = 'data: ' + JSON.stringify({
              jsonrpc: '2.0',
              method: method,
              params: (params === undefined ? null : params)
            }) + '\n\n';
            for (var i = subscribers.length - 1; i >= 0; i--) {
              if (!writeSubscriber(subscribers[i], frame)) subscribers.splice(i, 1);
            }
          }
          serverObj._notify = notifyListeners;

          /* AGP-035: server→client requests over the streamable HTTP/SSE
           * channel. A request is pushed on the session's SSE stream; the
           * client answers with a JSON-RPC response POSTed to the endpoint. */
          var srvReqSeq = 0;
          var srvPending = {};
          var srvReqTimeoutMs = (typeof opts.requestTimeoutMs === 'number' && opts.requestTimeoutMs > 0)
            ? opts.requestTimeoutMs : 30000;
          function sessionStreamPref(sidWanted) {
            var order = [];
            for (var i = subscribers.length - 1; i >= 0; i--) {
              var sub = subscribers[i];
              var s = sub && sub.sid ? sub.sid : '';
              if (sidWanted && s !== sidWanted) continue;
              if (s && Object.prototype.hasOwnProperty.call(sessions, s)) order.push(sub);
            }
            if (sidWanted && !order.length) return null;
            return order.length ? order[0] : null;
          }
          function sessionCaps(sid) {
            var rec = (sid && sessions[sid]) || null;
            return (rec && rec.caps && typeof rec.caps === 'object') ? rec.caps : {};
          }
          serverObj.request = function (method, params) {
            return new Promise(function (resolve, reject) {
              if (!serverObj._started) {
                reject(makeError('E_MCP_NO_SESSION', 'mcp server is not started'));
                return;
              }
              var m = String(method || '');
              var need = m === 'sampling/createMessage' ? 'sampling'
                : m === 'elicitation/create' ? 'elicitation'
                : m === 'roots/list' ? 'roots' : null;
              if (!need) {
                var me = makeError('E_MCP_METHOD_NOT_SUPPORTED', 'server request method not supported: ' + m);
                me.code = -32601;
                reject(me);
                return;
              }
              /* Target the most recent client session that still has an
               * open event stream. Capabilities are checked strictly for
               * THAT session: an unadvertised capability gets -32601, never
               * a silent fall-through to some other connected client. */
              var latestSub = sessionStreamPref('');
              if (!latestSub) {
                reject(makeError('E_MCP_NO_SESSION', 'no connected client session has an open event stream'));
                return;
              }
              var chosenSid = latestSub && latestSub.sid ? latestSub.sid : '';
              var chosenSub = latestSub;
              if (!chosenSid || !sessionCaps(chosenSid)[need]) {
                var ce = makeError('E_MCP_METHOD_NOT_SUPPORTED',
                  'client did not advertise the "' + need + '" capability');
                ce.code = -32601;
                reject(ce);
                return;
              }
              srvReqSeq++;
              var id = 800000000 + srvReqSeq;
              var frame = 'data: ' + JSON.stringify({
                jsonrpc: '2.0', id: id, method: m, params: params || {}
              }) + '\n\n';
              srvPending[String(id)] = {
                timer: setTimeout(function () {
                  if (srvPending[String(id)]) {
                    delete srvPending[String(id)];
                    reject(makeError('E_MCP_TIMEOUT', 'server request "' + m + '" timed out after ' + srvReqTimeoutMs + ' ms'));
                  }
                }, srvReqTimeoutMs),
                resolve: resolve,
                reject: reject,
              };
              if (!writeSubscriber(chosenSub, frame)) {
                clearTimeout(srvPending[String(id)].timer);
                delete srvPending[String(id)];
                reject(makeError('E_MCP_NO_SESSION', 'the client event stream closed before the request was sent'));
              }
            });
          };
          serverObj.requestSampling = function (params) { return serverObj.request('sampling/createMessage', params); };
          serverObj.requestElicitation = function (params) { return serverObj.request('elicitation/create', params); };
          serverObj.listRoots = function () { return serverObj.request('roots/list', {}); };

          /* One JSON-RPC message -> { body, session }. body === null means
           * "no response element" (a notification). */
          async function dispatch(msg) {
            var id = msg.id;
            var method = msg.method;
            /* AGP-035: a JSON-RPC response from the client settles a pending
             * server→client request; no reply element is produced. */
            if (method === undefined && id !== undefined && (msg.result !== undefined || msg.error !== undefined)) {
              var pk = String(id);
              var pend = srvPending[pk];
              if (pend) {
                delete srvPending[pk];
                if (pend.timer) { try { clearTimeout(pend.timer); } catch (ePT) { /* already fired */ } }
                if (msg.error) pend.reject(new Error(String((msg.error && msg.error.message) || ('MCP error ' + (msg.error && msg.error.code)))));
                else pend.resolve(msg.result === undefined ? null : msg.result);
              }
              return { body: null };
            }
            if (method === 'initialize') {
              sessionSeq++;
              var newSid = 'sofuu-sess-' + sessionSeq;
              sessions[newSid] = {
                caps: (msg.params && msg.params.capabilities && typeof msg.params.capabilities === 'object')
                  ? msg.params.capabilities : {},
              };
              return {
                session: newSid,
                body: {
                  jsonrpc: '2.0',
                  id: id,
                  result: {
                    protocolVersion: '2025-06-18',
                    capabilities: { tools: { listChanged: true }, resources: {}, prompts: {} },
                    serverInfo: { name: serverObj._name, version: serverObj._version }
                  }
                }
              };
            }
            if (typeof method === 'string' && method.indexOf('notifications/') === 0) {
              return { body: null };
            }
            if (method === 'ping') {
              return { body: { jsonrpc: '2.0', id: id, result: {} } };
            }
            if (method === 'tools/list') {
              var toolList = [];
              for (var tk in serverObj._tools) {
                var t = serverObj._tools[tk];
                toolList.push({
                  name: t.name,
                  description: t.description,
                  inputSchema: (t.schema && (t.schema.schema || t.schema.parameters || t.schema)) || { type: 'object', properties: {} }
                });
              }
              return { body: { jsonrpc: '2.0', id: id, result: { tools: toolList } } };
            }
            if (method === 'resources/list') {
              var resList = [];
              for (var rk in serverObj._resources) {
                var r = serverObj._resources[rk];
                resList.push({ uri: r.uri, name: r.name, mimeType: r.mimeType });
              }
              return { body: { jsonrpc: '2.0', id: id, result: { resources: resList } } };
            }
            if (method === 'prompts/list') {
              var prList = [];
              for (var pk in serverObj._prompts) {
                var p = serverObj._prompts[pk];
                prList.push({ name: p.name, description: p.description, arguments: p.arguments });
              }
              return { body: { jsonrpc: '2.0', id: id, result: { prompts: prList } } };
            }
            if (method === 'tools/call') {
              var tName = msg.params && msg.params.name;
              var tEntry = serverObj._tools && serverObj._tools[tName];
              if (!tEntry) {
                return { body: { jsonrpc: '2.0', id: id, error: { code: -32601, message: 'Tool not found: ' + tName } } };
              }
              var tArgs = (msg.params && msg.params.arguments) || {};
              var tViolation = mcpArgsViolation(tEntry, tArgs);
              if (tViolation) {
                return { body: { jsonrpc: '2.0', id: id, error: {
                  code: -32602,
                  message: 'Invalid params: ' + tViolation.path + ' ' + tViolation.reason,
                  data: { field: tViolation.path, reason: tViolation.reason }
                } } };
              }
              try {
                var mws = serverObj._middlewares || [];
                var mIdx = 0;
                var callCtx = { toolName: tName, args: tArgs, params: msg.params, server: serverObj, result: null };
                async function execPipeline() {
                  if (mIdx < mws.length) {
                    var m = mws[mIdx++];
                    await m(callCtx, execPipeline);
                  } else {
                    callCtx.result = await tEntry.handler(callCtx.args);
                  }
                }
                await execPipeline();
                var callOut = callCtx.result;
                var formatted = (callOut && typeof callOut === 'object' && Array.isArray(callOut.content))
                  ? callOut
                  : { content: [{ type: 'text', text: typeof callOut === 'string' ? callOut : JSON.stringify(callOut) }] };
                return { body: { jsonrpc: '2.0', id: id, result: formatted } };
              } catch (eExec) {
                return {
                  body: {
                    jsonrpc: '2.0',
                    id: id,
                    result: { content: [{ type: 'text', text: String((eExec && eExec.message) || eExec) }], isError: true }
                  }
                };
              }
            }
            return { body: { jsonrpc: '2.0', id: id, error: { code: -32601, message: 'Method not found: ' + method } } };
          }

          serverObj.start = function (cb) {
            if (!sofuu.http || typeof sofuu.http.createServer !== 'function') {
              throw makeError('E_MCP_HTTP_SERVER_UNAVAILABLE', 'sofuu.http.createServer is required for transport: "http"');
            }
            httpServer = sofuu.http.createServer(async function (req, res) {
              var headers = req.headers || {};
              var expectedToken = '';
              if (opts.auth && opts.auth.type === 'bearer') {
                if (opts.auth.token) expectedToken = String(opts.auth.token);
                else if (opts.auth.secretEnv) expectedToken = String(envOf()[opts.auth.secretEnv] || '');
              }
              if (expectedToken) {
                var authHeader = String(headers['authorization'] || headers['Authorization'] || '');
                var prefix = 'Bearer ';
                if (!authHeader.startsWith(prefix) || authHeader.slice(prefix.length).trim() !== expectedToken) {
                  res.writeHead(401, { 'Content-Type': 'application/json' });
                  res.end(JSON.stringify({
                    jsonrpc: '2.0',
                    id: null,
                    error: { code: -32000, message: 'Unauthorized: invalid or missing bearer token' }
                  }));
                  return;
                }
              }
              var rawPath = String(req.url || '/');
              var qMark = rawPath.indexOf('?');
              if (qMark >= 0) rawPath = rawPath.slice(0, qMark);
              if (rawPath !== endpointPath) {
                res.writeHead(404, { 'Content-Type': 'application/json' });
                res.end(JSON.stringify({
                  jsonrpc: '2.0',
                  id: null,
                  error: { code: -32601, message: 'Not Found: ' + rawPath }
                }));
                return;
              }
              var sid = String(headers['mcp-session-id'] || '');
              if (req.method === 'GET') {
                if (!sessionValid(sid)) { badRequest(res, null, 'missing or invalid Mcp-Session-Id'); return; }
                res.writeHead(200, {
                  'Content-Type': 'text/event-stream',
                  'Cache-Control': 'no-cache'
                });
                res.write(': connected\n\n');
                subscribers.push({ res: res, sid: sid });
                return;
              }
              if (req.method === 'DELETE') {
                if (!sessionValid(sid)) { badRequest(res, null, 'missing or invalid Mcp-Session-Id'); return; }
                delete sessions[sid];
                res.writeHead(200);
                res.end();
                return;
              }
              if (req.method !== 'POST') {
                res.writeHead(405, { 'Content-Type': 'application/json' });
                res.end(JSON.stringify({ error: 'Method Not Allowed' }));
                return;
              }
              var msg = {};
              try { msg = JSON.parse(req.body || '{}'); } catch (eJson) {
                res.writeHead(400, { 'Content-Type': 'application/json' });
                res.end(JSON.stringify({ jsonrpc: '2.0', id: null, error: { code: -32700, message: 'Parse error' } }));
                return;
              }
              /* MC-062: a JSON-RPC 2.0 batch is answered with a batch array;
               * notification elements produce no element at all. */
              var batch = Array.isArray(msg);
              var msgs = batch ? msg : [msg];
              var initOnly = !batch && msg && typeof msg === 'object' && msg.method === 'initialize';
              if (!initOnly && !sessionValid(sid)) {
                badRequest(res, (batch ? null : (msg && msg.id)), 'missing or invalid Mcp-Session-Id');
                return;
              }
              var replies = [];
              var issued = '';
              for (var i = 0; i < msgs.length; i++) {
                var one = msgs[i];
                if (!one || typeof one !== 'object' || Array.isArray(one)) {
                  if (batch) {
                    replies.push({ jsonrpc: '2.0', id: null, error: { code: -32600, message: 'Invalid Request: batch element is not an object' } });
                  }
                  continue;
                }
                var out = await dispatch(one);
                if (out && out.session) issued = out.session;
                if (out && out.body !== null && out.body !== undefined) replies.push(out.body);
              }
              if (batch) {
                if (!replies.length) { res.writeHead(202); res.end(); return; }
                var batchHeaders = { 'Content-Type': 'application/json' };
                if (issued) batchHeaders['Mcp-Session-Id'] = issued;
                res.writeHead(200, batchHeaders);
                res.end(JSON.stringify(replies));
                return;
              }
              if (!replies.length) { res.writeHead(202); res.end(); return; }
              var oneHeaders = { 'Content-Type': 'application/json' };
              if (issued) oneHeaders['Mcp-Session-Id'] = issued;
              res.writeHead(200, oneHeaders);
              res.end(JSON.stringify(replies[0]));
            });

            httpServer.listen(port, function () {
              serverObj._started = true;
              if (typeof cb === 'function') cb();
            });
            return serverObj;
          };

          serverObj.stop = function () {
            serverObj._started = false;
            for (var si = 0; si < subscribers.length; si++) {
              var subEnd = subscribers[si] && subscribers[si].res ? subscribers[si].res : subscribers[si];
              try { subEnd.end(); } catch (eSubEnd) { /* subscriber already gone */ }
            }
            subscribers.length = 0;
            sessions = {};
            if (httpServer) {
              if (typeof httpServer.close === 'function') {
                try { httpServer.close(); } catch (eCl) { /* http server close clean up */ }
              } else if (typeof httpServer.unref === 'function') {
                try { httpServer.unref(); } catch (eUn) { /* http server unref clean up */ }
              }
            }
            httpServer = null;
          };
        }

        return serverObj;
      };
      sofuu.mcp.__serveWrapped = true;
    }

    /* The schema a registered MCP tool was declared with.
     * `server.tool(name, {description, schema}, handler)` stores that opts
     * object, so the schema itself is opts.schema; a tool registered without
     * one accepts any arguments, which is the stdio server's documented
     * permissive behaviour. */
    function mcpToolSchema(entry) {
      if (!entry) return null;
      var s = entry.schema;
      if (!s || typeof s !== 'object') return null;
      if (s.schema && typeof s.schema === 'object') return s.schema;
      if (s.parameters && typeof s.parameters === 'object') return s.parameters;
      return s;
    }
    /* The stdio server (rt/mcp.rs) validates the arguments against the
     * registered schema BEFORE the handler runs, so the same registered
     * tool must not behave differently over the HTTP or the in-process
     * transport. */
    function mcpArgsViolation(entry, args) {
      var schema = mcpToolSchema(entry);
      if (!schema) return null;
      var bad = schemaWalk(args || {}, schema, '$');
      if (!bad) return null;
      return { path: bad.path || '$', reason: bad.error || 'invalid arguments' };
    }

    /* AGP-035: the capability groups a client is willing to serve. Kept in
     * one place so the initialize reply, the direct transport and the native
     * handshake cannot disagree about what was promised. */
    function mcpCapsOf(cfg) {
      var c = (cfg && typeof cfg.capabilities === 'object') ? cfg.capabilities : {};
      var caps = {};
      if (c.sampling) caps.sampling = {};
      if (c.elicitation) caps.elicitation = {};
      if (c.roots !== false) caps.roots = { listChanged: false };
      /* Not a wire capability: tells the transport that the host's JS
       * handler (not the native policy answer) owns roots/list. */
      caps.rootsHandler = !!c.rootsHandler;
      return caps;
    }

    /* AGP-035: wire capabilities a client advertises on HTTP/SSE. Sampling
     * and elicitation are promised only when the caller supplied the
     * corresponding capability flag (the handler may be installed right
     * after connect, before the first call); roots default on. */
    function mcpWireCaps(cfg) {
      var c = (cfg && typeof cfg.capabilities === 'object') ? cfg.capabilities : {};
      var caps = {};
      if (c.sampling) caps.sampling = {};
      if (c.elicitation) caps.elicitation = {};
      if (c.roots !== false) caps.roots = { listChanged: false };
      return caps;
    }
    /* AGP-035 shared server→client request kit used by the HTTP and SSE
     * transports: capability-gated dispatch, per-request deadlines, and
     * respond()/respondError() replies mirrored to the transport. */
    function mcpMakeServerRequestKit(cfg, postReply) {
      var c = (cfg && typeof cfg.capabilities === 'object') ? cfg.capabilities : {};
      var advertised = {
        sampling: !!c.sampling,
        elicitation: !!c.elicitation,
        roots: c.roots !== false,
      };
      var handlerFn = null;
      var pending = {};
      var timeoutMs = (cfg && typeof cfg.serverRequestTimeoutMs === 'number' && cfg.serverRequestTimeoutMs > 0)
        ? cfg.serverRequestTimeoutMs : 30000;
      function sendReply(id, result, error) {
        var key = String(id);
        var p = pending[key];
        if (p && p.timer) { try { clearTimeout(p.timer); } catch (eT) { /* already fired */ } }
        delete pending[key];
        var reply = { jsonrpc: '2.0', id: id };
        if (error) reply.error = error;
        else reply.result = result === undefined ? null : result;
        try {
          var pr = postReply(reply);
          if (pr && typeof pr.catch === 'function') pr.catch(function () {});
        } catch (eR) { /* the transport is gone; nothing to reply to */ }
      }
      function respond(id, result) {
        var val = result;
        if (typeof result === 'string') {
          try { val = JSON.parse(result); } catch (eJson) { val = result; }
        }
        sendReply(id, val, null);
        return true;
      }
      function respondError(id, code, message) {
        sendReply(id, null, {
          code: (typeof code === 'number' ? code : -32603),
          message: String(message || 'error'),
        });
        return true;
      }
      function handleServerRequest(msg) {
        var id = msg.id;
        var method = String(msg.method || '');
        if (method === 'ping') { sendReply(id, {}, null); return; }
        var need = method === 'sampling/createMessage' ? 'sampling'
          : method === 'elicitation/create' ? 'elicitation'
          : method === 'roots/list' ? 'roots' : null;
        if (!need || !advertised[need]) {
          sendReply(id, null, { code: -32601, message: 'Method not found: ' + method });
          return;
        }
        if (typeof handlerFn === 'function') {
          var key = String(id);
          pending[key] = { timer: setTimeout(function () {
            if (pending[key]) sendReply(id, null, { code: -32001, message: 'client request handler timed out' });
          }, timeoutMs) };
          try {
            handlerFn(id, method, JSON.stringify(msg.params === undefined ? null : msg.params));
          } catch (eH) {
            sendReply(id, null, { code: -32603, message: String((eH && eH.message) || eH) });
          }
          return;
        }
        if (method === 'roots/list') {
          var roots = [];
          try {
            var pol = JSON.parse(sofuu.policy.get());
            if (pol && pol.fs && Array.isArray(pol.fs.roots)) roots = pol.fs.roots;
          } catch (eR) { /* unreadable policy: empty roots is the safe answer */ }
          sendReply(id, { roots: roots.map(function (p) { return { uri: 'file://' + p }; }) }, null);
          return;
        }
        sendReply(id, null, { code: -32601, message: 'Method not found: ' + method });
      }
      return {
        handleServerRequest: handleServerRequest,
        respond: respond,
        respondError: respondError,
        setHandler: function (fn) { handlerFn = (typeof fn === 'function') ? fn : null; },
      };
    }

    /* In-Memory Direct MCP Transport client constructor */
    var connectDirect = function (srv, cfg) {
      if (!srv) return Promise.reject(new Error('mcp.connect: target server is required for direct transport'));
      var disconnected = false;
      var clientCaps = mcpCapsOf(cfg);
      var serverRequestFn = null;
      var requestSeq = 0;
      var pendingServer = {};

      /* MC-008 (AUDIT-2026-11-08): the direct transport speaks the same
       * notification surface as the pipe transports. `client.onNotification(
       * method, handler)` registers a per-method handler; the older
       * `client.onNotification = fn` assignment still installs one catch-all,
       * delivered as (method, paramsJson) — the native hook's shape. */
      var noteByMethod = {};
      var noteLegacy = null;

      /* Handlers get (method, paramsJson) on EVERY transport: the native stdio
       * hook hands the callback a JSON string, so the direct transport does
       * the same instead of inventing a second shape. */
      function directDeliver(method, params) {
        var m = String(method);
        var json = (params === undefined || params === null) ? null : JSON.stringify(params);
        var bucket = noteByMethod[m];
        if (bucket) {
          for (var i = 0; i < bucket.length; i++) {
            try { bucket[i](m, json); } catch (eH) { /* one bad handler must not starve the rest. */ }
          }
        }
        var wild = noteByMethod['*'];
        if (wild) {
          for (var j = 0; j < wild.length; j++) {
            try { wild[j](m, json); } catch (eW) { /* same rule for the catch-all bucket. */ }
          }
        }
        if (noteLegacy) {
          try { noteLegacy(m, json); } catch (eL) { /* host hook: a throw must not stop delivery. */ }
        }
      }

      function directNoteApi(method, handler) {
        if (typeof handler === 'function') {
          var key = String(method);
          var bucket = noteByMethod[key] || (noteByMethod[key] = []);
          bucket.push(handler);
          return function off() {
            var at = bucket.indexOf(handler);
            if (at >= 0) bucket.splice(at, 1);
          };
        }
        if (typeof method === 'function' && handler === undefined) {
          noteLegacy = method;
          return function off() { if (noteLegacy === method) noteLegacy = null; };
        }
        /* A callback installed by assignment can still be invoked the old
         * way: client.onNotification(method, paramsJson). */
        if (noteLegacy) return noteLegacy(String(method), handler);
        throw new TypeError('onNotification(method, handler) needs a handler function');
      }

      /* An in-process server pushes through `_notify` (the name the HTTP
       * transport's broadcaster already uses), so a direct client installs —
       * or chains onto — one and sees exactly what its server emits. */
      function attachNotifications() {
        var subs = srv._directNotifySubs || (srv._directNotifySubs = []);
        if (subs.indexOf(directDeliver) < 0) subs.push(directDeliver);
        if (srv._directNotifyChained) return;
        var prev = (typeof srv._notify === 'function') ? srv._notify : null;
        srv._directNotifyChained = true;
        srv._notify = function (method, params) {
          if (prev) {
            try { prev.call(this, method, params); } catch (ePrev) { /* the other broadcaster reports its own failures. */ }
          }
          var list = srv._directNotifySubs || [];
          for (var i = 0; i < list.length; i++) {
            try { list[i](method, params); } catch (eSub) { /* one client's handler failure stays local. */ }
          }
        };
        /* A direct server had no broadcaster before this; `notify` is the
         * public name for the one now installed. */
        if (typeof srv.notify !== 'function') srv.notify = srv._notify;
      }
      attachNotifications();

      function detachNotifications() {
        var subs = srv._directNotifySubs || [];
        var at = subs.indexOf(directDeliver);
        if (at >= 0) subs.splice(at, 1);
      }

      /* AGP-035: the SERVER side of the direct transport. `srv.request()`
       * is the one entry point; it refuses before the handler runs when this
       * client never advertised the capability, which is the same rule the
       * native handshake enforces. */
      function directCanServe(method) {
        if (method === 'sampling/createMessage') return !!clientCaps.sampling;
        if (method === 'elicitation/create') return !!clientCaps.elicitation;
        if (method === 'roots/list') return !!clientCaps.rootsHandler;
        return false;
      }
      function directServerRequest(method, params) {
        return new Promise(function (resolve, reject) {
          if (!directCanServe(method)) {
            reject(makeError('E_MCP_CAPABILITY',
              "the connected client did not advertise '" + method + "'"));
            return;
          }
          if (typeof serverRequestFn !== 'function') {
            reject(makeError('E_MCP_CAPABILITY',
              "no onServerRequest handler is installed for '" + method + "'"));
            return;
          }
          var id = ++requestSeq;
          var timer = setTimeout(function () {
            delete pendingServer[id];
            reject(makeError('E_TIMEOUT', 'MCP server request timed out: ' + method));
          }, 30000);
          pendingServer[id] = { resolve: resolve, reject: reject, timer: timer, method: method };
          try {
            var ret = serverRequestFn(id, method, (params === undefined) ? 'null' : JSON.stringify(params));
            if (ret && typeof ret.then === 'function') {
              ret.catch(function (e) {
                var p = pendingServer[id];
                if (!p) return;
                clearTimeout(p.timer);
                delete pendingServer[id];
                p.reject(e || makeError('E_MCP_PROTOCOL_ERROR', 'MCP handler rejected'));
              });
            }
          } catch (e) {
            clearTimeout(timer);
            delete pendingServer[id];
            reject(e);
          }
        });
      }

      var rawClient = {
        transport: 'direct',
        state: 'CONNECTED',
        url: undefined,
        pid: function () { return (typeof process !== 'undefined' && process.pid) || 0; },
        protocolVersion: function () { return '2025-06-18'; },
        endpoint: function () { return 'in-process://' + ((srv && srv._name) || 'mcp'); },
        sessionId: function () { return 'direct-sess-1'; },
        /* Callable registry, and an assignment still means "catch-all". */
        get onNotification() { return directNoteApi; },
        set onNotification(fn) { noteLegacy = (typeof fn === 'function') ? fn : null; },
        get onServerRequest() { return serverRequestFn; },
        set onServerRequest(fn) { serverRequestFn = (typeof fn === 'function') ? fn : null; },
        capabilities: function () { return clientCaps; },
        respond: function (id, result) {
          var p = pendingServer[id];
          if (!p) return false;
          clearTimeout(p.timer);
          delete pendingServer[id];
          p.resolve(result);
          return true;
        },
        respondError: function (id, code, message) {
          var p = pendingServer[id];
          if (!p) return false;
          clearTimeout(p.timer);
          delete pendingServer[id];
          var err = makeError('E_MCP_SERVER_REQUEST',
            "the client refused '" + p.method + "': " + String(message || code || 'error'));
          err.rpcCode = (typeof code === 'number') ? code : -32603;
          p.reject(err);
          return true;
        },
        /* Server-facing request entry (used by srv.request below). */
        _requestFromServer: directServerRequest,
        disconnect: function () {
          if (disconnected) return;
          disconnected = true;
          detachNotifications();
          var list = srv._directClients || [];
          var at = list.indexOf(rawClient);
          if (at >= 0) list.splice(at, 1);
          Object.keys(pendingServer).forEach(function (k) {
            var p = pendingServer[k];
            if (!p) return;
            clearTimeout(p.timer);
            delete pendingServer[k];
            p.reject(makeError('E_MCP_DISCONNECTED', 'MCP client is disconnected'));
          });
        },
        listTools: async function () {
          if (disconnected) throw makeError('E_MCP_DISCONNECTED', 'MCP client is disconnected');
          var tools = [];
          if (srv && srv._tools) {
            for (var k in srv._tools) {
              var t = srv._tools[k];
              tools.push({
                name: t.name,
                description: t.description || ('Direct tool ' + t.name),
                inputSchema: (t.schema && (t.schema.schema || t.schema.parameters || t.schema)) || { type: 'object', properties: {} }
              });
            }
          }
          return { tools: tools };
        },
        listResources: async function () {
          if (disconnected) throw makeError('E_MCP_DISCONNECTED', 'MCP client is disconnected');
          var res = [];
          if (srv && srv._resources) {
            for (var rk in srv._resources) {
              var r = srv._resources[rk];
              res.push({ uri: r.uri, name: r.name, mimeType: r.mimeType });
            }
          }
          return { resources: res };
        },
        call: async function (method, params) {
          if (disconnected) {
            var discErr = new Error('MCP client is disconnected');
            discErr.code = 'E_MCP_DISCONNECTED';
            throw discErr;
          }
          params = params || {};
          /* MC-034/MC-067 (AUDIT-2026-11-08): `client.call(name, args)` is a
           * TOOL call — the same bare-name routing the stdio and HTTP clients
           * already do. Slash-free protocol methods keep their names. */
          var m = String(method);
          var p = params;
          if (m.indexOf('/') < 0 && m !== 'ping' && m !== 'initialize') {
            p = { name: m, arguments: params };
            m = 'tools/call';
          }
          if (m === 'initialize') {
            return {
              protocolVersion: '2025-06-18',
              capabilities: { tools: { listChanged: true }, resources: {}, prompts: {} },
              serverInfo: { name: (srv && srv._name) || 'sofuu-direct', version: (srv && srv._version) || '1.0.0' }
            };
          }
          if (m === 'notifications/initialized' || m === 'ping') {
            return {};
          }
          if (m === 'tools/list') {
            return rawClient.listTools();
          }
          if (m === 'resources/list') {
            return rawClient.listResources();
          }
          if (m === 'prompts/list') {
            var prs = [];
            if (srv && srv._prompts) {
              for (var pk in srv._prompts) {
                var p = srv._prompts[pk];
                prs.push({ name: p.name, description: p.description, arguments: p.arguments });
              }
            }
            return { prompts: prs };
          }
          /* MC-020/MC-021 (AUDIT-2026-11-08): the direct transport answers the
           * two READS, not just the lists. Result shapes mirror the native
           * stdio server (rt/mcp.rs): a resource handler's string becomes
           * {contents:[{uri, mimeType, text}]}, a prompt handler's string
           * becomes one user message. */
          if (m === 'resources/read') {
            var readUri = String((p && p.uri) || '');
            var resEntry = srv && srv._resources && srv._resources[readUri];
            if (!resEntry) {
              var noRes = new Error("Resource not found: '" + readUri + "'");
              noRes.code = -32602;
              throw noRes;
            }
            var resRead = (typeof resEntry.handler === 'function') ? await resEntry.handler(readUri) : '';
            if (resRead && typeof resRead === 'object' && Array.isArray(resRead.contents)) return resRead;
            if (Array.isArray(resRead)) return { contents: resRead };
            var resText = typeof resRead === 'string' ? resRead : JSON.stringify(resRead);
            return {
              contents: [{ uri: readUri, mimeType: resEntry.mimeType || 'text/plain', text: resText }]
            };
          }
          if (m === 'prompts/get') {
            var promptName = String((p && p.name) || '');
            var promptEntry = srv && srv._prompts && srv._prompts[promptName];
            if (!promptEntry) {
              var noPrompt = new Error("Prompt not found: '" + promptName + "'");
              noPrompt.code = -32602;
              throw noPrompt;
            }
            var promptArgs = (p && p.arguments && typeof p.arguments === 'object') ? p.arguments : {};
            var promptOut = (typeof promptEntry.handler === 'function') ? await promptEntry.handler(promptArgs) : {};
            if (promptOut && typeof promptOut === 'object' && Array.isArray(promptOut.messages)) {
              return {
                description: (promptOut.description === undefined) ? (promptEntry.description || '') : promptOut.description,
                messages: promptOut.messages
              };
            }
            var promptText = typeof promptOut === 'string' ? promptOut : JSON.stringify(promptOut);
            return {
              description: promptEntry.description || '',
              messages: [{ role: 'user', content: { type: 'text', text: promptText } }]
            };
          }
          if (m === 'tools/call') {
            var toolName = p.name;
            var t = srv && srv._tools && srv._tools[toolName];
            if (!t) {
              var notFound = new Error("Tool not found: '" + toolName + "'");
              notFound.code = -32601;
              throw notFound;
            }
            var directViolation = mcpArgsViolation(t, p.arguments || {});
            if (directViolation) {
              var badArgs = new Error("Invalid params: " + directViolation.path + ' ' + directViolation.reason);
              badArgs.code = -32602;
              badArgs.data = { field: directViolation.path, reason: directViolation.reason };
              throw badArgs;
            }

            var srvMws = (srv && srv._middlewares) || [];
            var sIdx = 0;
            var srvCtx = {
              toolName: toolName,
              args: p.arguments || {},
              params: p,
              server: srv,
              result: null
            };

            async function srvNext() {
              if (sIdx < srvMws.length) {
                var mw = srvMws[sIdx++];
                await mw(srvCtx, srvNext);
              } else {
                srvCtx.result = await t.handler(srvCtx.args);
              }
            }

            await srvNext();
            var out = srvCtx.result;
            if (out && typeof out === 'object' && Array.isArray(out.content)) {
              return out;
            }
            var textOut = typeof out === 'string' ? out : JSON.stringify(out);
            return {
              content: [
                { type: 'text', text: textOut }
              ]
            };
          }

          throw makeError('E_MCP_METHOD_NOT_SUPPORTED', "Method not supported on direct transport: '" + m + "'");
        }
      };

      var clients = srv._directClients || (srv._directClients = []);
      if (clients.indexOf(rawClient) < 0) clients.push(rawClient);
      if (!srv._directRequestInstalled) {
        srv._directRequestInstalled = true;
        /* One request dispatcher for the whole in-process server. It picks a
         * client that advertised the capability; with none, the refusal is
         * typed and happens BEFORE any handler runs. */
        srv.request = function (method, params) {
          var list = (srv._directClients || []).slice();
          for (var i = 0; i < list.length; i++) {
            var cl = list[i];
            var caps = (typeof cl.capabilities === 'function') ? (cl.capabilities() || {}) : {};
            var ok = (method === 'sampling/createMessage') ? !!caps.sampling
              : (method === 'elicitation/create') ? !!caps.elicitation
              : (method === 'roots/list') ? !!caps.rootsHandler
              : false;
            if (ok) return cl._requestFromServer(method, params);
          }
          return Promise.reject(makeError('E_MCP_CAPABILITY',
            "no connected client advertised '" + method + "'"));
        };
        srv.requestSampling = function (params) { return srv.request('sampling/createMessage', params); };
        srv.requestElicitation = function (params) { return srv.request('elicitation/create', params); };
        srv.listRoots = function () { return srv.request('roots/list', {}); };
      }
      return Promise.resolve(rawClient);
    };

    var realConnect = sofuu.mcp.connect;
    function all(client, method, key) {
      var out = [];
      var cursor = null;
      var pages = 0;
      function step() {
        var params = cursor ? { cursor: cursor } : {};
        return Promise.resolve(client.call(method, params)).then(function (res) {
          var arr = (res && res[key]) || [];
          for (var i = 0; i < arr.length; i++) out.push(arr[i]);
          var next = res && res.nextCursor;
          pages++;
          if (next && next !== cursor && pages < 32) {
            cursor = next;
            return step();
          }
          var r = {};
          r[key] = out;
          return r;
        });
      }
      return step();
    }
    /* S6/R7.5: "${secret:NAME}" env values are resolved HERE, at connect
     * time, through policy.secret(). Configs and loadConfig() only ever see
     * the name; an unresolved name is a hard error (never spawn with the
     * literal sentinel). */
    function resolveSecretEnv(env) {
      if (!env || typeof env !== 'object') return env;
      var out = {};
      for (var k in env) {
        if (!Object.prototype.hasOwnProperty.call(env, k)) continue;
        var v = env[k];
        if (v === null) { out[k] = null; continue; }
        var m = (typeof v === 'string') ? /^\$\{secret:([A-Za-z0-9_.-]+)\}$/.exec(v) : null;
        if (!m) { out[k] = String(v); continue; }
        if (!sofuu.policy || typeof sofuu.policy.secret !== 'function') {
          throw makeError('E_MCP_SECRET_UNAVAILABLE', 'mcp.connect: env ' + k + ' needs a secret but sofuu.policy.secret is unavailable');
        }
        out[k] = sofuu.policy.secret(m[1]);
      }
      return out;
    }
    /* S5/M1: the policy's default MCP call deadline. Applied only when the
     * caller passed no timeout, so an explicit {timeoutMs} always wins. */
    function policyCallTimeout() {
      try {
        if (!sofuu.policy || typeof sofuu.policy.get !== 'function') return 0;
        var p = JSON.parse(sofuu.policy.get());
        var ms = p && p.mcp && p.mcp.callTimeoutMs;
        if (typeof ms === 'number' && ms > 0) return Math.min(600000, Math.max(50, ms));
      } catch (e) { /* no per-server timeout configured: the default ceiling stands. */ }
      return 0;
    }
    /* ── M2 (2026-10-23): Streamable HTTP transport (JS) ─────────────
     * One POST per JSON-RPC message; a response may be JSON or an SSE
     * stream carrying the reply (and any interleaved server traffic).
     * `Mcp-Session-Id` is echoed after initialize and DELETEd on
     * disconnect. Legacy HTTP+SSE is an explicit typed refusal for now
     * (the risk register's "ship Streamable HTTP first" call). */
    function httpHostOf(url) {
      var h = String(url || '').replace(/^[a-z][a-z0-9+.-]*:\/\//i, '');
      var slash = h.indexOf('/'); if (slash >= 0) h = h.slice(0, slash);
      var q = h.indexOf('?'); if (q >= 0) h = h.slice(0, q);
      var at = h.lastIndexOf('@'); if (at >= 0) h = h.slice(at + 1);
      if (h.charAt(0) === '[') { var rb = h.indexOf(']'); if (rb > 0) return h.slice(1, rb); }
      var colon = h.lastIndexOf(':'); if (colon > 0) h = h.slice(0, colon);
      return h;
    }
    /* M3 (2026-10-29): legacy HTTP+SSE helpers. The `endpoint` event carries
     * a URI that is usually relative to the stream URL, and stream chunks are
     * arbitrary byte splits, so a multi-byte UTF-8 glyph can straddle two of
     * them. Both are transport details, not policy. */
    function sseResolveRef(base, ref) {
      if (/^[a-z][a-z0-9+.-]*:\/\//i.test(ref)) return ref;
      var m = /^([a-z][a-z0-9+.-]*:\/\/[^\/?#]*)/i.exec(String(base));
      var origin = m ? m[1] : String(base);
      if (ref.charAt(0) === '/') return origin + ref;
      var path = String(base).split('#')[0].split('?')[0];
      var slash = path.lastIndexOf('/');
      return (slash >= 0 ? path.slice(0, slash + 1) : origin + '/') + ref;
    }
    function sseUtf8(bytes, carry) {
      var arr = carry.concat(bytes);
      var out = '', i = 0;
      while (i < arr.length) {
        var b = arr[i] & 255;
        if (b < 0x80) { out += String.fromCharCode(b); i++; continue; }
        var n = (b & 0xE0) === 0xC0 ? 2 : ((b & 0xF0) === 0xE0 ? 3 : ((b & 0xF8) === 0xF0 ? 4 : 0));
        if (!n) { out += '\ufffd'; i++; continue; }
        if (i + n > arr.length) break; /* incomplete tail — hold it for the next chunk */
        var cp = b & (0xFF >> (n + 1)), ok = true;
        for (var k = 1; k < n; k++) {
          var c = arr[i + k] & 255;
          if ((c & 0xC0) !== 0x80) { ok = false; break; }
          cp = (cp << 6) | (c & 0x3F);
        }
        if (!ok) { out += '\ufffd'; i++; continue; }
        if (cp > 0xFFFF) {
          cp -= 0x10000;
          out += String.fromCharCode(0xD800 + (cp >> 10), 0xDC00 + (cp & 0x3FF));
        } else out += String.fromCharCode(cp);
        i += n;
      }
      carry.length = 0;
      for (; i < arr.length; i++) carry.push(arr[i] & 255);
      return out;
    }
    function mcpFetch(url, init) {
      var f = (typeof fetch === 'function') ? fetch : (sofuu.fetch || null);
      if (!f) throw makeError('E_MCP_FETCH_UNAVAILABLE', 'mcp http: fetch is unavailable in this build');
      return f(url, init);
    }
    var connectHttp = function (cfg) {
      cfg = cfg || {};
      var url = String(cfg.url || '');
      if (!url) return Promise.reject(new Error('mcp.connect: url required for the HTTP transport'));
      var host = httpHostOf(url);
      var serverId = cfg.name ? String(cfg.name) : url;
      try { requireMcpPolicy('net.fetch', { host: host }); }
      catch (eNet) { return Promise.reject(eNet); }
      var baseHeaders = { 'content-type': 'application/json', 'accept': 'application/json, text/event-stream' };
      if (cfg.auth && cfg.auth.type === 'bearer') {
        var tok = cfg.auth.token || (cfg.auth.secretEnv && envOf()[cfg.auth.secretEnv]);
        if (tok) baseHeaders['authorization'] = 'Bearer ' + String(tok);
      }
      if (cfg.headers && typeof cfg.headers === 'object') {
        for (var hk in cfg.headers) {
          if (Object.prototype.hasOwnProperty.call(cfg.headers, hk)) baseHeaders[hk.toLowerCase()] = String(cfg.headers[hk]);
        }
      }
      var sessionId = '';
      var nextId = 1;
      var pending = {};
      var noteCb = null;
      var protocol = '2025-06-18';
      var closed = false;
      var serverKit = mcpMakeServerRequestKit(cfg, function (reply) {
        return postMessage(reply).then(consumeResponse, function () {});
      });

      function wireHeaders() {
        var h = {};
        for (var k in baseHeaders) h[k] = baseHeaders[k];
        if (sessionId) h['mcp-session-id'] = sessionId;
        return h;
      }
      function postMessage(msg) {
        return mcpFetch(url, { method: 'POST', headers: wireHeaders(), body: JSON.stringify(msg) });
      }
      function settle(id, ok, value) {
        var p = pending[id];
        if (!p) return;
        delete pending[id];
        if (p.timer) clearTimeout(p.timer);
        if (ok) p.resolve(value); else p.reject(value);
      }
      function handleMessage(msg) {
        if (!msg || msg.jsonrpc !== '2.0') return;
        if (msg.id !== undefined && !msg.method) {
          var v = (msg.result === undefined) ? null : msg.result;
          if (msg.error) {
            settle(msg.id, false, new Error(String((msg.error && msg.error.message) || ('MCP error ' + (msg.error && msg.error.code)))));
          } else settle(msg.id, true, v);
          return;
        }
        if (msg.method && msg.id !== undefined) {
          serverKit.handleServerRequest(msg);
          return;
        }
        if (msg.method && noteCb) {
          try { noteCb(String(msg.method), JSON.stringify(msg.params === undefined ? null : msg.params)); } catch (eN) { /* the notify callback is a host hook; a throw must not abort the message loop. */ }
        }
      }
      async function consumeResponse(res) {
        try {
          var sid = res.headers && res.headers.get ? res.headers.get('mcp-session-id') : '';
          if (sid) sessionId = String(sid);
        } catch (eH) { /* a response without readable headers simply carries no session id. */ }
        if (res.status === 202 || res.status === 204) return;
        if (!res.ok && res.status >= 400) {
          var bodyText = '';
          try { bodyText = await res.text(); } catch (eT) { /* the status code alone identifies the failure. */ }
          throw makeError('E_MCP_HTTP_ERROR', 'mcp http: HTTP ' + res.status + (bodyText ? (': ' + bodyText.slice(0, 200)) : ''));
        }
        var ct = '';
        try { ct = String((res.headers && res.headers.get && res.headers.get('content-type')) || ''); } catch (eC) { /* no headers object: an empty content-type selects the JSON parser. */ }
        if (ct.indexOf('text/event-stream') >= 0) { await readSseStream(res); return; }
        var text = await res.text();
        if (!text || !text.trim()) return;
        var one;
        try { one = JSON.parse(text); } catch (eP) { throw makeError('E_MCP_JSON_ERROR', 'mcp http: response is not JSON'); }
        if (Array.isArray(one)) { for (var i = 0; i < one.length; i++) handleMessage(one[i]); }
        else handleMessage(one);
      }
      async function readSseStream(res) {
        var it = res.body[Symbol.asyncIterator]();
        var buf = '';
        for (;;) {
          var step = await it.next();
          if (step.done) break;
          var chunk = '';
          var v = step.value;
          if (typeof v === 'string') chunk = v;
          else { for (var b = 0; b < v.length; b++) chunk += String.fromCharCode(v[b]); }
          buf += chunk;
          for (;;) {
            var nl = buf.indexOf('\n');
            if (nl < 0) break;
            var line = buf.slice(0, nl).replace(/\r$/, '');
            buf = buf.slice(nl + 1);
            if (!line || line.charAt(0) === ':') continue;
            if (line.indexOf('data:') === 0) {
              var data = line.slice(5);
              if (data.charAt(0) === ' ') data = data.slice(1);
              var parsed;
              try { parsed = JSON.parse(data); } catch (eD) { continue; }
              if (Array.isArray(parsed)) { for (var j = 0; j < parsed.length; j++) handleMessage(parsed[j]); }
              else handleMessage(parsed);
            }
          }
          if (closed) break;
        }
      }
      function rpc(method, params, timeoutMs) {
        var id = nextId++;
        var msg = { jsonrpc: '2.0', id: id, method: method, params: params === undefined ? {} : params };
        return new Promise(function (resolve, reject) {
          pending[id] = { resolve: resolve, reject: reject, timer: null };
          if (timeoutMs > 0) {
            pending[id].timer = setTimeout(function () {
              if (!pending[id]) return;
              var err = makeError('E_MCP_TIMEOUT', 'MCP call timed out after ' + timeoutMs + ' ms');
              settle(id, false, err);
            }, timeoutMs);
          }
          postMessage(msg).then(consumeResponse, function () {
            settle(id, false, makeError('E_MCP_TRANSPORT', 'MCP request transport failed after dispatch'));
          })
            .then(function () {}, function (e2) {
              settle(id, false, e2 && e2.code ? e2 : makeError('E_MCP_TRANSPORT', 'MCP response transport failed after dispatch'));
            });
        });
      }
      var client = {
        transport: 'http',
        url: url,
        sessionId: function () { return sessionId; },
        protocolVersion: function () { return protocol; },
        set onNotification(fn) { noteCb = (typeof fn === 'function') ? fn : null; },
        get onNotification() { return noteCb; },
        set onServerRequest(fn) { serverKit.setHandler(fn); },
        get onServerRequest() { return null; },
        respond: serverKit.respond,
        respondError: serverKit.respondError,
        capabilities: function () { return mcpWireCaps(cfg); },
        call: function (method, params, opts) {
          if (closed) return Promise.reject(new Error('mcp: disconnected'));
          var timeout = 0;
          if (opts && typeof opts === 'object' && typeof opts.timeoutMs === 'number' && opts.timeoutMs > 0) {
            timeout = Math.min(600000, Math.floor(opts.timeoutMs));
          }
          var m = String(method), p = (params === undefined ? {} : params);
          if (m.indexOf('/') < 0 && m !== 'ping') { p = { name: m, arguments: p || {} }; m = 'tools/call'; }
          return rpc(m, p, timeout);
        },
        listTools: function () { return rpc('tools/list', {}); },
        listResources: function () { return rpc('resources/list', {}); },
        disconnect: function () {
          if (closed) return;
          closed = true;
          var sids = Object.keys(pending);
          for (var i = 0; i < sids.length; i++) settle(Number(sids[i]), false, makeError('E_MCP_DISCONNECTED', 'mcp: disconnected'));
          if (sessionId) {
            try { mcpFetch(url, { method: 'DELETE', headers: wireHeaders() }).catch(function () { /* a server that refuses the session delete is allowed to. */ }); } catch (e) { /* and a fetch that throws synchronously is equally harmless here. */ }
          }
        },
      };
      return (async function () {
        var init = await rpc('initialize', {
          protocolVersion: '2025-06-18', capabilities: mcpWireCaps(cfg),
          clientInfo: { name: 'sofuu', version: '0.1.0' },
        }, 30000);
        if (init && typeof init.protocolVersion === 'string' && init.protocolVersion) protocol = init.protocolVersion;
        try {
          var ack = await postMessage({ jsonrpc: '2.0', method: 'notifications/initialized' });
          await consumeResponse(ack);
        } catch (eAck) { /* the server may not implement the initialized notification; the session still works. */ }
        /* AGP-035: open the server→client GET SSE stream (streamable HTTP).
         * A server that does not serve GET (404/405) is still usable; server-
         * initiated requests then simply have no open channel. */
        try {
          var gh = wireHeaders();
          gh['accept'] = 'text/event-stream';
          gh['cache-control'] = 'no-cache';
          Promise.resolve(mcpFetch(url, { method: 'GET', headers: gh })).then(function (getRes) {
            if (!getRes || getRes.status !== 200) return;
            var gct = '';
            try { gct = String((getRes.headers && getRes.headers.get && getRes.headers.get('content-type')) || ''); } catch (eG) { /* headers unavailable: treat content-type as absent and skip the GET stream */ }
            if (gct.indexOf('text/event-stream') < 0) return;
            return readSseStream(getRes).catch(function () {});
          }, function () {});
        } catch (eGet) { /* the optional GET stream failing never breaks the session */ }
        return client;
      })();
    };

    /* ── M3 (2026-10-29): legacy HTTP+SSE transport (protocol 2024-11-05) ──
     * Two channels: a GET that stays open as text/event-stream, whose first
     * frame is "event: endpoint" naming the URI JSON-RPC messages are POSTed
     * to; each POST is answered 202 Accepted and the JSON-RPC reply (plus any
     * server notification) arrives as an "event: message" frame on that GET
     * stream. Streamable HTTP multiplexes one POST; this transport cannot, so
     * connect has to hold the stream open before it can initialize. */
    var connectSse = function (cfg) {
      cfg = cfg || {};
      var url = String(cfg.url || '');
      if (!url) return Promise.reject(new Error('mcp.connect: url required for the SSE transport'));
      var host = httpHostOf(url);
      try { requireMcpPolicy('net.fetch', { host: host }); }
      catch (eNet) { return Promise.reject(eNet); }
      var streamHeaders = { accept: 'text/event-stream', 'cache-control': 'no-cache' };
      var postHeaders = { 'content-type': 'application/json', accept: 'application/json' };
      if (cfg.headers && typeof cfg.headers === 'object') {
        for (var hk in cfg.headers) {
          if (!Object.prototype.hasOwnProperty.call(cfg.headers, hk)) continue;
          streamHeaders[hk.toLowerCase()] = String(cfg.headers[hk]);
          postHeaders[hk.toLowerCase()] = String(cfg.headers[hk]);
        }
      }
      var nextId = 1, pending = {}, noteCb = null, closed = false;
      var protocol = '2024-11-05';
      var endpoint = '';
      var epTimer = null, epSettled = false, epResolve = null, epReject = null;
      var epWait = new Promise(function (res, rej) { epResolve = res; epReject = rej; });
      var serverKit = mcpMakeServerRequestKit(cfg, function (reply) {
        return postMessage(reply);
      });
      function finishEndpoint(err) {
        if (epSettled) return;
        epSettled = true;
        if (epTimer) { clearTimeout(epTimer); epTimer = null; }
        if (err) epReject(err); else epResolve(endpoint);
      }
      function settle(id, ok, value) {
        var p = pending[id];
        if (!p) return;
        delete pending[id];
        if (p.timer) clearTimeout(p.timer);
        if (ok) p.resolve(value); else p.reject(value);
      }
      function failAll(err) {
        var ids = Object.keys(pending);
        for (var i = 0; i < ids.length; i++) settle(Number(ids[i]), false, err);
      }
      function handleMessage(msg) {
        if (!msg || msg.jsonrpc !== '2.0') return;
        if (msg.id !== undefined && !msg.method) {
          var v = (msg.result === undefined) ? null : msg.result;
          if (msg.error) {
            settle(msg.id, false, new Error(String((msg.error && msg.error.message) || ('MCP error ' + (msg.error && msg.error.code)))));
          } else settle(msg.id, true, v);
          return;
        }
        if (msg.method && msg.id !== undefined) {
          serverKit.handleServerRequest(msg);
          return;
        }
        if (msg.method && noteCb) {
          try { noteCb(String(msg.method), JSON.stringify(msg.params === undefined ? null : msg.params)); } catch (eN) { /* same host hook contract as the HTTP path above. */ }
        }
      }
      async function postMessage(msg) {
        if (closed) throw makeError('E_MCP_DISCONNECTED', 'mcp: disconnected');
        var res = await mcpFetch(endpoint, { method: 'POST', headers: postHeaders, body: JSON.stringify(msg) });
        var status = res ? res.status : 0;
        if (status === 202 || status === 204) return;
        if (!res || (!res.ok && status >= 400)) {
          var bodyText = '';
          try { bodyText = await res.text(); } catch (eT) { /* the status code alone identifies the failure. */ }
          throw makeError('E_MCP_HTTP_ERROR', 'mcp sse: HTTP ' + status + (bodyText ? (': ' + bodyText.slice(0, 200)) : ''));
        }
        var pct = '';
        try { pct = String((res.headers && res.headers.get && res.headers.get('content-type')) || ''); } catch (eC) { /* no headers: an empty content-type falls back to the SSE parser. */ }
        if (pct.indexOf('text/event-stream') >= 0) {
          throw makeError('E_MCP_PROTOCOL_ERROR', 'mcp sse: the server answered a message POST with an event stream — it is not speaking the legacy SSE transport');
        }
        var text = '';
        try { text = await res.text(); } catch (eB) { /* an unreadable body leaves the caller with the status. */ }
        if (!text || !text.trim()) return;
        var one;
        try { one = JSON.parse(text); } catch (eP) { return; }
        if (Array.isArray(one)) { for (var i = 0; i < one.length; i++) handleMessage(one[i]); }
        else handleMessage(one);
      }
      function rpc(method, params, timeoutMs) {
        var id = nextId++;
        var msg = { jsonrpc: '2.0', id: id, method: method, params: params === undefined ? {} : params };
        return new Promise(function (resolve, reject) {
          pending[id] = { resolve: resolve, reject: reject, timer: null };
          if (timeoutMs > 0) {
            pending[id].timer = setTimeout(function () {
              if (!pending[id]) return;
              settle(id, false, makeError('E_MCP_TIMEOUT', 'MCP call timed out after ' + timeoutMs + ' ms'));
            }, timeoutMs);
          }
          postMessage(msg).catch(function (e) {
            settle(id, false, e && e.code ? e : makeError('E_MCP_TRANSPORT', 'MCP request transport failed after dispatch'));
          });
        });
      }
      async function readStream(res) {
        var body = res && res.body;
        if (!body || typeof body[Symbol.asyncIterator] !== 'function') {
          throw makeError('E_MCP_STREAM_ERROR', 'mcp sse: response body is not streamable in this build');
        }
        var it = body[Symbol.asyncIterator]();
        var carry = [], buf = '', evName = '', dataLines = [];
        function dispatch() {
          if (!dataLines.length) { evName = ''; return; }
          var data = dataLines.join('\n'), name = evName || 'message';
          evName = ''; dataLines = [];
          if (name === 'endpoint') {
            if (!endpoint && data) {
              endpoint = sseResolveRef(url, String(data).trim());
              finishEndpoint(null);
            }
            return;
          }
          var parsed;
          try { parsed = JSON.parse(data); } catch (eD) { return; }
          if (Array.isArray(parsed)) { for (var j = 0; j < parsed.length; j++) handleMessage(parsed[j]); }
          else handleMessage(parsed);
        }
        for (;;) {
          var step = await it.next();
          if (step.done) break;
          var v = step.value, chunk;
          if (typeof v === 'string') chunk = v;
          else {
            var bytes = [];
            for (var b = 0; b < v.length; b++) bytes.push(v[b] & 255);
            chunk = sseUtf8(bytes, carry);
          }
          buf += chunk;
          for (;;) {
            var nl = buf.indexOf('\n');
            if (nl < 0) break;
            var line = buf.slice(0, nl);
            buf = buf.slice(nl + 1);
            if (line.slice(-1) === '\r') line = line.slice(0, -1);
            if (!line) { dispatch(); continue; }
            if (line.charAt(0) === ':') continue; /* comment / keepalive */
            var colon = line.indexOf(':');
            var field = colon < 0 ? line : line.slice(0, colon);
            var val = colon < 0 ? '' : line.slice(colon + 1);
            if (val.charAt(0) === ' ') val = val.slice(1);
            if (field === 'event') evName = val;
            else if (field === 'data') dataLines.push(val);
          }
          if (closed) break;
        }
        throw makeError('E_MCP_STREAM_CLOSED', 'mcp sse: event stream closed');
      }
      var client = {
        transport: 'sse',
        url: url,
        endpoint: function () { return endpoint; },
        sessionId: function () { return ''; },
        protocolVersion: function () { return protocol; },
        set onNotification(fn) { noteCb = (typeof fn === 'function') ? fn : null; },
        get onNotification() { return noteCb; },
        set onServerRequest(fn) { serverKit.setHandler(fn); },
        get onServerRequest() { return null; },
        respond: serverKit.respond,
        respondError: serverKit.respondError,
        capabilities: function () { return mcpWireCaps(cfg); },
        call: function (method, params, opts) {
          if (closed) return Promise.reject(new Error('mcp: disconnected'));
          var timeout = 0;
          if (opts && typeof opts === 'object' && typeof opts.timeoutMs === 'number' && opts.timeoutMs > 0) {
            timeout = Math.min(600000, Math.floor(opts.timeoutMs));
          }
          var m = String(method), p = (params === undefined ? {} : params);
          if (m.indexOf('/') < 0 && m !== 'ping') { p = { name: m, arguments: p || {} }; m = 'tools/call'; }
          return rpc(m, p, timeout);
        },
        listTools: function () { return rpc('tools/list', {}); },
        listResources: function () { return rpc('resources/list', {}); },
        disconnect: function () {
          if (closed) return;
          closed = true;
          failAll(makeError('E_MCP_DISCONNECTED', 'mcp: disconnected'));
          if (endpoint) {
            /* Legacy SSE has no delete verb; a cooperating server drops the
             * session, a spec-only one answers 404/405. Best effort only. */
            try { mcpFetch(endpoint, { method: 'DELETE', headers: postHeaders }).catch(function () { /* legacy SSE has no delete verb; 404/405 is a valid answer. */ }); } catch (eD2) { /* same for a synchronous fetch failure. */ }
          }
        },
      };
      return (async function () {
        var res;
        try { res = await mcpFetch(url, { method: 'GET', headers: streamHeaders }); }
        catch (eGet) {
          closed = true;
          throw makeError('E_MCP_OPEN_ERROR', 'mcp sse: cannot open ' + url + ': ' + ((eGet && eGet.message) || eGet));
        }
        if (!res || res.status !== 200) {
          closed = true;
          var err0 = new Error('mcp sse: ' + url + ' did not open an event stream (' + (res ? ('HTTP ' + res.status) : 'no response') + ')');
          err0.code = 'E_TRANSPORT';
          throw err0;
        }
        var ct = '';
        try { ct = String((res.headers && res.headers.get && res.headers.get('content-type')) || ''); } catch (eC0) { /* no headers: the JSON parser is the fallback. */ }
        if (ct && ct.indexOf('text/event-stream') < 0) {
          closed = true;
          var err1 = new Error('mcp sse: ' + url + ' answered Content-Type "' + ct + '", not text/event-stream');
          err1.code = 'E_TRANSPORT';
          throw err1;
        }
        epTimer = setTimeout(function () {
          finishEndpoint(new Error('mcp sse: the server sent no endpoint event within 15000 ms'));
        }, 15000);
        readStream(res).catch(function (eS) {
          var err = eS && eS.code ? eS : makeError('E_MCP_TRANSPORT', 'MCP event stream transport failed');
          failAll(err); finishEndpoint(err);
        });
        try {
          await epWait;
          var init = await rpc('initialize', {
            protocolVersion: '2025-06-18', capabilities: mcpWireCaps(cfg),
            clientInfo: { name: 'sofuu', version: '0.1.0' },
          }, 30000);
          if (init && typeof init.protocolVersion === 'string' && init.protocolVersion) protocol = init.protocolVersion;
          try { await postMessage({ jsonrpc: '2.0', method: 'notifications/initialized' }); } catch (eAck) { /* a server that does not implement this notification still serves the session. */ }
          return client;
        } catch (eConn) {
          closed = true;
          failAll(eConn);
          throw eConn;
        }
      })();
    };

    sofuu.mcp.connect = function (arg, opts) {
      /* S6/M2: normalize both call shapes into the object the transports
       * understand. Config entries also carry {name, tools}; those are
       * caller-side fields and stay out of the child/HTTP spec. */
      var cfg = { command: '' };
      if (typeof arg === 'string') cfg.command = arg;
      else if (arg && typeof arg === 'object') {
        if (arg.command) cfg.command = String(arg.command);
        if (typeof arg.url === 'string') cfg.url = arg.url;
        if (arg.name) cfg.name = String(arg.name);
      }
      var src = (arg && typeof arg === 'object') ? arg : opts;
      if (src && typeof src === 'object') {
        if (Array.isArray(src.args)) cfg.args = src.args.map(String);
        if (src.env && typeof src.env === 'object') cfg.env = src.env;
        if (typeof src.cwd === 'string' && src.cwd) cfg.cwd = src.cwd;
        if (src.headers && typeof src.headers === 'object') cfg.headers = src.headers;
        if (src.auth && typeof src.auth === 'object') cfg.auth = src.auth;
        if (src.capabilities && typeof src.capabilities === 'object') cfg.capabilities = src.capabilities;
      }
      if (opts && typeof opts === 'object' && opts.capabilities && typeof opts.capabilities === 'object' && !cfg.capabilities) {
        cfg.capabilities = opts.capabilities;
      }
      var transport = '';
      if (arg && typeof arg === 'object' && arg.transport) transport = String(arg.transport);
      else if (opts && typeof opts === 'object' && opts.transport) transport = String(opts.transport);
      var isDirect = (transport === 'direct') ||
        (arg && (arg._isDirectServer || (typeof arg.tool === 'function' && typeof arg._tools === 'object')));
      var directServer = isDirect ? ((arg && arg.server) ? arg.server : arg) : null;
      if (transport === 'http' && !cfg.url) {
        return Promise.reject(new Error("mcp.connect: transport 'http' needs a url"));
      }
      /* M3 (2026-10-29): legacy HTTP+SSE is a real transport now. It needs a
       * url (the SSE endpoint) and is never inferred silently — 'http' stays
       * the default for a bare {url}, so existing callers are unchanged. */
      var useSse = !isDirect && (transport === 'sse' || transport === 'http+sse');
      if (useSse && !cfg.url) {
        return Promise.reject(new Error("mcp.connect: transport 'sse' needs a url"));
      }
      var useHttp = !isDirect && ((transport === 'http') || (!useSse && transport !== 'stdio' && !!cfg.url));
      var server = (opts && opts.server) ? String(opts.server)
        : ((useHttp || useSse) ? (cfg.name || cfg.url) : ((arg && typeof arg === 'object' && arg.server)
          ? String(arg.server) : cfg.command));
      /* M3.3: the native client re-checks mcp.servers.allow (string and
       * path/hash pinned entries) before spawning; it reads `server` from
       * the config object, so carry the resolved id through. */
      if (server) cfg.server = server;
      /* S6/S4: the MCP allowlist is a policy decision on the server id (or
       * the raw command for a plain-script caller). */
      try { requireMcpPolicy('mcp.connect', { server: server, command: cfg.command || '' }); }
      catch (ePolicy) { return Promise.reject(ePolicy); }
      try { cfg.env = resolveSecretEnv(cfg.env); }
      catch (eSec) { return Promise.reject(eSec); }
      function isTransportLoss(err) {
        if (!err) return false;
        if (err.code === -32000 || err.code === 'E_MCP_DISCONNECTED' || err.code === 'EPIPE' || err.code === 'ECONNRESET') return true;
        var msg = String((err && err.message) || err || '');
        return (
          msg.indexOf('MCP server process exited') >= 0 ||
          msg.indexOf('MCP server disconnected') >= 0 ||
          msg.indexOf('pipe is gone') >= 0 ||
          msg.indexOf('killed by signal') >= 0 ||
          msg.indexOf('exit code') >= 0 ||
          msg.indexOf('broken pipe') >= 0
        );
      }

      /* Only these inventory/health requests are safe to replay without an
       * explicit idempotency contract. A bare method name may denote a tool
       * call, and every other method is conservatively treated as an effect. */
      function mayHaveEffects(method) {
        return ['ping', 'tools/list', 'resources/list', 'prompts/list'].indexOf(String(method)) < 0;
      }
      function isUncertainTransportFailure(err) {
        if (isTransportLoss(err)) return true;
        var code = err && err.code;
        if (code === -32001 || code === -32005 || code === 'E_TIMEOUT' || code === 'ETIMEDOUT' ||
            code === 'E_NETWORK' || code === 'E_MCP_TIMEOUT' || code === 'E_MCP_TRANSPORT' ||
            code === 'E_MCP_HTTP_ERROR' || code === 'E_MCP_JSON_ERROR' ||
            code === 'E_MCP_PROTOCOL_ERROR' || code === 'E_MCP_STREAM_ERROR' ||
            code === 'E_MCP_STREAM_CLOSED') return true;
        return /\b(timeout|timed out|connection reset|broken pipe)\b/i.test(String((err && err.message) || err || ''));
      }
      function unknownCompletion() {
        return makeError('E_MCP_OUTCOME_UNKNOWN', 'MCP request lost its response; completion is unknown. Check the operation before retrying.');
      }

      function createRawClient() {
        if (isDirect) return Promise.resolve(connectDirect(directServer, cfg));
        if (useSse) return Promise.resolve(connectSse(cfg));
        if (useHttp) {
          return Promise.resolve(connectHttp(cfg)).catch(function (eHttp) {
            /* Transport 'auto' with a command: fall back to stdio. */
            if (transport === 'auto' && cfg.command) {
              var spec = { command: cfg.command, server: server };
              if (cfg.args) spec.args = cfg.args;
              if (cfg.env) spec.env = cfg.env;
              if (cfg.cwd) spec.cwd = cfg.cwd;
              return Promise.resolve(realConnect(spec));
            }
            throw eHttp;
          });
        }
        return Promise.resolve(realConnect(cfg)).catch(function (eNative) {
          /* The native connect refuses a server command the host policy
           * denies (R7.6/shell.*, or the operator's SOFUU_NO_SHELL switch).
           * Surface it with the same typed code the JS policy gate uses. */
          if (eNative && eNative.code === -32006) {
            var denied = makeError('E_POLICY_DENIED', String((eNative && eNative.message) || eNative));
            denied.rule = (eNative.data && eNative.data.rule) || 'R7';
            denied.decision = 'deny';
            throw denied;
          }
          throw eNative;
        });
      }

      function wrapResilient(rawClient) {
        if (!rawClient || rawClient.__paged) return rawClient;

        var recCfg = (opts && opts.reconnect) || (arg && arg.reconnect) || {};
        var reconnectEnabled = (recCfg.enabled !== undefined)
          ? Boolean(recCfg.enabled)
          : (!useHttp && !useSse && !isDirect);
        var maxRetries = (typeof recCfg.maxRetries === 'number' && recCfg.maxRetries >= 0)
          ? recCfg.maxRetries
          : 3;
        var initialBackoffMs = (typeof recCfg.initialBackoffMs === 'number' && recCfg.initialBackoffMs > 0)
          ? recCfg.initialBackoffMs
          : 250;
        var maxBackoffMs = (typeof recCfg.maxBackoffMs === 'number' && recCfg.maxBackoffMs > 0)
          ? recCfg.maxBackoffMs
          : 2000;

        var curClient = rawClient;
        var clientState = 'CONNECTED';
        var replayQueue = [];
        var reconnectingPromise = null;

        function dispatchCall(method, params, opts) {
          var key = opts && opts.idempotencyKey;
          if (key === undefined || !mayHaveEffects(method)) {
            return curClient.call(method, params, opts);
          }
          if (typeof key !== 'string' || !key || key.length > 512) {
            throw makeError('E_INVALID', 'MCP idempotencyKey must be a non-empty string of at most 512 bytes');
          }
          if (!sofuu.session || typeof sofuu.session._operational !== 'function') {
            throw makeError('E_CAPABILITY', 'MCP idempotency keys require SQLite WAL');
          }
          var project = typeof process !== 'undefined' && process.env && process.env.SOFUU_PROJECT || '.';
          var payload = JSON.stringify([server, method, params]);
          function operation(op) {
            var reply = JSON.parse(sofuu.session._operational(JSON.stringify({
              op: op, id: key, project: project, payload: payload,
            })));
            if (!reply.ok) throw makeError('E_STORAGE', reply.message);
            return reply.value;
          }
          var status = operation('op_begin');
          if (status === 'pending') throw unknownCompletion();
          if (status === 'committed') {
            throw makeError('E_MCP_ALREADY_COMPLETED', 'MCP operation already completed for this idempotency key');
          }
          if (status !== 'started') {
            throw makeError('E_INVALID', 'MCP idempotency key refers to a different operation');
          }
          return Promise.resolve(curClient.call(method, params, opts)).then(function (result) {
            try {
              if (operation('op_commit') !== 'committed') throw unknownCompletion();
            } catch (err) {
              throw unknownCompletion();
            }
            return result;
          });
        }

        function enqueueRequest(method, params, copts, resolve, reject) {
          var item = { method: method, params: params, copts: copts,
                       resolve: resolve, reject: reject, enqueuedAt: Date.now(), timer: null };
          replayQueue.push(item);
          if (copts && typeof copts.timeoutMs === 'number' && copts.timeoutMs > 0) {
            item.timer = setTimeout(function () {
              var index = replayQueue.indexOf(item);
              if (index < 0) return;
              replayQueue.splice(index, 1);
              reject(makeError('E_TIMEOUT', 'MCP request timed out while waiting for reconnection'));
            }, Math.min(600000, Math.floor(copts.timeoutMs)));
          }
        }

        /* Pillar 1 §3.3: Remote Transport Circuit Breaker */
        var circuitState = 'CLOSED';
        var circuitFailures = 0;
        var circuitTripUntil = 0;

        function startReconnectLoop() {
          if (reconnectingPromise) return reconnectingPromise;
          reconnectingPromise = (async function () {
            var lastErr = null;
            for (var attempt = 1; attempt <= maxRetries; attempt++) {
              var backoff = Math.min(maxBackoffMs, initialBackoffMs * Math.pow(2, attempt - 1));
              await new Promise(function (res) { setTimeout(res, backoff); });
              if (clientState === 'CLOSED') { reconnectingPromise = null; return; }
              try {
                // Reconnection launches a new server/transport. A policy that
                // changed since the original connection must be rechecked
                // before any new process or network connection is opened.
                requireMcpPolicy('mcp.connect', { server: server, command: cfg.command || '' });
                var freshClient = await createRawClient();
                if (clientState === 'CLOSED') {
                  if (freshClient && typeof freshClient.disconnect === 'function') freshClient.disconnect();
                  reconnectingPromise = null;
                  return;
                }
                clientState = 'REPLAYING';
                var toolsRes = await all(freshClient, 'tools/list', 'tools').catch(function () { return { tools: [] }; });
                if (clientState === 'CLOSED') {
                  if (freshClient && typeof freshClient.disconnect === 'function') freshClient.disconnect();
                  reconnectingPromise = null;
                  return;
                }
                var toolNames = {};
                var tArr = (toolsRes && toolsRes.tools) || [];
                for (var ti = 0; ti < tArr.length; ti++) {
                  if (tArr[ti] && tArr[ti].name) toolNames[tArr[ti].name] = true;
                }
                curClient = freshClient;
                /* A reconnected transport is a fresh object: reinstall the
                 * notification hook so the registry keeps receiving push. */
                noteHookRaw();
                clientState = 'CONNECTED';
                reconnectingPromise = null;

                /* Drain and replay pending requests */
                var queued = replayQueue.slice();
                replayQueue = [];
                for (var q = 0; q < queued.length; q++) {
                  var item = queued[q];
                  if (item.timer) clearTimeout(item.timer);
                  if (item.method === 'tools/call' && item.params && item.params.name && !toolNames[item.params.name]) {
                    var missingErr = new Error("MCP tool '" + item.params.name + "' not found on reconnected server");
                    missingErr.code = 'E_SCHEMA';
                    item.reject(missingErr);
                    continue;
                  }
                  var remainingMs = undefined;
                  if (item.copts && typeof item.copts.timeoutMs === 'number') {
                    var elapsed = Date.now() - item.enqueuedAt;
                    remainingMs = item.copts.timeoutMs - elapsed;
                    if (remainingMs <= 0) {
                      var toErr = new Error('MCP call timed out during reconnection');
                      toErr.code = 'E_TIMEOUT';
                      item.reject(toErr);
                      continue;
                    }
                  }
                  var callOpts = item.copts;
                  if (remainingMs !== undefined) {
                    callOpts = {};
                    for (var cp in item.copts) callOpts[cp] = item.copts[cp];
                    callOpts.timeoutMs = remainingMs;
                  }
                  (function (it, cOpts) {
                    var dispatched = false;
                    Promise.resolve().then(function () {
                      if (clientState === 'CLOSED') throw makeError('E_MCP_DISCONNECTED', 'MCP client was disconnected before dispatch');
                      checkMcpToolPolicy(it.method, it.params);
                      dispatched = true;
                      return dispatchCall(it.method, it.params, cOpts);
                    }).then(it.resolve, function (err) {
                      // A request queued during reconnection has not been sent
                      // before. Once dispatched, it has the same uncertain
                      // completion semantics as a normal call.
                      if (dispatched && mayHaveEffects(it.method) && isUncertainTransportFailure(err)) {
                        if (!useHttp && !useSse && isTransportLoss(err) && reconnectEnabled && clientState === 'CONNECTED') {
                          clientState = 'RECONNECTING';
                          startReconnectLoop();
                        }
                        it.reject(unknownCompletion());
                      } else {
                        it.reject(err);
                      }
                    });
                  })(item, callOpts);
                }
                return;
              } catch (eRetry) {
                lastErr = eRetry;
                if (eRetry && (eRetry.code === 'E_POLICY_DENIED' ||
                    eRetry.code === 'E_POLICY_APPROVAL_REQUIRED' || eRetry.code === 'E_POLICY_UNAVAILABLE')) {
                  clientState = 'CLOSED';
                  reconnectingPromise = null;
                  var deniedQueue = replayQueue.slice();
                  replayQueue = [];
                  for (var di = 0; di < deniedQueue.length; di++) {
                    if (deniedQueue[di].timer) clearTimeout(deniedQueue[di].timer);
                    deniedQueue[di].reject(eRetry);
                  }
                  return;
                }
                /* retry next backoff iteration */
              }
            }
            clientState = 'CLOSED';
            reconnectingPromise = null;
            var discErr = new Error('MCP server disconnected and reconnect failed after ' + maxRetries + ' attempts' + (lastErr ? ': ' + (lastErr.message || lastErr) : ''));
            discErr.code = 'E_MCP_DISCONNECTED';
            var failed = replayQueue.slice();
            replayQueue = [];
            for (var f = 0; f < failed.length; f++) {
              if (failed[f].timer) clearTimeout(failed[f].timer);
              failed[f].reject(discErr);
            }
          })();
          return reconnectingPromise;
        }

        /* MC-008 (AUDIT-2026-11-08): ONE notification registry above the
         * transports. `client.onNotification(method, handler)` is the
         * documented surface (docs/MCP.md); `client.onNotification = fn`
         * stays supported for the drivers written against the old shape. The
         * registry lives on the wrapper, so it survives a reconnect, and the
         * transport hook is reinstalled on each replacement client. */
        var noteByMethod = {};
        var noteLegacy = null;

        function noteFire(method, paramsJson) {
          var m = String(method);
          function runBucket(bucket) {
            if (!bucket) return;
            for (var i = 0; i < bucket.length; i++) {
              try { bucket[i](m, paramsJson); } catch (eH) { /* one bad handler must not starve the rest. */ }
            }
          }
          runBucket(noteByMethod[m]);
          if (m !== '*') runBucket(noteByMethod['*']);
          if (noteLegacy) {
            try { noteLegacy(m, paramsJson); } catch (eL) { /* host hook: a throw must not stop delivery. */ }
          }
        }

        var serverReqFn = null;
        function noteHookRaw() {
          if (!curClient) return;
          try { curClient.onNotification = noteFire; } catch (eHook) { /* a transport without a writable hook keeps its own. */ }
          /* AGP-035: a reconnect replaces the transport object, so the
           * server-request hook must be reinstalled on the new one. */
          if (typeof serverReqFn === 'function') {
            try { curClient.onServerRequest = serverReqFn; } catch (eReq) { /* transports without request support stay silent. */ }
          }
        }

        function noteApi(method, handler) {
          if (typeof handler === 'function') {
            var key = String(method);
            var bucket = noteByMethod[key] || (noteByMethod[key] = []);
            bucket.push(handler);
            noteHookRaw();
            return function off() {
              var at = bucket.indexOf(handler);
              if (at >= 0) bucket.splice(at, 1);
            };
          }
          if (typeof method === 'function' && handler === undefined) {
            noteLegacy = method;
            noteHookRaw();
            return function off() { if (noteLegacy === method) noteLegacy = null; };
          }
          /* A callback installed by assignment can still be invoked the old
           * way: client.onNotification(method, paramsJson). */
          if (noteLegacy) return noteLegacy(String(method), handler);
          throw new TypeError('onNotification(method, handler) needs a handler function');
        }

        var clientMiddlewares = [];
        var wrapper = {
          use: function (fn) {
            if (typeof fn === 'function') clientMiddlewares.push(fn);
            return wrapper;
          },
          /* The resilience layer must not swallow the transport surface: the
           * e2e driver and the chat/agent callers read client.transport, call
           * endpoint()/sessionId() to show where a session lives, and set
           * onNotification to receive server push. Reconnecting replaces
           * curClient underneath, so these forward on every read instead of
           * being copied once at connect time. */
          get transport() { return curClient ? curClient.transport : undefined; },
          get url() { return curClient ? curClient.url : undefined; },
          endpoint: function () {
            return (curClient && typeof curClient.endpoint === 'function') ? curClient.endpoint() : '';
          },
          sessionId: function () {
            return (curClient && typeof curClient.sessionId === 'function') ? curClient.sessionId() : '';
          },
          /* Callable registry (method, handler); an assignment still means
           * "one catch-all callback", the shape the drivers use. */
          set onNotification(fn) {
            noteLegacy = (typeof fn === 'function') ? fn : null;
            noteHookRaw();
          },
          get onNotification() {
            return noteApi;
          },
          /* AGP-035: server→client requests (sampling / elicitation / roots)
           * are forwarded through the current transport; the handler answers
           * with respond()/respondError() whenever it is ready. */
          set onServerRequest(fn) {
            serverReqFn = (typeof fn === 'function') ? fn : null;
            noteHookRaw();
          },
          get onServerRequest() { return serverReqFn; },
          respond: function (id, result) {
            return (curClient && typeof curClient.respond === 'function') ? curClient.respond(id, result) : false;
          },
          respondError: function (id, code, message) {
            return (curClient && typeof curClient.respondError === 'function') ? curClient.respondError(id, code, message) : false;
          },
          capabilities: function () {
            return (curClient && typeof curClient.capabilities === 'function') ? curClient.capabilities() : {};
          },
          get state() { return clientState; },
          get circuitState() { return circuitState; },
          get reconnect() { return { enabled: reconnectEnabled, maxRetries: maxRetries, initialBackoffMs: initialBackoffMs, maxBackoffMs: maxBackoffMs }; },
          pid: function () {
            if (curClient && typeof curClient.pid === 'function') return curClient.pid();
            return 0;
          },
          protocolVersion: function () {
            if (curClient && typeof curClient.protocolVersion === 'function') return curClient.protocolVersion();
            return 'unknown';
          },
          disconnect: function () {
            clientState = 'CLOSED';
            var failed = replayQueue.slice();
            replayQueue = [];
            var closedErr = new Error('MCP client was disconnected by caller');
            closedErr.code = 'E_MCP_DISCONNECTED';
            for (var f = 0; f < failed.length; f++) {
              if (failed[f].timer) clearTimeout(failed[f].timer);
              failed[f].reject(closedErr);
            }
            if (curClient && typeof curClient.disconnect === 'function') {
              try { curClient.disconnect(); } catch (eDisc) { /* best-effort child termination */ }
            }
          },
          listTools: function () {
            if (clientState === 'CLOSED') return Promise.reject(new Error('MCP client is disconnected'));
            return all(wrapper, 'tools/list', 'tools');
          },
          listResources: function () {
            if (clientState === 'CLOSED') return Promise.reject(new Error('MCP client is disconnected'));
            return all(wrapper, 'resources/list', 'resources');
          },
          call: function (method, params, copts) {
            if (clientState === 'CLOSED') {
              var closedErr = new Error('MCP client is disconnected');
              closedErr.code = 'E_MCP_DISCONNECTED';
              return Promise.reject(closedErr);
            }

            function execCall(m, p, co) {
              try { checkMcpToolPolicy(m, p, co && co.approvalIdentity); }
              catch (ePolicy) { return Promise.reject(ePolicy); }
              /* Remote Circuit Breaker evaluation */
              if (useHttp || useSse) {
                var now = Date.now();
                if (circuitState === 'OPEN') {
                  if (now < circuitTripUntil) {
                    var cbErr = new Error("MCP circuit breaker is OPEN for server '" + server + "' (cooling down for 15s)");
                    cbErr.code = 'E_MCP_CIRCUIT_OPEN';
                    return Promise.reject(cbErr);
                  }
                  circuitState = 'HALF_OPEN';
                }
              }

              /* Apply policy default timeout if not set */
              var defMs = policyCallTimeout();
              if (defMs > 0) {
                var hasTo = co && typeof co === 'object' && co.timeoutMs !== undefined;
                if (!hasTo) {
                  var merged = { timeoutMs: defMs };
                  if (co && typeof co === 'object') {
                    for (var ck in co) {
                      if (Object.prototype.hasOwnProperty.call(co, ck)) merged[ck] = co[ck];
                    }
                  }
                  co = merged;
                }
              }

              /* If reconnecting or replaying, queue the request */
              if (clientState === 'RECONNECTING' || clientState === 'REPLAYING') {
                if (replayQueue.length >= 64) {
                  var ovfErr = new Error('MCP replay queue overflow (limit 64)');
                  ovfErr.code = 'E_MCP_QUEUE_FULL';
                  return Promise.reject(ovfErr);
                }
                return new Promise(function (res, rej) {
                  enqueueRequest(m, p, co, res, rej);
                });
              }

              return new Promise(function (resolve, reject) {
                Promise.resolve().then(function () { return dispatchCall(m, p, co); }).then(function (res) {
                  if (useHttp || useSse) {
                    circuitFailures = 0;
                    circuitState = 'CLOSED';
                  }
                  resolve(res);
                }, function (err) {
                  if (useHttp || useSse) {
                    var emsg = String((err && err.message) || err || '');
                    if (/status\s*5\d\d|5\d\d|timeout|timed out|ETIMEDOUT/i.test(emsg) ||
                        (err && (err.code === 'ETIMEDOUT' || err.code === 'E_MCP_TIMEOUT'))) {
                      circuitFailures++;
                      if (circuitFailures >= 2 || circuitState === 'HALF_OPEN') {
                        circuitState = 'OPEN';
                        circuitTripUntil = Date.now() + 15000;
                        circuitFailures = 0;
                      }
                    }
                  }
                  /* A lost reply or deadline after dispatch does not tell us
                   * whether a side effect happened. Never replay that request,
                   * including a bare tool-name alias. Reconnect the transport
                   * for later calls when applicable, but return uncertainty
                   * to this caller without exposing request contents. */
                  if (mayHaveEffects(m) && isUncertainTransportFailure(err)) {
                    if (!useHttp && !useSse && isTransportLoss(err) && reconnectEnabled && clientState === 'CONNECTED') {
                      clientState = 'RECONNECTING';
                      startReconnectLoop();
                    }
                    reject(unknownCompletion());
                    return;
                  }
                  if (useHttp || useSse) {
                    reject(err);
                    return;
                  }

                  /* Stdio transport loss check: auto-respawn and replay */
                  if (isTransportLoss(err) && reconnectEnabled && clientState === 'CONNECTED') {
                    clientState = 'RECONNECTING';
                    if (replayQueue.length >= 64) {
                      var qErr = new Error('MCP replay queue overflow (limit 64)');
                      qErr.code = 'E_MCP_QUEUE_FULL';
                      reject(qErr);
                      return;
                    }
                    enqueueRequest(m, p, co, resolve, reject);
                    startReconnectLoop();
                    return;
                  }

                  reject(err);
                });
              });
            }

            if (clientMiddlewares.length > 0) {
              var midIdx = 0;
              var mwCtx = {
                method: method,
                toolName: method === 'tools/call' ? (params && params.name) : undefined,
                args: method === 'tools/call' ? (params && params.arguments) : undefined,
                params: params,
                client: wrapper,
                result: null
              };
              async function runClientMws() {
                if (midIdx < clientMiddlewares.length) {
                  var mw = clientMiddlewares[midIdx++];
                  await mw(mwCtx, runClientMws);
                } else {
                  if (mwCtx.params && mwCtx.args && mwCtx.method === 'tools/call') {
                    mwCtx.params.arguments = mwCtx.args;
                  }
                  mwCtx.result = await execCall(mwCtx.method, mwCtx.params, copts);
                }
              }
              return (async function () {
                await runClientMws();
                return mwCtx.result;
              })();
            }

            return execCall(method, params, copts);
          }
        };

        try { Object.defineProperty(wrapper, '__paged', { value: true, enumerable: false }); }
        catch (eP) { /* defineProperty fallback */ wrapper.__paged = true; }
        return wrapper;
      }

      return Promise.resolve(createRawClient()).then(wrapResilient);
    };
    sofuu.mcp.__paged = true;
  })();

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
