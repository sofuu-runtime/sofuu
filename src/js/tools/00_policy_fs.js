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

