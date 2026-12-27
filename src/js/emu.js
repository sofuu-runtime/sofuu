/* src/js/emu.js — `sofuu.emu`: persistent emulator sessions + MCP tools.
 *
 * PLAN-GPU-PLATFORM-UI-EMULATOR Phase E9.4. Every session owns one
 * `sofuu ui emu` process and talks to its engine-owned `EmuDriver` over the
 * opt-in local `--control-stdio` channel. Input, waits, assertions and
 * screenshots therefore run inside the emulator (real pointer/key events and
 * the GPU thread's own framebuffer); nothing here touches the host desktop.
 *
 * A command is a JSON line `{ "cmd": ..., "id": ... }`; the reply is the
 * matching JSON line with `session: "sofuu-emu"` and the caller's id.
 */
(function () {
  'use strict';

  var g = (typeof globalThis !== 'undefined') ? globalThis : this;
  if (!g.sofuu) g.sofuu = {};
  var sofuu = g.sofuu;
  if (sofuu.emu && sofuu.emu._loaded) return;

  var emu = {};
  emu._loaded = true;

  var sessions = Object.create(null);
  var seq = 0;

  function nextId() {
    return 'emu-' + (++seq);
  }

  function exePath() {
    try {
      if (typeof process !== 'undefined' && process.argv && process.argv[0]) {
        return String(process.argv[0]);
      }
    } catch (e) { /* fall through */ }
    return 'sofuu';
  }

  function tmpPath(tag) {
    var dir = '/tmp';
    try {
      if (typeof process !== 'undefined' && process.env && process.env.TMPDIR) {
        dir = String(process.env.TMPDIR).replace(/[\\/]+$/, '');
      } else if (typeof sofuu.os !== 'undefined' && sofuu.os && typeof sofuu.os.tmpdir === 'function') {
        dir = String(sofuu.os.tmpdir());
      }
    } catch (e) { /* keep /tmp */ }
    return dir + '/sofuu-emu-' + tag + '-' + String(seq) + '-' +
      String(Math.floor(Math.random() * 1e6)) + '.png';
  }

  function lastJsonLine(text) {
    var lines = String(text || '').split('\n');
    for (var i = lines.length - 1; i >= 0; i--) {
      var line = lines[i].replace(/\r$/, '').trim();
      if (line && line.charAt(0) === '{') return line;
    }
    return '';
  }

  /** Parse a command's JSON payload: one compact line, or pretty-printed
   *  output (the profiles manifest) after any driver chatter. */
  function parsePayload(text) {
    var trimmed = String(text || '').trim();
    if (!trimmed) return null;
    var line = lastJsonLine(trimmed);
    if (line) {
      try { return JSON.parse(line); } catch (e) { /* try the whole body */ }
    }
    var start = trimmed.indexOf('{');
    if (start >= 0) {
      try { return JSON.parse(trimmed.slice(start)); } catch (e2) { /* no JSON */ }
    }
    return null;
  }

  /** Run the `sofuu` binary once and resolve the JSON payload of the last line.
   *  With `allowNonZero`, a non-zero exit whose stdout still carries a JSON
   *  payload (e.g. `verify` exit 2 on a failed repair contract) resolves. */
  function runCli(args, allowNonZero) {
    return new Promise(function (resolve, reject) {
      if (typeof sofuu.spawn !== 'function') {
        reject(new Error('sofuu.emu: sofuu.spawn is unavailable in this runtime'));
        return;
      }
      var out = '';
      var err = '';
      var child;
      try {
        child = sofuu.spawn({
          command: exePath(),
          args: args,
          onStdout: function (chunk) { out += String(chunk); },
          onStderr: function (chunk) { err += String(chunk); },
          onExit: function (code) {
            if (code !== 0 && !allowNonZero) {
              var detail = err.trim() || out.trim();
              reject(new Error('sofuu ' + args.slice(0, 2).join(' ') +
                ' exited with ' + code + (detail ? ': ' + detail : '')));
              return;
            }
            var parsed = parsePayload(out);
            if (!parsed) {
              reject(new Error('sofuu.emu: command produced no JSON' +
                (err.trim() ? ': ' + err.trim() : '')));
              return;
            }
            resolve(parsed);
          },
        });
      } catch (e) {
        reject(e);
      }
      void child;
    });
  }

  function envArgs(args, s) {
    args.push('--platform', String(s.env.platform));
    if (s.env.device) args.push('--device', String(s.env.device));
    args.push('--theme', String(s.env.theme));
    args.push('--orientation', String(s.env.orientation));
    if (s.env.keyboardOpen) args.push('--keyboard-open');
    if (s.env.scenario) args.push('--scenario', String(s.env.scenario));
    if (s.env.props !== null && s.env.props !== undefined) {
      args.push('--props', JSON.stringify(s.env.props));
    }
    if (s.env.scale) args.push('--scale', String(s.env.scale));
    if (s.env.mock) args.push('--mock');
    if (s.env.offline) args.push('--offline');
    if (s.env.mockConfig) args.push('--mock-config', JSON.stringify(s.env.mockConfig));
    if (s.env.slowmo) args.push('--slowmo', String(s.env.slowmo));
    if (s.watch) args.push('--watch');
    if (s.design) args.push('--design');
    if (s.designDoc) args.push('--design-doc', String(s.designDoc));
    if (s.designNoDoc) args.push('--no-design-doc');
    if (s.designAutosaveOn) args.push('--design-autosave');
    return args;
  }

  function copyObject(value) {
    var out = {};
    for (var k in value) {
      if (Object.prototype.hasOwnProperty.call(value, k)) out[k] = value[k];
    }
    return out;
  }

  function reportPayload(capture) {
    var audit = (capture && capture.audit) ? capture.audit : (capture || {});
    var summary = audit.summary || {};
    return {
      capture_png: (capture && capture.capture_png) || audit.capture_png,
      mode: (capture && capture.mode) || audit.mode,
      platform: (capture && capture.platform) || audit.platform,
      device: (capture && capture.device) || audit.device,
      error_count: summary.errors || 0,
      warning_count: summary.warnings || 0,
      audit: audit,
    };
  }

  /** One long-lived emulator process plus its JSON-line control channel. */
  function Session(app, opts) {
    opts = opts || {};
    this.id = nextId();
    this.app = String(app || '');
    this.env = {
      platform: opts.platform || 'ios',
      device: opts.device || null,
      theme: opts.theme || 'light',
      orientation: opts.orientation || 'portrait',
      keyboardOpen: !!opts.keyboardOpen,
      scenario: opts.scenario || null,
      props: (opts.props !== undefined ? opts.props : null),
      scale: opts.scale || null,
      mock: !!opts.mock || !!opts.offline || !!opts.mockConfig,
      offline: !!opts.offline,
      mockConfig: opts.mockConfig || null,
      slowmo: opts.slowmo || null,
    };
    this.closed = false;
    this.exited = false;
    this.headless = opts.headless !== false;
    this.watch = !!opts.watch;
    this.design = !!opts.design || !!opts.designMode;
    this.designDoc = opts.designDoc || opts.design_doc || null;
    this.designNoDoc = !!opts.designNoDoc || !!opts.noDesignDoc;
    this.designAutosaveOn = !!opts.designAutosave || !!opts.autosave;
    this.process = null;
    this._buf = '';
    this._stderr = '';
    this._stderrTail = [];
    this._pending = Object.create(null);
    this._reqSeq = 0;
    this._spawnError = null;
    this._spawn();
  }

  Session.prototype._spawn = function () {
    var self = this;
    if (typeof sofuu.spawn !== 'function') {
      this._spawnError = new Error('sofuu.emu: sofuu.spawn is unavailable in this runtime');
      this.ready = Promise.reject(this._spawnError);
      this.ready.catch(function () {});
      return;
    }
    var args = ['ui', 'emu', this.app];
    envArgs(args, this);
    if (this.headless) args.push('--headless');
    args.push('--control-stdio');
    try {
      this.process = sofuu.spawn({
        command: exePath(),
        args: args,
        onStdout: function (chunk) { self._onStdout(chunk); },
        onStderr: function (chunk) { self._onStderr(chunk); },
        onExit: function (code) { self._onExit(code); },
      });
    } catch (e) {
      this._spawnError = e;
    }
    if (!this.process) {
      this._spawnError = this._spawnError || new Error('sofuu.emu: failed to start the emulator');
      this.ready = Promise.reject(this._spawnError);
      this.ready.catch(function () {});
      return;
    }
    /* The control server starts after the app mounts, so the first state
     * command is also the readiness probe. */
    this.ready = this._rawRequest({ cmd: 'state' }, 20000).then(function () {
      return self;
    });
    this.ready.catch(function () {});
  };

  Session.prototype._write = function (line) {
    if (!this.process || typeof this.process.write !== 'function') {
      throw new Error('sofuu.emu: session ' + this.id + ' has no control channel');
    }
    this.process.write(line);
  };

  Session.prototype._rawRequest = function (cmd, timeoutMs) {
    var self = this;
    if (this.closed) return Promise.reject(new Error('sofuu.emu: session ' + this.id + ' is closed'));
    if (!this.process) {
      return Promise.reject(this._spawnError || new Error('sofuu.emu: emulator did not start'));
    }
    var body = copyObject(cmd);
    var id = 'r' + (++this._reqSeq);
    body.request_id = id;
    return new Promise(function (resolve, reject) {
      var timer = setTimeout(function () {
        delete self._pending[id];
        reject(new Error('sofuu.emu: ' + String(cmd.cmd || 'command') +
          ' timed out after ' + String(timeoutMs || 20000) + 'ms'));
      }, timeoutMs || 20000);
      self._pending[id] = { resolve: resolve, reject: reject, timer: timer };
      try {
        self._write(JSON.stringify(body) + '\n');
      } catch (e) {
        clearTimeout(timer);
        delete self._pending[id];
        reject(e);
      }
    });
  };

  Session.prototype.request = function (cmd, timeoutMs) {
    var self = this;
    return this.ready.then(function () {
      return self._rawRequest(cmd, timeoutMs);
    });
  };

  Session.prototype._onStdout = function (chunk) {
    this._buf += String(chunk);
    var lines = this._buf.split('\n');
    this._buf = lines.pop();
    for (var i = 0; i < lines.length; i++) {
      var text = lines[i].replace(/\r$/, '').trim();
      if (!text) continue;
      var msg;
      try { msg = JSON.parse(text); } catch (e) { continue; }
      if (!msg || msg.session !== 'sofuu-emu') continue;
      var pending = this._pending[msg.request_id];
      if (!pending) continue;
      clearTimeout(pending.timer);
      delete this._pending[msg.request_id];
      if (msg.ok) pending.resolve(msg.result);
      else pending.reject(new Error(msg.error || 'emulator command failed'));
    }
  };

  Session.prototype._onStderr = function (chunk) {
    var text = String(chunk);
    this._stderr += text;
    if (this._stderr.length > 16000) this._stderr = this._stderr.slice(-16000);
    var lines = this._stderr.split('\n');
    this._stderrTail = lines.slice(-60);
  };

  Session.prototype._onExit = function (code) {
    this.exited = true;
    var self = this;
    var detail = this._stderrTail.join('\n').trim();
    var error = new Error('sofuu.emu: session ' + this.id + ' exited with ' +
      String(code) + (detail ? ': ' + detail : ''));
    this._rejectAll(error);
    this.process = null;
    void self;
  };

  Session.prototype._rejectAll = function (error) {
    for (var id in this._pending) {
      if (!Object.prototype.hasOwnProperty.call(this._pending, id)) continue;
      var pending = this._pending[id];
      clearTimeout(pending.timer);
      try { pending.reject(error); } catch (e) { /* already settled */ }
    }
    this._pending = Object.create(null);
  };

  Session.prototype._assert = function () {
    if (this.closed) throw new Error('sofuu.emu: session ' + this.id + ' is closed');
    if (this.exited) {
      throw new Error('sofuu.emu: session ' + this.id + ' exited');
    }
    if (!this.app) throw new Error('sofuu.emu: session has no app entry file');
  };

  Session.prototype.tap = function (id) {
    this._assert();
    if (id && typeof id === 'object') return this.tapAt(id.x, id.y);
    return this.request({ cmd: 'tap', id: String(id) });
  };

  Session.prototype.tapAt = function (x, y) {
    this._assert();
    return this.request({ cmd: 'tap_at', x: Number(x), y: Number(y) });
  };

  Session.prototype.pointer = function (action, x, y, button) {
    this._assert();
    return this.request({
      cmd: 'pointer',
      action: String(action || 'move'),
      x: Number(x || 0),
      y: Number(y || 0),
      button: Number(button || 0),
    });
  };

  Session.prototype.drag = function (from, to, opts) {
    this._assert();
    opts = opts || {};
    return this.request({
      cmd: 'drag',
      from: from,
      to: to,
      steps: opts.steps || 12,
      duration_ms: (opts.duration_ms !== undefined ? opts.duration_ms : opts.durationMs) || 240,
    });
  };

  Session.prototype.swipe = function (from, to, opts) {
    return this.drag(from, to, opts);
  };

  /** Scroll a node/point. `scroll(id, dy)` or `scroll({id|point,dx,dy})`. */
  Session.prototype.scroll = function (id, deltaY) {
    this._assert();
    if (id && typeof id === 'object') {
      var o = id;
      id = o.id;
      deltaY = o.dy !== undefined ? o.dy : o.deltaY;
    }
    var body = { cmd: 'scroll', dx: 0, dy: Number(deltaY || 0) };
    if (id) body.id = String(id);
    return this.request(body);
  };

  Session.prototype.key = function (key, modifiers) {
    this._assert();
    return this.request({ cmd: 'key', key: String(key), modifiers: Number(modifiers || 0) });
  };

  Session.prototype.text = function (text) {
    this._assert();
    return this.request({ cmd: 'text', text: String(text === undefined ? '' : text) });
  };

  Session.prototype.paste = function (text) {
    this._assert();
    return this.request({ cmd: 'paste', text: String(text === undefined ? '' : text) });
  };

  Session.prototype.type = function (id, text) {
    var self = this;
    this._assert();
    return this.tap(id).then(function () { return self.text(text); });
  };

  Session.prototype.submit = function (id, text) {
    var self = this;
    this._assert();
    var p = id ? this.tap(id) : Promise.resolve(null);
    return p.then(function () {
      return text === undefined ? null : self.text(text);
    }).then(function () {
      return self.key('Enter');
    });
  };

  Session.prototype.back = function () {
    this._assert();
    return this.request({ cmd: 'back' });
  };

  Session.prototype.waitSettled = function (timeoutMs) {
    this._assert();
    return this.request({
      cmd: 'wait',
      settled: true,
      timeout_ms: timeoutMs || 10000,
    }, (timeoutMs || 10000) + 5000);
  };

  Session.prototype.wait = function (msOrSpec) {
    this._assert();
    if (msOrSpec === 'settled') return this.waitSettled();
    if (msOrSpec && typeof msOrSpec === 'object') {
      if (msOrSpec.settled) return this.waitSettled(msOrSpec.timeout_ms);
      return this.request({
        cmd: 'wait',
        ms: Number(msOrSpec.ms || 16),
        timeout_ms: Number(msOrSpec.timeout_ms || 0) || undefined,
      });
    }
    var ms = Number(msOrSpec || 16);
    return this.request({ cmd: 'wait', ms: ms }, ms + 5000);
  };

  Session.prototype.state = function () {
    this._assert();
    return this.request({ cmd: 'state' });
  };

  Session.prototype.assert = function (spec) {
    this._assert();
    return this.request({ cmd: 'assert', assert: spec });
  };

  Session.prototype.screenshot = function (path, opts) {
    if (path && typeof path === 'object' && opts === undefined) {
      opts = path;
      path = null;
    }
    opts = opts || {};
    this._assert();
    var mode = opts.mode || 'clean';
    if (mode === 'filmstrip') {
      return Promise.reject(new Error('sofuu.emu: filmstrip is a batch-only capture mode'));
    }
    return this.request({
      cmd: 'screenshot',
      path: path || opts.out || tmpPath('shot'),
      mode: mode,
      audit: opts.audit !== false,
      rules: opts.rules || undefined,
    }, 60000).then(function (reply) {
      var audit = (reply && reply.audit) ? reply.audit : {};
      var keys = ['width', 'height', 'mode', 'renderer'];
      for (var i = 0; i < keys.length; i++) {
        if (reply[keys[i]] !== undefined) audit[keys[i]] = reply[keys[i]];
      }
      audit.capture_png = reply.path || audit.capture_png;
      audit.platform = audit.platform || undefined;
      return audit;
    });
  };

  Session.prototype._action = function (action) {
    this._assert();
    return this.request({ cmd: 'action', action: String(action) });
  };

  /** Run one Design Mode command through the emulator's own control route. */
  Session.prototype.designAction = function (action, args) {
    this._assert();
    var body = copyObject(args || {});
    body.cmd = 'design';
    body.action = String(action || 'state');
    return this.request(body);
  };

  Session.prototype.designState = function () {
    return this.designAction('state').then(function (reply) {
      return (reply && reply.state) ? reply.state : reply;
    });
  };

  /** Select one key/array of keys; `add` appends to the current selection. */
  Session.prototype.designSelect = function (key, opts) {
    var body = {};
    if (Array.isArray(key)) body.keys = key;
    else body.key = String(key);
    if (opts && opts.toggle && !Array.isArray(key)) {
      return this.designAction('toggle_select', body);
    }
    if (opts && opts.add) body.add = true;
    return this.designAction('select', body);
  };

  Session.prototype.designMove = function (dx, dy) {
    return this.designAction('move', { dx: Number(dx || 0), dy: Number(dy || 0) });
  };

  Session.prototype.designAlign = function (edge, keys) {
    var body = { align: String(edge || 'left') };
    if (Array.isArray(keys)) body.keys = keys;
    return this.designAction('align', body);
  };

  Session.prototype.designDistribute = function (axis, keys) {
    var body = { axis: String(axis || 'horizontal') };
    if (Array.isArray(keys)) body.keys = keys;
    return this.designAction('distribute', body);
  };

  /** Numeric inspector edit: `designFrame({x,y,w,h})` or `(x,y,w,h)`. */
  Session.prototype.designFrame = function (x, y, w, h) {
    var body;
    if (x && typeof x === 'object') {
      body = copyObject(x);
    } else {
      body = {};
      if (x !== undefined && x !== null) body.x = Number(x);
      if (y !== undefined && y !== null) body.y = Number(y);
      if (w !== undefined && w !== null) body.width = Number(w);
      if (h !== undefined && h !== null) body.height = Number(h);
    }
    return this.designAction('frame', body);
  };

  Session.prototype.designSave = function () {
    return this.designAction('save');
  };

  Session.prototype.designRevert = function () {
    return this.designAction('revert');
  };

  Session.prototype.designReload = function () {
    return this.designAction('reload');
  };

  Session.prototype.designPrune = function () {
    return this.designAction('prune');
  };

  Session.prototype.designAutosave = function (on) {
    return this.designAction('autosave', { on: on !== false });
  };

  /** D4: export the current designed layout to a `.js` or `.json` build input. */
  Session.prototype.designExport = function (path) {
    return this.designAction('export', { path: String(path) });
  };

  /** D5: press a GPU panel control by id (headless/control path). */
  Session.prototype.designPanelPress = function (id) {
    return this.designAction('panel_press', { id: String(id) });
  };

  Session.prototype.setTheme = function (theme) {
    var self = this;
    theme = (theme === 'dark') ? 'dark' : 'light';
    return this.request({ cmd: 'set_env', theme: theme }).then(function () {
      self.env.theme = theme;
      return self;
    });
  };

  Session.prototype.setKeyboard = function (open) {
    var self = this;
    open = !!open;
    if (open === this.env.keyboardOpen) return Promise.resolve(this);
    return this._action('keyboard').then(function () {
      self.env.keyboardOpen = open;
      return self;
    });
  };

  Session.prototype.setPlatform = function (platform) {
    var self = this;
    platform = String(platform || 'ios');
    if (platform === this.env.platform) return Promise.resolve(this);
    return this._action('platform:' + platform).then(function () {
      self.env.platform = platform;
      self.env.device = null;
      return self;
    });
  };

  Session.prototype.setDevice = function (device) {
    var self = this;
    if (!device) return Promise.resolve(this);
    return this._action('device:' + String(device)).then(function () {
      self.env.device = String(device);
      return self;
    });
  };

  Session.prototype.setOrientation = function (orientation) {
    var self = this;
    orientation = (orientation === 'landscape') ? 'landscape' : 'portrait';
    if (orientation === this.env.orientation) return Promise.resolve(this);
    return this._action('rotate').then(function () {
      self.env.orientation = orientation;
      return self;
    });
  };

  Session.prototype.rotate = function () {
    return this.setOrientation(this.env.orientation === 'landscape' ? 'portrait' : 'landscape');
  };

  Session.prototype.setScenario = function () {
    return Promise.reject(new Error('sofuu.emu: scenario is fixed at open(); start a new session'));
  };

  Session.prototype.setProps = function () {
    return Promise.reject(new Error('sofuu.emu: props are fixed at open(); start a new session'));
  };

  /** Change environment fields in order; returns the session. */
  Session.prototype.setEnv = function (env) {
    var self = this;
    env = env || {};
    this._assert();
    var steps = [];
    if (env.platform !== undefined) steps.push(function () { return self.setPlatform(env.platform); });
    if (env.device !== undefined) steps.push(function () { return self.setDevice(env.device); });
    if (env.theme !== undefined) steps.push(function () { return self.setTheme(env.theme); });
    if (env.orientation !== undefined) steps.push(function () { return self.setOrientation(env.orientation); });
    if (env.keyboardOpen !== undefined || env.keyboard !== undefined) {
      var open = env.keyboardOpen !== undefined ? env.keyboardOpen : env.keyboard;
      steps.push(function () { return self.setKeyboard(open); });
    }
    if (env.scenario !== undefined) this.env.scenario = env.scenario || null;
    if (env.props !== undefined) this.env.props = (env.props === undefined ? null : env.props);
    if (env.scale !== undefined) this.env.scale = env.scale || null;
    if (env.mock !== undefined) this.env.mock = !!env.mock;
    if (env.offline !== undefined) {
      this.env.offline = !!env.offline;
      if (this.env.offline) this.env.mock = true;
    }
    if (env.mockConfig !== undefined) {
      this.env.mockConfig = env.mockConfig || null;
      if (this.env.mockConfig) this.env.mock = true;
    }
    if (env.slowmo !== undefined) this.env.slowmo = env.slowmo || null;
    var p = Promise.resolve(this);
    for (var i = 0; i < steps.length; i++) p = p.then(steps[i]);
    return p.then(function () { return self; });
  };

  Session.prototype.envInfo = function () {
    return {
      session: this.id,
      app: this.app,
      platform: this.env.platform,
      device: this.env.device,
      theme: this.env.theme,
      orientation: this.env.orientation,
      keyboardOpen: this.env.keyboardOpen,
      scenario: this.env.scenario,
      mock: this.env.mock,
      offline: this.env.offline,
      slowmo: this.env.slowmo,
      actions: [],
      headless: this.headless,
    };
  };

  Session.prototype.close = function () {
    if (this.closed) return true;
    this.closed = true;
    delete sessions[this.id];
    var proc = this.process;
    if (proc) {
      try { proc.write(JSON.stringify({ cmd: 'shutdown' }) + '\n'); } catch (e) { /* gone */ }
      setTimeout(function () {
        try { if (proc.kill) proc.kill(); } catch (e2) { /* already gone */ }
      }, 800);
    }
    this._rejectAll(new Error('sofuu.emu: session ' + this.id + ' closed'));
    this.process = null;
    return true;
  };

  function makeSession(app, opts) {
    var s = new Session(app, opts);
    sessions[s.id] = s;
    return s;
  }

  /**
   * Open a persistent emulator session.
   *
   *   var s = sofuu.emu.open('./app.js', { platform: 'android', headless: true });
   *   await s.tap('tab_settings');
   *   await s.setKeyboard(true);
   *   var audit = await s.screenshot('/tmp/settings.png', { mode: 'annotated' });
   *   s.close();
   */
  emu.open = function (app, opts) {
    if (!app || typeof app !== 'string') {
      throw new Error('sofuu.emu.open(app, opts): app entry path is required');
    }
    return makeSession(app, opts);
  };

  /** One-shot capture without keeping a session. */
  emu.screenshot = function (app, path, opts) {
    var s = makeSession(app, opts || {});
    return s.screenshot(path, opts || {}).then(function (audit) {
      s.close();
      return audit;
    }, function (e) {
      s.close();
      throw e;
    });
  };

  /**
   * Run the bounded AI repair loop (`sofuu ui verify`, `EMU-REL-3`).
   *
   * `job` is a `VerifyJob`: `{ app: <Scene>, config, patches: ScenePatch[],
   * max_attempts, auto_fix, out, annotated_out, scale_limit }`. Resolves with
   * the `ui-contract-v1` VerifyReport even when verification fails (the CLI
   * exits 2 but still prints the JSON report).
   */
  emu.verify = function (job, opts) {
    if (!job || typeof job !== 'object') {
      throw new Error('sofuu.emu.verify(job, opts): job object is required');
    }
    if (!sofuu.fs || typeof sofuu.fs.writeFileSync !== 'function') {
      throw new Error('sofuu.emu.verify: sofuu.fs.writeFileSync is unavailable in this runtime');
    }
    opts = opts || {};
    var path = tmpPath('verify') + '.json';
    sofuu.fs.writeFileSync(path, JSON.stringify(job), 'utf8');
    var args = ['ui', 'verify', '--job', path];
    if (opts.autoFix || job.auto_fix) args.push('--auto-fix');
    var attempts = opts.maxAttempts || job.max_attempts;
    if (attempts) args.push('--max-attempts', String(attempts));
    if (opts.backend) args.push('--backend', String(opts.backend));
    if (opts.out) args.push('--out', String(opts.out));
    if (opts.annotatedOut) args.push('--annotated-out', String(opts.annotatedOut));
    return runCli(args, true);
  };

  /** Platform/device manifest from `sofuu ui profiles`. */
  emu.profiles = function () {
    return runCli(['ui', 'profiles']).then(function (manifest) {
      return manifest.profiles ? manifest : { profiles: manifest };
    });
  };

  function sessionFrom(id) {
    var s = sessions[String(id || '')];
    if (!s) throw new Error('ui_emu: unknown session `' + String(id || '') + '`');
    if (s.closed) throw new Error('ui_emu: session `' + id + '` is closed');
    return s;
  }

  function runActions(s, list) {
    var p = Promise.resolve(null);
    for (var i = 0; i < list.length; i++) {
      (function (action) {
        p = p.then(function () { return runAction(s, action); });
      })(list[i]);
    }
    return p;
  }

  function runAction(s, action) {
    if (!action || typeof action !== 'object') {
      return Promise.reject(new Error('ui_emu: action must be an object'));
    }
    var type = String(action.type || (action.id ? 'tap' : 'wait_settled'));
    switch (type) {
      case 'tap':
        return action.id ? s.tap(action.id) : s.tapAt(action.x, action.y);
      case 'tap_at':
      case 'tapAt':
        return s.tapAt(action.x, action.y);
      case 'pointer':
        return s.pointer(action.action, action.x, action.y, action.button);
      case 'drag':
      case 'swipe':
        return s.drag(action.from, action.to, action);
      case 'scroll':
        return s.scroll(action);
      case 'key':
        return s.key(action.key, action.modifiers);
      case 'text':
      case 'text_input':
        return s.text(action.text);
      case 'paste':
        return s.paste(action.text);
      case 'type':
        return action.id ? s.type(action.id, action.text) : s.text(action.text);
      case 'submit':
        return s.submit(action.id, action.text);
      case 'wait_settled':
        return s.waitSettled(action.timeout_ms);
      case 'wait':
        return s.wait(action.wait !== undefined ? action.wait :
          (action.settled ? 'settled' : action.ms));
      case 'state':
        return s.state().then(function (state) {
          action.state = state;
          return state;
        });
      case 'assert':
        return s.assert(action.assert || action);
      case 'set_env':
        return s.setEnv(action);
      case 'keyboard':
        return s.setKeyboard(action.open !== false);
      case 'back':
        return s.back();
      case 'action':
        return s._action(action.action);
      default:
        return Promise.reject(new Error('ui_emu: unknown action `' + type + '`'));
    }
  }

  var OPEN_SCHEMA = {
    type: 'object',
    properties: {
      app: { type: 'string', description: 'App entry file (JS) that mounts a sofuu.ui surface' },
      platform: { type: 'string', enum: ['ios', 'android', 'macos', 'windows', 'linux'] },
      device: { type: 'string', description: 'Device preset id (see ui_emu_profiles)' },
      theme: { type: 'string', enum: ['light', 'dark'] },
      orientation: { type: 'string', enum: ['portrait', 'landscape'] },
      keyboard: { type: 'boolean', description: 'Composite the software keyboard' },
      scenario: { type: 'string', description: 'Scenario name or alternate entry file' },
      props: { type: 'object', description: 'Preview props exposed as __sofuu_emu_props' },
      headless: { type: 'boolean', description: 'false launches the interactive window' },
      watch: { type: 'boolean', description: 'Interactive window hot-reloads on change' },
      scale: { type: 'number', description: 'Cap the physical pixel scale' },
      mock: { type: 'boolean', description: 'Stub fetch/sofuu.ai locally (no network)' },
      offline: { type: 'boolean', description: 'Reject unmocked fetches with E_EMU_OFFLINE' },
      mockConfig: { type: 'object', description: 'Mocked routes: {routes:[{url,method,status,json|text}]}' },
      slowmo: { type: 'number', description: 'Interactive pump pace (2 = half speed)' },
      design: { type: 'boolean', description: 'Start in Design Mode (emulator only)' },
      designDoc: { type: 'string', description: 'Design document path (default: sibling *.design.json)' },
      designNoDoc: { type: 'boolean', description: 'Do not load a design document' },
      designAutosave: { type: 'boolean', description: 'Save the design document after committed edits' },
    },
    required: ['app'],
  };

  var INTERACT_SCHEMA = {
    type: 'object',
    properties: {
      session: { type: 'string' },
      type: {
        type: 'string',
        description: 'tap|tap_at|pointer|drag|swipe|scroll|key|text|paste|type|submit|wait|wait_settled|state|assert|set_env|keyboard|back|action',
      },
      id: { type: 'string' },
      x: { type: 'number' },
      y: { type: 'number' },
      action: { type: 'string' },
      from: { type: 'array', items: { type: 'number' } },
      to: { type: 'array', items: { type: 'number' } },
      point: { type: 'array', items: { type: 'number' } },
      steps: { type: 'number' },
      duration_ms: { type: 'number' },
      dx: { type: 'number' },
      dy: { type: 'number' },
      key: { type: 'string' },
      modifiers: { type: 'number' },
      text: { type: 'string' },
      open: { type: 'boolean' },
      timeout_ms: { type: 'number' },
      assert: { type: 'object' },
      actions: {
        type: 'array',
        description: 'Array of action objects; each may use any field above',
        items: { type: 'object' },
      },
      mode: { type: 'string', enum: ['clean', 'annotated'] },
      path: { type: 'string', description: 'PNG path (defaults to a temp file)' },
    },
    required: ['session'],
  };

  var SHOT_SCHEMA = {
    type: 'object',
    properties: {
      session: { type: 'string' },
      path: { type: 'string', description: 'PNG output path' },
      mode: { type: 'string', enum: ['clean', 'annotated'] },
      audit_json: { type: 'string', description: 'Also write the AuditReport JSON here' },
    },
    required: ['session'],
  };

  var ENV_SCHEMA = {
    type: 'object',
    properties: {
      session: { type: 'string' },
      platform: { type: 'string', enum: ['ios', 'android', 'macos', 'windows', 'linux'] },
      device: { type: 'string' },
      theme: { type: 'string', enum: ['light', 'dark'] },
      orientation: { type: 'string', enum: ['portrait', 'landscape'] },
      keyboard: { type: 'boolean' },
      scenario: { type: 'string' },
      props: { type: 'object' },
      scale: { type: 'number' },
      mock: { type: 'boolean' },
      offline: { type: 'boolean' },
      mockConfig: { type: 'object' },
      slowmo: { type: 'number' },
    },
    required: ['session'],
  };

  var CLOSE_SCHEMA = {
    type: 'object',
    properties: {
      session: { type: 'string' },
    },
    required: ['session'],
  };

  var DESIGN_SCHEMA = {
    type: 'object',
    properties: {
      session: { type: 'string' },
      action: {
        type: 'string',
        description: 'state|select|select_all|toggle_select|move|align|distribute|frame|save|revert|reload|prune|autosave|undo|redo|delete|duplicate|preview|export|panel_press',
      },
      key: { type: 'string' },
      id: { type: 'string', description: 'Node id or GPU panel control id (panel_press)' },
      keys: { type: 'array', items: { type: 'string' } },
      add: { type: 'boolean', description: 'Append to the current selection' },
      dx: { type: 'number' },
      dy: { type: 'number' },
      x: { type: 'number' },
      y: { type: 'number' },
      w: { type: 'number' },
      h: { type: 'number' },
      frame: { type: 'array', items: { type: 'number' }, description: '[x,y,w,h]' },
      align: { type: 'string', enum: ['left', 'center', 'right', 'top', 'middle', 'bottom'] },
      axis: { type: 'string', enum: ['horizontal', 'vertical'] },
      on: { type: 'boolean' },
      entry: { type: 'string', description: 'Catalog entry for insert/library_pick' },
      index: { type: 'number' },
      path: { type: 'string', description: 'Output path for action=export' },
    },
    required: ['session', 'action'],
  };

  /**
   * Built-in MCP tool server (`sofuu ui mcp`).
   *
   * Tools: ui_emu_open, ui_emu_interact, ui_emu_screenshot, ui_emu_set_env,
   * ui_emu_design, ui_emu_verify, ui_emu_close, ui_emu_profiles. Every open/
   * interact/screenshot returns the full AuditReport so an agent can gate on
   * `audit.summary.errors`; `ui_emu_design` returns `state_json.design`;
   * `ui_emu_verify` runs the bounded repair loop and returns the
   * `ui-contract-v1` VerifyReport.
   */
  emu.mcp = function (opts) {
    if (!sofuu.mcp || typeof sofuu.mcp.serve !== 'function') {
      throw new Error('sofuu.emu.mcp: sofuu.mcp.serve is unavailable in this runtime');
    }
    opts = opts || {};
    var server = sofuu.mcp.serve({
      name: opts.name || 'sofuu-ui-emu',
      version: opts.version || '2.0.0',
    });
    var lastApp = opts.app || '';

    server.tool('ui_emu_open', {
      description: 'Open a persistent emulator session for an app and return its initial audit.',
      schema: OPEN_SCHEMA,
    }, function (args) {
      args = args || {};
      var app = args.app || lastApp;
      if (!app) throw new Error('ui_emu_open requires `app`');
      lastApp = app;
      var s = makeSession(app, args);
      return s.ready.then(function () {
        return s.screenshot(tmpPath('open'), { mode: 'clean' });
      }).then(function (capture) {
        return {
          session: s.id,
          app: app,
          platform: capture.platform || s.env.platform,
          device: capture.device || s.env.device,
          env: s.envInfo(),
          initial: reportPayload(capture),
        };
      }, function (e) {
        s.close();
        throw e;
      });
    });

    server.tool('ui_emu_interact', {
      description: 'Apply emulator-native input/state/assert actions and return the resulting audit.',
      schema: INTERACT_SCHEMA,
    }, function (args) {
      args = args || {};
      var s = sessionFrom(args.session);
      var list = Array.isArray(args.actions) ? args.actions : null;
      if (!list) {
        var action = copyObject(args);
        delete action.session;
        delete action.mode;
        delete action.path;
        list = [action];
      }
      var mode = args.mode === 'annotated' ? 'annotated' : 'clean';
      var out = args.path || tmpPath('interact');
      return s.ready.then(function () {
        return runActions(s, list);
      }).then(function () {
        return s.screenshot(out, { mode: mode });
      }).then(function (capture) {
        var payload = reportPayload(capture);
        payload.session = s.id;
        payload.platform = capture.platform || s.env.platform;
        payload.device = capture.device || s.env.device;
        payload.env = s.envInfo();
        return payload;
      });
    });

    server.tool('ui_emu_screenshot', {
      description: 'Capture a clean/annotated PNG of the current frame plus the AuditReport.',
      schema: SHOT_SCHEMA,
    }, function (args) {
      args = args || {};
      var s = sessionFrom(args.session);
      return s.ready.then(function () {
        return s.screenshot(args.path || tmpPath('shot'), { mode: args.mode || 'annotated' });
      }).then(function (capture) {
        var payload = reportPayload(capture);
        payload.session = s.id;
        payload.platform = capture.platform || s.env.platform;
        payload.device = capture.device || s.env.device;
        payload.env = s.envInfo();
        return payload;
      });
    });

    server.tool('ui_emu_set_env', {
      description: 'Change platform/device/theme/orientation/keyboard for the running session.',
      schema: ENV_SCHEMA,
    }, function (args) {
      args = args || {};
      var s = sessionFrom(args.session);
      return s.setEnv(args).then(function () {
        return {
          session: s.id,
          env: s.envInfo(),
          hint: 'Call ui_emu_interact with wait_settled or ui_emu_screenshot to render the new environment.',
        };
      });
    });

    server.tool('ui_emu_design', {
      description: 'Run a Design Mode command (select/move/align/distribute/frame/save/prune) and return the design state.',
      schema: DESIGN_SCHEMA,
    }, function (args) {
      args = args || {};
      var s = sessionFrom(args.session);
      var action = String(args.action || 'state');
      var body = copyObject(args);
      delete body.session;
      delete body.action;
      if (body.w !== undefined && body.width === undefined) body.width = body.w;
      if (body.h !== undefined && body.height === undefined) body.height = body.h;
      if (Array.isArray(body.frame) && body.frame.length === 4) {
        if (body.x === undefined) body.x = Number(body.frame[0]);
        if (body.y === undefined) body.y = Number(body.frame[1]);
        if (body.width === undefined) body.width = Number(body.frame[2]);
        if (body.height === undefined) body.height = Number(body.frame[3]);
        delete body.frame;
      }
      return s.ready.then(function () {
        return s.designAction(action, body);
      }).then(function (reply) {
        return {
          session: s.id,
          action: action,
          result: reply,
          state: (reply && reply.state) ? reply.state : null,
        };
      });
    });

    server.tool('ui_emu_verify', {
      description: 'Run the bounded AI repair loop (ui-contract-v1) on a scene + candidate patches; returns diagnostics, attempt history and validated suggested patches.',
      schema: {
        type: 'object',
        properties: {
          app: { type: 'object', description: 'Scene IR (the last-known-good scene)' },
          config: { type: 'object', description: 'EmulatorConfig (platform, device, theme, ...)' },
          patches: { type: 'array', items: { type: 'object' }, description: 'Candidate ScenePatch[] to apply' },
          max_attempts: { type: 'number', description: 'Attempt budget 1..=5 (default 3)' },
          auto_fix: { type: 'boolean', description: 'Apply auto-fixable suggested patches automatically' },
          out: { type: 'string', description: 'Clean PNG output path' },
          annotated_out: { type: 'string', description: 'Annotated PNG output path' },
          scale_limit: { type: 'number' },
        },
        required: ['app'],
      },
    }, function (args) {
      args = args || {};
      return emu.verify(args, args);
    });

    server.tool('ui_emu_close', {
      description: 'Close an emulator session and release its process.',
      schema: CLOSE_SCHEMA,
    }, function (args) {
      args = args || {};
      var s = sessionFrom(args.session);
      s.close();
      return { session: args.session, closed: true };
    });

    server.tool('ui_emu_profiles', {
      description: 'List the five platform profiles, device presets, sizes and touch rules.',
      schema: { type: 'object', properties: {} },
    }, function () {
      return emu.profiles();
    });

    return server;
  };

  emu._sessions = function () {
    var out = [];
    for (var id in sessions) {
      if (Object.prototype.hasOwnProperty.call(sessions, id)) out.push(sessions[id].envInfo());
    }
    return out;
  };

  sofuu.emu = emu;
})();
