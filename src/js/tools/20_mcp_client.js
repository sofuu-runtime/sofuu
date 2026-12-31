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

