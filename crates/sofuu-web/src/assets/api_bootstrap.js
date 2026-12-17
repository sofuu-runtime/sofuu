// sofuu-web API route / server action bootstrap (QuickJS).
// Input: globalThis.__SOFUU_API_INPUT__ (JSON string).
// Output: globalThis.__SOFUU_API_RESULT__ (JSON string).

import "/_sofuu/web.js";

function __sofuuApiResult(v) {
  globalThis.__SOFUU_API_RESULT__ = JSON.stringify(v);
}

function __sofuuHeaderPairs(headers) {
  var out = [];
  if (!headers) return out;
  if (typeof headers.forEach === "function") {
    headers.forEach(function (v, k) { out.push([String(k), String(v)]); });
    return out;
  }
  if (Array.isArray(headers)) {
    for (var i = 0; i < headers.length; i++) out.push([String(headers[i][0]), String(headers[i][1])]);
    return out;
  }
  var ks = Object.keys(headers);
  for (var j = 0; j < ks.length; j++) out.push([String(ks[j]), String(headers[ks[j]])]);
  return out;
}

async function __sofuuNormalizeResponse(res) {
  if (res === undefined || res === null) return { status: 204, headers: [], body: "" };
  if (typeof Response !== "undefined" && res instanceof Response) {
    var body = "";
    try { body = await res.text(); } catch (e) { body = ""; }
    return { status: res.status, headers: __sofuuHeaderPairs(res.headers), body: body };
  }
  if (typeof res === "string") {
    return { status: 200, headers: [["content-type", "text/plain; charset=utf-8"]], body: res };
  }
  if (typeof res === "object" && typeof res.status === "number" && typeof res.text === "function") {
    var b2 = "";
    try { b2 = await res.text(); } catch (e) {}
    return { status: res.status, headers: __sofuuHeaderPairs(res.headers), body: b2 };
  }
  var json = "";
  try { json = JSON.stringify(res); } catch (e) { json = String(res); }
  return { status: 200, headers: [["content-type", "application/json; charset=utf-8"]], body: json };
}

// ---- middleware (middleware.ts / middleware.js) ----------------------------------
if (typeof globalThis.NextResponse === "undefined" && typeof Response !== "undefined") {
  class NextResponse extends Response {
    static next(init) {
      var r = new Response(null, { status: 200, headers: (init && init.headers) || {} });
      r.headers.set("x-middleware-next", "1");
      return r;
    }
    static rewrite(destination, init) {
      var r = new Response(null, { status: 200, headers: (init && init.headers) || {} });
      r.headers.set("x-middleware-rewrite", String(destination));
      return r;
    }
    static redirect(destination, init) {
      var status = (init && init.status) || 307;
      return new Response(null, { status: status, headers: { location: String(destination) } });
    }
  }
  globalThis.NextResponse = NextResponse;
}

function __sofuuMatcherHit(matcher, pathname) {
  if (matcher === undefined || matcher === null) return true;
  var list = Array.isArray(matcher) ? matcher : [matcher];
  for (var i = 0; i < list.length; i++) {
    var src = typeof list[i] === "string" ? list[i] : (list[i] && (list[i].source || list[i].pattern) || "");
    if (!src) continue;
    var re = "";
    for (var j = 0; j < src.length; j++) {
      var c = src.charAt(j);
      if (c === "*") re += ".*";
      else if (c === ":") {
        var k = j + 1;
        while (k < src.length && /[A-Za-z0-9_]/.test(src.charAt(k))) k++;
        if (k > j + 1) { re += "[^/]+"; j = k - 1; } else re += ":";
      } else if (".+?^$()[]{}|\\".indexOf(c) >= 0) re += "\\" + c;
      else re += c;
    }
    try { if (new RegExp("^" + re + "$").test(pathname)) return true; } catch (e) {}
  }
  return false;
}

async function __sofuuMiddlewareMain(mod, input) {
  var fn = (typeof mod.middleware === "function" && mod.middleware) || (typeof mod.default === "function" && mod.default) || null;
  if (!fn) { __sofuuApiResult({ ok: true, kind: "next" }); return; }
  var pathname = input.path || "/";
  try { pathname = new URL(input.url).pathname; } catch (e) {}
  var matcher = mod.matcher !== undefined ? mod.matcher : (mod.config && mod.config.matcher);
  if (!__sofuuMatcherHit(matcher, pathname)) { __sofuuApiResult({ ok: true, kind: "next" }); return; }
  var method = String(input.method || "GET").toUpperCase();
  var req = new Request(input.url, {
    method: method,
    headers: input.headers || [],
    body: input.body === undefined || input.body === null || method === "GET" || method === "HEAD" ? undefined : input.body,
  });
  var out = await fn(req, { params: {} });
  if (out === undefined || out === null) { __sofuuApiResult({ ok: true, kind: "next" }); return; }
  if (typeof Response !== "undefined" && out instanceof Response) {
    if (out.headers.get("x-middleware-next") !== null) { __sofuuApiResult({ ok: true, kind: "next" }); return; }
    var rw = out.headers.get("x-middleware-rewrite");
    if (rw) { __sofuuApiResult({ ok: true, kind: "rewrite", url: rw }); return; }
    var nb = await __sofuuNormalizeResponse(out);
    __sofuuApiResult({ ok: true, kind: "response", status: nb.status, headers: nb.headers, body: nb.body });
    return;
  }
  if (typeof out === "object") {
    if (typeof out.rewrite === "string") { __sofuuApiResult({ ok: true, kind: "rewrite", url: out.rewrite }); return; }
    if (typeof out.redirect === "string") { __sofuuApiResult({ ok: true, kind: "response", status: out.status || 307, headers: [["location", out.redirect]], body: "" }); return; }
    if (out.next === true && out.status === undefined) { __sofuuApiResult({ ok: true, kind: "next" }); return; }
    var nj = await __sofuuNormalizeResponse(out);
    __sofuuApiResult({ ok: true, kind: "response", status: nj.status, headers: nj.headers, body: nj.body });
    return;
  }
  if (typeof out === "string") {
    __sofuuApiResult({ ok: true, kind: "response", status: 200, headers: [["content-type", "text/plain; charset=utf-8"]], body: out });
    return;
  }
  __sofuuApiResult({ ok: true, kind: "next" });
}

async function __sofuuApiMain() {
  if (typeof globalThis.queueMicrotask !== "function") {
    globalThis.queueMicrotask = function (fn) { Promise.resolve().then(fn); };
  }
  var input = globalThis.__SOFUU_API_INPUT__ || {};
  var mod = null;
  try {
    mod = await import(input.module);
  } catch (e) {
    __sofuuApiResult({ ok: false, code: "E_API_IMPORT", message: String((e && (e.stack || e.message)) || e) });
    return;
  }
  try {
    if (input.middleware) {
      await __sofuuMiddlewareMain(mod, input);
      return;
    }
    if (input.kind === "action") {
      var fn = mod[input.export];
      if (typeof fn !== "function") {
        __sofuuApiResult({ ok: false, code: "E_ACTION_MISSING", message: "Server action \"" + input.export + "\" was not found in " + input.module });
        return;
      }
      var result = await fn.apply(null, input.args || []);
      if (typeof Response !== "undefined" && result instanceof Response) {
        var nb = await __sofuuNormalizeResponse(result);
        __sofuuApiResult({ ok: true, result: nb.body, status: nb.status, headers: nb.headers });
        return;
      }
      __sofuuApiResult({ ok: true, result: result === undefined ? null : result });
      return;
    }
    // API route dispatch: method export first, then default.
    var method = String(input.method || "GET").toUpperCase();
    var handler = null;
    if (typeof mod[method] === "function") handler = mod[method];
    else if (method === "HEAD" && typeof mod["GET"] === "function") handler = mod["GET"];
    else if (typeof mod.default === "function") handler = mod.default;
    if (!handler) {
      var allow = [];
      var names = ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"];
      for (var i = 0; i < names.length; i++) if (typeof mod[names[i]] === "function") allow.push(names[i]);
      __sofuuApiResult({ ok: true, status: 405, headers: [["allow", allow.join(", ")], ["content-type", "application/json; charset=utf-8"]], body: JSON.stringify({ error: "Method Not Allowed", method: method, allow: allow }) });
      return;
    }
    var req = new Request(input.url, {
      method: method,
      headers: input.headers || [],
      body: input.body === undefined || input.body === null || method === "GET" || method === "HEAD" ? undefined : input.body,
    });
    var ctx = { params: input.params || {}, req: req };
    var out = await handler(req, ctx);
    var norm = await __sofuuNormalizeResponse(out);
    __sofuuApiResult({ ok: true, status: norm.status, headers: norm.headers, body: norm.body });
  } catch (e) {
    __sofuuApiResult({ ok: false, code: "E_API_HANDLER", message: String((e && (e.stack || e.message)) || e) });
  }
}

__sofuuApiMain().catch(function (e) {
  __sofuuApiResult({ ok: false, code: "E_API_BOOT", message: String((e && (e.stack || e.message)) || e) });
});
