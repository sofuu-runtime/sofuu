// sofuu-web SSR bootstrap. Executed in a fresh QuickJS context by ssr.rs.
// Input: globalThis.__SOFUU_SSR_INPUT__ (JSON string).
// Output: globalThis.__SOFUU_SSR_RESULT__ (JSON string).

import * as UI from "/_sofuu/ui.js";
import "/_sofuu/web.js";

function __sofuuSsrEnv(input) {
  var g = globalThis;
  if (typeof g.queueMicrotask !== "function") {
    g.queueMicrotask = function (fn) { Promise.resolve().then(fn); };
  }
  if (typeof g.requestAnimationFrame !== "function") {
    g.requestAnimationFrame = function () { return 0; };
    g.cancelAnimationFrame = function () {};
  }
  if (typeof g.setTimeout !== "function") {
    g.setTimeout = function () { return 0; };
    g.clearTimeout = function () {};
  }
  var path = input.path || "/";
  var search = input.search || "";
  var loc = {
    pathname: path,
    search: search,
    hash: "",
    href: "http://localhost" + path + search,
    origin: "http://localhost",
    protocol: "http:",
    host: "localhost",
    hostname: "localhost",
    port: "",
    reload: function () {},
  };
  var w = {
    location: loc,
    history: {
      pushState: function () {},
      replaceState: function () {},
      back: function () {},
      forward: function () {},
      state: null,
    },
    addEventListener: function () {},
    removeEventListener: function () {},
    scrollTo: function () {},
    scrollIntoView: function () {},
    navigator: { userAgent: "sofuu-ssr" },
    innerWidth: 1280,
    innerHeight: 720,
    requestAnimationFrame: g.requestAnimationFrame,
    cancelAnimationFrame: g.cancelAnimationFrame,
    setTimeout: g.setTimeout,
    clearTimeout: g.clearTimeout,
    queueMicrotask: g.queueMicrotask,
  };
  g.window = w;
  g.location = loc;
  g.navigator = w.navigator;
  g.requestAnimationFrame = w.requestAnimationFrame;
  g.cancelAnimationFrame = w.cancelAnimationFrame;
  g.setTimeout = w.setTimeout;
  g.clearTimeout = w.clearTimeout;
  if (typeof g.document === "undefined") {
    g.document = {
      title: "",
      head: null,
      body: null,
      documentElement: { lang: "en" },
      activeElement: null,
      addEventListener: function () {},
      removeEventListener: function () {},
      getElementById: function () { return null; },
      querySelector: function () { return null; },
      querySelectorAll: function () { return []; },
      createElement: function () { return { setAttribute: function () {}, appendChild: function () {}, style: {}, textContent: "", innerHTML: "" }; },
      createElementNS: function () { return {}; },
      createTextNode: function (t) { return { nodeType: 3, textContent: t }; },
      createDocumentFragment: function () { return {}; },
    };
  }
}

function __sofuuSsrCss() {
  var store = globalThis.__SOFUU_CSS_STORE__ || {};
  var out = {};
  var keys = Object.keys(store);
  for (var i = 0; i < keys.length; i++) out[keys[i]] = String(store[keys[i]]);
  return out;
}

function __sofuuSsrResult(v) {
  globalThis.__SOFUU_SSR_RESULT__ = JSON.stringify(v);
}

function __sofuuErrText(e) {
  if (e === null || e === undefined) return String(e);
  if (typeof e === "string") return e;
  var head = "";
  if (e.name) head += String(e.name);
  if (e.message) head += (head ? ": " : "") + String(e.message);
  var stack = e.stack ? String(e.stack) : "";
  if (head && stack) return head + "\n" + stack;
  return head || stack || String(e);
}

async function __sofuuSsrMain() {
  var input = globalThis.__SOFUU_SSR_INPUT__ || {};
  __sofuuSsrEnv(input);
  var data = input.data || {};
  var entry = null;
  try {
    entry = await import(input.entry);
  } catch (e) {
    __sofuuSsrResult({
      ok: false,
      code: "E_SSR_IMPORT",
      message: __sofuuErrText(e),
    });
    return;
  }
  try {
    var ctx = { params: data.params || {}, searchParams: data.searchParams || {} };
    var baseMeta = Object.assign({}, entry.metadata || {});
    if (typeof entry.generateMetadata === "function") {
      var gen = await entry.generateMetadata(ctx);
      if (gen && typeof gen === "object") baseMeta = Object.assign(baseMeta, gen);
    }
    if (!baseMeta.title && typeof entry.metadata === "object") baseMeta.title = entry.metadata.title;
    var tree = UI.__sofuu_compose(entry, data);
    if (input.stream) {
      // True streaming: render the shell synchronously (Suspense fallbacks),
      // publish HEAD, then yield one chunk per boundary as promises settle.
      // The host reads __SOFUU_SSR_CHUNK__ and calls the gate resolver.
      var stream = UI.renderToStream(tree);
      globalThis.__SOFUU_SSR_HEAD__ = JSON.stringify({ ok: true, metadata: baseMeta, css: __sofuuSsrCss(), status: 200 });
      var reader = stream.getReader();
      var dec = typeof TextDecoder !== "undefined" ? new TextDecoder() : null;
      while (true) {
        var rr = await reader.read();
        if (rr.done) break;
        var chunk = rr.value;
        if (typeof chunk !== "string") chunk = dec ? dec.decode(chunk, { stream: true }) : String(chunk);
        globalThis.__SOFUU_SSR_CHUNK__ = chunk;
        await new Promise(function (resolve) { globalThis.__sofuuStreamGate__ = resolve; });
      }
      globalThis.__SOFUU_SSR_STREAM_DONE__ = JSON.stringify({ ok: true });
      return;
    }
    var html = UI.renderToString(tree);
    __sofuuSsrResult({
      ok: true,
      html: html,
      metadata: baseMeta,
      css: __sofuuSsrCss(),
      status: 200,
    });
  } catch (e) {
    if (e && e.__sofuuRedirect) {
      __sofuuSsrResult({
        ok: true,
        html: "",
        metadata: {},
        css: {},
        status: e.status || 307,
        redirect: String(e.url || e.location || "/"),
      });
      return;
    }
    if (e && e.__sofuuNotFound) {
      if (typeof entry.notFound === "function") {
        try {
          var nfEntry = Object.assign({}, entry, { page: entry.notFound, loading: null, error: null });
          var nfHtml = UI.renderToString(UI.__sofuu_compose(nfEntry, data));
          __sofuuSsrResult({
            ok: true,
            html: nfHtml,
            metadata: Object.assign({}, entry.metadata || {}, { title: (entry.metadata && entry.metadata.title ? entry.metadata.title + " - " : "") + "Not Found" }),
            css: __sofuuSsrCss(),
            status: 404,
          });
          return;
        } catch (e2) {
          e = e2;
        }
      } else {
        __sofuuSsrResult({ ok: true, html: "<main><h1>404</h1><p>Page not found.</p></main>", metadata: { title: "Not Found" }, css: {}, status: 404 });
        return;
      }
    }
    __sofuuSsrResult({
      ok: false,
      code: "E_SSR_RENDER",
      message: __sofuuErrText(e),
    });
  }
}

__sofuuSsrMain().catch(function (e) {
  __sofuuSsrResult({
    ok: false,
    code: "E_SSR_BOOT",
    message: __sofuuErrText(e),
  });
});