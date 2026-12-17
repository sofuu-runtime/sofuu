// sofuu-web client entry: hydrate the SSR tree, then connect the dev HMR socket.
import * as UI from "/_sofuu/ui.js";
import "/_sofuu/web.js";

function __sofuuShowOverlay(title, detail) {
  if (typeof document === "undefined" || !document.body) return;
  var old = document.getElementById("sofuu-error-overlay");
  if (old) old.remove();
  var box = document.createElement("div");
  box.id = "sofuu-error-overlay";
  box.setAttribute("style", "position:fixed;z-index:2147483647;left:0;right:0;bottom:0;max-height:60vh;overflow:auto;background:#1b1b1f;color:#ffd7d7;font:13px/1.5 ui-monospace,Menlo,monospace;padding:16px 20px;border-top:3px solid #e5484d;white-space:pre-wrap;");
  var head = document.createElement("div");
  head.setAttribute("style", "font-weight:700;color:#ff7b72;margin-bottom:6px;");
  head.textContent = "sofuu-web: " + title;
  var body = document.createElement("div");
  body.textContent = detail || "";
  var close = document.createElement("button");
  close.textContent = "Dismiss";
  close.setAttribute("style", "position:absolute;right:14px;top:12px;background:#333;color:#eee;border:1px solid #555;border-radius:4px;padding:2px 8px;cursor:pointer;");
  close.onclick = function () { box.remove(); };
  box.appendChild(close);
  box.appendChild(head);
  box.appendChild(body);
  document.body.appendChild(box);
}

function __sofuuClearOverlay() {
  var old = document.getElementById("sofuu-error-overlay");
  if (old) old.remove();
}

function __sofuuSetupErrors() {
  if (typeof window === "undefined" || typeof window.addEventListener !== "function") return;
  window.addEventListener("error", function (ev) {
    var m = ev && ev.error ? (ev.error.stack || ev.error.message) : (ev && ev.message);
    __sofuuShowOverlay("runtime error", String(m || "unknown error"));
  });
  window.addEventListener("unhandledrejection", function (ev) {
    var r = ev && ev.reason;
    __sofuuShowOverlay("unhandled rejection", String((r && (r.stack || r.message)) || r));
  });
}

// --- HMR state (module-local) -----------------------------------------------
// data: the JSON from #__SOFUU_DATA__; entry: current route entry module;
// tree: the last vnode tree we rendered (roots expose _hooks for Fast Refresh).
var __sofuuHmr = { data: null, entry: null, tree: null, ready: false, version: 0 };

export function __sofuuWithVersion(url, version) {
  if (!version) return url;
  return url + (url.indexOf("?") >= 0 ? "&" : "?") + "t=" + version;
}

function __sofuuHmrRender(entry, data, snap) {
  var tree = UI.__sofuu_compose(entry, data);
  var restored = false;
  try { restored = !!UI.__sofuu_hmr_restore(tree, snap); } catch (e) {}
  var root = document.getElementById("root");
  if (root) UI.render(tree, root);
  __sofuuHmr.entry = entry;
  __sofuuHmr.tree = tree;
  globalThis.__SOFUU_READY__ = true;
  return restored;
}

export async function __sofuuApplyJsUpdate(msg) {
  if (!__sofuuHmr.ready || !__sofuuHmr.data) { window.location.reload(); return; }
  var snap = null;
  try { snap = UI.__sofuu_hmr_snapshot(__sofuuHmr.tree); } catch (e) {}
  var nextUrl = __sofuuWithVersion(__sofuuHmr.data.entry, msg.version);
  try {
    var entry = await import(nextUrl);
    var restored = __sofuuHmrRender(entry, __sofuuHmr.data, snap);
    __sofuuHmr.version = msg.version || 0;
    __sofuuClearOverlay();
    if (typeof console !== "undefined") console.log("[sofuu-web] hot update applied" + (restored ? " (state preserved)" : ""));
  } catch (e) {
    __sofuuShowOverlay("hot update failed", String((e && (e.stack || e.message)) || e));
  }
}

export function __sofuuApplyHmrMessage(msg) {
  if (!msg || !msg.type) return;
  if (msg.type === "full-reload" || msg.type === "reload") {
    window.location.reload();
  } else if (msg.type === "css-update") {
    UI.__sofuu_css(msg.id || "css-live", msg.css || "");
  } else if (msg.type === "js-update") {
    return __sofuuApplyJsUpdate(msg);
  } else if (msg.type === "error") {
    __sofuuShowOverlay("build error", String(msg.message || msg.error || ""));
  } else if (msg.type === "clear-error") {
    __sofuuClearOverlay();
  } else if (msg.type === "server-update") {
    if (typeof console !== "undefined") console.log("[sofuu-web] server modules updated", msg.path || "");
  }
}

function __sofuuConnectHmr() {
  if (typeof window === "undefined" || typeof WebSocket === "undefined") return;
  if (window.__SOFUU_DEV__ !== true) return;
  var proto = window.location.protocol === "https:" ? "wss://" : "ws://";
  var url = proto + window.location.host + "/_sofuu/ws";
  var retry = 0;
  var connect = function () {
    var ws;
    try { ws = new WebSocket(url); } catch (e) { return; }
    ws.onopen = function () { retry = 0; };
    ws.onmessage = function (ev) {
      var msg = null;
      try { msg = JSON.parse(ev.data); } catch (e) { return; }
      try { var p = __sofuuApplyHmrMessage(msg); if (p && p.catch) p.catch(function (e) { __sofuuShowOverlay("hot update failed", String(e)); }); } catch (e) {
        __sofuuShowOverlay("hot update failed", String((e && (e.stack || e.message)) || e));
      }
    };
    ws.onclose = function () {
      retry++;
      var wait = Math.min(5000, 250 * retry);
      window.setTimeout(connect, wait);
    };
    ws.onerror = function () {};
  };
  connect();
}

async function __sofuuClientMain() {
  __sofuuSetupErrors();
  __sofuuConnectHmr();
  if (globalThis.__SOFUU_NO_HYDRATE__) return;
  var el = document.getElementById("__SOFUU_DATA__");
  var data = {};
  try { data = JSON.parse(el ? el.textContent : "{}"); } catch (e) {}
  if (!data.entry) return;
  __sofuuHmr.data = data;
  try {
    var entry = await import(data.entry);
    var tree = UI.__sofuu_compose(entry, data);
    var root = document.getElementById("root");
    if (root) UI.hydrate(tree, root);
    __sofuuHmr.entry = entry;
    __sofuuHmr.tree = tree;
    __sofuuHmr.ready = true;
    globalThis.__SOFUU_READY__ = true;
  } catch (e) {
    __sofuuShowOverlay("hydration failed", String((e && (e.stack || e.message)) || e));
    throw e;
  }
}

if (typeof window !== "undefined") {
  window.__sofuuHmr = __sofuuHmr;
  window.__sofuuApplyHmrMessage = __sofuuApplyHmrMessage;
}

__sofuuClientMain().catch(function (e) {
  __sofuuShowOverlay("bootstrap error", String((e && (e.stack || e.message)) || e));
});
