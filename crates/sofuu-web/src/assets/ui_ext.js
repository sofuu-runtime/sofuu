
// ============================================================================
// sofuu-web SSR + hydration extension, appended to the core UI runtime.
// Same module scope: shares h, Fragment, currentComponent, hookIndex, render.
// ============================================================================

export function Suspense(props) {
  return props && props.fallback !== undefined && props.children === undefined ? props.fallback : (props ? props.children : null);
}
Suspense.__sofuuSuspense = true;

export function ErrorBoundary(props) {
  return props ? props.children : null;
}
ErrorBoundary.__sofuuErrorBoundary = true;

export function notFound() {
  var e = new Error("SOFUU_NOT_FOUND");
  e.__sofuuNotFound = true;
  throw e;
}

export function redirect(url, status) {
  var e = new Error("SOFUU_REDIRECT");
  e.__sofuuRedirect = String(url);
  e.__sofuuStatus = status || 307;
  e.url = String(url);
  e.location = String(url);
  e.status = e.__sofuuStatus;
  throw e;
}

export function isNotFoundError(e) {
  return !!(e && e.__sofuuNotFound);
}

var __sofuuVoid = new Set(["area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"]);
var __sofuuUnitless = new Set(["animationIterationCount", "aspectRatio", "borderImageOutset", "borderImageSlice", "borderImageWidth", "boxFlex", "boxFlexGroup", "boxOrdinalGroup", "columnCount", "columns", "flex", "flexGrow", "flexPositive", "flexShrink", "flexNegative", "flexOrder", "gridArea", "gridRow", "gridRowEnd", "gridRowSpan", "gridRowStart", "gridColumn", "gridColumnEnd", "gridColumnSpan", "gridColumnStart", "fontWeight", "lineClamp", "lineHeight", "opacity", "order", "orphans", "tabSize", "widows", "zIndex", "zoom", "fillOpacity", "floodOpacity", "stopOpacity", "strokeDasharray", "strokeDashoffset", "strokeMiterlimit", "strokeOpacity", "strokeWidth"]);

function __sofuuEscText(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}
function __sofuuEscAttr(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}
function __sofuuStyleStr(style) {
  if (style === null || style === undefined) return "";
  if (typeof style === "string") return style;
  var out = [];
  for (var k in style) {
    if (!Object.prototype.hasOwnProperty.call(style, k)) continue;
    var v = style[k];
    if (v === null || v === undefined || v === false) continue;
    var name = k.indexOf("-") >= 0 ? k : k.replace(/[A-Z]/g, function (m) { return "-" + m.toLowerCase(); });
    if (name.indexOf("--") === 0) name = k;
    if (typeof v === "number" && v !== 0 && !__sofuuUnitless.has(k)) v = v + "px";
    out.push(name + ":" + String(v));
  }
  return out.join(";");
}

var __sofuuSsrBoundarySeq = 0;
// Set while a streaming render is in flight: { pending: [], cache: Map }.
var __sofuuStreamState = null;

function __sofuuChildren(props) {
  var c = props ? props.children : undefined;
  if (c === undefined || c === null) return [];
  return Array.isArray(c) ? c : [c];
}

function __sofuuRenderNode(node) {
  if (node === null || node === undefined || typeof node === "boolean") return "";
  if (typeof node === "string" || typeof node === "number") return __sofuuEscText(node);
  if (Array.isArray(node)) {
    var buf = "";
    for (var i = 0; i < node.length; i++) buf += __sofuuRenderNode(node[i]);
    return buf;
  }
  var type = node.type;
  if (!type) return "";
  var props = node.props || {};

  if (type === Suspense || type.__sofuuSuspense) {
    var bid = "b" + (__sofuuSsrBoundarySeq++);
    try {
      return "<!--sofuu:suspense:start:" + bid + "-->" + __sofuuRenderNode(props.children) + "<!--sofuu:suspense:end:" + bid + "-->";
    } catch (err) {
      if (err && typeof err.then === "function") {
        if (__sofuuStreamState) {
          __sofuuStreamState.pending.push({ id: bid, children: props.children, wait: err });
        }
        return "<!--sofuu:suspense:start:" + bid + "-->" + __sofuuRenderNode(props.fallback) + "<!--sofuu:suspense:end:" + bid + "-->";
      }
      throw err;
    }
  }
  if (type.__sofuuErrorBoundary) {
    try {
      return __sofuuRenderNode(props.children);
    } catch (err) {
      if (err && (err.__sofuuNotFound || err.__sofuuRedirect)) throw err;
      var EC = props.component;
      if (typeof EC === "function") {
        return __sofuuRenderNode(h(EC, { error: err, reset: function () {} }));
      }
      return '<div style="padding:16px;background:#fef2f2;color:#991b1b;border:1px solid #f87171;border-radius:8px;font-family:monospace"><strong>Render error:</strong> ' + __sofuuEscText(err && err.message ? err.message : String(err)) + "</div>";
    }
  }
  if (type === Fragment || (type && type.__sofuuFragment)) return __sofuuRenderNode(props.children);
  if (typeof type === "function") {
    if (__sofuuStreamState) {
      var cached = __sofuuStreamState.cache.get(node);
      if (cached) {
        if (cached.error) throw cached.error;
        if (cached.done) return __sofuuRenderNode(cached.value);
      }
    }
    var prevC = currentComponent;
    var prevI = hookIndex;
    var inst = { type: type, props: props, hooks: [] };
    currentComponent = inst;
    hookIndex = 0;
    var out;
    try {
      out = type(props);
    } finally {
      currentComponent = prevC;
      hookIndex = prevI;
    }
    if (out && typeof out.then === "function") {
      if (__sofuuStreamState) {
        var srec = { done: false, value: undefined, error: null, promise: out };
        __sofuuStreamState.cache.set(node, srec);
        out.then(function (v) { srec.value = v; srec.done = true; }, function (e) { srec.error = e || new Error("async component failed"); srec.done = true; });
      }
      throw out;
    }
    return __sofuuRenderNode(out);
  }
  if (typeof type !== "string") return "";

  var isSvg = typeof SVG_TAGS !== "undefined" && SVG_TAGS.has(type);
  var attrs = "";
  for (var k in props) {
    if (!Object.prototype.hasOwnProperty.call(props, k)) continue;
    if (k === "children" || k === "key" || k === "ref" || k === "dangerouslySetInnerHTML") continue;
    var v = props[k];
    if (typeof v === "function" || typeof v === "symbol") continue;
    if (k === "style") {
      var st = __sofuuStyleStr(v);
      if (st) attrs += ' style="' + __sofuuEscAttr(st) + '"';
      continue;
    }
    var name = k === "className" ? "class" : k === "htmlFor" ? "for" : (isSvg && typeof SVG_ATTR_MAP !== "undefined" && SVG_ATTR_MAP[k]) ? SVG_ATTR_MAP[k] : k;
    if (v === null || v === undefined || v === false) continue;
    if (v === true) {
      if (k.indexOf("aria-") === 0 || k.indexOf("data-") === 0) attrs += ' ' + name + '="true"';
      else attrs += ' ' + name;
      continue;
    }
    if (typeof v === "object") {
      if (k === "value" && v && typeof v === "object" && "value" in v) { attrs += ' ' + name + '="' + __sofuuEscAttr(v.value) + '"'; }
      continue;
    }
    attrs += ' ' + name + '="' + __sofuuEscAttr(v) + '"';
  }

  if (type === "input" && props.value !== undefined && props.value !== null) {
    // already emitted as an attribute above
  }

  if (__sofuuVoid.has(type)) return "<" + type + attrs + ">";

  var inner = "";
  if (props.dangerouslySetInnerHTML && props.dangerouslySetInnerHTML.__html !== undefined) {
    inner = String(props.dangerouslySetInnerHTML.__html);
  } else if (type === "script" || type === "style") {
    var ch = __sofuuChildren(props);
    for (var j = 0; j < ch.length; j++) inner += (ch[j] === null || ch[j] === undefined ? "" : String(ch[j]));
  } else {
    inner = __sofuuRenderNode(props.children);
  }
  return "<" + type + attrs + ">" + inner + "</" + type + ">";
}

export function renderToString(vnode) {
  var prevStream = __sofuuStreamState;
  __sofuuStreamState = null;
  __sofuuSsrBoundarySeq = 0;
  try {
    return __sofuuRenderNode(vnode);
  } finally {
    __sofuuStreamState = prevStream;
  }
}

// Streaming SSR: render the shell synchronously (Suspense boundaries emit
// their fallback), then resolve async components boundary by boundary.
// Each later chunk is an inline patch script that swaps the boundary's
// contents via window.__sofuuStreamResolve(id, html) (defined inline in
// the document by ssr_stream.rs). Shell + patch chunks work without JS
// being needed for the initial paint.
export function renderToStream(vnode) {
  var state = { pending: [], cache: new Map() };
  __sofuuSsrBoundarySeq = 0;
  __sofuuStreamState = state;
  var shell;
  try {
    shell = __sofuuRenderNode(vnode);
  } finally {
    __sofuuStreamState = null;
  }
  var shellSent = false;
  function escJson(s) {
    return JSON.stringify(s).replace(/</g, "\\u003c").replace(/\u2028/g, "\\u2028").replace(/\u2029/g, "\\u2029");
  }
  async function nextChunk() {
    if (!shellSent) {
      shellSent = true;
      return { done: false, value: shell };
    }
    while (state.pending.length > 0) {
      var batch = state.pending;
      state.pending = [];
      var waits = [];
      for (var i = 0; i < batch.length; i++) {
        waits.push(Promise.resolve(batch[i].wait).then(function () {}, function () {}));
      }
      await Promise.all(waits);
      var out = "";
      for (var j = 0; j < batch.length; j++) {
        var rec = batch[j];
        var html;
        __sofuuStreamState = state;
        try {
          html = __sofuuRenderNode(rec.children);
        } catch (e) {
          html = '<div data-sofuu-stream-error="1" style="padding:16px;background:#fef2f2;color:#991b1b;border:1px solid #f87171;border-radius:8px">' + __sofuuEscText(e && e.message ? e.message : String(e)) + "</div>";
        } finally {
          __sofuuStreamState = null;
        }
        out += "<!--sofuu:suspense:patch:" + rec.id + "-->" +
          '<script>window.__sofuuStreamResolve&&window.__sofuuStreamResolve(' + escJson(rec.id) + "," + escJson(html) + ");<\/script>";
      }
      if (out) return { done: false, value: out };
    }
    return { done: true, value: undefined };
  }
  var stream = {
    next() { return nextChunk(); },
    [Symbol.asyncIterator]() { return this; },
    getReader() {
      return {
        read() { return nextChunk(); },
        async cancel() { state.pending = []; },
        releaseLock() {},
      };
    },
  };
  return stream;
}

export function __sofuu_css(id, css) {
  if (typeof globalThis !== "undefined") {
    if (!globalThis.__SOFUU_CSS_STORE__) globalThis.__SOFUU_CSS_STORE__ = {};
    globalThis.__SOFUU_CSS_STORE__[id] = css;
  }
  if (typeof document === "undefined" || !document.head) return;
  var all = document.querySelectorAll("style[data-sofuu-css]");
  var el = null;
  for (var i = 0; i < all.length; i++) {
    if (all[i].getAttribute("data-sofuu-css") === id) { el = all[i]; break; }
  }
  if (!el) {
    el = document.createElement("style");
    el.setAttribute("data-sofuu-css", id);
    document.head.appendChild(el);
  }
  if (el.textContent !== css) el.textContent = css;
}

export function __sofuu_compose(entry, data) {
  data = data || {};
  var params = data.params || {};
  var searchParams = data.searchParams || {};
  var page = entry.page || entry.default || null;
  var tree = page ? h(page, { params: params, searchParams: searchParams }) : null;
  if (entry.loading) tree = h(Suspense, { fallback: h(entry.loading, {}) }, tree);
  if (entry.error) tree = h(ErrorBoundary, { component: entry.error }, tree);
  var layouts = entry.layouts || [];
  for (var i = layouts.length - 1; i >= 0; i--) {
    var L = layouts[i];
    if (typeof L === "function") tree = h(L, { params: params, searchParams: searchParams }, tree);
  }
  return tree;
}

export function serverAction(id) {
  return async function () {
    var args = [];
    for (var i = 0; i < arguments.length; i++) args.push(arguments[i]);
    var res = await fetch("/_sofuu/action/" + encodeURIComponent(id), {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ args: args }),
    });
    var data = await res.json();
    if (!res.ok || data.ok === false) throw new Error((data.error && data.error.message) || "Server action failed");
    return data.result !== undefined ? data.result : data;
  };
}

// ---- hydration -------------------------------------------------------------

function __sofuuSkipComments(parent, st) {
  while (st.i < parent.childNodes.length && parent.childNodes[st.i].nodeType === 8) st.i++;
}

function __sofuuHydrateProps(el, props) {
  if (!props) return;
  for (var key in props) {
    if (!Object.prototype.hasOwnProperty.call(props, key)) continue;
    var val = props[key];
    if (key === "children" || key === "key" || key === "dangerouslySetInnerHTML") continue;
    if (key === "ref") {
      if (typeof val === "function") { try { val(el); } catch (e) {} }
      else if (val && typeof val === "object") val.current = el;
      continue;
    }
    if (key === "onChange" && typeof val === "function") {
      el.addEventListener("input", val);
      el.addEventListener("change", val);
      continue;
    }
    if (key.slice(0, 2) === "on" && typeof val === "function") {
      el.addEventListener(key.slice(2).toLowerCase(), val);
      continue;
    }
    if (key === "className" || key === "class") continue;
    if (key === "style") {
      if (val && typeof val === "object") { try { Object.assign(el.style, val); } catch (e) {} }
      continue;
    }
    if (key === "value" || key === "checked" || key === "defaultValue" || key === "defaultChecked") {
      var prop = key === "defaultValue" ? "value" : key === "defaultChecked" ? "checked" : key;
      try { el[prop] = val; } catch (e) {}
    }
  }
}

function __sofuuHydrateNode(vnode, parent, st) {
  if (vnode === null || vnode === undefined || typeof vnode === "boolean") return true;
  if (typeof vnode === "string" || typeof vnode === "number") {
    __sofuuSkipComments(parent, st);
    var tn = parent.childNodes[st.i];
    if (tn && tn.nodeType === 3) {
      if (tn.nodeValue !== String(vnode)) tn.nodeValue = String(vnode);
      st.i++;
      return true;
    }
    if (!tn) {
      parent.appendChild(document.createTextNode(String(vnode)));
      st.i = parent.childNodes.length;
      return true;
    }
    return false;
  }
  if (Array.isArray(vnode)) {
    for (var i = 0; i < vnode.length; i++) if (!__sofuuHydrateNode(vnode[i], parent, st)) return false;
    return true;
  }
  if (!vnode.type) return true;
  var type = vnode.type;
  var props = vnode.props || {};
  if (type === Fragment) return __sofuuHydrateNode(props.children, parent, st);
  if (type === Suspense || type.__sofuuSuspense) {
    __sofuuSkipComments(parent, st);
    var okS = __sofuuHydrateNode(props.children, parent, st);
    __sofuuSkipComments(parent, st);
    return okS;
  }
  if (type.__sofuuErrorBoundary) {
    return __sofuuHydrateNode(props.children, parent, st);
  }
  if (typeof type === "function") {
    var prevC = currentComponent;
    var prevI = hookIndex;
    var inst = { type: type, props: props, hooks: [] };
    currentComponent = inst;
    hookIndex = 0;
    var out;
    try { out = type(props); } finally { currentComponent = prevC; hookIndex = prevI; }
    vnode._hooks = inst.hooks;
    return __sofuuHydrateNode(out, parent, st);
  }
  if (typeof type !== "string") return false;
  __sofuuSkipComments(parent, st);
  var el = parent.childNodes[st.i];
  if (!el || el.nodeType !== 1 || el.tagName.toLowerCase() !== String(type).toLowerCase()) return false;
  st.i++;
  __sofuuHydrateProps(el, props);
  if (props.dangerouslySetInnerHTML) return true;
  if (type === "script" || type === "style") return true;
  var cst = { i: 0 };
  if (!__sofuuHydrateNode(props.children, el, cst)) return false;
  for (var j = cst.i; j < el.childNodes.length; j++) {
    if (el.childNodes[j].nodeType !== 8) return false;
  }
  return true;
}

export function hydrate(vnode, container) {
  if (!container) throw new Error("hydrate: container is required");
  rootContainer = container;
  rootVNode = vnode;
  var st = { i: 0 };
  var ok = true;
  try { ok = __sofuuHydrateNode(vnode, container, st); } catch (e) { ok = false; }
  if (ok) {
    for (var j = st.i; j < container.childNodes.length; j++) {
      if (container.childNodes[j].nodeType !== 8) { ok = false; break; }
    }
  }
  if (!ok) {
    render(vnode, container);
    if (typeof globalThis !== "undefined") globalThis.__SOFUU_HYDRATED_MODE__ = "client";
    return false;
  }
  if (typeof globalThis !== "undefined") globalThis.__SOFUU_HYDRATED_MODE__ = "hydrated";
  return true;
}

// ============================================================================
// Fast Refresh (HMR) state preservation
// The core UI runtime only keeps a reference to the root vnode (rootVNode) after
// render, so that is the component whose hooks can be carried across a hot
// replacement. snapshot() copies the hook array; restore() re-attaches it to the
// freshly composed root vnode before render() so useState/useRef/useMemo values
// survive the update without a full page reload.
// ============================================================================

function __sofuuHmrWalk(node, path, fn) {
  if (node === null || node === undefined || typeof node !== "object") return;
  if (Array.isArray(node)) {
    for (var i = 0; i < node.length; i++) __sofuuHmrWalk(node[i], path + "/" + i, fn);
    return;
  }
  fn(node, path);
  var props = node.props;
  if (props && props.children !== undefined) __sofuuHmrWalk(props.children, path + "/c", fn);
}

// Snapshot hooks for EVERY function-component vnode in the composed tree
// (root layout, nested layouts, page, Suspense/ErrorBoundary wrappers…), keyed
// by structural path + component name, so layout-wrapped pages keep their
// state across a hot module replacement instead of only direct roots.
export function __sofuu_hmr_snapshot(tree) {
  try {
    var vnode = tree || (typeof rootVNode !== "undefined" ? rootVNode : null);
    if (!vnode) return null;
    var entries = [];
    __sofuuHmrWalk(vnode, "", function (node, path) {
      if (typeof node.type !== "function") return;
      var hooks = node._hooks;
      if (!hooks || !hooks.length) return;
      entries.push({ path: path, name: node.type.name || "", hooks: hooks.slice() });
    });
    if (!entries.length) return null;
    var root = null;
    for (var i = 0; i < entries.length; i++) {
      if (entries[i].path === "") { root = entries[i]; break; }
    }
    if (!root) root = entries[0];
    return { name: root.name || "", hooks: root.hooks, entries: entries };
  } catch (e) {
    return null;
  }
}

export function __sofuu_hmr_restore(tree, snap) {
  try {
    if (!tree || !snap) return false;
    var entries = Array.isArray(snap.entries)
      ? snap.entries
      : (snap.hooks ? [{ path: "", name: snap.name || "", hooks: snap.hooks }] : []);
    if (!entries.length) return false;
    var byPath = {};
    for (var i = 0; i < entries.length; i++) byPath[entries[i].path] = entries[i];
    var restored = 0;
    __sofuuHmrWalk(tree, "", function (node, path) {
      var e = byPath[path];
      if (!e || typeof node.type !== "function" || !e.hooks) return;
      var name = node.type.name || "";
      if (e.name && name && e.name !== name) return;
      node._hooks = e.hooks.slice();
      restored++;
    });
    return restored > 0;
  } catch (e) {
    return false;
  }
}
// ── useObject: schema-validated streaming structured output ─────────────
// Streams JSON deltas from an AI route (default POST /api/chat), repairs the
// partial JSON after every chunk, and validates it against a schema before
// exposing it. Works with microZod (sofuu.z) schemas (safeParse), JSON-Schema
// shaped objects ({ type, properties, required, items, enum }), a validate
// function, or an Array of allowed values.
//
//   var h = useObject({
//     api: "/api/chat",
//     schema: { type: "object", properties: { title: { type: "string" } }, required: ["title"] }
//   });
//   h.subscribe(function (s) { render(s.object, s.isLoading, s.error); });
//   await h.submit("Return JSON: {title:string}");
//   h.stop();   // abort an in-flight stream
//
// State shape: { object, text, isLoading, error }.

var __sofuuUseObjectDecoder = null;

function __sofuuDecodeChunk(chunk) {
  if (chunk === null || chunk === undefined) return "";
  if (typeof chunk === "string") return chunk;
  if (typeof TextDecoder !== "undefined") {
    try {
      if (!__sofuuUseObjectDecoder) __sofuuUseObjectDecoder = new TextDecoder();
      return __sofuuUseObjectDecoder.decode(chunk, { stream: true });
    } catch (e) {}
  }
  var out = "";
  for (var i = 0; i < chunk.length; i++) out += String.fromCharCode(chunk[i]);
  return out;
}

function __sofuuSchemaFail(path, message) {
  return { path: path || "$", message: String(message || "schema validation failed") };
}

// Returns null when valid, else { path, message }.
function __sofuuValidateSchema(value, schema, path) {
  path = path || "$";
  if (schema === null || schema === undefined) return null;
  if (typeof schema === "function") {
    try {
      var r0 = schema(value);
      if (r0 === false) return __sofuuSchemaFail(path, "validator returned false");
      if (r0 && typeof r0 === "object" && r0.ok === false) return __sofuuSchemaFail(path, r0.message || r0.error || "invalid");
      return null;
    } catch (e) {
      return __sofuuSchemaFail(path, e && e.message ? e.message : String(e));
    }
  }
  if (typeof schema.safeParse === "function") {
    try {
      var r = schema.safeParse(value);
      if (r && r.success) return null;
      var er = r && r.error ? r.error : {};
      var ep = Array.isArray(er.path) ? er.path.join(".") : "";
      return __sofuuSchemaFail(ep ? path + "." + ep : path, er.message || "schema validation failed");
    } catch (e) {
      return __sofuuSchemaFail(path, e && e.message ? e.message : String(e));
    }
  }
  if (typeof schema.validate === "function") {
    try {
      var rv = schema.validate(value);
      if (rv === false) return __sofuuSchemaFail(path, "validator returned false");
      return null;
    } catch (e) {
      return __sofuuSchemaFail(path, e && e.message ? e.message : String(e));
    }
  }
  if (Array.isArray(schema)) {
    var allowed = false;
    for (var ei = 0; ei < schema.length; ei++) if (schema[ei] === value) { allowed = true; break; }
    return allowed ? null : __sofuuSchemaFail(path, "value is not one of the allowed values");
  }
  if (Object.prototype.hasOwnProperty.call(schema, "const")) {
    var cv = schema.const;
    if (value !== cv && JSON.stringify(value) !== JSON.stringify(cv)) {
      return __sofuuSchemaFail(path, "value does not match const");
    }
  }
  if (Array.isArray(schema.enum)) {
    var ok = false;
    for (var i2 = 0; i2 < schema.enum.length; i2++) if (schema.enum[i2] === value) { ok = true; break; }
    if (!ok) return __sofuuSchemaFail(path, "value is not one of the allowed values");
  }
  var t = schema.type;
  if (t === "object" || schema.properties) {
    if (value === null || typeof value !== "object" || Array.isArray(value)) return __sofuuSchemaFail(path, "expected object");
    var req = schema.required || [];
    for (var ri = 0; ri < req.length; ri++) {
      if (value[req[ri]] === undefined) return __sofuuSchemaFail(path + "." + req[ri], "is required");
    }
    if (schema.properties) {
      var keys = Object.keys(schema.properties);
      for (var k = 0; k < keys.length; k++) {
        if (value[keys[k]] !== undefined) {
          var sub = __sofuuValidateSchema(value[keys[k]], schema.properties[keys[k]], path + "." + keys[k]);
          if (sub) return sub;
        }
      }
    }
    var props = schema.properties || {};
    if (schema.additionalProperties === false) {
      var vkeys = Object.keys(value);
      for (var vi = 0; vi < vkeys.length; vi++) {
        if (!Object.prototype.hasOwnProperty.call(props, vkeys[vi])) {
          return __sofuuSchemaFail(path + "." + vkeys[vi], "additional property is not allowed");
        }
      }
    } else if (schema.additionalProperties && typeof schema.additionalProperties === "object") {
      var vkeys2 = Object.keys(value);
      for (var vj = 0; vj < vkeys2.length; vj++) {
        if (!Object.prototype.hasOwnProperty.call(props, vkeys2[vj])) {
          var subX = __sofuuValidateSchema(value[vkeys2[vj]], schema.additionalProperties, path + "." + vkeys2[vj]);
          if (subX) return subX;
        }
      }
    }
    return null;
  }
  if (t === "array" || schema.items) {
    if (!Array.isArray(value)) return __sofuuSchemaFail(path, "expected array");
    if (typeof schema.minItems === "number" && value.length < schema.minItems) return __sofuuSchemaFail(path, "array is too short");
    if (typeof schema.maxItems === "number" && value.length > schema.maxItems) return __sofuuSchemaFail(path, "array is too long");
    if (schema.items) {
      for (var ai = 0; ai < value.length; ai++) {
        var subA = __sofuuValidateSchema(value[ai], schema.items, path + "[" + ai + "]");
        if (subA) return subA;
      }
    }
    return null;
  }
  if (t === "string") {
    if (typeof value !== "string") return __sofuuSchemaFail(path, "expected string");
    if (typeof schema.minLength === "number" && value.length < schema.minLength) return __sofuuSchemaFail(path, "string is too short");
    if (typeof schema.maxLength === "number" && value.length > schema.maxLength) return __sofuuSchemaFail(path, "string is too long");
    if (typeof schema.pattern === "string") {
      if (schema.pattern.length > 512) return __sofuuSchemaFail(path, "invalid pattern: pattern is too long");
      try {
        var rx = new RegExp(schema.pattern);
        if (!rx.test(value)) return __sofuuSchemaFail(path, "string does not match pattern");
      } catch (eRx) {
        return __sofuuSchemaFail(path, "invalid pattern");
      }
    }
    return null;
  }
  if (t === "number" || t === "integer") {
    if (typeof value !== "number" || isNaN(value)) return __sofuuSchemaFail(path, "expected number");
    if (t === "integer" && Math.floor(value) !== value) return __sofuuSchemaFail(path, "expected integer");
    if (typeof schema.minimum === "number" && value < schema.minimum) return __sofuuSchemaFail(path, "number is too small");
    if (typeof schema.maximum === "number" && value > schema.maximum) return __sofuuSchemaFail(path, "number is too large");
    return null;
  }
  if (t === "boolean") return typeof value === "boolean" ? null : __sofuuSchemaFail(path, "expected boolean");
  if (t === "null") return value === null ? null : __sofuuSchemaFail(path, "expected null");
  if (schema.anyOf && Array.isArray(schema.anyOf)) {
    for (var an = 0; an < schema.anyOf.length; an++) {
      if (!__sofuuValidateSchema(value, schema.anyOf[an], path)) return null;
    }
    return __sofuuSchemaFail(path, "does not match any allowed schema");
  }
  return null;
}

// Best-effort parse of a (possibly incomplete) JSON string: closes open
// strings/arrays/objects so the UI can render progressive state.
function __sofuuParsePartialJson(text) {
  var s = String(text === undefined || text === null ? "" : text).trim();
  if (!s) return undefined;
  try { return JSON.parse(s); } catch (e) {}
  var stack = [], inStr = false, esc = false;
  for (var i = 0; i < s.length; i++) {
    var ch = s.charAt(i);
    if (inStr) {
      if (esc) esc = false;
      else if (ch === "\\") esc = true;
      else if (ch === '"') inStr = false;
    } else if (ch === '"') inStr = true;
    else if (ch === "{" || ch === "[") stack.push(ch === "{" ? "}" : "]");
    else if (ch === "}" || ch === "]") stack.pop();
  }
  var out = s;
  if (inStr) {
    if (esc) out = out.slice(0, -1);
    out += '"';
  }
  out = out.replace(/[,\s:]+$/, "");
  for (var j = stack.length - 1; j >= 0; j--) out += stack[j];
  try { return JSON.parse(out); } catch (e2) { return undefined; }
}

function __sofuuUseObjectBody(options, input) {
  if (typeof options.body === "function") return options.body(input);
  if (options.body && typeof options.body === "object") return options.body;
  if (Array.isArray(options.messages)) return { messages: options.messages };
  if (input === undefined || input === null) return options.json || {};
  if (typeof input === "string") return { messages: [{ role: "user", content: input }] };
  if (Array.isArray(input)) return { messages: input };
  if (typeof input === "object" && (input.messages || input.prompt)) return input;
  return { messages: [{ role: "user", content: JSON.stringify(input) }] };
}

export function useObject(options) {
  options = options || {};
  var api = options.api || options.url || "/api/chat";
  var schema = options.schema || null;
  var state = { object: undefined, text: "", isLoading: false, error: null };
  var listeners = [];
  var controller = null;
  var runSeq = 0;

  function snapshot() {
    return { object: state.object, text: state.text, isLoading: state.isLoading, error: state.error };
  }
  function emit() {
    var snap = snapshot();
    for (var i = 0; i < listeners.length; i++) {
      try { listeners[i](snap); } catch (e) {}
    }
  }
  function patch(p) {
    if (p.object !== undefined) state.object = p.object;
    if (p.text !== undefined) state.text = p.text;
    if (p.isLoading !== undefined) state.isLoading = p.isLoading;
    if (p.error !== undefined) state.error = p.error;
    emit();
  }
  function validate(obj) {
    var bad = __sofuuValidateSchema(obj, schema, "$");
    return bad;
  }
  function consumeText(accum, final) {
    state.text = accum;
    var obj = __sofuuParsePartialJson(accum);
    if (obj !== undefined) {
      var bad = validate(obj);
      if (!bad) state.object = obj;
      else if (final) state.error = bad.path + ": " + bad.message;
    }
    emit();
  }

  async function submit(input) {
    if (state.isLoading) return state.object;
    var seq = ++runSeq;
    var ctl = null;
    if (typeof AbortController !== "undefined") {
      try { ctl = new AbortController(); } catch (e) { ctl = null; }
    }
    controller = ctl;
    state.text = "";
    state.object = undefined;
    state.error = null;
    patch({ isLoading: true });

    var init = { method: options.method || "POST" };
    var hdrs = { "Content-Type": "application/json" };
    if (options.headers) {
      var hk = Object.keys(options.headers);
      for (var i = 0; i < hk.length; i++) hdrs[hk[i]] = options.headers[hk[i]];
    }
    init.headers = hdrs;
    if (ctl) init.signal = ctl.signal;
    if (options.credentials) init.credentials = options.credentials;
    var payload = __sofuuUseObjectBody(options, input);
    // Carry a JSON-serializable schema to the built-in /api/chat route so
    // ai_worker.rs can constrain decoding and validate the final object.
    // Serialization order: explicit options.jsonSchema, a schema object's
    // own toJSONSchema() (microZod / sofuu.z), a raw .jsonSchema field, then
    // plain JSON-stringify for JSON-Schema objects. Function/Ajv validators
    // cannot cross JSON and stay client-side only.
    var wireSchema = options.jsonSchema !== undefined ? options.jsonSchema : schema;
    if (wireSchema && typeof wireSchema !== "function" && payload && typeof payload === "object" && payload.schema === undefined) {
      try {
        var rawSchema = (typeof wireSchema.toJSONSchema === "function") ? wireSchema.toJSONSchema()
          : (wireSchema.jsonSchema && typeof wireSchema.jsonSchema === "object") ? wireSchema.jsonSchema
          : wireSchema;
        var schemaJson = JSON.stringify(rawSchema);
        if (schemaJson && schemaJson !== "{}" && schemaJson !== "null") payload.schema = JSON.parse(schemaJson);
      } catch (e) {}
    }
    init.body = JSON.stringify(payload);

    try {
      var res = await fetch(api, init);
      if (!res.ok) {
        var detail = "";
        try { detail = await res.text(); } catch (e) {}
        var msg = "HTTP " + res.status;
        try {
          var dj = JSON.parse(detail);
          if (dj && dj.error) msg = (dj.error && dj.error.message) || dj.error || msg;
          if (dj && dj.message) msg = dj.message;
        } catch (e) {}
        throw new Error(msg);
      }
      var ctype = "";
      try { ctype = (res.headers && res.headers.get ? res.headers.get("content-type") : "") || ""; } catch (e) {}
      var accum = "";

      if (ctype.indexOf("application/json") === 0) {
        var whole = await res.json();
        state.text = JSON.stringify(whole);
        var bad0 = validate(whole);
        if (bad0) throw new Error(bad0.path + ": " + bad0.message);
        state.object = whole;
        emit();
      } else if (res.body && typeof res.body.getReader === "function") {
        var reader = res.body.getReader();
        var buf = "";
        while (true) {
          var step = await reader.read();
          if (step.done) break;
          if (seq !== runSeq) break;
          buf += __sofuuDecodeChunk(step.value);
          var cut;
          while ((cut = buf.indexOf("\n\n")) >= 0) {
            var block = buf.slice(0, cut);
            buf = buf.slice(cut + 2);
            var lines = block.split("\n");
            for (var li = 0; li < lines.length; li++) {
              var line = lines[li];
              if (line.indexOf("data:") !== 0) continue;
              var payload = line.slice(5);
              if (payload.charAt(0) === " ") payload = payload.slice(1);
              if (payload === "[DONE]") continue;
              var ev;
              try { ev = JSON.parse(payload); } catch (e) { accum += payload; consumeText(accum, false); continue; }
              if (ev && (ev.ok === false || ev.error)) {
                var em = ev.error && ev.error.message ? ev.error.message : (ev.error || "stream error");
                throw new Error(em);
              }
              var piece = "";
              if (typeof ev.delta === "string") piece = ev.delta;
              else if (typeof ev.text === "string") piece = ev.text;
              else if (typeof ev.content === "string") piece = ev.content;
              else if (typeof ev.delta === "object" && ev.delta) piece = JSON.stringify(ev.delta);
              if (piece) { accum += piece; consumeText(accum, false); }
            }
          }
        }
        if (seq === runSeq) {
          consumeText(accum, true);
          if (state.error) {
            if (typeof options.onError === "function") try { options.onError(state.error); } catch (e) {}
          } else if (typeof options.onFinish === "function") {
            try { options.onFinish(state.object); } catch (e) {}
          }
        }
      } else {
        accum = await res.text();
        consumeText(accum, true);
        var bad1 = validate(state.object !== undefined ? state.object : __sofuuParsePartialJson(accum));
        if (state.object === undefined && bad1) state.error = bad1.path + ": " + bad1.message;
        if (state.error) { if (typeof options.onError === "function") try { options.onError(state.error); } catch (e) {} }
        else if (typeof options.onFinish === "function") try { options.onFinish(state.object); } catch (e) {}
      }
    } catch (err) {
      var aborted = ctl && ctl.signal && ctl.signal.aborted;
      if (!aborted && seq === runSeq) {
        state.error = err && err.message ? err.message : String(err);
        if (typeof options.onError === "function") try { options.onError(state.error); } catch (e) {}
      }
    } finally {
      if (seq === runSeq) {
        state.isLoading = false;
        if (controller === ctl) controller = null;
        emit();
      }
    }
    return state.object;
  }

  function stop() {
    if (controller) { try { controller.abort(); } catch (e) {} controller = null; }
    if (state.isLoading) { state.isLoading = false; emit(); }
  }
  function reset() {
    stop();
    state.object = undefined;
    state.text = "";
    state.error = null;
    emit();
  }

  return {
    get object() { return state.object; },
    get text() { return state.text; },
    get isLoading() { return state.isLoading; },
    get error() { return state.error; },
    get state() { return snapshot(); },
    subscribe: function (fn) {
      if (typeof fn === "function") listeners.push(fn);
      return function () {
        var at = listeners.indexOf(fn);
        if (at >= 0) listeners.splice(at, 1);
      };
    },
    submit: submit,
    stop: stop,
    reset: reset
  };
}
