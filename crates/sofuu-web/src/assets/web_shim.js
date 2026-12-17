// sofuu-web — minimal Web API shim for SSR and API-route QuickJS contexts.
// Installed only when the global is missing (browsers have real ones).
(function () {
  if (typeof globalThis.URLSearchParams === "undefined") {
    class URLSearchParams {
      constructor(init) {
        this._pairs = [];
        if (init == null) return;
        if (typeof init === "string") {
          var s = init.charAt(0) === "?" ? init.slice(1) : init;
          if (!s) return;
          var parts = s.split("&");
          for (var i = 0; i < parts.length; i++) {
            if (parts[i] === "") continue;
            var eq = parts[i].indexOf("=");
            var k = eq < 0 ? parts[i] : parts[i].slice(0, eq);
            var v = eq < 0 ? "" : parts[i].slice(eq + 1);
            this._pairs.push([this._dec(k), this._dec(v)]);
          }
        } else if (Array.isArray(init)) {
          for (var j = 0; j < init.length; j++) this._pairs.push([String(init[j][0]), String(init[j][1])]);
        } else if (typeof init === "object") {
          var keys = Object.keys(init);
          for (var n = 0; n < keys.length; n++) this._pairs.push([keys[n], String(init[keys[n]])]);
        }
      }
      _dec(s) { try { return decodeURIComponent(String(s).replace(/\+/g, " ")); } catch (e) { return String(s); } }
      get(name) { for (var i = 0; i < this._pairs.length; i++) if (this._pairs[i][0] === name) return this._pairs[i][1]; return null; }
      getAll(name) { var out = []; for (var i = 0; i < this._pairs.length; i++) if (this._pairs[i][0] === name) out.push(this._pairs[i][1]); return out; }
      has(name) { return this.get(name) !== null; }
      set(name, value) { var done = false; var next = []; for (var i = 0; i < this._pairs.length; i++) { if (this._pairs[i][0] === name) { if (!done) { next.push([name, String(value)]); done = true; } } else next.push(this._pairs[i]); } if (!done) next.push([name, String(value)]); this._pairs = next; }
      append(name, value) { this._pairs.push([name, String(value)]); }
      delete(name) { this._pairs = this._pairs.filter(function (p) { return p[0] !== name; }); }
      sort() { this._pairs.sort(function (a, b) { return a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0; }); }
      forEach(cb, thisArg) { for (var i = 0; i < this._pairs.length; i++) cb.call(thisArg, this._pairs[i][1], this._pairs[i][0], this); }
      entries() { return this._pairs.slice()[Symbol.iterator](); }
      keys() { return this._pairs.map(function (p) { return p[0]; })[Symbol.iterator](); }
      values() { return this._pairs.map(function (p) { return p[1]; })[Symbol.iterator](); }
      [Symbol.iterator]() { return this.entries(); }
      toString() { return this._pairs.map(function (p) { return encodeURIComponent(p[0]) + "=" + encodeURIComponent(p[1]); }).join("&"); }
    }
    globalThis.URLSearchParams = URLSearchParams;
  }

  if (typeof globalThis.URL === "undefined") {
    class SofuuURL {
      constructor(input, base) {
        var s = String(input == null ? "" : input);
        var b = base ? String(base) : (globalThis.location && globalThis.location.href) || "http://localhost/";
        if (!/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(s)) {
          var bm = /^([a-zA-Z][a-zA-Z0-9+.-]*:)\/\/([^\/?#]*)([^?#]*)/.exec(b);
          var proto = bm ? bm[1] : "http:";
          var host = bm ? bm[2] : "localhost";
          if (s.slice(0, 2) === "//") s = proto + s;
          else if (s.charAt(0) === "/") s = proto + "//" + host + s;
          else {
            var path = bm ? bm[3] : "/";
            var dir = path.slice(0, path.lastIndexOf("/") + 1);
            s = proto + "//" + host + dir + s;
          }
        }
        var m = /^([a-zA-Z][a-zA-Z0-9+.-]*:)\/\/([^\/?#]*)([^?#]*)(\?[^#]*)?(#.*)?$/.exec(s);
        if (!m) m = ["http://localhost/", "http:", "localhost", "/", "", ""];
        this.protocol = m[1]; this.host = m[2]; this.hostname = m[2].split(":")[0];
        this.port = (m[2].split(":")[1] || ""); this.pathname = m[3] || "/";
        this.search = m[4] || ""; this.hash = m[5] || "";
        this.origin = this.protocol + "//" + this.host;
        this.searchParams = new URLSearchParams(this.search);
        this.href = this.origin + this.pathname + this.search + this.hash;
      }
      toString() { return this.href; }
      toJSON() { return this.href; }
      get username() { return ""; }
      get password() { return ""; }
      clone() { return new SofuuURL(this.href); }
    }
    globalThis.URL = SofuuURL;
  }

  if (typeof globalThis.Headers === "undefined") {
    class Headers {
      constructor(init) {
        this._map = new Map();
        if (!init) return;
        if (init instanceof Headers) { init.forEach((v, k) => this.set(k, v)); return; }
        if (Array.isArray(init)) { for (var i = 0; i < init.length; i++) this.append(init[i][0], init[i][1]); return; }
        if (typeof init === "object") { var ks = Object.keys(init); for (var j = 0; j < ks.length; j++) this.set(ks[j], init[ks[j]]); }
      }
      _k(k) { return String(k).toLowerCase(); }
      get(k) { var v = this._map.get(this._k(k)); return v === undefined ? null : v; }
      set(k, v) { this._map.set(this._k(k), String(v)); }
      append(k, v) { var key = this._k(k); var old = this._map.get(key); this._map.set(key, old === undefined ? String(v) : old + ", " + String(v)); }
      has(k) { return this._map.has(this._k(k)); }
      delete(k) { this._map.delete(this._k(k)); }
      forEach(cb, thisArg) { this._map.forEach((v, k) => cb.call(thisArg, v, k, this)); }
      entries() { return this._map.entries(); }
      keys() { return this._map.keys(); }
      values() { return this._map.values(); }
      [Symbol.iterator]() { return this._map.entries(); }
      toJSON() { var o = {}; this._map.forEach((v, k) => { o[k] = v; }); return o; }
    }
    globalThis.Headers = Headers;
  }

  if (typeof globalThis.Response === "undefined") {
    class Response {
      constructor(body, init) {
        init = init || {};
        this.status = init.status === undefined ? 200 : init.status;
        this.statusText = init.statusText || "";
        this.headers = new Headers(init.headers);
        this.ok = this.status >= 200 && this.status < 300;
        this._body = body === undefined || body === null ? null : body;
        this.bodyUsed = false;
      }
      static json(data, init) {
        init = init || {};
        var h = new Headers(init.headers || {});
        if (!h.has("content-type")) h.set("content-type", "application/json");
        return new Response(JSON.stringify(data), { status: init.status, statusText: init.statusText, headers: h });
      }
      static redirect(url, status) {
        return new Response(null, { status: status || 302, headers: { location: String(url) } });
      }
      static error() { return new Response(null, { status: 500 }); }
      async _text() {
        if (this._body === null || this._body === undefined) return "";
        if (typeof this._body === "string") return this._body;
        if (this._body instanceof ArrayBuffer) return new TextDecoder().decode(new Uint8Array(this._body));
        if (this._body && this._body.buffer instanceof ArrayBuffer) return new TextDecoder().decode(this._body);
        if (typeof this._body === "object" && typeof this._body.text === "function") return await this._body.text();
        return String(this._body);
      }
      async text() { this.bodyUsed = true; return await this._text(); }
      async json() { var t = await this.text(); return JSON.parse(t); }
      async arrayBuffer() {
        var t = await this._text();
        if (typeof TextEncoder !== "undefined") return new TextEncoder().encode(t).buffer;
        var a = new Uint8Array(t.length); for (var i = 0; i < t.length; i++) a[i] = t.charCodeAt(i) & 255; return a.buffer;
      }
      clone() { return new Response(this._body, { status: this.status, statusText: this.statusText, headers: this.headers }); }
    }
    globalThis.Response = Response;
  }

  if (typeof globalThis.Request === "undefined") {
    class Request {
      constructor(input, init) {
        init = init || {};
        if (input && typeof input === "object" && "url" in input) {
          this.url = input.url; this.method = input.method || "GET"; this.headers = new Headers(input.headers);
          this._body = input._body !== undefined ? input._body : null;
        } else {
          var raw = String(input);
          var base = globalThis.__SOFUU_REQUEST_URL__ || "http://localhost/";
          try { this.url = new URL(raw, base).href; } catch (e) { this.url = raw; }
          this.method = String(init.method || "GET").toUpperCase();
          this.headers = new Headers(init.headers);
          this._body = init.body === undefined ? null : init.body;
        }
        this.bodyUsed = false;
      }
      async text() { this.bodyUsed = true; var b = this._body; if (b == null) return ""; if (typeof b === "string") return b; if (b instanceof ArrayBuffer) return new TextDecoder().decode(new Uint8Array(b)); if (b.buffer instanceof ArrayBuffer) return new TextDecoder().decode(b); return String(b); }
      async json() { return JSON.parse(await this.text()); }
      async arrayBuffer() { var t = await this.text(); return new TextEncoder().encode(t).buffer; }
      clone() { var r = new Request(this.url, { method: this.method, headers: this.headers, body: this._body }); return r; }
    }
    globalThis.Request = Request;
  }

  if (typeof globalThis.TextEncoder === "undefined") {
    globalThis.TextEncoder = class TextEncoder { encode(s) { var out = []; s = String(s); for (var i = 0; i < s.length; i++) { var c = s.charCodeAt(i); if (c < 128) out.push(c); else if (c < 2048) { out.push(192 | (c >> 6), 128 | (c & 63)); } else { out.push(224 | (c >> 12), 128 | ((c >> 6) & 63), 128 | (c & 63)); } } return new Uint8Array(out); } };
  }
  if (typeof globalThis.TextDecoder === "undefined") {
    globalThis.TextDecoder = class TextDecoder { decode(buf) { var a = buf instanceof Uint8Array ? buf : new Uint8Array(buf || []); var s = ""; for (var i = 0; i < a.length; i++) s += String.fromCharCode(a[i]); try { return decodeURIComponent(escape(s)); } catch (e) { return s; } } };
  }
  if (typeof globalThis.console === "undefined") {
    globalThis.console = { log: function () {}, warn: function () {}, error: function () {}, info: function () {}, debug: function () {} };
  }
  if (typeof globalThis.fetch === "undefined") {
    globalThis.fetch = function (url) { return Promise.reject(new Error("sofuu-web: fetch() is not bridged in the dev API runtime yet (requested " + url + ")")); };
  }
})();
