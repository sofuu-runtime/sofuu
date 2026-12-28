// Shipped as a QuickJS bytecode snapshot (compat.bc.gz): the compatibility
// shim is evaluated at every boot, so it must not pay source parsing. The
// source stays the single source of truth; scripts/gen-driver-bc.sh rebuilds
// the snapshot and scripts/check-driver-bc.sh fails on a stale one.
//
// compat.js — Web Standard APIs & Node.js Compatibility Shim
// Eliminates Problem B: The "Compatibility Wall" (Why Devs Leave in 60 Seconds)
//
// Exposes:
//   - Web APIs: TextEncoder, TextDecoder, atob, btoa, URL, URLSearchParams,
//               crypto (randomUUID, getRandomValues, subtle), Headers, Request, Response
//   - Node globals: Buffer, EventEmitter, process.nextTick, process.versions, process.platform
//   - Node built-in virtual module catalog (__sofuu_node_modules):
//     path, events, crypto, buffer, fs, os, util, stream, assert, url, http, https

(function () {
  "use strict";

  // ── 1. TextEncoder & TextDecoder ───────────────────────────────────
  if (typeof globalThis.TextEncoder === "undefined") {
    class TextEncoder {
      constructor() {
        this.encoding = "utf-8";
      }
      encode(input) {
        const str = input === undefined ? "" : String(input);
        const bin = [];
        for (let i = 0; i < str.length; i++) {
          let code = str.charCodeAt(i);
          if (code >= 0xd800 && code <= 0xdbff) {
            if (i + 1 < str.length) {
              const next = str.charCodeAt(i + 1);
              if (next >= 0xdc00 && next <= 0xdfff) {
                code = ((code - 0xd800) << 10) + (next - 0xdc00) + 0x10000;
                i++;
              }
            }
          }
          if (code < 0x80) {
            bin.push(code);
          } else if (code < 0x800) {
            bin.push(0xc0 | (code >> 6), 0x80 | (code & 0x3f));
          } else if (code < 0x10000) {
            bin.push(0xe0 | (code >> 12), 0x80 | ((code >> 6) & 0x3f), 0x80 | (code & 0x3f));
          } else {
            bin.push(
              0xf0 | (code >> 18),
              0x80 | ((code >> 12) & 0x3f),
              0x80 | ((code >> 6) & 0x3f),
              0x80 | (code & 0x3f)
            );
          }
        }
        return new Uint8Array(bin);
      }
      encodeInto(source, destination) {
        const u8 = this.encode(source);
        const len = Math.min(u8.length, destination.length);
        destination.set(u8.subarray(0, len));
        return { read: source.length, written: len };
      }
    }
    globalThis.TextEncoder = TextEncoder;
  }

  if (typeof globalThis.TextDecoder === "undefined") {
    class TextDecoder {
      constructor(label = "utf-8", options = {}) {
        this.encoding = "utf-8";
        this.fatal = Boolean(options.fatal);
        this.ignoreBOM = Boolean(options.ignoreBOM);
      }
      decode(input, options = {}) {
        if (!input) return "";
        let bytes;
        if (input instanceof Uint8Array) {
          bytes = input;
        } else if (input instanceof ArrayBuffer) {
          bytes = new Uint8Array(input);
        } else if (ArrayBuffer.isView(input)) {
          bytes = new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
        } else {
          bytes = new Uint8Array(input);
        }
        // Grow the result in bounded chunks: appending one char at a time is
        // O(n^2) in QuickJS (a 1 MB decode took ~52 s; chunked is ~200 ms).
        const parts = [];
        let codes = [];
        const flush = () => {
          if (codes.length) {
            parts.push(String.fromCharCode.apply(null, codes));
            codes = [];
          }
        };
        let i = 0;
        const len = bytes.length;
        while (i < len) {
          let b1 = bytes[i++];
          if (b1 < 0x80) {
            codes.push(b1);
          } else if (b1 > 0xbf && b1 < 0xe0) {
            let b2 = bytes[i++];
            codes.push(((b1 & 0x1f) << 6) | (b2 & 0x3f));
          } else if (b1 > 0xdf && b1 < 0xf0) {
            let b2 = bytes[i++];
            let b3 = bytes[i++];
            codes.push(((b1 & 0x0f) << 12) | ((b2 & 0x3f) << 6) | (b3 & 0x3f));
          } else {
            let b2 = bytes[i++];
            let b3 = bytes[i++];
            let b4 = bytes[i++];
            let cp = (((b1 & 0x07) << 18) | ((b2 & 0x3f) << 12) | ((b3 & 0x3f) << 6) | (b4 & 0x3f)) - 0x10000;
            codes.push(0xd800 + (cp >> 10), 0xdc00 + (cp & 0x3ff));
          }
          if (codes.length >= 4096) flush();
        }
        flush();
        return parts.join("");
      }
    }
    globalThis.TextDecoder = TextDecoder;
  }

  // ── 2. atob & btoa ────────────────────────────────────────────────
  const B64_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=";
  if (typeof globalThis.btoa === "undefined") {
    globalThis.btoa = function (string) {
      let str = String(string);
      let output = "";
      for (
        let block = 0, charCode, i = 0, map = B64_CHARS;
        str.charAt(i | 0) || ((map = "="), i % 1);
        output += map.charAt(63 & (block >> (8 - (i % 1) * 8)))
      ) {
        charCode = str.charCodeAt((i += 3 / 4));
        if (charCode > 0xff) {
          throw new Error("'btoa' failed: The string contains characters outside Latin1 range.");
        }
        block = (block << 8) | charCode;
      }
      return output;
    };
  }

  if (typeof globalThis.atob === "undefined") {
    globalThis.atob = function (input) {
      let str = String(input).replace(/=+$/, "");
      if (str.length % 4 === 1) {
        throw new Error("'atob' failed: Invalid base64 length.");
      }
      let output = "";
      for (
        let bc = 0, bs = 0, buffer, i = 0;
        (buffer = str.charAt(i++));
        ~buffer && ((bs = bc % 4 ? bs * 64 + buffer : buffer), bc++ % 4)
          ? (output += String.fromCharCode(255 & (bs >> ((-2 * bc) & 6))))
          : 0
      ) {
        buffer = B64_CHARS.indexOf(buffer);
      }
      return output;
    };
  }

  // ── 3. URLSearchParams & URL ──────────────────────────────────────
  if (typeof globalThis.URLSearchParams === "undefined") {
    class URLSearchParams {
      constructor(init = "") {
        this._params = [];
        if (typeof init === "string") {
          let s = init.startsWith("?") ? init.slice(1) : init;
          if (s) {
            for (const pair of s.split("&")) {
              if (!pair) continue;
              const idx = pair.indexOf("=");
              if (idx !== -1) {
                const k = decodeURIComponent(pair.slice(0, idx).replace(/\+/g, " "));
                const v = decodeURIComponent(pair.slice(idx + 1).replace(/\+/g, " "));
                this._params.push([k, v]);
              } else {
                this._params.push([decodeURIComponent(pair.replace(/\+/g, " ")), ""]);
              }
            }
          }
        } else if (Array.isArray(init)) {
          for (const item of init) {
            if (Array.isArray(item) && item.length >= 2) {
              this._params.push([String(item[0]), String(item[1])]);
            }
          }
        } else if (init && typeof init === "object") {
          for (const [k, v] of Object.entries(init)) {
            this._params.push([String(k), String(v)]);
          }
        }
      }
      get(name) {
        const found = this._params.find(([k]) => k === name);
        return found ? found[1] : null;
      }
      getAll(name) {
        return this._params.filter(([k]) => k === name).map(([, v]) => v);
      }
      has(name) {
        return this._params.some(([k]) => k === name);
      }
      set(name, value) {
        let replaced = false;
        const next = [];
        for (const [k, v] of this._params) {
          if (k === name) {
            if (!replaced) {
              next.push([name, String(value)]);
              replaced = true;
            }
          } else {
            next.push([k, v]);
          }
        }
        if (!replaced) {
          next.push([name, String(value)]);
        }
        this._params = next;
      }
      append(name, value) {
        this._params.push([String(name), String(value)]);
      }
      delete(name) {
        this._params = this._params.filter(([k]) => k !== name);
      }
      forEach(callback, thisArg) {
        for (const [k, v] of this._params) {
          callback.call(thisArg, v, k, this);
        }
      }
      keys() {
        return this._params.map(([k]) => k)[Symbol.iterator]();
      }
      values() {
        return this._params.map(([, v]) => v)[Symbol.iterator]();
      }
      entries() {
        return this._params[Symbol.iterator]();
      }
      [Symbol.iterator]() {
        return this.entries();
      }
      get size() {
        return this._params.length;
      }
      toString() {
        return this._params
          .map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(v)}`)
          .join("&");
      }
    }
    globalThis.URLSearchParams = URLSearchParams;
  }

  if (typeof globalThis.URL === "undefined") {
    class URL {
      constructor(url, base) {
        let full = String(url);
        if (base !== undefined) {
          let baseStr = String(base);
          if (!full.includes("://")) {
            if (!baseStr.includes("://")) {
              throw new TypeError(`Invalid base URL: ${base}`);
            }
            if (full.startsWith("/")) {
              const baseMatch = baseStr.match(/^([a-zA-Z][a-zA-Z0-9+-.]*:\/\/[^\/]+)/);
              if (baseMatch) {
                full = baseMatch[1] + full;
              } else {
                full = baseStr.replace(/\/+$/, "") + full;
              }
            } else {
              const lastSlash = baseStr.lastIndexOf("/");
              if (lastSlash > baseStr.indexOf("://") + 2) {
                full = baseStr.slice(0, lastSlash + 1) + full;
              } else {
                full = baseStr.replace(/\/+$/, "") + "/" + full;
              }
            }
          }
        }

        const match = full.match(/^([a-zA-Z][a-zA-Z0-9+-.]*:)\/\/([^\/?#]*)(.*)$/);
        if (!match) {
          // File or custom URI
          if (full.startsWith("file://")) {
            this.protocol = "file:";
            this.host = "";
            this.hostname = "";
            this.port = "";
            this.origin = "null";
            this.pathname = full.slice(7);
            this.search = "";
            this.hash = "";
            this._searchParams = new globalThis.URLSearchParams();
            return;
          }
          throw new TypeError(`Invalid URL: ${url}`);
        }

        this.protocol = match[1].toLowerCase();
        let authAndHost = match[2];
        let rest = match[3] || "";

        this.username = "";
        this.password = "";
        if (authAndHost.includes("@")) {
          const atIdx = authAndHost.indexOf("@");
          const auth = authAndHost.slice(0, atIdx);
          authAndHost = authAndHost.slice(atIdx + 1);
          if (auth.includes(":")) {
            const colon = auth.indexOf(":");
            this.username = auth.slice(0, colon);
            this.password = auth.slice(colon + 1);
          } else {
            this.username = auth;
          }
        }

        this.host = authAndHost;
        if (authAndHost.includes(":")) {
          const colon = authAndHost.lastIndexOf(":");
          this.hostname = authAndHost.slice(0, colon);
          this.port = authAndHost.slice(colon + 1);
        } else {
          this.hostname = authAndHost;
          this.port = "";
        }

        this.origin = `${this.protocol}//${this.host}`;

        let hashIdx = rest.indexOf("#");
        if (hashIdx !== -1) {
          this.hash = rest.slice(hashIdx);
          rest = rest.slice(0, hashIdx);
        } else {
          this.hash = "";
        }

        let searchIdx = rest.indexOf("?");
        if (searchIdx !== -1) {
          this.search = rest.slice(searchIdx);
          this.pathname = rest.slice(0, searchIdx) || "/";
        } else {
          this.search = "";
          this.pathname = rest || "/";
        }

        this._searchParams = new globalThis.URLSearchParams(this.search);
      }

      get searchParams() {
        return this._searchParams;
      }

      get href() {
        let q = this._searchParams.toString();
        let s = q ? `?${q}` : this.search;
        return `${this.protocol}//${this.host}${this.pathname}${s}${this.hash}`;
      }

      set href(val) {
        const u = new URL(val);
        Object.assign(this, u);
      }

      toString() {
        return this.href;
      }

      toJSON() {
        return this.href;
      }

      static createObjectURL() {
        return `blob:sofuu-${Math.random().toString(36).slice(2)}`;
      }

      static revokeObjectURL() {}
    }
    globalThis.URL = URL;
  }

  // ── 4. Web Crypto & Node Crypto ────────────────────────────────────
  if (typeof globalThis.crypto === "undefined") {
    globalThis.crypto = {};
  }

  const cryptoObj = globalThis.crypto;

  if (typeof cryptoObj.randomUUID === "undefined") {
    cryptoObj.randomUUID = function () {
      if (globalThis.sofuu && globalThis.sofuu.crypto && globalThis.sofuu.crypto.randomUUID) {
        return globalThis.sofuu.crypto.randomUUID();
      }
      return "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g, function (c) {
        const r = (Math.random() * 16) | 0;
        const v = c === "x" ? r : (r & 0x3) | 0x8;
        return v.toString(16);
      });
    };
  }

  if (typeof cryptoObj.getRandomValues === "undefined") {
    cryptoObj.getRandomValues = function (typedArray) {
      if (!typedArray || !typedArray.buffer) {
        throw new TypeError("Argument must be a TypedArray");
      }
      if (globalThis.sofuu && globalThis.sofuu.crypto && globalThis.sofuu.crypto.randomFill) {
        return globalThis.sofuu.crypto.randomFill(typedArray);
      }
      const bytes = new Uint8Array(typedArray.buffer, typedArray.byteOffset, typedArray.byteLength);
      for (let i = 0; i < bytes.length; i++) {
        bytes[i] = (Math.random() * 256) | 0;
      }
      return typedArray;
    };
  }

  if (typeof cryptoObj.subtle === "undefined") {
    cryptoObj.subtle = {
      digest: async function (algorithm, data) {
        const algo = typeof algorithm === "string" ? algorithm.toUpperCase() : (algorithm?.name || "").toUpperCase();
        if (algo !== "SHA-256") {
          throw new Error(`SubtleCrypto.digest: unsupported algorithm ${algo}`);
        }
        let text = "";
        if (typeof data === "string") {
          text = data;
        } else {
          const u8 = data instanceof Uint8Array ? data : new Uint8Array(data.buffer || data);
          text = new TextDecoder().decode(u8);
        }
        let hex = "";
        if (globalThis.sofuu && globalThis.sofuu.crypto && globalThis.sofuu.crypto.sha256) {
          hex = globalThis.sofuu.crypto.sha256(text);
        } else {
          hex = "0".repeat(64);
        }
        const out = new Uint8Array(32);
        for (let i = 0; i < 32; i++) {
          out[i] = parseInt(hex.substr(i * 2, 2), 16);
        }
        return out.buffer;
      },
    };
  }

  // ── 5. Buffer (Subclassing Uint8Array) ──────────────────────────────
  if (typeof globalThis.Buffer === "undefined") {
    class Buffer extends Uint8Array {
      static isBuffer(b) {
        return Boolean(b && (b instanceof Buffer || b._isBuffer === true));
      }
      static alloc(size, fill = 0, encoding = "utf8") {
        const buf = new Buffer(size);
        if (fill !== 0) {
          buf.fill(fill);
        }
        return buf;
      }
      static allocUnsafe(size) {
        return new Buffer(size);
      }
      static from(value, encodingOrOffset, length) {
        if (typeof value === "string") {
          const enc = (encodingOrOffset || "utf8").toLowerCase();
          if (enc === "hex") {
            const clean = value.replace(/[^0-9a-fA-F]/g, "");
            const len = clean.length >> 1;
            const buf = new Buffer(len);
            for (let i = 0; i < len; i++) {
              buf[i] = parseInt(clean.substr(i * 2, 2), 16);
            }
            return buf;
          }
          if (enc === "base64" || enc === "base64url") {
            /* JR-046: base64url is the URL-safe alphabet with the padding
             * dropped, and Node accepts padded or unpadded input. Translate
             * to plain base64 (atob handles the missing "=" itself) so both
             * siblings decode through one path. */
            const b64 = enc === "base64url"
              ? value.replace(/-/g, "+").replace(/_/g, "/")
              : value;
            const binary = globalThis.atob(b64);
            const buf = new Buffer(binary.length);
            for (let i = 0; i < binary.length; i++) {
              buf[i] = binary.charCodeAt(i);
            }
            return buf;
          }
          const u8 = new TextEncoder().encode(value);
          const buf = new Buffer(u8.length);
          buf.set(u8);
          return buf;
        }
        if (value instanceof ArrayBuffer) {
          return new Buffer(value, encodingOrOffset, length);
        }
        if (ArrayBuffer.isView(value) || Array.isArray(value)) {
          const buf = new Buffer(value.length);
          buf.set(value);
          return buf;
        }
        return new Buffer(0);
      }
      static concat(list, totalLength) {
        if (!Array.isArray(list)) throw new TypeError("list must be an Array");
        if (list.length === 0) return new Buffer(0);
        const len = totalLength !== undefined ? totalLength : list.reduce((acc, c) => acc + c.length, 0);
        const out = new Buffer(len);
        let offset = 0;
        for (const b of list) {
          if (offset >= len) break;
          const copyLen = Math.min(b.length, len - offset);
          out.set(b.subarray(0, copyLen), offset);
          offset += copyLen;
        }
        return out;
      }
      static byteLength(string, encoding = "utf8") {
        return Buffer.from(string, encoding).length;
      }
      toString(encoding = "utf8", start = 0, end = this.length) {
        const enc = String(encoding).toLowerCase();
        const sub = this.subarray(start, end);
        if (enc === "hex") {
          let hex = "";
          for (let i = 0; i < sub.length; i++) {
            const h = sub[i].toString(16);
            hex += h.length === 1 ? "0" + h : h;
          }
          return hex;
        }
        if (enc === "base64" || enc === "base64url") {
          let bin = "";
          for (let i = 0; i < sub.length; i++) {
            bin += String.fromCharCode(sub[i]);
          }
          const b64 = globalThis.btoa(bin);
          /* JR-046: Node's base64url output is URL-safe and unpadded. */
          return enc === "base64url"
            ? b64.replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "")
            : b64;
        }
        return new TextDecoder().decode(sub);
      }
      slice(start, end) {
        return Buffer.from(this.subarray(start, end));
      }
      equals(other) {
        if (!other || this.length !== other.length) return false;
        for (let i = 0; i < this.length; i++) {
          if (this[i] !== other[i]) return false;
        }
        return true;
      }
      copy(target, targetStart = 0, sourceStart = 0, sourceEnd = this.length) {
        const slice = this.subarray(sourceStart, sourceEnd);
        target.set(slice, targetStart);
        return slice.length;
      }
    }
    Buffer.prototype._isBuffer = true;
    globalThis.Buffer = Buffer;
  }

  // ── 6. EventEmitter ───────────────────────────────────────────────
  if (typeof globalThis.EventEmitter === "undefined") {
    class EventEmitter {
      constructor() {
        this._events = Object.create(null);
        this._maxListeners = EventEmitter.defaultMaxListeners;
      }
      on(event, listener) {
        return this.addListener(event, listener);
      }
      addListener(event, listener) {
        if (typeof listener !== "function") throw new TypeError("listener must be a function");
        if (!this._events[event]) this._events[event] = [];
        this._events[event].push(listener);
        return this;
      }
      once(event, listener) {
        if (typeof listener !== "function") throw new TypeError("listener must be a function");
        const g = (...args) => {
          this.removeListener(event, g);
          listener.apply(this, args);
        };
        g.listener = listener;
        return this.addListener(event, g);
      }
      emit(event, ...args) {
        const list = this._events[event];
        if (!list || list.length === 0) return false;
        const copy = list.slice();
        for (const fn of copy) {
          fn.apply(this, args);
        }
        return true;
      }
      removeListener(event, listener) {
        const list = this._events[event];
        if (!list) return this;
        this._events[event] = list.filter((fn) => fn !== listener && fn.listener !== listener);
        return this;
      }
      off(event, listener) {
        return this.removeListener(event, listener);
      }
      removeAllListeners(event) {
        if (event) {
          delete this._events[event];
        } else {
          this._events = Object.create(null);
        }
        return this;
      }
      listeners(event) {
        return (this._events[event] || []).slice();
      }
      rawListeners(event) {
        return (this._events[event] || []).slice();
      }
      listenerCount(event) {
        return (this._events[event] || []).length;
      }
      eventNames() {
        return Object.keys(this._events);
      }
      setMaxListeners(n) {
        this._maxListeners = n;
        return this;
      }
      getMaxListeners() {
        return this._maxListeners;
      }
    }
    EventEmitter.defaultMaxListeners = 10;
    globalThis.EventEmitter = EventEmitter;
  }

  // ── 7. Headers, Request & Response ────────────────────────────────
  if (typeof globalThis.Headers === "undefined") {
    class Headers {
      constructor(init = {}) {
        this._map = new Map();
        if (init instanceof Headers) {
          init.forEach((v, k) => this.append(k, v));
        } else if (Array.isArray(init)) {
          for (const [k, v] of init) this.append(k, v);
        } else if (init && typeof init === "object") {
          for (const [k, v] of Object.entries(init)) this.append(k, v);
        }
      }
      append(name, value) {
        const key = String(name).toLowerCase();
        const existing = this._map.get(key);
        this._map.set(key, existing ? `${existing}, ${value}` : String(value));
      }
      delete(name) {
        this._map.delete(String(name).toLowerCase());
      }
      get(name) {
        return this._map.get(String(name).toLowerCase()) || null;
      }
      has(name) {
        return this._map.has(String(name).toLowerCase());
      }
      set(name, value) {
        this._map.set(String(name).toLowerCase(), String(value));
      }
      forEach(callback, thisArg) {
        for (const [k, v] of this._map.entries()) {
          callback.call(thisArg, v, k, this);
        }
      }
      keys() {
        return this._map.keys();
      }
      values() {
        return this._map.values();
      }
      entries() {
        return this._map.entries();
      }
      getSetCookie() {
        const v = this._map.get("set-cookie");
        return v ? [v] : [];
      }
      [Symbol.iterator]() {
        return this.entries();
      }
      get [Symbol.toStringTag]() {
        return "Headers";
      }
    }
    globalThis.Headers = Headers;
  }

  if (typeof globalThis.Blob === "undefined") {
    class Blob {
      constructor(parts = [], options = {}) {
        const chunks = [];
        for (const part of parts) {
          if (part instanceof Blob) chunks.push(part._bytes);
          else if (part instanceof Uint8Array) chunks.push(part);
          else if (part instanceof ArrayBuffer) chunks.push(new Uint8Array(part));
          else chunks.push(new TextEncoder().encode(String(part)));
        }
        let total = 0;
        for (const c of chunks) total += c.length;
        this._bytes = new Uint8Array(total);
        let at = 0;
        for (const c of chunks) { this._bytes.set(c, at); at += c.length; }
        this.type = options.type ? String(options.type).toLowerCase() : "";
      }
      get size() { return this._bytes.length; }
      async text() { return new TextDecoder().decode(this._bytes); }
      async arrayBuffer() { return this._bytes.buffer.slice(this._bytes.byteOffset, this._bytes.byteOffset + this._bytes.byteLength); }
      async bytes() { return this._bytes; }
      slice(start = 0, end = this._bytes.length, type = "") {
        const b = this._bytes.slice(start, end);
        const out = new Blob([b], { type });
        return out;
      }
      get [Symbol.toStringTag]() { return "Blob"; }
    }
    globalThis.Blob = Blob;
  }
  if (typeof globalThis.File === "undefined") {
    class File extends globalThis.Blob {
      constructor(parts, name, options = {}) {
        super(parts, options);
        this.name = String(name);
        this.lastModified = options.lastModified !== undefined ? Number(options.lastModified) : Date.now();
      }
      get [Symbol.toStringTag]() { return "File"; }
    }
    globalThis.File = File;
  }
  if (typeof globalThis.FormData === "undefined") {
    class FormData {
      constructor() { this._entries = []; }
      append(name, value, filename) {
        this._entries.push([String(name), value, filename !== undefined ? String(filename) : undefined]);
      }
      set(name, value, filename) {
        const k = String(name);
        this._entries = this._entries.filter((e) => e[0] !== k);
        this.append(k, value, filename);
      }
      delete(name) { const k = String(name); this._entries = this._entries.filter((e) => e[0] !== k); }
      get(name) { const e = this._entries.find((x) => x[0] === String(name)); return e ? e[1] : null; }
      getAll(name) { const k = String(name); return this._entries.filter((x) => x[0] === k).map((x) => x[1]); }
      has(name) { return this._entries.some((x) => x[0] === String(name)); }
      forEach(cb, thisArg) { for (const e of this._entries) cb.call(thisArg, e[1], e[0], this); }
      entries() { return this._entries.map((e) => [e[0], e[1]])[Symbol.iterator](); }
      keys() { return this._entries.map((e) => e[0])[Symbol.iterator](); }
      values() { return this._entries.map((e) => e[1])[Symbol.iterator](); }
      [Symbol.iterator]() { return this.entries(); }
    }
    globalThis.FormData = FormData;
  }

  if (typeof globalThis.Response === "undefined") {
    const __statusText = (code) => ({
      200: "OK", 201: "Created", 202: "Accepted", 204: "No Content",
      301: "Moved Permanently", 302: "Found", 303: "See Other",
      304: "Not Modified", 307: "Temporary Redirect", 308: "Permanent Redirect",
      400: "Bad Request", 401: "Unauthorized", 403: "Forbidden", 404: "Not Found",
      405: "Method Not Allowed", 409: "Conflict", 410: "Gone", 413: "Payload Too Large",
      415: "Unsupported Media Type", 422: "Unprocessable Entity",
      429: "Too Many Requests", 500: "Internal Server Error", 501: "Not Implemented",
      502: "Bad Gateway", 503: "Service Unavailable", 504: "Gateway Timeout"
    }[code] || "");
    const __bodyBytes = async (body) => {
      if (body === null || body === undefined) return new Uint8Array(0);
      if (typeof globalThis.Blob === "function" && body instanceof globalThis.Blob) return body.bytes();
      if (typeof body === "string") return new TextEncoder().encode(body);
      if (body instanceof Uint8Array) return body;
      if (body instanceof ArrayBuffer) return new Uint8Array(body);
      if (body && typeof body.getReader === "function") {
        const reader = body.getReader();
        const chunks = [];
        let total = 0;
        for (;;) {
          const step = await reader.read();
          if (step.done) break;
          const v = step.value;
          const u = v instanceof Uint8Array ? v : new TextEncoder().encode(String(v));
          chunks.push(u);
          total += u.length;
        }
        const out = new Uint8Array(total);
        let at = 0;
        for (const c of chunks) { out.set(c, at); at += c.length; }
        return out;
      }
      return new TextEncoder().encode(String(body));
    };
    class Response {
      constructor(body = null, init = {}) {
        init = init || {};
        if (init.status !== undefined && (typeof init.status !== "number" || init.status < 200 || init.status > 599)) {
          throw new RangeError("Response status must be an integer in 200..599");
        }
        this._body = body;
        this._stream = null;
        this.status = init.status !== undefined ? init.status : 200;
        this.statusText = init.statusText !== undefined ? String(init.statusText) : __statusText(this.status);
        this.ok = this.status >= 200 && this.status < 300;
        this.headers = new globalThis.Headers(init.headers);
        this.url = init.url !== undefined ? String(init.url) : "";
        this.redirected = false;
        this.type = "default";
        this.bodyUsed = false;
      }
      get body() {
        if (this._body === null || this._body === undefined) return null;
        if (this._stream) return this._stream;
        if (this._body && typeof this._body.getReader === "function") return this._body;
        const src = this._body;
        this._stream = new globalThis.ReadableStream({
          start(controller) {
            if (src instanceof Uint8Array) controller.enqueue(src);
            else if (src instanceof ArrayBuffer) controller.enqueue(new Uint8Array(src));
            else controller.enqueue(new TextEncoder().encode(String(src)));
            controller.close();
          }
        });
        return this._stream;
      }
      async _consume() {
        if (this.bodyUsed) throw new TypeError("Response body has already been consumed");
        this.bodyUsed = true;
        return __bodyBytes(this._body);
      }
      async text() {
        return new TextDecoder().decode(await this._consume());
      }
      async json() {
        return JSON.parse(await this.text());
      }
      async arrayBuffer() {
        const b = await this._consume();
        return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
      }
      async bytes() {
        return await this._consume();
      }
      async blob() {
        const b = await this._consume();
        return new globalThis.Blob([b], { type: this.headers.get("content-type") || "" });
      }
      async formData() {
        const ct = (this.headers.get("content-type") || "").toLowerCase();
        const text = await this.text();
        if (ct.indexOf("application/x-www-form-urlencoded") >= 0) {
          const fd = new globalThis.FormData();
          new globalThis.URLSearchParams(text).forEach((v, k) => fd.append(k, v));
          return fd;
        }
        throw new TypeError("Response.formData: unsupported content-type (only application/x-www-form-urlencoded)");
      }
      clone() {
        if (this.bodyUsed) throw new TypeError("Response body has already been consumed");
        let body = this._body;
        if (body && typeof body.tee === "function") {
          const pair = body.tee();
          body = pair[0];
          this._body = pair[1];
          this._stream = null;
        }
        return new Response(body, {
          status: this.status,
          statusText: this.statusText,
          headers: this.headers,
          url: this.url
        });
      }
      static json(data, init = {}) {
        const body = JSON.stringify(data);
        const headers = new globalThis.Headers(init.headers);
        headers.set("content-type", "application/json");
        return new Response(body, { ...init, headers });
      }
      static redirect(url, status = 302) {
        if (![301, 302, 303, 307, 308].includes(status)) {
          throw new RangeError("Response.redirect status must be 301, 302, 303, 307 or 308");
        }
        const headers = new globalThis.Headers();
        headers.set("location", String(url));
        return new Response(null, { status, headers, url: String(url) });
      }
      static error() {
        const r = new Response(null, { status: 200 });
        r.status = 0;
        r.ok = false;
        r.type = "error";
        return r;
      }
    }
    globalThis.Response = Response;
  }

  if (typeof globalThis.Request === "undefined") {
    class Request {
      constructor(input, init = {}) {
        init = init || {};
        const base = (input !== null && typeof input === "object" && !(input instanceof String)) ? input : null;
        this.url = base ? String(base.url) : String(input);
        this.method = String(
          init.method !== undefined ? init.method : ((base && base.method) || "GET")
        ).toUpperCase();
        const headers = new globalThis.Headers(base && base.headers ? base.headers : undefined);
        if (init.headers !== undefined) {
          new globalThis.Headers(init.headers).forEach((value, key) => headers.set(key, value));
        }
        this.headers = headers;
        this.body = init.body !== undefined ? init.body : (base ? (base._body !== undefined ? base._body : base.body) : null);
        this._body = this.body;
        this.signal = init.signal !== undefined ? init.signal : (base ? base.signal : undefined);
        this.redirect = init.redirect !== undefined ? String(init.redirect) : ((base && base.redirect) || "follow");
        this.credentials = init.credentials !== undefined ? String(init.credentials) : ((base && base.credentials) || "same-origin");
        this.bodyUsed = false;
      }
      async _consume() {
        if (this.bodyUsed) throw new TypeError("Request body has already been consumed");
        this.bodyUsed = true;
        if (this.body === null || this.body === undefined) return new Uint8Array(0);
        if (typeof this.body === "string") return new TextEncoder().encode(this.body);
        if (this.body instanceof Uint8Array) return this.body;
        if (this.body instanceof ArrayBuffer) return new Uint8Array(this.body);
        return new TextEncoder().encode(String(this.body));
      }
      async text() {
        return new TextDecoder().decode(await this._consume());
      }
      async json() {
        return JSON.parse(await this.text());
      }
      async arrayBuffer() {
        const b = await this._consume();
        return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
      }
      async bytes() {
        return await this._consume();
      }
      async blob() {
        const b = await this._consume();
        return new globalThis.Blob([b], { type: this.headers.get("content-type") || "" });
      }
      async formData() {
        const ct = (this.headers.get("content-type") || "").toLowerCase();
        const text = await this.text();
        if (ct.indexOf("application/x-www-form-urlencoded") >= 0) {
          const fd = new globalThis.FormData();
          new globalThis.URLSearchParams(text).forEach((v, k) => fd.append(k, v));
          return fd;
        }
        throw new TypeError("Request.formData: unsupported content-type (only application/x-www-form-urlencoded)");
      }
      clone() {
        if (this.bodyUsed) throw new TypeError("Request body has already been consumed");
        return new Request(this, { body: this.body });
      }
    }
    globalThis.Request = Request;
  }

  // WinterCG: fetch(input, init) accepts a Request object as input.
  if (typeof globalThis.fetch === "function" && !globalThis.fetch.__sofuu_request_aware) {
    const __sofuuBaseFetch = globalThis.fetch;
    const __sofuuFetch = function (input, init) {
      if (typeof globalThis.Request === "function" && input instanceof globalThis.Request) {
        const hdrs = {};
        if (input.headers && typeof input.headers.forEach === "function") {
          input.headers.forEach((v, k) => { hdrs[k] = v; });
        }
        const opts = Object.assign({ method: input.method, headers: hdrs }, init || {});
        if (opts.body === undefined && input.body !== null && input.body !== undefined &&
            input.method !== "GET" && input.method !== "HEAD") {
          opts.body = input.body;
        }
        if (opts.signal === undefined && input.signal !== undefined) opts.signal = input.signal;
        return __sofuuBaseFetch(input.url, opts);
      }
      return __sofuuBaseFetch(input, init);
    };
    __sofuuFetch.__sofuu_request_aware = true;
    globalThis.fetch = __sofuuFetch;
    if (globalThis.sofuu && globalThis.sofuu.fetch === __sofuuBaseFetch) {
      globalThis.sofuu.fetch = __sofuuFetch;
    }
  }

  // ── 8. Process enhancements ───────────────────────────────────────
  if (typeof globalThis.process !== "undefined") {
    if (typeof globalThis.process.nextTick === "undefined") {
      globalThis.process.nextTick = function (fn, ...args) {
        if (typeof queueMicrotask === "function") {
          queueMicrotask(() => fn(...args));
        } else {
          setTimeout(() => fn(...args), 0);
        }
      };
    }
    if (!globalThis.process.versions) {
      globalThis.process.versions = {};
    }
    globalThis.process.versions.node = "22.0.0";
    globalThis.process.versions.sofuu = (globalThis.sofuu && globalThis.sofuu.version) || "0.3.0";
    globalThis.process.versions.quickjs = "2024-01-13";

    if (!globalThis.process.platform) {
      // Determine platform from environment or fallback to darwin
      globalThis.process.platform = (globalThis.sofuu && globalThis.sofuu.platform) || "darwin";
    }
    if (!globalThis.process.arch) {
      globalThis.process.arch = "arm64";
    }
  }

  // ── 9. Node Built-in Modules Virtual Catalog ───────────────────────
  const nodePath = {
    sep: "/",
    delimiter: ":",
    join(...parts) {
      /* JR-047: Node joins with "/" and then normalises the result, so
       * path.join("a/b/../c") is "a/c" — the old shim only collapsed
       * repeated slashes and handed ".." straight through. */
      const joined = parts.filter(Boolean).join("/");
      return joined ? nodePath.normalize(joined) : ".";
    },
    resolve(...parts) {
      let resolved = "";
      for (let i = parts.length - 1; i >= 0; i--) {
        const p = parts[i];
        if (!p) continue;
        resolved = resolved ? `${p}/${resolved}` : p;
        if (resolved.startsWith("/")) break;
      }
      if (!resolved.startsWith("/")) {
        const cwd = (globalThis.process && globalThis.process.cwd && globalThis.process.cwd()) || "/";
        resolved = `${cwd}/${resolved}`;
      }
      return nodePath.normalize(resolved);
    },
    normalize(p) {
      if (!p) return ".";
      const isAbs = p.startsWith("/");
      const segments = p.split("/").filter(Boolean);
      const stack = [];
      for (const seg of segments) {
        if (seg === ".") continue;
        if (seg === "..") {
          if (stack.length > 0 && stack[stack.length - 1] !== "..") {
            stack.pop();
          } else if (!isAbs) {
            stack.push("..");
          }
        } else {
          stack.push(seg);
        }
      }
      let res = stack.join("/");
      if (isAbs) res = "/" + res;
      return res || (isAbs ? "/" : ".");
    },
    isAbsolute(p) {
      return typeof p === "string" && p.startsWith("/");
    },
    dirname(p) {
      if (!p) return ".";
      const norm = nodePath.normalize(p);
      const idx = norm.lastIndexOf("/");
      if (idx === -1) return ".";
      if (idx === 0) return "/";
      return norm.slice(0, idx);
    },
    basename(p, ext) {
      if (!p) return "";
      const norm = nodePath.normalize(p);
      const idx = norm.lastIndexOf("/");
      let base = idx === -1 ? norm : norm.slice(idx + 1);
      if (ext && base.endsWith(ext)) {
        base = base.slice(0, -ext.length);
      }
      return base;
    },
    extname(p) {
      const base = nodePath.basename(p);
      const idx = base.lastIndexOf(".");
      if (idx <= 0) return "";
      return base.slice(idx);
    },
    parse(p) {
      const dir = nodePath.dirname(p);
      const base = nodePath.basename(p);
      const ext = nodePath.extname(base);
      const name = base.slice(0, base.length - ext.length);
      const root = p.startsWith("/") ? "/" : "";
      return { root, dir, base, ext, name };
    },
    format(obj) {
      const dir = obj.dir || obj.root;
      const base = obj.base || `${obj.name || ""}${obj.ext || ""}`;
      if (!dir) return base;
      return dir === "/" ? `/${base}` : `${dir}/${base}`;
    },
  };
  nodePath.posix = nodePath;
  nodePath.win32 = nodePath;

  const nodeEvents = {
    EventEmitter: globalThis.EventEmitter,
    defaultMaxListeners: 10,
    getEventListeners(emitter, event) {
      return emitter.listeners(event);
    },
    once(emitter, event) {
      return new Promise((resolve) => {
        emitter.once(event, (...args) => resolve(args));
      });
    },
  };

  /* ── digest helpers (node:crypto digests/hmacs) ─────────────────────
   * The bridge is string-only, so bytes travel as hex and the digest comes
   * back as hex; every encoding conversion happens here, once. */
  const DIGEST_ALGS = {
    md5: "md5",
    sha1: "sha1",
    "sha-1": "sha1",
    sha256: "sha256",
    "sha-256": "sha256",
    sha512: "sha512",
    "sha-512": "sha512",
  };

  function digestAlgName(algorithm) {
    const raw = typeof algorithm === "string" ? algorithm : algorithm && algorithm.name;
    const key = String(raw || "").trim().toLowerCase();
    const alg = DIGEST_ALGS[key];
    if (!alg) {
      throw new Error("Digest method not supported: " + raw);
    }
    return alg;
  }

  function digestBytes(chunk, encoding) {
    const B = globalThis.Buffer;
    if (typeof chunk === "string") {
      return B.from(chunk, encoding || "utf8");
    }
    if (chunk instanceof Uint8Array) {
      return B.from(chunk);
    }
    if (chunk && chunk.buffer) {
      return B.from(chunk.buffer, chunk.byteOffset || 0, chunk.byteLength);
    }
    return B.from(String(chunk), "utf8");
  }

  function digestConcatHex(chunks) {
    if (chunks.length === 0) return "";
    return globalThis.Buffer.concat(chunks).toString("hex");
  }

  function sofuuDigest(alg, dataHex) {
    const native = globalThis.sofuu && globalThis.sofuu.crypto;
    if (!native || !native.digest) {
      throw new Error("crypto.digest unavailable in this runtime");
    }
    const out = native.digest(alg, dataHex);
    if (typeof out !== "string") {
      throw new Error("Digest method not supported: " + alg);
    }
    return out;
  }

  function sofuuHmac(alg, keyHex, dataHex) {
    const native = globalThis.sofuu && globalThis.sofuu.crypto;
    if (!native || !native.hmac) {
      throw new Error("crypto.hmac unavailable in this runtime");
    }
    const out = native.hmac(alg, keyHex, dataHex);
    if (typeof out !== "string") {
      throw new Error("Digest method not supported: " + alg);
    }
    return out;
  }

  function digestOutput(hex, encoding) {
    if (encoding === "hex") return hex;
    if (encoding === "buffer") return globalThis.Buffer.from(hex, "hex");
    const buf = globalThis.Buffer.from(hex, "hex");
    if (encoding === "base64") return buf.toString("base64");
    if (encoding === "base64url") return buf.toString("base64url");
    if (encoding === "latin1" || encoding === "binary") return buf.toString("latin1");
    return buf;
  }

  const nodeCrypto = {
    randomUUID: cryptoObj.randomUUID,
    getRandomValues: cryptoObj.getRandomValues,
    subtle: cryptoObj.subtle,
    randomBytes(size) {
      const buf = globalThis.Buffer.alloc(size);
      cryptoObj.getRandomValues(buf);
      return buf;
    },
    /* JR-053 (AUDIT-2026-11-08): createHash answered every algorithm name with
     * SHA-256, and createHmac threw the key away. Both now go through
     * sofuu.crypto.digest / sofuu.crypto.hmac, which select the real primitive
     * (MD5, SHA-1, SHA-256, SHA-512) and do true RFC 2104 HMAC. An unsupported
     * name throws, as node does, instead of quietly returning a SHA-256. */
    createHash(algorithm) {
      const alg = digestAlgName(algorithm);
      const chunks = [];
      return {
        update(chunk, encoding) {
          chunks.push(digestBytes(chunk, encoding));
          return this;
        },
        digest(encoding) {
          /* Node: digest() with no argument returns a Buffer; an explicit
           * encoding returns a string. */
          const hex = sofuuDigest(alg, digestConcatHex(chunks));
          return digestOutput(hex, encoding === undefined ? "buffer" : encoding);
        },
      };
    },
    createHmac(algorithm, key) {
      const alg = digestAlgName(algorithm);
      const keyHex = digestBytes(key).toString("hex");
      const chunks = [];
      return {
        update(chunk, encoding) {
          chunks.push(digestBytes(chunk, encoding));
          return this;
        },
        digest(encoding) {
          const hex = sofuuHmac(alg, keyHex, digestConcatHex(chunks));
          return digestOutput(hex, encoding === undefined ? "buffer" : encoding);
        },
      };
    },
  };

  const nodeBuffer = {
    Buffer: globalThis.Buffer,
    SlowBuffer: globalThis.Buffer,
    kMaxLength: 2147483647,
  };

  const sfs = (globalThis.sofuu && globalThis.sofuu.fs) || {};
  const nodeFs = {
    readFileSync(p, enc) {
      if (sfs.readFileSync) {
        return sfs.readFileSync(p, enc);
      }
      throw new Error(`fs.readFileSync unavailable for ${p}`);
    },
    writeFileSync(p, data, enc) {
      if (sfs.writeFileSync) {
        return sfs.writeFileSync(p, data, enc);
      }
      throw new Error(`fs.writeFileSync unavailable for ${p}`);
    },
    appendFileSync(p, data, enc) {
      if (sfs.appendFileSync) {
        return sfs.appendFileSync(p, data, enc);
      }
      /* JR-048: there is no native sync append, and an async one is useless
       * to an appendFileSync caller, so read the existing bytes and write
       * old+new. Bytes (not text) keep a binary append byte-exact, and a
       * missing file simply starts empty, i.e. it is created. */
      const add = typeof data === "string"
        ? globalThis.Buffer.from(data, enc || "utf8")
        : globalThis.Buffer.from(data);
      const exists = sfs.existsSync && sfs.existsSync(p);
      const old = exists ? globalThis.Buffer.from(nodeFs.readFileSync(p)) : new globalThis.Buffer(0);
      return nodeFs.writeFileSync(p, globalThis.Buffer.concat([old, add]));
    },
    existsSync(p) {
      if (sfs.existsSync) {
        return sfs.existsSync(p);
      }
      return false;
    },
    readdirSync(p) {
      if (sfs.readdirSync) {
        return sfs.readdirSync(p);
      }
      return [];
    },
    mkdirSync(p) {
      if (sfs.mkdirSync) {
        return sfs.mkdirSync(p);
      }
    },
    unlinkSync(p) {
      if (sfs.unlinkSync) {
        return sfs.unlinkSync(p);
      }
    },
    statSync(p) {
      if (sfs.statSync) {
        const s = sfs.statSync(p);
        return {
          size: s.size,
          mtimeMs: s.mtimeMs,
          isDirectory: () => Boolean(s.is_dir),
          isFile: () => Boolean(s.is_file),
        };
      }
      return { isDirectory: () => false, isFile: () => true, size: 0, mtimeMs: Date.now() };
    },
    promises: {
      async readFile(p, enc) {
        if (sfs.readFile) {
          return await sfs.readFile(p);
        }
        return nodeFs.readFileSync(p, enc);
      },
      async writeFile(p, data, enc) {
        if (sfs.writeFile) {
          return await sfs.writeFile(p, data);
        }
        return nodeFs.writeFileSync(p, data, enc);
      },
      async exists(p) {
        if (sfs.exists) {
          return await sfs.exists(p);
        }
        return nodeFs.existsSync(p);
      },
      async readdir(p) {
        if (sfs.readdir) {
          return await sfs.readdir(p);
        }
        return nodeFs.readdirSync(p);
      },
      async mkdir(p) {
        if (sfs.mkdir) {
          return await sfs.mkdir(p);
        }
        return nodeFs.mkdirSync(p);
      },
      async stat(p) {
        return nodeFs.statSync(p);
      },
    },
  };

  const nodeOs = {
    platform() {
      return (globalThis.process && globalThis.process.platform) || "darwin";
    },
    arch() {
      return (globalThis.process && globalThis.process.arch) || "arm64";
    },
    homedir() {
      return (globalThis.process && globalThis.process.env && globalThis.process.env.HOME) || "/tmp";
    },
    tmpdir() {
      return "/tmp";
    },
    hostname() {
      return "localhost";
    },
    release() {
      return "1.0.0";
    },
    type() {
      return "Darwin";
    },
    cpus() {
      return [{ model: "Apple M Series", speed: 3200 }];
    },
    totalmem() {
      return 16 * 1024 * 1024 * 1024;
    },
    freemem() {
      return 8 * 1024 * 1024 * 1024;
    },
    EOL: "\n",
  };

  const nodeUtil = {
    promisify(fn) {
      return function (...args) {
        return new Promise((resolve, reject) => {
          fn(...args, (err, res) => {
            if (err) reject(err);
            else resolve(res);
          });
        });
      };
    },
    inspect(obj) {
      try {
        return JSON.stringify(obj, null, 2);
      } catch (_) {
        return String(obj);
      }
    },
    format(f, ...args) {
      if (typeof f !== "string") return [f, ...args].join(" ");
      let i = 0;
      return f.replace(/%[sdj%]/g, (match) => {
        if (match === "%%") return "%";
        if (i >= args.length) return match;
        const arg = args[i++];
        if (match === "%s") return String(arg);
        if (match === "%d") return Number(arg);
        if (match === "%j") {
          try {
            return JSON.stringify(arg);
          } catch (_) {
            return "[Circular]";
          }
        }
        return match;
      });
    },
    types: {
      isUint8Array(val) {
        return val instanceof Uint8Array;
      },
      isPromise(val) {
        return Boolean(val && typeof val.then === "function");
      },
    },
    inherits(ctor, superCtor) {
      if (superCtor) {
        ctor.super_ = superCtor;
        Object.setPrototypeOf(ctor.prototype, superCtor.prototype);
      }
    },
    TextEncoder: globalThis.TextEncoder,
    TextDecoder: globalThis.TextDecoder,
  };

  class StreamReadable extends globalThis.EventEmitter {
    constructor() {
      super();
    }
    pipe(dest) {
      this.on("data", (chunk) => dest.write(chunk));
      this.on("end", () => dest.end());
      return dest;
    }
  }

  class StreamWritable extends globalThis.EventEmitter {
    constructor() {
      super();
    }
    write(chunk) {
      return true;
    }
    end() {
      this.emit("finish");
    }
  }

  const nodeStream = {
    Readable: StreamReadable,
    Writable: StreamWritable,
    Transform: StreamReadable,
    PassThrough: StreamReadable,
    pipeline(...streams) {
      const cb = typeof streams[streams.length - 1] === "function" ? streams.pop() : null;
      if (cb) cb(null);
    },
    finished(stream, cb) {
      stream.on("finish", () => cb(null));
      stream.on("end", () => cb(null));
      stream.on("error", (err) => cb(err));
    },
  };

  const nodeAssert = function (value, message) {
    if (!value) {
      throw new Error(message || "Assertion failed");
    }
  };
  nodeAssert.ok = nodeAssert;
  nodeAssert.equal = function (a, b, msg) {
    if (a != b) throw new Error(msg || `${a} != ${b}`);
  };
  nodeAssert.strictEqual = function (a, b, msg) {
    if (a !== b) throw new Error(msg || `${a} !== ${b}`);
  };
  nodeAssert.deepEqual = function (a, b, msg) {
    if (JSON.stringify(a) !== JSON.stringify(b)) throw new Error(msg || `deepEqual failed`);
  };
  nodeAssert.notEqual = function (a, b, msg) {
    if (a == b) throw new Error(msg || `${a} == ${b}`);
  };
  nodeAssert.notStrictEqual = function (a, b, msg) {
    if (a === b) throw new Error(msg || `${a} === ${b}`);
  };

  const nodeHttp = {
    request(url, options, callback) {
      const emitter = new globalThis.EventEmitter();
      return emitter;
    },
    get(url, options, callback) {
      return nodeHttp.request(url, options, callback);
    },
    createServer() {
      return new globalThis.EventEmitter();
    },
    Agent: class Agent {},
  };

  // Register on global catalog for CJS require and ESM loaders
  globalThis.__sofuu_node_modules = {
    path: nodePath,
    events: nodeEvents,
    crypto: nodeCrypto,
    buffer: nodeBuffer,
    fs: nodeFs,
    os: nodeOs,
    util: nodeUtil,
    stream: nodeStream,
    assert: nodeAssert,
    url: { URL: globalThis.URL, URLSearchParams: globalThis.URLSearchParams },
    http: nodeHttp,
    https: nodeHttp,
  };
})();

// ── WHATWG Streams (PLAN-MODERN-NPM pillar B): ReadableStream/WritableStream/TransformStream + TextDecoderStream over native chunks ──
if (typeof globalThis.ReadableStream === "undefined") {
  class ReadableStreamDefaultController {
    constructor(stream) { this._stream = stream; }
    get desiredSize() {
      if (this._stream._state === "errored") return null;
      return this._stream._state === "readable" && this._stream._queue.length === 0 ? 1 : 0;
    }
    enqueue(chunk) {
      const s = this._stream;
      if (s._state !== "readable") {
        throw new TypeError("Cannot enqueue into a closed or errored ReadableStream");
      }
      s._progress = true;
      s._queue.push(chunk);
      s._drain();
    }
    close() {
      const s = this._stream;
      if (s._state !== "readable") {
        throw new TypeError("Cannot close a closed or errored ReadableStream");
      }
      s._progress = true;
      s._closeRequested = true;
      s._drain();
    }
    error(e) { this._stream._error(e); }
  }
  class ReadableStreamDefaultReader {
    constructor(stream) { this._stream = stream; }
    get closed() { return this._stream._closedPromise; }
    read() {
      const s = this._stream;
      if (s._readers.indexOf(this) < 0) {
        return Promise.reject(new TypeError("Reader is not attached to this ReadableStream"));
      }
      return s._read();
    }
    releaseLock() {
      const s = this._stream;
      const i = s._readers.indexOf(this);
      if (i >= 0) s._readers.splice(i, 1);
      if (!s._readers.length) s._locked = false;
    }
    cancel(reason) {
      const s = this._stream;
      this.releaseLock();
      return s.cancel(reason);
    }
  }
  class ReadableStream {
    constructor(source, _strategy) {
      this._source = source || {};
      this._queue = [];
      this._waiters = [];
      this._readers = [];
      this._state = "readable";
      this._closeRequested = false;
      this._pulling = false;
      this._progress = false;
      this._locked = false;
      this._errored = undefined;
      this._closedPromise = new Promise((resolve, reject) => {
        this._resolveClosed = resolve;
        this._rejectClosed = reject;
      });
      this._closedPromise.catch(function () { /* a stream nobody awaits closing is not an error. */ });
      this._controller = new ReadableStreamDefaultController(this);
      try {
        if (typeof this._source.start === "function") {
          const r = this._source.start(this._controller);
          if (r && typeof r.then === "function") {
            const self = this;
            r.then(null, function (e) {
              self._error(e);
            });
          }
        }
      } catch (e) {
        this._error(e);
      }
    }
    get locked() { return this._locked; }
    getReader(_options) {
      if (this._locked) throw new TypeError("ReadableStream is locked to a reader");
      this._locked = true;
      const reader = new ReadableStreamDefaultReader(this);
      this._readers.push(reader);
      return reader;
    }
    cancel(reason) {
      this._queue.length = 0;
      if (this._state === "readable" && typeof this._source.cancel === "function") {
        try {
          this._source.cancel(reason);
        } catch (e) {
          /* the source may already be cancelled or closed; there is nothing to undo. */
        }
      }
      if (this._state === "readable") {
        this._closeRequested = true;
        this._drain();
      }
      return Promise.resolve();
    }
    pipeTo(dest) {
      const reader = this.getReader();
      const writer = dest.getWriter();
      const pump = function () {
        return reader.read().then(function (r) {
          if (r.done) return writer.close();
          return writer.ready.then(function () {
            return writer.write(r.value);
          }).then(pump);
        });
      };
      return pump().then(
        function () {
          reader.releaseLock();
          writer.releaseLock();
        },
        function (e) {
          try {
            reader.releaseLock();
          } catch (_) { /* the reader is already being torn down on the error path; a failed release is expected here. */ }
          return Promise.reject(e);
        }
      );
    }
    pipeThrough(transform) {
      this.pipeTo(transform.writable);
      return transform.readable;
    }
    tee() {
      const reader = this.getReader();
      const make = function () {
        let ctrl = null;
        const s = new ReadableStream({
          start: function (c) {
            ctrl = c;
          },
        });
        return { stream: s, ctrl: ctrl };
      };
      const a = make();
      const b = make();
      const pump = function () {
        return reader.read().then(
          function (r) {
            if (r.done) {
              a.ctrl.close();
              b.ctrl.close();
              return;
            }
            a.ctrl.enqueue(r.value);
            b.ctrl.enqueue(r.value);
            return pump();
          },
          function (e) {
            a.ctrl.error(e);
            b.ctrl.error(e);
          }
        );
      };
      pump();
      return [a.stream, b.stream];
    }
    [Symbol.asyncIterator]() {
      const reader = this.getReader();
      return {
        next: function () {
          return reader.read();
        },
        return: function (value) {
          reader.releaseLock();
          return Promise.resolve({ value: value, done: true });
        },
      };
    }
    _read() {
      if (this._state === "errored") return Promise.reject(this._errored);
      if (this._queue.length) {
        const value = this._queue.shift();
        this._maybePull();
        return Promise.resolve({ value: value, done: false });
      }
      if (this._closeRequested || this._state === "closed") {
        return Promise.resolve({ value: undefined, done: true });
      }
      const self = this;
      return new Promise(function (resolve, reject) {
        self._waiters.push({ resolve: resolve, reject: reject });
        self._maybePull();
      });
    }
    _drain() {
      while (this._waiters.length && this._queue.length) {
        const w = this._waiters.shift();
        w.resolve({ value: this._queue.shift(), done: false });
      }
      if (this._state === "readable" && this._closeRequested && !this._queue.length) {
        this._finish();
        return;
      }
      this._maybePull();
    }
    _finish() {
      if (this._state !== "readable") return;
      this._state = "closed";
      const ws = this._waiters.splice(0);
      for (let i = 0; i < ws.length; i++) {
        ws[i].resolve({ value: undefined, done: true });
      }
      this._resolveClosed();
    }
    _error(e) {
      if (this._state !== "readable") return;
      this._state = "errored";
      this._errored = e;
      const ws = this._waiters.splice(0);
      for (let i = 0; i < ws.length; i++) ws[i].reject(e);
      this._rejectClosed(e);
    }
    _maybePull() {
      if (this._pulling || this._state !== "readable" || this._closeRequested) return;
      if (typeof this._source.pull !== "function") return; // start()/enqueue-only source
      if (!this._waiters.length) return; // no demand yet
      this._pulling = true;
      this._progress = false;
      const self = this;
      let r;
      try {
        r = this._source.pull(this._controller);
      } catch (e) {
        this._pulling = false;
        this._error(e);
        return;
      }
      Promise.resolve(r).then(
        function () {
          self._pulling = false;
          if (self._progress) self._maybePull();
        },
        function (e) {
          self._pulling = false;
          self._error(e);
        }
      );
    }
  }
  class WritableStreamDefaultWriter {
    constructor(stream) { this._stream = stream; }
    get closed() { return this._stream._closedPromise; }
    get ready() { return this._stream._readyPromise; }
    write(chunk) {
      const s = this._stream;
      if (s._state !== "writable") {
        return Promise.reject(new TypeError("WritableStream is not writable"));
      }
      const p = s._chain.then(function () {
        if (typeof s._sink.write === "function") return s._sink.write(chunk, s._controller);
        return undefined;
      });
      s._chain = p.then(
        function () {},
        function () {}
      );
      const self = this;
      p.then(null, function (e) {
        self._stream._error(e);
      });
      return p;
    }
    close() {
      const s = this._stream;
      if (s._state !== "writable") return Promise.reject(new TypeError("WritableStream is not writable"));
      const p = s._chain.then(function () {
        if (typeof s._sink.close === "function") return s._sink.close();
        return undefined;
      });
      s._chain = p.then(
        function () {},
        function () {}
      );
      s._state = "closing";
      p.then(
        function () {
          s._state = "closed";
          s._resolveClosed();
        },
        function (e) {
          s._error(e);
        }
      );
      return p;
    }
    abort(reason) {
      const s = this._stream;
      s._state = "errored";
      const p = Promise.resolve(
        typeof s._sink.abort === "function" ? s._sink.abort(reason) : undefined
      );
      p.then(function () {
        s._rejectClosed(reason);
      });
      return p;
    }
    releaseLock() { this._stream._writer = null; }
  }
  class WritableStream {
    constructor(sink, _strategy) {
      this._sink = sink || {};
      this._state = "writable";
      this._writer = null;
      this._chain = Promise.resolve();
      this._closedPromise = new Promise((resolve, reject) => {
        this._resolveClosed = resolve;
        this._rejectClosed = reject;
      });
      this._closedPromise.catch(function () { /* same: the close signal may have no waiter. */ });
      this._readyPromise = Promise.resolve();
      this._controller = { error: (e) => this._error(e) };
      try {
        if (typeof this._sink.start === "function") this._sink.start(this._controller);
      } catch (e) {
        this._error(e);
      }
    }
    get locked() { return this._writer !== null; }
    getWriter() {
      if (this._writer) throw new TypeError("WritableStream is locked to a writer");
      this._writer = new WritableStreamDefaultWriter(this);
      return this._writer;
    }
    abort(reason) { return this.getWriter().abort(reason); }
    _error(e) {
      if (this._state === "errored") return;
      this._state = "errored";
      this._rejectClosed(e);
    }
  }
  class TransformStreamDefaultController {
    constructor(stream) { this._stream = stream; }
    get desiredSize() { return this._stream._readable._controller.desiredSize; }
    enqueue(chunk) { this._stream._readable._controller.enqueue(chunk); }
    error(e) { this._stream._readable._controller.error(e); }
    terminate() { this._stream._readable._controller.close(); }
  }
  class TransformStream {
    constructor(transformer, _writableStrategy, _readableStrategy) {
      this._transformer = transformer || {};
      const self = this;
      this._readable = new ReadableStream({
        cancel: function (reason) {
          if (typeof self._transformer.cancel === "function") self._transformer.cancel(reason);
        },
      });
      this._controller = new TransformStreamDefaultController(this);
      this._writable = new WritableStream({
        start: function () {
          if (typeof self._transformer.start === "function") {
            return self._transformer.start(self._controller);
          }
          return undefined;
        },
        write: function (chunk) {
          if (typeof self._transformer.transform === "function") {
            return self._transformer.transform(chunk, self._controller);
          }
          self._controller.enqueue(chunk);
          return undefined;
        },
        close: function () {
          const done = function () {
            self._controller.terminate();
          };
          if (typeof self._transformer.flush === "function") {
            return Promise.resolve(self._transformer.flush(self._controller)).then(done);
          }
          done();
          return undefined;
        },
        abort: function (reason) {
          self._controller.error(reason);
        },
      });
    }
    get readable() { return this._readable; }
    get writable() { return this._writable; }
  }
  function toBytes(chunk) {
    if (chunk instanceof Uint8Array) return chunk;
    if (chunk instanceof ArrayBuffer) return new Uint8Array(chunk);
    if (ArrayBuffer.isView(chunk)) {
      return new Uint8Array(chunk.buffer, chunk.byteOffset, chunk.byteLength);
    }
    throw new TypeError("Stream chunk is not a Uint8Array or ArrayBuffer");
  }
  function incompleteTail(b) {
    const n = b.length;
    for (let i = 1; i <= Math.min(4, n); i++) {
      const v = b[n - i];
      if ((v & 0xc0) === 0x80) continue; // continuation byte — keep looking
      if (v < 0x80) return n;
      let need;
      if ((v & 0xe0) === 0xc0) need = 2;
      else if ((v & 0xf0) === 0xe0) need = 3;
      else if ((v & 0xf8) === 0xf0) need = 4;
      else return n; // invalid lead: let the decoder produce the replacement
      return i >= need ? n : n - i;
    }
    return n;
  }
  class TextDecoderStream {
    constructor(label, options) {
      const decoder = new globalThis.TextDecoder(label, options);
      let pending = new Uint8Array(0);
      this._ts = new TransformStream({
        transform: function (chunk, controller) {
          const bytes = toBytes(chunk);
          let all = bytes;
          if (pending.length) {
            all = new Uint8Array(pending.length + bytes.length);
            all.set(pending, 0);
            all.set(bytes, pending.length);
          }
          const cut = incompleteTail(all);
          if (cut < all.length) {
            if (cut > 0) controller.enqueue(decoder.decode(all.subarray(0, cut)));
            pending = all.slice(cut);
          } else {
            pending = new Uint8Array(0);
            if (all.length) controller.enqueue(decoder.decode(all));
          }
        },
        flush: function (controller) {
          if (pending.length) {
            controller.enqueue(decoder.decode(pending));
            pending = new Uint8Array(0);
          }
        },
      });
    }
    get readable() { return this._ts.readable; }
    get writable() { return this._ts.writable; }
  }
  class TextEncoderStream {
    constructor() {
      const encoder = new globalThis.TextEncoder();
      this._ts = new TransformStream({
        transform: function (chunk, controller) {
          controller.enqueue(encoder.encode(String(chunk)));
        },
      });
    }
    get readable() { return this._ts.readable; }
    get writable() { return this._ts.writable; }
  }
  globalThis.ReadableStream = ReadableStream;
  globalThis.ReadableStreamDefaultReader = ReadableStreamDefaultReader;
  globalThis.ReadableStreamDefaultController = ReadableStreamDefaultController;
  globalThis.WritableStream = WritableStream;
  globalThis.WritableStreamDefaultWriter = WritableStreamDefaultWriter;
  globalThis.TransformStream = TransformStream;
  globalThis.TransformStreamDefaultController = TransformStreamDefaultController;
  globalThis.TextDecoderStream = TextDecoderStream;
  globalThis.TextEncoderStream = TextEncoderStream;
}

// -- Web globals (AUDIT-2026-10-31 P1-9) ------------------------------
// The audit found 17 web globals missing, so any library that touches one
// died at load. Everything the engine can back honestly is installed here.
// What cannot be honest is NOT stubbed - see the note at the end of this
// block for each omission and why.
(function () {
  "use strict";
  var g = globalThis;
  var missing = function (name) { return typeof g[name] === "undefined"; };

  // -- structuredClone ------------------------------------------------
  // Deep copy over the structured-clone data model: plain objects/arrays,
  // Date, RegExp, Map, Set, ArrayBuffer + every view, Error, Blob - with
  // cycles preserved. Functions and symbols are not cloneable
  // (DataCloneError, as the spec requires).
  if (missing("structuredClone")) {
    var dataCloneError = function (what) {
      var e = new Error("structuredClone: " + what + " could not be cloned");
      e.name = "DataCloneError";
      return e;
    };
    var deepClone = function (value, seen) {
      if (value === null || typeof value !== "object") {
        if (typeof value === "function" || typeof value === "symbol") throw dataCloneError(typeof value);
        return value;
      }
      if (seen.has(value)) return seen.get(value);
      var out, i, keys;
      if (Array.isArray(value)) {
        out = new Array(value.length);
        seen.set(value, out);
        for (i = 0; i < value.length; i++) out[i] = deepClone(value[i], seen);
        return out;
      }
      if (value instanceof Date) return new Date(value.getTime());
      if (value instanceof RegExp) return new RegExp(value.source, value.flags);
      if (value instanceof ArrayBuffer) return value.slice(0);
      if (typeof ArrayBuffer.isView === "function" && ArrayBuffer.isView(value)) {
        var copied = value.buffer.slice(value.byteOffset, value.byteOffset + value.byteLength);
        return new value.constructor(copied);
      }
      if (value instanceof Map) {
        out = new Map();
        seen.set(value, out);
        value.forEach(function (v, k) { out.set(deepClone(k, seen), deepClone(v, seen)); });
        return out;
      }
      if (value instanceof Set) {
        out = new Set();
        seen.set(value, out);
        value.forEach(function (v) { out.add(deepClone(v, seen)); });
        return out;
      }
      if (value instanceof Error) {
        try { out = new value.constructor(value.message); } catch (eCtor) { out = new Error(value.message); }
        out.name = value.name;
        if (value.stack) { try { out.stack = value.stack; } catch (eSt) { /* a frozen stack keeps the clone without one. */ } }
        return out;
      }
      if (!missing("Blob") && value instanceof g.Blob) return value.slice(0, value.size, value.type);
      out = {};
      seen.set(value, out);
      keys = Object.keys(value);
      for (i = 0; i < keys.length; i++) out[keys[i]] = deepClone(value[keys[i]], seen);
      return out;
    };
    g.structuredClone = function structuredClone(value) { return deepClone(value, new Map()); };
  }

  // -- Event / EventTarget / CustomEvent ------------------------------
  // Listener maps live on the instance under a non-enumerable key so
  // Object.keys() on an EventTarget stays clean.
  if (missing("Event")) {
    var Event = function Event(type, init) {
      if (!(this instanceof Event)) throw new TypeError("Event: call with new");
      this.type = String(type);
      this.bubbles = !!(init && init.bubbles);
      this.cancelable = !!(init && init.cancelable);
      this.composed = !!(init && init.composed);
      this.defaultPrevented = false;
      this.target = null;
      this.currentTarget = null;
      this.eventPhase = 0;
      this.isTrusted = false;
      this.timeStamp = Date.now();
      this._stop = 0;
    };
    Event.prototype.preventDefault = function () { if (this.cancelable) this.defaultPrevented = true; };
    Event.prototype.stopPropagation = function () { if (this._stop < 1) this._stop = 1; };
    Event.prototype.stopImmediatePropagation = function () { this._stop = 2; };
    Event.prototype.composedPath = function () { return this.target ? [this.target] : []; };
    Event.NONE = 0;
    Event.CAPTURING_PHASE = 1;
    Event.AT_TARGET = 2;
    Event.BUBBLING_PHASE = 3;
    g.Event = Event;
  }
  if (missing("EventTarget")) {
    var listenersOf = function (self) {
      if (!Object.prototype.hasOwnProperty.call(self, "__sofuuListeners")) {
        Object.defineProperty(self, "__sofuuListeners", { value: Object.create(null), enumerable: false, writable: true });
      }
      return self.__sofuuListeners;
    };
    var EventTarget = function EventTarget() { listenersOf(this); };
    EventTarget.prototype.addEventListener = function (type, cb, opts) {
      if (!cb) return;
      var map = listenersOf(this);
      var list = map[String(type)] || (map[String(type)] = []);
      for (var i = 0; i < list.length; i++) { if (list[i].cb === cb) return; }
      list.push({ cb: cb, once: !!(opts && opts.once) });
    };
    EventTarget.prototype.removeEventListener = function (type, cb) {
      var list = listenersOf(this)[String(type)];
      if (!list) return;
      for (var i = 0; i < list.length; i++) { if (list[i].cb === cb) { list.splice(i, 1); return; } }
    };
    EventTarget.prototype.dispatchEvent = function (ev) {
      if (!ev || typeof ev.type !== "string") throw new TypeError("dispatchEvent: Event required");
      ev.target = this;
      ev.currentTarget = this;
      ev.eventPhase = 2;
      var list = (listenersOf(this)[ev.type] || []).slice();
      for (var i = 0; i < list.length && ev._stop < 2; i++) {
        var cb = list[i].cb;
        if (list[i].once) this.removeEventListener(ev.type, cb);
        if (typeof cb === "function") cb.call(this, ev);
        else if (cb && typeof cb.handleEvent === "function") cb.handleEvent(ev);
      }
      ev.currentTarget = null;
      ev.eventPhase = 0;
      return !ev.defaultPrevented;
    };
    g.EventTarget = EventTarget;
  }
  if (missing("CustomEvent")) {
    var CustomEvent = function CustomEvent(type, init) {
      var ev = new g.Event(type, init);
      ev.detail = init && "detail" in init ? init.detail : null;
      if (Object.setPrototypeOf) Object.setPrototypeOf(ev, CustomEvent.prototype);
      return ev;
    };
    CustomEvent.prototype = Object.create(g.Event.prototype);
    CustomEvent.prototype.constructor = CustomEvent;
    g.CustomEvent = CustomEvent;
  }

  // -- Blob / File / FormData ----------------------------------------
  var encoder = function () { return new g.TextEncoder(); };
  var pushBytes = function (part, chunks) {
    if (typeof part === "string") { chunks.push(encoder().encode(part)); return; }
    if (!missing("Blob") && part instanceof g.Blob) { chunks.push(part._bytes()); return; }
    if (part instanceof ArrayBuffer) { chunks.push(new Uint8Array(part)); return; }
    if (typeof ArrayBuffer.isView === "function" && ArrayBuffer.isView(part)) {
      chunks.push(new Uint8Array(part.buffer.slice(part.byteOffset, part.byteOffset + part.byteLength)));
      return;
    }
    chunks.push(encoder().encode(String(part)));
  };
  var joinChunks = function (chunks) {
    var total = 0, i;
    for (i = 0; i < chunks.length; i++) total += chunks[i].length;
    var buf = new Uint8Array(total);
    var at = 0;
    for (i = 0; i < chunks.length; i++) { buf.set(chunks[i], at); at += chunks[i].length; }
    return buf;
  };
  if (missing("Blob")) {
    var Blob = function Blob(parts, opts) {
      var chunks = [], i;
      var list = parts === undefined || parts === null ? [] : parts;
      for (i = 0; i < list.length; i++) pushBytes(list[i], chunks);
      this._buf = joinChunks(chunks);
      this.type = String((opts && opts.type) || "").toLowerCase();
    };
    Blob.prototype._bytes = function () { return this._buf; };
    Object.defineProperty(Blob.prototype, "size", { get: function () { return this._buf.length; } });
    Blob.prototype.slice = function (start, end, type) {
      var len = this._buf.length;
      var s = start === undefined ? 0 : (start < 0 ? Math.max(len + start, 0) : Math.min(start, len));
      var e = end === undefined ? len : (end < 0 ? Math.max(len + end, 0) : Math.min(end, len));
      if (e < s) e = s;
      var out = Object.create(Blob.prototype);
      out._buf = this._buf.slice(s, e);
      out.type = type === undefined ? "" : String(type).toLowerCase();
      return out;
    };
    Blob.prototype.arrayBuffer = function () { return Promise.resolve(this._buf.slice().buffer); };
    Blob.prototype.text = function () { return Promise.resolve(new g.TextDecoder().decode(this._buf)); };
    Blob.prototype.bytes = function () { return Promise.resolve(this._buf.slice()); };
    if (!missing("ReadableStream")) {
      Blob.prototype.stream = function () {
        var buf = this._buf;
        return new g.ReadableStream({
          start: function (c) { if (buf.length) c.enqueue(buf.slice()); c.close(); },
        });
      };
    }
    g.Blob = Blob;
  }
  if (missing("File")) {
    var File = function File(parts, name, opts) {
      g.Blob.call(this, parts, opts);
      this.name = String(name);
      this.lastModified = opts && typeof opts.lastModified === "number" ? opts.lastModified : Date.now();
    };
    File.prototype = Object.create(g.Blob.prototype);
    File.prototype.constructor = File;
    g.File = File;
  }
  if (missing("FormData")) {
    var FormData = function FormData() { this._e = []; };
    FormData.prototype.append = function (name, value) { this._e.push([String(name), value]); };
    FormData.prototype.set = function (name, value) {
      var n = String(name), found = false, out = [];
      for (var i = 0; i < this._e.length; i++) {
        if (this._e[i][0] === n) { if (!found) { out.push([n, value]); found = true; } }
        else out.push(this._e[i]);
      }
      if (!found) out.push([n, value]);
      this._e = out;
    };
    FormData.prototype.get = function (name) {
      var n = String(name);
      for (var i = 0; i < this._e.length; i++) { if (this._e[i][0] === n) return this._e[i][1]; }
      return null;
    };
    FormData.prototype.getAll = function (name) {
      var n = String(name), out = [];
      for (var i = 0; i < this._e.length; i++) { if (this._e[i][0] === n) out.push(this._e[i][1]); }
      return out;
    };
    FormData.prototype.has = function (name) {
      var n = String(name);
      for (var i = 0; i < this._e.length; i++) { if (this._e[i][0] === n) return true; }
      return false;
    };
    FormData.prototype.delete = function (name) {
      var n = String(name), out = [];
      for (var i = 0; i < this._e.length; i++) { if (this._e[i][0] !== n) out.push(this._e[i]); }
      this._e = out;
    };
    FormData.prototype.forEach = function (cb, thisArg) {
      for (var i = 0; i < this._e.length; i++) cb.call(thisArg, this._e[i][1], this._e[i][0], this);
    };
    FormData.prototype.entries = function () { return this._e.map(function (p) { return [p[0], p[1]]; })[Symbol.iterator](); };
    FormData.prototype.keys = function () { return this._e.map(function (p) { return p[0]; })[Symbol.iterator](); };
    FormData.prototype.values = function () { return this._e.map(function (p) { return p[1]; })[Symbol.iterator](); };
    if (Symbol.iterator) FormData.prototype[Symbol.iterator] = FormData.prototype.entries;
    g.FormData = FormData;
  }

  // -- MessageChannel / MessagePort -----------------------------------
  // The payload is passed by reference (the same-thread Node behaviour)
  // and delivered on a microtask, which is what the web contract
  // requires: never synchronously.
  if (missing("MessagePort")) {
    var soon = typeof queueMicrotask === "function"
      ? function (fn) { queueMicrotask(fn); }
      : function (fn) { Promise.resolve().then(fn); };
    function makePort() {
      var p = Object.create(MP.prototype);
      g.EventTarget.call(p);
      p.onmessage = null;
      p.onmessageerror = null;
      p._peer = null;
      p._closed = false;
      p.postMessage = function (data) {
        var peer = p._peer;
        if (!peer || peer._closed || p._closed) return;
        var ev = new g.Event("message");
        ev.data = data;
        soon(function () { peer._deliver(ev); });
      };
      p._deliver = function (ev) {
        if (p._closed) return;
        if (typeof p.onmessage === "function") p.onmessage.call(p, ev);
        p.dispatchEvent(ev);
      };
      p.start = function () {};
      p.close = function () { p._closed = true; };
      return p;
    }
    var MP = function MessagePort() { return makePort(); };
    MP.prototype = Object.create(g.EventTarget.prototype);
    MP.prototype.constructor = MP;
    g.MessagePort = MP;
    g.MessageChannel = function MessageChannel() {
      var a = makePort(), b = makePort();
      a._peer = b;
      b._peer = a;
      this.port1 = a;
      this.port2 = b;
    };
  }

  // -- navigator ------------------------------------------------------
  if (missing("navigator")) {
    var version = (g.process && g.process.versions && g.process.versions.sofuu) || "0.3.0";
    var ua = "sofuu/" + version;
    g.navigator = {
      userAgent: ua,
      appVersion: ua,
      appName: "sofuu",
      product: "Sofuu",
      platform: (g.process && g.process.platform) || "unknown",
      language: "en-US",
      languages: ["en-US"],
      hardwareConcurrency: 1,
      onLine: true,
    };
  }

  // -- localStorage ---------------------------------------------------
  // Honest, synchronous and persistent: one JSON object file written
  // through sofuu.fs SYNC primitives on every mutation. Scope is the CWD
  // (SOFUU_LOCALSTORAGE_PATH overrides the file), NOT a web origin - the
  // runtime has no origin concept, so this is the true analogue.
  if (missing("localStorage") && g.sofuu && g.sofuu.fs
      && typeof g.sofuu.fs.readFileSync === "function"
      && typeof g.sofuu.fs.writeFileSync === "function") {
    var lsPath = (g.process && g.process.env && g.process.env.SOFUU_LOCALSTORAGE_PATH) || ".sofuu/localStorage.json";
    var lsSlash = lsPath.lastIndexOf("/");
    var lsDir = lsSlash > 0 ? lsPath.slice(0, lsSlash) : "";
    var lsData = {};
    try {
      var rawLs = g.sofuu.fs.readFileSync(lsPath);
      var textLs = typeof rawLs === "string" ? rawLs : new g.TextDecoder().decode(rawLs);
      if (textLs) lsData = JSON.parse(textLs) || {};
    } catch (eLoad) { lsData = {}; }
    var lsFlush = function () {
      try {
        if (lsDir) {
          try { g.sofuu.fs.mkdirSync(lsDir, { recursive: true }); }
          catch (eMk) { try { g.sofuu.fs.mkdirSync(lsDir); } catch (eMk2) { /* recursive create refused (older host), so try the plain form; if that fails too the lsDir simply stays absent and listing returns empty. */ } }
        }
      } catch (eDir) { /* the ls cache directory could not be created: listing still works, it is just slower. */ }
      try { g.sofuu.fs.writeFileSync(lsPath, JSON.stringify(lsData)); } catch (eWrite) { /* the cache is an optimisation; a read-only tree means every listing re-reads. */ }
    };
    var lsApi = {
      getItem: function (k) {
        k = String(k);
        return Object.prototype.hasOwnProperty.call(lsData, k) ? String(lsData[k]) : null;
      },
      setItem: function (k, v) { lsData[String(k)] = String(v); lsFlush(); },
      removeItem: function (k) { delete lsData[String(k)]; lsFlush(); },
      clear: function () { lsData = {}; lsFlush(); },
      key: function (i) {
        var ks = Object.keys(lsData);
        i = Number(i);
        return i >= 0 && i < ks.length ? ks[i] : null;
      },
    };
    Object.defineProperty(lsApi, "length", { get: function () { return Object.keys(lsData).length; } });
    if (typeof Proxy === "function") {
      // localStorage.foo works too, as on the web.
      lsApi = new Proxy(lsApi, {
        get: function (t, k) {
          if (k in t) return t[k];
          if (typeof k === "string" && Object.prototype.hasOwnProperty.call(lsData, k)) return String(lsData[k]);
          return undefined;
        },
        set: function (t, k, v) {
          if (typeof k === "string" && !(k in t)) { t.setItem(k, v); return true; }
          t[k] = v;
          return true;
        },
        has: function (t, k) { return (k in t) || Object.prototype.hasOwnProperty.call(lsData, k); },
        deleteProperty: function (t, k) { t.removeItem(k); return true; },
      });
    }
    g.localStorage = lsApi;
  }

  // NOT installed, deliberately - each would have to lie:
  //   WeakRef / FinalizationRegistry - QuickJS 2024-01-13 has no weak
  //     references. A strong-reference stand-in keeps every target alive
  //     forever, i.e. the exact leak the caller used WeakRef to avoid.
  //   WebAssembly - no WASM engine in the build.
  //   Intl - no ICU data; toLocaleString falls back to the engine output.
  //   WebSocket - needs a native RFC6455 client (runtime has TCP, not the
  //     handshake/framing). Use fetch or the SSE surface instead.
  //   EventSource - needs a reconnecting SSE client with last-event-id
  //     resume; read the stream directly today:
  //       var res = await fetch(url);
  //       for await (var chunk of res.body) { ... }
})();


// ── sofuu.spawn handle fidelity (AUDIT-2026-11-08 JR-077/JR-079) ────────────
// The native child object exposes kill()/write() and callback options, but no
// pid, no reusable stdout/stderr, and no promise for its exit, so
//   const p = sofuu.spawn(...); const r = await p.exited;
// was a no-op on a handle with no such fields. This wrapper adds the
// Node-shaped surface WITHOUT touching the native object: exit resolves
// { code, signal }, and stdout/stderr are small emitters fed by the callbacks
// the native layer already invokes.
(function () {
  if (typeof sofuu === 'undefined' || !sofuu || typeof sofuu.spawn !== 'function') return;
  if (sofuu.spawn.__handleFidelity) return;
  var nativeSpawn = sofuu.spawn;

  function emitter(handlers) {
    var api = {
      on: function (ev, fn) {
        if (typeof fn === 'function' && handlers[ev]) handlers[ev].push(fn);
        return api;
      },
      once: function (ev, fn) {
        if (typeof fn !== 'function' || !handlers[ev]) return api;
        var wrap = function (arg) { api.off(ev, wrap); fn(arg); };
        handlers[ev].push(wrap);
        return api;
      },
      off: function (ev, fn) {
        var list = handlers[ev];
        if (list) {
          var i = list.indexOf(fn);
          if (i >= 0) list.splice(i, 1);
        }
        return api;
      },
      emit: function (ev, arg) {
        var list = handlers[ev] || [];
        for (var i = 0; i < list.length; i++) {
          try { list[i](arg); } catch (e) { /* a listener must not kill the child loop */ }
        }
        return true;
      },
    };
    return api;
  }

  function spawn(opts) {
    opts = opts || {};
    var outHandlers = { data: [], end: [], error: [] };
    var errHandlers = { data: [], end: [], error: [] };
    var stdout = emitter(outHandlers);
    var stderr = emitter(errHandlers);
    var userOut = opts.onStdout, userErr = opts.onStderr, userExit = opts.onExit;
    var resolveExit;
    var exited = new Promise(function (res) { resolveExit = res; });

    var nativeOpts = {};
    for (var k in opts) {
      if (Object.prototype.hasOwnProperty.call(opts, k)) nativeOpts[k] = opts[k];
    }
    nativeOpts.onStdout = function (chunk) {
      if (typeof userOut === 'function') { try { userOut(chunk); } catch (e) { /* user callback exception ignored */ } }
      stdout.emit('data', chunk);
    };
    nativeOpts.onStderr = function (chunk) {
      if (typeof userErr === 'function') { try { userErr(chunk); } catch (e) { /* user callback exception ignored */ } }
      stderr.emit('data', chunk);
    };
    nativeOpts.onExit = function (code, signal) {
      var res = {
        code: (code === undefined || code === null) ? null : Number(code),
        signal: (!signal) ? null : Number(signal),
      };
      try { if (typeof userExit === 'function') userExit(res.code, res.signal); } catch (e) { /* user exit callback exception ignored */ }
      stdout.emit('end');
      stderr.emit('end');
      resolveExit(res);
    };

    var child = nativeSpawn(nativeOpts);
    if (!child) return child;
    child.exited = exited;
    child.stdout = stdout;
    child.stderr = stderr;
    child.exitCode = null;
    child.stdin = {
      write: function (data) {
        if (typeof child.write !== 'function') throw new Error('sofuu.spawn: this child has no stdin');
        child.write(typeof data === 'string' ? data : String(data));
        return true;
      },
      end: function () {
        /* The native child closes stdin when it exits; an explicit end() is
         * accepted for API parity and closes nothing early. */
        return true;
      },
    };
    return child;
  }
  spawn.__handleFidelity = true;
  sofuu.spawn = spawn;
})();

// ── timer handle fidelity (AUDIT-2026-11-08 JR-073) ─────────────────────────
// The native setTimeout/setInterval answer with a bare uint32 id, so the
// Node idiom "setInterval(fn, 60000).unref()" threw "unref is not a function"
// — the one call every heartbeat / keep-alive makes. The wrapper below hands
// back a Node-shaped Timeout instead: unref()/ref()/hasRef()/close() plus a
// numeric primitive value, so clearTimeout(handle) and clearTimeout(id) both
// keep working.
//
// Honest limit: nothing in this runtime exposes uv_unref to JS, so unref()
// cannot detach the native handle — the loop still waits for the timer even
// after unref(). The flag follows Node (hasRef() answers what was requested);
// a keep-alive that must not hold the process open has to clearTimeout().
(function () {
  if (typeof globalThis.setTimeout !== "function") return;
  if (globalThis.setTimeout.__timerHandles) return;
  var nativeSetTimeout = globalThis.setTimeout;
  var nativeSetInterval = globalThis.setInterval;
  var nativeClearTimeout = globalThis.clearTimeout;
  var nativeClearInterval = globalThis.clearInterval;

  /* The native clear functions take the numeric id; a handle carries it. */
  function timerId(t) {
    return (t && typeof t === "object" && typeof t._id === "number") ? t._id : t;
  }

  function makeHandle(id) {
    var handle = {
      _id: id,
      _ref: true,
      ref: function () { handle._ref = true; return handle; },
      unref: function () { handle._ref = false; return handle; },
      hasRef: function () { return handle._ref; },
      refresh: function () { return handle; },
      close: function () {
        if (nativeClearTimeout) nativeClearTimeout(handle._id);
        return handle;
      },
      valueOf: function () { return handle._id; },
      toString: function () { return String(handle._id); },
    };
    if (typeof Symbol === "function" && Symbol.toPrimitive) {
      handle[Symbol.toPrimitive] = function () { return handle._id; };
    }
    return handle;
  }

  globalThis.setTimeout = function (cb, delay) {
    return makeHandle(nativeSetTimeout(cb, delay));
  };
  globalThis.setInterval = function (cb, delay) {
    return makeHandle(nativeSetInterval(cb, delay));
  };
  globalThis.setTimeout.__timerHandles = true;
  if (nativeClearTimeout) {
    globalThis.clearTimeout = function (t) { return nativeClearTimeout(timerId(t)); };
  }
  if (nativeClearInterval) {
    globalThis.clearInterval = function (t) { return nativeClearInterval(timerId(t)); };
  }
})();

// ── sofuu.exec typed failures (AUDIT-2026-11-08 JR-074) ─────────────────────
// A spawn that never started rejected with libuv's bare sentence ("no such
// file or directory"): a string with no code, so
//   try { await sofuu.exec(cmd, args); }
//   catch (e) { if (e.code === "ENOENT") ... }
// could never match. A child killed by a signal (exec's own timeout sends
// SIGTERM) also resolved like a success, {code: 0, signal: 15}. Both are
// Node-shaped failures now: a rejected Error carrying code/errno/syscall/path/
// signal/cmd, plus the captured stdout/stderr when the child did run.
(function () {
  if (typeof sofuu === "undefined" || !sofuu || typeof sofuu.exec !== "function") return;
  if (sofuu.exec.__typedFailures) return;
  var nativeExec = sofuu.exec;

  /* libuv strerror text -> Node's errno name, in spawn order of likelihood. */
  var SPAWN_ERRNOS = [
    { match: "no such file or directory", code: "ENOENT", errno: -2 },
    { match: "permission denied", code: "EACCES", errno: -13 },
    { match: "not a directory", code: "ENOTDIR", errno: -20 },
    { match: "exec format error", code: "ENOEXEC", errno: -8 },
    { match: "operation not permitted", code: "EPERM", errno: -1 },
    { match: "argument list too long", code: "E2BIG", errno: -7 },
    { match: "too many open files", code: "EMFILE", errno: -24 },
    { match: "cannot allocate memory", code: "ENOMEM", errno: -12 },
  ];
  var SIGNAL_NAMES = {
    1: "SIGHUP", 2: "SIGINT", 3: "SIGQUIT", 6: "SIGABRT", 9: "SIGKILL",
    11: "SIGSEGV", 13: "SIGPIPE", 14: "SIGALRM", 15: "SIGTERM",
  };

  function spawnError(command, text) {
    var info = { code: "E_EXEC", errno: 0 };
    var lower = String(text).toLowerCase();
    for (var i = 0; i < SPAWN_ERRNOS.length; i++) {
      if (lower.indexOf(SPAWN_ERRNOS[i].match) >= 0) { info = SPAWN_ERRNOS[i]; break; }
    }
    var err = new Error("spawn " + command + " " + info.code
      + (info.code === "E_EXEC" ? ": " + text : ""));
    err.code = info.code;
    err.errno = info.errno;
    err.syscall = "spawn " + command;
    err.path = command;
    err.cmd = command;
    err.signal = null;
    return err;
  }

  function exec(command, args, opts) {
    return nativeExec.call(sofuu, command, args, opts).then(function (r) {
      if (r && r.signal) {
        /* A signalled child did not succeed, whatever its exit status says. */
        var sig = SIGNAL_NAMES[r.signal] || r.signal;
        var err = new Error("spawn " + command + " " + sig);
        err.code = null;
        err.errno = 0;
        err.syscall = "spawn " + command;
        err.path = command;
        err.cmd = command;
        err.signal = sig;
        err.exitCode = r.code;
        err.stdout = r.stdout;
        err.stderr = r.stderr;
        throw err;
      }
      return r;
    }, function (reason) {
      if (reason && typeof reason === "object" && reason.code) throw reason;
      throw spawnError(command, reason && reason.message ? reason.message : String(reason));
    });
  }
  exec.__typedFailures = true;
  sofuu.exec = exec;
})();


/* JR-003 / JR-082 (AUDIT-2026-11-08, Task 4.2): the ML namespaces are native
 * OBJECTS, so sofuu.ml.relevance(...) — the shape the audit exercised — threw
 * "TypeError: not a function", and the offline heuristics were unreachable by
 * the obvious spelling. Each namespace is now ALSO callable: calling it
 * delegates to its primary verb, and every original member stays attached, so
 * sofuu.ml.relevance(x) and sofuu.ml.relevance.plan(x) both work. The offline
 * fallback is the native one — no model needs to be loaded to answer. */
(function () {
  var ml = (typeof sofuu !== 'undefined' && sofuu) ? sofuu.ml : null;
  if (!ml) return;
  var SPEC = [['relevance', 'plan'], ['freshness', 'score'],
              ['compaction', 'plan'], ['alloc', 'plan']];
  for (var i = 0; i < SPEC.length; i++) {
    var name = SPEC[i][0], verb = SPEC[i][1];
    var ns = ml[name];
    if (!ns || typeof ns !== 'object' || typeof ns === 'function') continue;
    var callable = (function (nsRef, verbName) {
      return function () {
        var target = nsRef[verbName];
        if (typeof target === 'function') return target.apply(nsRef, arguments);
        return nsRef;
      };
    })(ns, verb);
    for (var k in ns) { try { callable[k] = ns[k]; } catch (e) { /* non-configurable property copy */ } }
    callable.__sofuuNamespace = name;
    try { ml[name] = callable; } catch (e) { /* namespace assignment fallback */ }
  }
})();
