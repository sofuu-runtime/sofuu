<p align="center"><img src="https://sofuu.xyz/logo.png" width="110" alt="Sofuu logo"></p>

# Sofuu (素風)

> **Sofuu is a general-purpose runtime for AI — built to run anywhere from servers to smart devices.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-0.3.0--beta-orange.svg)](https://github.com/sofuu-runtime/sofuu/releases)
[![Binary Size](https://img.shields.io/badge/binary-%3C%2010%20MB-emerald.svg)](https://sofuu.xyz)
[![Platform](https://img.shields.io/badge/platform-macOS%20%7C%20Linux-lightgrey.svg)](https://sofuu.xyz/install)
[![TypeScript](https://img.shields.io/badge/TypeScript-Native-blue.svg)](https://sofuu.xyz)
[![MCP Native](https://img.shields.io/badge/MCP-Native-purple.svg)](https://docs.sofuu.xyz/plugins/)
[![Docs](https://img.shields.io/badge/docs-sofuu.xyz-blue.svg)](https://docs.sofuu.xyz/)

> *Beta software in active development. Feature readiness and platform verification vary across targets — see [BENCHMARKS.md](BENCHMARKS.md), [COMPAT.md](COMPAT.md), and [TESTING.md](TESTING.md).*

---

## Built for AI Agents & AI Applications

Sofuu unifies the AI application substrate inside a single native runtime (Rust, QuickJS, libuv) — eliminating Python virtual environments, heavyweight Node dependency trees, and separate vector database daemons.

### What Ships at the Core

* **Autonomous Agent Runtime (`sofuu.agent`, `sofuu.ai`):** Multi-step agent loops, cooperative scheduling, sub-agents, deterministic step/token budgets, prompt-cache prefix support, declared failover model routing, multimodal image/audio history, declarative `.agent.json` persistence, explicit event-sink backpressure modes, and native streaming across OpenAI, Anthropic, and compatible endpoints (`vLLM`, `llama.cpp`, Ollama, OpenRouter).
* **Kaze Language & Standalone Compilation (`sofuu compile`):** Compile JavaScript, TypeScript, or pure `.kaze` AI routines ([example-agents](example-agents/README.md)) into single executables across profile sizes (`micro`, `lean`, `full`).
* **Model Context Protocol (`sofuu.mcp`):** Native MCP client and server (`stdio`, Streamable HTTP, SSE, and zero-spawn `direct` in-process transport) with bidirectional `sampling`/`elicitation`/`roots` requests, namespaced approval receipts, multi-MB result streaming, configurable tool policies, and standalone MCP server binaries (`sofuu mcp build`).
* **On-Device Cognitive Memory (`sofuu.memory`):** Built-in **SQLite WAL** local vector & structured storage (`sofuu.memory`, `W_BRAIN`, `sofuu.storage`) by default, with decay/consolidation, offline 768-dim trigram embeddings (`sofuu.ai.embedLocal`), SIMD search, and optional legacy `.qtsq` read-compat/migration (`sofuu brain migrate --from qtsq --to sqlite`).
* **Serving & SDKs:** `sofuu serve` multi-tenant isolation (sessions, logs, memory brains, policies, quotas) with fail-closed management scopes and short-lived EdDSA/JWKS scoped bearer tokens; lossless `tool_use`/`tool_result` session export/import/resume; typed Swift and Kotlin session/memory/model/tool inspection APIs sharing one canonical usage envelope.
* **Safety, Diagnostics & Observability:** Policy/sandbox isolation (`sofuu.sandbox`, SSRF/path/secret guards), unified `v1` error envelopes, Scouter mathematical context/memory health checks (`sofuu.scouter`), JSONL run traces (`sofuu runs`, `sofuu resume`), plus built-in `sofuu lint` and isolated `sofuu test`. Network and filesystem containment are enforced at the syscall boundary — DNS-pinned `fetch` (`CURLOPT_RESOLVE` per redirect hop), `openat`/`O_NOFOLLOW` opens under policy roots, optional signed plugin manifests, pinned MCP server binaries, and `sofuu doctor` TLS/PQC posture reporting (`SOFUU_REQUIRE_PQC_TLS=1` fails closed).
* **Built-In Web & Full-Stack Engine (`sofuu dev` / `sofuu-web`):** Pure-Rust App/Pages filesystem router, QuickJS SSR & streaming `Suspense`, pooled runtime workers with `fetch()`, policy-file enforcement, native HMR/layout-aware Fast Refresh, server actions with CSRF guards, inline V3 source maps, `sofuu compile --web` full AOT runtime (pages, API routes, actions, middleware, streaming) with integrity-checked `SFUUWEB2` trailer, and schema-constrained `useObject` AI streaming.

---

## Quick Start

### Install

```bash
# macOS & Linux
curl -fsSL https://sofuu.xyz/install | sh

# Or via npm
npm install -g sofuu
```

### Build an AI Agent in One File

```javascript
// quickstart.js — local vector memory + tool execution + agent definition
const brain = sofuu.memory.open("./brain.db", 768);
brain.remember(sofuu.ai.embedLocal("runtime"), "Sofuu single-binary AI runtime.");

const [hit] = brain.recall(sofuu.ai.embedLocal("speed"), 1);
const sys = sofuu.tools.execute("system_info", {});

const agent = sofuu.agent.define({
  name: "assistant",
  system: "Cite sources.",
  tools: ["coding", "memory", "web"],
});

console.log(hit.text, "•", sys.platform || process.platform, "• agent:", agent.name);
```

Run it directly, serve an HTTP API, or compile into a native binary:

```bash
sofuu run quickstart.js
sofuu compile quickstart.js -o my-agent
sofuu agent run assistant "Summarize this workspace"
sofuu serve --brain ./brain.db
```

---

## Other Capabilities & Platform Surface

<details>
<summary>Plugins, Messaging Channels, Native GPU UI, Embeddable C ABI (`libsofuu`), PQC & Preview Modules</summary>

* **Plugins & Tools (`sofuu plugin`):** Drop-in JS/TS (`defineTool`, `defineProvider`, `defineService`) or WASM tools with schema validation, circuit breakers, and MCP export.
* **Messaging Channels (`sofuu.channels`):** Telegram, WhatsApp Cloud API, Slack/Discord/ntfy webhooks, and `sofuu gateway` with strict inbound policy checks ([CHANNELS.md](CHANNELS.md)).
* **Embeddable C ABI (`libsofuu`):** Pure-interpreter core (no JIT) with Swift (`sofuu-ios/`, `sofuu-macos/`), Kotlin (`sofuu-android-v-2/`), and C (`sofuu-capi`) bindings for mobile, desktop, and edge hardware.
* **Native GPU UI (`sofuu-ui`, `sofuu-gpu`, `sofuu-emu`):** Pure-Rust Scene IR compiler and native Metal / Vulkan / OpenGL / GLES compositor (zero WebView/browser) — built separately from the lean CLI (`cargo build -p sofuu-emu`, `cargo build -p sofuu-gpu --release`).
* **Adaptive Lifecycle & PQC (`sofuu-pqc`):** On-demand worker coordinator (`sofuu runtime status|drain`) and post-quantum cryptography primitives (`ML-KEM-768`, `ML-DSA`, `X25519` hybrid; LAN tunnel opt-in via `--features pqc-lan`).
* **Opt-In / Frozen Modules (excluded from default `./sofuu`):** `sofuu-web` and `sofuu-emu` live in standalone crates outside `default-members` (`cargo build -p sofuu-web`, `cargo build -p sofuu-emu`); in-core preview robotics (`--features robotics`), legacy web server (`--features web-legacy`), and frozen in-process inference (`--features infer`, frozen `2026-12-06`) are off by default and fail closed with `[E_CAPABILITY]`. Check active flags anytime via `sofuu capabilities`.

</details>

---

## Products Built on Sofuu

The Sofuu terminal **CLI** (`sofuu chat`) and **Mac app** (`sofuu-macos/`, alongside companion mobile/desktop shells) are reference products built **on top of** the Sofuu runtime — not Sofuu itself:

```bash
sofuu chat                 # Interactive terminal assistant built on Sofuu
sofuu lint --strict        # Static contract & safety check
sofuu test --strict        # Isolated per-file test runner
```

---

## Building from Source

Requires **Rust 1.80+**, `clang`/`gcc`, `cmake`, `make`, and system `libsqlite3` (preinstalled on macOS; `libsqlite3-dev` on Debian/Ubuntu). The [QTSQ](https://github.com/haruhito2666/qtsq) static library (`libqtsq.a`) is **optional** (only needed for legacy `.qtsq` read/migrate/export):

```bash
# 1. Build Sofuu (SQLite WAL default — no external QTSQ checkout required)
git clone https://github.com/sofuu-runtime/sofuu && cd sofuu
make deps
make

# Optional: link legacy QTSQ codec support for reading/migrating .qtsq stores
# export SOFUU_QTSQ_DIR=~/projects/qtsq && make -C "$SOFUU_QTSQ_DIR" && SOFUU_QTSQ_DIR="$SOFUU_QTSQ_DIR" make

# Optional: build standalone companions or opt-in core features
# cargo build --release -p sofuu-web     # web dev/build/AOT companion
# cargo build --release -p sofuu-emu     # UI emulator companion (needs sibling sofuu-ui/)
# cargo build --release -p sofuu-core --bin sofuu --features robotics,web-legacy,infer,pqc-lan

# 3. Verify locally
./sofuu doctor
make gate-fast     # unified gate, Tier 0 (static/caps/ABI/docs)
make gate          # unified gate, Tier 0 + Tier 1 suites + Tier 2 runtime invariants
```

See [TESTING.md](TESTING.md) and [SECURITY.md](SECURITY.md) for verification suites and security posture, and [CHANGELOG.md](CHANGELOG.md) for recent changes.

---

## License & Governance

Open source under the **MIT License** ([LICENSE](LICENSE)); [QTSQ](https://github.com/haruhito2666/qtsq) is licensed under Apache 2.0.

* **Author & Maintainer:** Built and maintained exclusively by **Haruhito** (external pull requests are not accepted; bug reports and feedback via [GitHub Issues](https://github.com/sofuu-runtime/sofuu/issues) are welcome).
* **Links:** [sofuu.xyz](https://sofuu.xyz) · [docs.sofuu.xyz](https://docs.sofuu.xyz/) · [@sofuu_runtime](https://x.com/sofuu_runtime)
