<p align="center"><img src="https://sofuu.xyz/logo.png" width="118" alt="Sofuu logo"></p>

# Sofuu (素風)

> *An early-stage native runtime for AI applications and agents. Written in Rust, QuickJS, and libuv, Sofuu includes JS/TS agent loops, Kaze scripting, QTSQ vector memory, and Model Context Protocol (MCP) support. Some workflows require model files, external services, or system libraries.*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-0.3.0--beta-orange.svg)](https://github.com/sofuu-runtime/sofuu/releases)
[![Binary Size](https://img.shields.io/badge/binary-%3C%2010%20MB-emerald.svg)](https://sofuu.xyz)
[![Platform](https://img.shields.io/badge/platform-macOS%20%7C%20Linux-lightgrey.svg)](https://sofuu.xyz/install)
[![TypeScript](https://img.shields.io/badge/TypeScript-Native-blue.svg)](https://sofuu.xyz)
[![MCP Native](https://img.shields.io/badge/MCP-Native-purple.svg)](https://docs.sofuu.xyz/plugins/)
[![Docs](https://img.shields.io/badge/docs-sofuu.xyz-blue.svg)](https://docs.sofuu.xyz/)
[![X](https://img.shields.io/badge/follow-%40sofuu__runtime-black?logo=x&logoColor=white)](https://x.com/sofuu_runtime)

> **Active development — iterating fast.** Open-source and MIT-licensed.

---

## Why Sofuu?

Sofuu brings agent loops, tools, local vector memory, and MCP into a native runtime for AI applications. Selected local workflows can run in one process; cloud models, remote tools, MCP servers, and some inference providers require external services.

The project is beta. Features and evidence vary by platform and execution path:

* **Native runtime:** QuickJS runs without a JIT. See [BENCHMARKS.md](BENCHMARKS.md) for measured startup conditions, not a universal latency bound.
* **On-Device Vector Memory (QTSQ):** Local vector storage is encrypted by default; plaintext mode and unencrypted exports are available. `embedLocal` uses a 768-dimensional trigram hash, not a trained semantic model.
* **Agents & Kaze:** JS/TS agent loops and domain toolpacks; Kaze routines and standalone compilation. Pure-Kaze local GGUF model execution on Metal GPU, durable memory persistence (`memory=durable`), real alert sinks (`stdout`, `stderr`, `file:<path>`), and the asynchronous model-and-tool bridge are verified in source; published binaries remain separately unverified.
* **Model Context Protocol (MCP):** Client and server support for selected protocol versions and transports; see the limitations below.
* **Policy and sandbox tools:** Selected tool, filesystem, network, and shell paths have policy checks; boundaries and approval handling depend on the execution surface. The agent run index, approvals and the `tool.run` policy decision are answered by JS, CLI, HTTP and the C ABI from the same trace/policy documents (`T8.10`); MCP server-initiated sampling/roots are available to in-process servers, while native/HTTP servers cannot initiate them yet. Model-backed `sofuu agent eval` needs an existing local GGUF and reports a coverage gap without one; scoring itself is deterministic and never fabricates an answer.
* **Unified Diagnostics:** Versioned diagnostic contract across all 11 divisions (`rt/diag_contract.rs`). Rustc-style human rendering with source line excerpts, masked literals, and multiline caret spans; structured JSON envelopes, crash-card postmortem integration, and `sofuu.diagnostics.*` JavaScript FFI surface (`sofuu.diagnostics.{classify,make,event}`).
* **Scouter Integrity Engine:** Deterministic, out-of-band analysis of model context health and cognitive memory integrity — no ML classifier, no second model, and no prompt rewriting. It measures the context it is given; it does not verify what the model said. Active in the interactive TUI, in headless agent runs (`sofuu agent run`), in autonomous agent loops, in the HTTP server (`GET /health`, `GET /v1/scouter`) and in the `system_info` tool. A surface with no Scouter substrate reports `scouter_unavailable` rather than a health verdict, and a score that was never measured is reported as `null`.
* **Embedding:** A C ABI and mobile wrappers are available; support and testing vary by platform. Hardware and app-store acceptance are not universally established.

---

## Quick Start (30 Seconds)

### 1. Install Sofuu

```bash
# One-line install (Linux & macOS, auto-detects architecture)
curl -fsSL https://sofuu.xyz/install | sh

# Or via npm
npm install -g sofuu
```

Official pre-compiled single binaries are available for macOS (Apple Silicon) and Linux (`x86_64` and `arm64` / Raspberry Pi 5). The published Linux archives are still over the project's 5.5 MiB release cap and need a re-cut — see [Platform evidence](#platform-evidence-2026-11-10) below.

---

### 2. Everything in One Process: Write AI as Normal Code

The following JavaScript example creates local vector memory, calls a native tool, and defines an agent. It does not invoke a model:

```javascript
// memory · native tools · agents · zero daemons
const brain = sofuu.memory.open("./brain.qtsq", 768);
brain.remember(sofuu.ai.embedLocal("runtime"), "AI runtime. Under 10 MB.");

// Recall from local memory using the same embedding space
const [hit] = brain.recall(sofuu.ai.embedLocal("speed"), 1);

// Native tool executed in-process
const sys = sofuu.tools.execute("system_info", {});

// Define an agent; invoking it requires a configured model provider
const agent = sofuu.agent.define({
  name: "assistant",
  system: "Cite sources.",
  tools: ["coding", "memory", "web"],
});

console.log(hit.text, "•", sys.platform || process.platform, "• agent:", agent.name);
// -> AI runtime. Under 10 MB. · darwin · agent: assistant
```

*This example does not invoke an agent or model. Local memory does not require a database server. The repository's `quickstart.js` runs these same three steps and prints a labelled line for each; the output above is the shortened snippet.*

Run it immediately with zero setup, or compile it into a standalone native executable:

```bash
# 1. Run directly
$ sofuu run quickstart.js

# 2. Compile into a native executable
$ sofuu compile quickstart.js -o my-agent
$ ./my-agent
```

> Local memory and selected local tools can work offline. Model-backed agents need a supported local model/backend or a configured remote provider; remote services need network access.

---

### 3. Instant Terminal Testing (No Files Needed)

You can also test Sofuu's capabilities directly from your terminal:

```bash
# Launch interactive AI chat with persistent session memory
$ sofuu chat

# One-liner vector memory test
$ sofuu eval 'const b = sofuu.memory.open("./brain.qtsq", 768); b.remember(sofuu.ai.embedLocal("fast"), "Local vector memory"); console.log(b.recall(sofuu.ai.embedLocal("speed"), 1)[0].text);'
```

---

### 4. Kaze: a language for AI applications

Kaze's language core is intended to be independently designed and implemented;
documented external host and security providers remain dependencies, not
Kaze-owned code. A Kaze-written compiler is a long-term self-hosting direction,
not an implemented feature. See [KAZE-VISION.md](KAZE-VISION.md).

The intended design is one Kaze language with human-oriented and
machine-oriented source syntaxes sharing semantics and safety rules. The
leading machine-syntax candidate is a tagged prefix-tree text form, subject to
comparison and further design; human syntax would evolve from current Kaze.
Machine syntax and conversion are planned, not implemented features.

Kaze is intended as a general-purpose language within AI: its vision spans AI software applications and AI-powered physical systems, not general-purpose computing outside AI. This is a goal, not a claim that every AI use case is supported today; see [KAZE-VISION.md](KAZE-VISION.md). The current embedded engine provides a parser, checker, VM, capability declarations and standalone compilation for supported routines. A script or compiled agent that declares AI or tool needs runs through an asynchronous bridge that routes AI calls through Sofuu's AI API and tool calls through its built-in tools or MCP client under the applicable policies. **A real Kaze model-and-authorized-tool journey has been exercised on a debug build, through `sofuu.kaze.runAsync`, a compiled agent, and `sofuu script run` for source and bytecode — with a configured remote provider and, separately, with pre-existing local GGUF weights and a real local MCP server.** A script that declares neither capability keeps the engine-free synchronous runner and refuses unavailable AI and tool backends. Memory backends are `memory=ephemeral` (a per-run in-memory CMA store), `memory=durable` and `memory=file:<path>` (persisted across process restarts); alert sinks are `alert=stdout`, `alert=stderr` and `alert=file:<path>`. Sensor, device and physical-hardware operations remain unavailable. Physical simulation is explicitly selected for drone or rover testing. Released binaries, other providers and live hardware still need separate verification. Do not use the examples for real-world actions or treat their output as evidence of verified live integrations.

See [embedded Kaze capability status](KAZE-EMBEDDED.md) for policy, backend and verification details.

The [Kaze examples](example-agents/README.md) can be inspected and checked without executing their capabilities:

```bash
sofuu script check example-agents/local_brief/agent.kaze
```

One of them, [Local Brief](example-agents/local_brief/README.md), is a real read-only workflow: a pure Kaze routine reads one operator-selected local file through an authorized MCP tool and returns a real model's answer about it. The other three are language examples whose capability calls fail closed because no backend is configured for them. None of them places an order, treats a patient, actuates equipment or sends a clinical alert; the trading, clinical and greenhouse themes are illustrative only.

Compilation packages supported routines as one executable; system libraries and any real backends needed by the workload remain separate.

## Platform evidence (2026-11-10)

| Platform | Available evidence | Limits |
| :--- | :--- | :--- |
| macOS arm64 | Published CLI archive and local build; startup and size measurements in [BENCHMARKS.md](BENCHMARKS.md). | An inspected compiled executable dynamically links system libraries. Measurements apply only to the recorded workload. |
| Linux arm64 and x86_64 | Published CLI archives and local builds are listed in [BENCHMARKS.md](BENCHMARKS.md). | Published Linux artifacts exceed the project's size cap; re-release and platform-specific verification are pending. |
| Android | Android source and an SDK package are described at [sofuu.xyz/embed](https://sofuu.xyz/embed). | Capability coverage varies by device and build; verify the artifact and device before use. |
| iOS / macOS SDK | C ABI and Swift wrapper sources exist. | SwiftPM/CocoaPods coordinates at the cited 0.3.0-beta tag were not installable in the 2026-10-31 site audit; verify a current release before using them. No app-store approval is claimed. |
| Watches, rings, RTOS, other smart devices | Future targets. | No device, OS, or app-store acceptance evidence established in this audit. |

## Core Runtime vs. Experimental Preview

Sofuu groups the main runtime surfaces and experimental modules below. Core means included in the product; it does not imply production readiness or a security guarantee.

| Subsystem | Status | Description |
| :--- | :---: | :--- |
| **Autonomous Agent Engine** | **Core** | `sofuu.agent`, cooperative scheduling (`scheduler.yield`), step budgets, resilient `edit_file` edits (whitespace-tolerant match, syntax dry-run), and real-time trace streaming. |
| **Domain Toolpacks** | **Core** | Modular toolpacks (`coding`, `web`, `memory`, `system`), single-instruction fuel sandbox, numbered unified diffs. |
| **Standalone Compiler** | **Core** | `sofuu compile`: native executables with a 32-byte `SOFUU_BIN_V1` trailer; signing and dependencies vary by platform. |
| **Vector Memory (QTSQ)** | **Core** | On-device `.qtsq` vector containers, cached KDF v2, plaintext zero-KDF mode, hardware SIMD search. |
| **Model Context Protocol (MCP)** | **Core** | Native client & server supporting stdio, HTTP, SSE, and direct in-process transports; dynamic tool discovery. |
| **Kaze Language for AI** | **Core** | AI-domain language and VM with authorized async model/tool dispatch. The broad AI application vision is not yet fully implemented. The local-GGUF path is verified in source (3/3 runs, source and compiled); the released artifact, other providers and live hardware stay unverified. |
| **Security Sandbox** | **Core** | Deterministic path traversal blocking, private CIDR SSRF filtering, credential shielding (`.env`, `id_rsa`). |
| **Local Inference Engine** | **Preview** | Built-in custom GGUF/SafeTensors engine. (For deployed local inference, use `sofuu-plugin-llamacpp` or remote providers). |
| **Robotics & MAVLink** | **Preview** | `sofuu drone`, MAVLink v2 codec, and GPIO line timers through hardware safety gates. |
| **Native Frontend Engine** | **Preview** | `sofuu dev` streaming JSX/TSX transpiler and reactive micro-runtime. |

---

## Core Capabilities

### 1. Model Context Protocol (MCP)

Sofuu provides native MCP client and server support for protocol versions `2025-06-18` and `2024-11-05`. Client transports include stdio, Streamable HTTP, legacy SSE, and in-process direct transport. Server behavior varies by transport; stdio resource and prompt handlers must be synchronous. External servers have their own requirements: the `npx` example below needs Node.js, npx, and access to the package.

#### MCP Client
Connect to local or remote MCP servers to discover tools, read resources, and execute actions:

```javascript
// Connect via stdio, Streamable HTTP, or legacy SSE
const client = await sofuu.mcp.connect("npx -y @modelcontextprotocol/server-filesystem /tmp");
// or: await sofuu.mcp.connect({ url: "http://127.0.0.1:9000/mcp", transport: "http" });

// Discover tool inventory and call tools
const tools = await client.listTools();
const result = await client.call("read_file", { path: "/tmp/notes.txt" });
console.log(result.text);

client.disconnect();
```

* **Transports Supported:** `stdio` (command spawning with newline-delimited JSON-RPC), `http` (Streamable HTTP with session handling), `sse` (HTTP+SSE), and `direct` (in-memory).
* **Configuration & Policy (`~/.sofuu/mcp.json`):** Configure persistent servers with per-server tool allow/deny filters (`tools: { allow: ["read_file"], deny: ["write_file"] }`) and secret store resolution (`TOKEN: { secret: "MCP_TOKEN" }`).
* **Current tool limitations:** A lost MCP response or deadline after a potentially effectful call is reported as `E_MCP_OUTCOME_UNKNOWN`; inspect the operation before retrying. Calls requiring `approval.mode: "always"` are settled by a single-use approval receipt minted at the prompt (sha256 over the canonical arguments, 60 s TTL); a dispatch that reaches the tool boundary without a receipt still fails closed with `E_POLICY_APPROVAL_REQUIRED`. Guardrail detectors exist but default to `off`; `mask`/`deny` are opt-in.

#### MCP Server
Build standalone or in-process MCP servers in TypeScript or JavaScript:

```javascript
const server = sofuu.mcp.serve({ name: "math-service", version: "1.0.0" });
const fib = n => {
  let a = 0, b = 1;
  for (let i = 0; i < n; i++) [a, b] = [b, a + b];
  return a;
};

// Register tools with schema validation
server.tool("fibonacci", {
  description: "Calculate the nth Fibonacci number",
  schema: { type: "object", properties: { n: { type: "integer", minimum: 0, maximum: 78 } }, required: ["n"] }
}, async ({ n }) => {
  return { result: fib(n) };
});

// Register resources and prompts
server.resource("system://platform", { mimeType: "application/json" }, () => {
  return JSON.stringify({ platform: process.platform });
});

// Composable onion middleware (applies to the direct and HTTP transports;
// a stdio server is served natively and does not run this pipeline)
server.use(async (ctx, next) => {
  console.error(`[MCP] Invoking ${ctx.toolName}`);
  await next();
});

server.start(); // Spawns over stdio for Cursor, Claude Desktop, or custom clients
```

#### In-Memory Direct Transport for Agents
Connect an in-process MCP server directly to an autonomous agent without process spawning or serialization overhead:

```javascript
const directClient = await sofuu.mcp.connect(server, { transport: "direct" });
const agent = sofuu.agent.define({
  name: "calculator-agent",
  tools: [directClient],
});
```

#### CLI Tooling & Standalone Micro-Binary Compilation
Sofuu includes CLI commands to test, inspect, link, and compile MCP servers:

```bash
# Test handshake, protocol negotiation, and tool count
sofuu mcp test "npx -y @modelcontextprotocol/server-filesystem /tmp"

# Inspect and execute a tool directly from the terminal
sofuu mcp inspect "npx -y some-server" --call echo --args '{"text":"hello"}'

# Synchronize server configurations into your editor
sofuu mcp link cursor           # Configure in Cursor IDE
sofuu mcp link claude-desktop   # Configure in Claude Desktop

# Compile any MCP server into a standalone single-file micro-binary (~2 MB)
sofuu mcp build server.ts -o dist/my-mcp-server
```

* **Micro-Profile Optimization (`sofuu-micro` base):** `sofuu mcp build` automatically targets the minimal `micro` compilation profile (~2 MB). It strips out cognitive agent loops, chat TUI, and local inference machinery, keeping only QuickJS, libuv, and the streamable MCP protocol engine.
* **Deployment:** The compiled executable does not need a separate Node.js or Python installation for supported code. It may still depend on OS libraries and any external servers or services it calls.

Documentation: [sofuu.xyz/mcp](https://sofuu.xyz/mcp)

---

### 2. Plugins & Extensibility

Sofuu is extensible directly from TypeScript, JavaScript, or WebAssembly with **no build step**. Drop a file into `./plugins/` (or `~/.sofuu/plugins/`), or install via `sofuu plugin add`, and it is discovered, validated, and registered at startup.

#### Plugin Categories
* **Tools (`defineTool`, `defineWasmTool`):** In-process JS/TS tools or zero-trust WASM sandboxed tools with isolated linear memory and fuel limits.
* **Providers (`defineProvider`):** Custom or local model backends (e.g. `sofuu plugin add llamacpp`, Ollama, or custom HTTP endpoints).
* **Storage & Vector Stores (`defineVectorStore` / `defineStorage`):** Connect remote databases (e.g. pgvector, Pinecone) as an asynchronous dual-write mirror behind local QTSQ memory. Exposed automatically as MCP resources.
* **Services (`defineService`):** Background lifecycle hooks (`onStart`, `onTurnStart`, `onToolCall`, `onToolResult`, `onTurnEnd`, `onStop`).
* **OpenAPI & MCP Ingest (`useOpenAPI`, `ingestMcp`):** Automatic zero-code bridging of external REST APIs and MCP servers.
* **Bi-Directional Serving (`sofuu plugin serve`, `exportAsMcp`):** Export 5-shield plugins outward as standard MCP servers over stdio or Streamable HTTP.

#### Defining a Sandboxed Tool
```typescript
import { defineTool, z } from "sofuu";

export default defineTool({
  name: "weather",
  description: "Get current weather for a city",
  schema: z.object({ city: z.string() }),
  timeoutMs: 5000,
  permissions: { net: ["api.weatherapi.com"] }, // Network allowlist
  circuitBreaker: { failureThreshold: 5, resetTimeoutMs: 30000 },
  async run({ city }, ctx) {
    const res = await ctx.fetch(`https://api.weatherapi.com/v1/current.json?q=${city}`);
    return res.json();
  },
});
```

#### Fault Isolation & Execution Safety
Plugin tools run in-process and must be trusted as code; their helpers provide checks but are not an OS-level sandbox:
* **Input & Output Validation:** Arguments are validated against the schema before handler execution (`E_SCHEMA`).
* **Guarded helpers:** `ctx.fs` scopes supported operations to the project directory, and `ctx.fetch` checks declared network hosts (`E_DENIED`).
* **Timeouts & Circuit Breakers:** Watchdogs report timeouts and signal cancellation; repeated failures can open a circuit. In-process code may not cooperate with cancellation.
* **Error Handling:** The wrapper converts supported exceptions and rejected promises to typed results (`E_TOOL`); it cannot contain every crash or resource exhaustion.

The plugin tool wrapper rejects missing, invalid, or failed policy evaluation.
`sofuu.plugins.invoke` handles policy approval requests; callers using a tool's
`execute` method directly are responsible for handling an `ask` decision.

#### CLI Workflow
```bash
sofuu plugin add llamacpp                   # Install official local LLM provider bridge
sofuu plugin init weather --category=tool   # Scaffold new tool in ./plugins/weather.ts
sofuu plugin validate plugins/weather.ts    # Parse, check types, and verify registration (or .wasm)
sofuu plugin test weather '{"city":"Oslo"}' # Invoke tool once and print execution envelope
sofuu plugin list                           # View all registered plugins and breaker states
sofuu plugin serve weather --port=8765 --http # Export 5-shield plugin as Streamable HTTP MCP server
```

Documentation: [docs.sofuu.xyz](https://docs.sofuu.xyz/)

---

### 3. Cloud LLM Streaming (Any Provider)

Stream from OpenAI, Anthropic, or any OpenAI-compatible server (DeepSeek, OpenRouter, vLLM, LM Studio) with zero SDKs to install. OpenAI and Anthropic are built in; any other OpenAI-compatible host is reached as a custom provider with an explicit `base_url`:

```javascript
// server.js
const server = sofuu.http.createServer(async (req, res) => {
  res.writeHead(200, { "Content-Type": "text/plain" });
  const stream = sofuu.ai.stream("Explain SIMD vector registers in simple terms.", {
    provider: "openai",
    model: "gpt-4o",
  });
  for await (const chunk of stream) {
    res.write(chunk.text);
  }
  res.end();
});

server.listen(3000, "0.0.0.0");
```

---

### 4. Universal Execution Sandbox

`sofuu.sandbox` executes JavaScript or TypeScript in an isolated QuickJS realm with strict memory and instruction-fuel limits:

```javascript
// Fresh realm, run untrusted code, and destroy
const report = sofuu.sandbox.run("1 + 2 * 3", {
  preset: "strict", // 2s deadline, 5M instruction fuel meter, 32MB memory cap
});
console.log(report.result);   // 7
console.log(report.fuelUsed); // instructions charged
```

---

### 5. Agent Observability & Recovery

Built-in append-only JSONL tracing and tamper-proof mathematical health monitoring:

* **Append-Only Traces:** Turns and tool steps append to `.sofuu/logs/agent-<run_id>.jsonl` with total-order sequence numbers.
* **Scouter Health & Integrity Monitor:** Deterministic out-of-band mathematical analyzer (`sofuu.scouter`, `/scouter`, `/health`) with no ML model in the loop. It evaluates sliding-window Shannon entropy, role-delimiter spoofing, Zipfian deviation, cognitive memory Sybil clusters, semantic contradictions, and gravity traps. Active in headless agent runs (`sofuu agent run`), autonomous agent loops, the HTTP server (`GET /health`, `GET /v1/scouter`) and the interactive TUI. It carries no published latency guarantee: there is no per-turn benchmark for it.
* **Secret Redaction:** Recognized credential and path patterns are redacted in supported diagnostic paths; coverage is not exhaustive.
* **Crash Post-Mortems:** Diagnostic cards may be written to `.sofuu/crashes/<crash_id>.json` on a best-effort basis.
* **Resumable Execution:** `sofuu resume <run_id>` requires a usable checkpoint; redacted or truncated checkpoints can be refused.

```bash
sofuu logs                     # List past agent runs
sofuu logs show <run_id>       # Render colored, step-by-step transcript
sofuu logs --last-error        # View post-mortem card for the latest failure
sofuu runs                     # List the trace-derived run index
sofuu runs show <run_id>       # One run as JSON
sofuu runs events <run_id>     # Paginated trace events
sofuu runs gc                  # Delete completed traces older than 30 days
sofuu resume <run_id>          # Resume an interrupted run from its last checkpoint
# Inside interactive chat (`sofuu chat`):
/scouter                       # Inspect mathematical context & memory health HUD
/health                        # Alias for /scouter diagnostics
```

---

### 6. Continuous Context Persistence & Local Model Reliability

Running multi-step agents against local inference servers (`llama.cpp`, Ollama, vLLM) with MCP tools often breaks on conventional runtimes due to schema token bloat and KV cache limits. Sofuu includes context-management techniques that may help within a model's limits; neither retention nor uninterrupted execution is guaranteed:

* **Real KV Cache Discovery:** Discovers active `meta.n_ctx` limits directly from local `/v1/models` endpoints, ensuring prompt budgeting aligns with true server KV cache allocation.
* **MCP Schema Slimming:** Under tight context budgets, tool descriptions and parameter schemas can be compacted; savings vary with the tool set and model.
* **Small Model Tool Steering:** Attempts to help supported local models produce tool calls; results depend on the model and task.
* **Budgeting & Retry:** Preflight budgeting includes tool overhead; some context-limit errors can trigger compaction and a retry. A retry can still fail or lose context.

---

### 7. Standalone Compiler & Minimum Size Profiles (`sofuu compile`)

Sofuu can compile supported JavaScript, TypeScript, and Kaze (`.kaze`) programs into a single executable with a 32-byte `SOFUU_BIN_V1` trailer. A separate Node.js or Python installation is not needed for supported code; OS libraries and workflow-specific models, servers, or providers may still be required.

To achieve minimal binary sizes across different deployment targets, Sofuu provides dedicated compiler profiles:

| Profile | Flag | Base Runtime | Target Size | Included Subsystems | Best For |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **Micro** | `--profile micro` | `sofuu-micro` | **~2.0–2.5 MB** | Minimal QuickJS + libuv + MCP stream parser. No agent loops, no TUI, no inference. | Single-purpose tools, microservices, MCP servers (`sofuu mcp build`). |
| **Lean** *(Default)* | `--lean` | `sofuu-agent` | **~5.4 MB** | Full QuickJS, libuv, vector memory (`sofuu.memory`), sandboxed tools, policy gates, and agent loop (`sofuu.agent`). Drops local GGUF engine and chat TUI. | Autonomous agents, background daemons, CLI tools. |
| **Full** | `--full` / `--with-inference` | `sofuu` | **~6.8 MB** | Entire engine: local GGUF/SafeTensors CPU inference, MAVLink robotics, JSX transpiler, and full CLI. | Fully self-contained local offline inference systems. |

#### Compiler CLI Usage

```bash
# 1. Compile an agent with the lean profile (default, under 10 MB):
sofuu compile agent.js -o dist/my-agent

# 2. Compile an MCP server with the ultra-lean micro-profile (~2 MB):
sofuu mcp build server.ts -o dist/my-mcp-server
# Or equivalently:
sofuu compile server.ts --profile micro -o dist/my-mcp-server

# 3. Carry on-device vector memory inside the binary trailer:
sofuu compile agent.js --embed-brain ./knowledge.qtsq -o dist/agent-with-brain

# 4. Compile pure declarative Kaze agents:
sofuu compile agent.kaze -o dist/kaze-agent
```

---

## Messaging Channels & Network Boundary

`sofuu.channels` is a platform-level messaging subsystem: Telegram, WhatsApp
Cloud API, Slack/Discord/ntfy-style webhooks, and native desktop notifications,
with verified two-way inbound messages routed into any agent. The transports are
fully domain-agnostic — an adapter sends exactly the text it is handed.

```js
await sofuu.channels.send({ title: 'Alert', text: 'Threshold crossed.', severity: 'warn' });

const sub = sofuu.channels.listen({
  agent: 'ops_assistant',      // tagged external prompt, per-sender session
  permissionProfile: 'plan',   // remote senders cannot write or run shell by default
});
```

Configure with `channels.json` and the same discovery model as `models.json`:
`--channels-config`, `SOFUU_CHANNELS_CONFIG`, `<binary>.channels.json`, then
`channels.json`. Secrets accept `env:VAR_NAME`; the wizard writes `0600` files.
Telegram inbound uses outbound long polling (zero open ports). WhatsApp and
generic webhooks arrive through `sofuu gateway` or the `/webhooks/*` routes on
`sofuu serve`, with constant-time HMAC/bearer checks, sender allowlists, body
caps, replay deduplication and loopback-first binding. Public binds require
`channels.inbound.allow_public_bind: true` in policy.

See [CHANNELS.md](CHANNELS.md) for the full schema, API, security model and
deployment guidance.

---

## CLI Cheatsheet

```bash
# Execution & REPL
sofuu run <file.js|ts>         # Run a JavaScript or TypeScript file
sofuu eval "<code>"            # Evaluate an expression inline
sofuu repl                     # Interactive JS/TS REPL

# Autonomous Agents & Kaze
sofuu agent run <name> "task"  # Run an autonomous agent headless
sofuu agent show <name>        # Print the resolved definition as JSON (inspect/dry-run aliases)
sofuu agent eval <suite.jsonl> # Score real runs against declared expectations
sofuu runs list|show|events|gc # Trace-derived run index, events, and cleanup
sofuu script run <file.kaze>   # Run a pure Kaze agent routine
sofuu compile <file.kaze|ts>   # Compile agent into standalone native binary (under 10 MB)
sofuu daemon install|run       # Manage a supervisor daemon

# Messaging Channels
sofuu run agent.js --setup-channel   # Configure Telegram/WhatsApp/webhook/desktop
sofuu run agent.js --list-channels   # Masked channel table + network mode
sofuu gateway                        # Loopback webhook ingress (127.0.0.1:8788)

# Model Context Protocol (MCP)
sofuu mcp list                      # List configured MCP servers
sofuu mcp test "npx -y <server>"    # Test handshake and protocol negotiation
sofuu mcp inspect <server> --call <tool> --args '<json>' # Inspect and invoke a tool
sofuu mcp link cursor|claude-desktop # Sync server configuration to IDEs
sofuu mcp build <server.ts> -o <out> # Compile MCP server to standalone native binary (~2 MB)

# Plugins & Extensibility
sofuu plugin list                   # List registered plugins and circuit breaker states
sofuu plugin add <llamacpp|ollama>  # Install provider plugin
sofuu plugin init <name> --category=tool # Scaffold a new plugin
sofuu plugin validate <file.ts|wasm> # Validate schemas and registration (JS/TS or WASM)
sofuu plugin test <name> '<json>'   # Test run a tool with circuit state reporting
sofuu plugin serve [name...]        # Export 5-shield plugins as MCP server (--transport=stdio|http)

# Memory & Serving
sofuu brain verify <path>      # Verify QTSQ cognitive memory container
sofuu serve --brain <path>     # Host OpenAI-compatible HTTP server

# System & Health
sofuu doctor                   # Verify QTSQ linkage, brain round-trip, and system health
sofuu version                  # Display semver, commit revision, and engine info
```

---

## Embedded Integration (`libsofuu`)

Sofuu ships an embeddable C ABI library (`libsofuu`) with Swift and Kotlin binding sources for iOS, Android and desktop hosts. The Swift package and CocoaPods coordinates in this tree were not installable at the 2026-10-31 site audit, and no device or app-store acceptance has been demonstrated:

```swift
// Swift (iOS / macOS)
import Sofuu

let sofuu = try Sofuu()
let brain = try Brain.openDefault(sofuu: sofuu)
try brain.remember("user prefers dark mode")
let matches = try brain.recall("theme preference", k: 1)
```

```kotlin
// Kotlin (Android)
val sofuu = SofuuRuntime.create()
val vec = sofuu.embedLocal("offline embeddings")
```

```c
// Native C ABI
#include "sofuu_embed.h"

SofuuRuntime *rt = sofuu_rt_new(NULL);
char *out = NULL;
sofuu_rt_call(rt, "memory.open", "{\"path\":\"./brain.qtsq\",\"dim\":768}", &out);
sofuu_free(out);
sofuu_rt_free(rt);
```

---

## Verified Benchmarks Snapshot

| Metric | Measured Value | Comparison / Notes |
| :--- | :--- | :--- |
| **Binary Size** | Varies by artifact | Published macOS arm64: 5.39 MiB; published Linux arm64: 5.88 MiB, x86_64: 6.80 MiB. See [BENCHMARKS.md](BENCHMARKS.md). |
| **Startup** | **14.58 ms p50** | `sofuu eval "1+1"`, 500 runs, macOS arm64, warm page cache, including process spawn, 2026-11-06; see [conditions and revisions](BENCHMARKS.md). |
| **Encrypted first flush** | **79.84 MB peak RSS** | One record, 64-dimensional store, fresh process, macOS arm64, 2026-11-05; see [BENCHMARKS.md](BENCHMARKS.md). |
| **Vector Memory Query** | Varies by device | See the 10,000-vector results and their limitations in [BENCHMARKS.md](BENCHMARKS.md). |

> *For benchmark conditions, historical measurements, and limitations, see [BENCHMARKS.md](BENCHMARKS.md).*

---

## Building from Source

Sofuu links the **QTSQ vector memory codec** (`libqtsq.a`) statically as a core runtime dependency. To build from source, compile the QTSQ codec first, then pass its path via `SOFUU_QTSQ_DIR` when building Sofuu:

### 1. Prerequisites
* **Rust & Cargo:** (1.80+) `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh`
* **C/C++ Toolchain:** `clang` or `gcc`, `cmake`, `make`
* **System Libraries:**
  * **macOS:** Xcode Command Line Tools (`xcode-select --install`)
  * **Linux (Ubuntu / Debian / AWS Linux):** `sudo apt-get install -y zlib1g-dev libcurl4-openssl-dev libssl-dev`

### 2. Build the QTSQ Vector Codec
```bash
# Clone QTSQ into your workspace
git clone https://github.com/haruhito2666/qtsq ~/projects/qtsq
cd ~/projects/qtsq

# Build the static archive (libqtsq.a)
make
export SOFUU_QTSQ_DIR=$(pwd)
cd ..
```

### 3. Build Sofuu
```bash
# Clone Sofuu
git clone https://github.com/sofuu-runtime/sofuu
cd sofuu

# 1. Build vendored libuv
make deps

# 2. Build release binary (statically links libqtsq.a)
SOFUU_QTSQ_DIR=$SOFUU_QTSQ_DIR make

# 3. Verify health check and QTSQ memory linkage
./sofuu doctor

# 4. Run a focused development check, then relevant integration checks
make test-area AREA=kaze
```

See [TESTING.md](TESTING.md) for area and contract-case selection, shared
dependency checks, and the full integration and release gates. A focused test
does not claim that the full suite or a release passed.

---

## License & Governance

Sofuu is open source under the **MIT License** — see [LICENSE](LICENSE).  
The underlying [QTSQ](https://github.com/haruhito2666/qtsq) cognitive memory engine is open source under the Apache License 2.0.

* **Author & Maintainer:** Built and maintained by **Haruhito**.
* **Governance:** Kaze and Sofuu are maintained exclusively by the author. External pull requests are not accepted.
* **Website:** [sofuu.xyz](https://sofuu.xyz)
* **Documentation:** [docs.sofuu.xyz](https://docs.sofuu.xyz/)
* **X (Twitter):** [@sofuu_runtime](https://x.com/sofuu_runtime)
