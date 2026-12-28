/**
 * sofuu.d.ts - TypeScript declarations for the Sofuu plugin SDK.
 *
 * Provenance: every member below is read off the shipped runtime, not invented.
 *   src/js/plugins.js                     defineTool / defineProvider / defineStorage /
 *                                         defineVectorStore / defineService / useOpenAPI /
 *                                         micro-Zod / the 5-Shield ToolContext
 *   src/js/storage.js                     sofuu.storage (QTSQ structured store)
 *   src/js/memory_api.js                  sofuu.memory
 *   src/js/agent.js                       sofuu.ai / sofuu.tools / sofuu.policy / sofuu.mcp
 *   src/js/observability.js               sofuu.observability.cli / renderRun
 *   crates/sofuu-core/src/rt/engine.rs    sofuu.version, sofuu.fs
 *
 * Two rules this file obeys:
 *   1. No method is declared unless the runtime can answer it today. Where a
 *      declaration is advisory (a shape the runtime registers but does not yet
 *      call, or a driver hook that lands in a later bytecode refresh), the doc
 *      comment says so in as many words.
 *   2. Everything is structural. Nothing here needs a build step, so these
 *      declarations double as the reference for what a plugin may touch.
 *
 * The declarations reference the host fetch/AbortController globals (Response,
 * RequestInit, AbortSignal). Sofuu provides all three at runtime, so include a
 * DOM or Node type library in the consuming project. `Response.body` is a
 * WHATWG `ReadableStream<Uint8Array>` (getReader / pipeThrough / tee / async
 * iteration), so the DOM library's types describe it correctly.
 *
 * Usage:
 *   import { defineTool, z } from 'sofuu';
 *
 *   export default defineTool({
 *     name: 'echo',
 *     description: 'Echo the input back',
 *     schema: z.object({ text: z.string() }),
 *     async run(args, ctx) {
 *       ctx.log('echoing', args.text.length, 'characters');
 *       return { text: args.text };
 *     }
 *   });
 */

/* ================================================================== 
 * Error taxonomy
 * ================================================================== */

/**
 * The normative Sofuu error codes. plugins.js defaults an unclassified throw
 * inside a tool to E_TOOL; the other codes are produced by the shield that
 * rejected the call:
 *   E_SCHEMA       Shield 1 - input/output validation
 *   E_DENIED       Shield 2 - policy, SSRF or filesystem jail
 *   E_CIRCUIT_OPEN Shield 3 - circuit breaker tripped
 *   E_TIMEOUT      Shield 4 - deadline watchdog fired
 *   E_TOOL         Shield 5 - the tool itself threw
 *   E_CAPABILITY   the runtime cannot answer (missing driver or feature)
 *   E_BACKPRESSURE a queue or budget refused the work
 *   E_RATE_LIMIT   a provider or queue throttled the caller
 *   E_INTERNAL     an engine bug, never a user or provider mistake
 *
 * The last two complete the normative taxonomy in OBSERVABILITY-SPEC §0: a
 * retryable throttle and the last-resort internal code. Codes the spec
 * forbids (E_NETWORK_TIMEOUT, E_SERVER_ERROR, E_UNCAUGHT_THROW) are
 * deliberately absent - network and timeout faults map to E_TIMEOUT, tool
 * faults to E_TOOL, policy to E_DENIED, validation to E_SCHEMA.
 */
export type SofuuErrorCode =
  | 'E_SCHEMA'
  | 'E_TIMEOUT'
  | 'E_DENIED'
  | 'E_CIRCUIT_OPEN'
  | 'E_TOOL'
  | 'E_CAPABILITY'
  | 'E_BACKPRESSURE'
  | 'E_RATE_LIMIT'
  | 'E_INTERNAL';

/**
 * A plugin-raised error. code is what the shield loop reads; a plain Error
 * (no code) is treated as E_TOOL.
 */
export interface SofuuError extends Error {
  code: SofuuErrorCode;
  details?: unknown;
}

/**
 * An error code from the taxonomy, or any string a plugin chose to throw.
 * Keeps editor completion for the seven normative codes without rejecting a
 * plugin that invents its own.
 */
export type ErrorCodeLike = SofuuErrorCode | (string & {});

/** The { ok: false, error } payload plugins.js builds for a failed call. */
export interface ToolErrorInfo {
  code: ErrorCodeLike;
  message: string;
  /** Dotted path of the offending argument, when Shield 1 rejected input. */
  path?: string;
  /**
   * JSON-RPC code beside the engine code, for JSON-RPC / MCP clients:
   * -32602 invalid params, -32601 unknown tool, -32603 internal error,
   * -32000 timeout, -32001 denied, -32002 circuit open, -32003 backpressure.
   */
  jsonrpc?: number;
  /** Structured JSON-RPC error data (tool name, code, offending path). */
  data?: { tool?: string; code?: string; path?: string } & Record<string, unknown>;
}

/* ================================================================== 
 * JSON Schema (what defineTool stores after zodToJSONSchema)
 * ================================================================== */

/**
 * The JSON Schema subset the runtime validator understands
 * (validateJSONSchema in plugins.js checks exactly these keywords).
 */
export interface JSONSchema {
  type?: 'object' | 'array' | 'string' | 'number' | 'integer' | 'boolean' | 'any';
  description?: string;
  properties?: Record<string, JSONSchema>;
  required?: string[];
  items?: JSONSchema;
  enum?: Array<string | number | boolean>;
  minimum?: number;
  [extension: string]: unknown;
}

/* ================================================================== 
 * Micro-Zod - mirrors the z object plugins.js installs
 * ================================================================== */

/** Validation outcome returned by every schema safeParse. */
export interface ZodSafeParseResult<T> {
  success: boolean;
  data?: T;
  error?: { message: string; path?: Array<string | number> };
}

/**
 * The brand every micro-Zod schema carries. plugins.js duck-types a schema
 * with isZodSchema() (parse / safeParse / _def), so a real zod instance is
 * accepted too.
 */
export interface ZodTypeDef {
  typeName?: string;
  type?: ZodTypeAny;
  shape?: ZodRawShape | (() => ZodRawShape);
  [extension: string]: unknown;
}

/**
 * Base schema contract.
 *
 * Note on optional(): the runtime mutates the SAME schema instance
 * (isOptional = true) and returns it. The ZodOptional wrapper below exists
 * only so z.infer can see '| undefined'; it is not a distinct object at
 * runtime. Likewise describe() returns the same instance.
 */
export interface ZodType<Output = unknown, Def extends ZodTypeDef = ZodTypeDef, Input = Output> {
  readonly _def: Def;
  readonly _output: Output;
  readonly _input: Input;
  /** True on every micro-Zod schema; absent on a real zod instance. */
  readonly _isJSONSchema?: boolean;
  description?: string;
  isOptional?: boolean;
  /** The value used when the key is absent (`.default(v)`). */
  _default?: Output;
  safeParse(value: unknown): ZodSafeParseResult<Output>;
  parse(value: unknown): Output;
  toJSONSchema(): JSONSchema;
  describe(text: string): this;
  optional(): ZodOptional<this>;
  /**
   * Supplies the value used when the key is absent, and marks the key
   * optional. The runtime applies defaults on a shallow copy, so the caller's
   * argument object is never mutated.
   */
  default(value: Output): this;
}

/** Anything schema-shaped: a micro-Zod schema or a real zod schema. */
export type ZodTypeAny = ZodType<unknown, ZodTypeDef, unknown>;

/**
 * A schema marked optional; optional() tags the runtime instance.
 *
 * The _optional brand keeps ZodOptional structurally distinct from the scalar
 * builders, so InferObject can tell an optional key from a required one even
 * though every schema is structurally compatible with a wider output type.
 */
export interface ZodOptional<T extends ZodTypeAny> extends ZodType<Infer<T> | undefined, ZodTypeDef, Infer<T> | undefined> {
  readonly _optional: true;
}

export interface ZodString extends ZodType<string, ZodTypeDef, string> {
  min(length: number): ZodString;
  max(length: number): ZodString;
}

export interface ZodNumber extends ZodType<number, ZodTypeDef, number> {
  /** Switches the JSON Schema type to integer and enforces it on parse. */
  int(): ZodNumber;
  /** Sets minimum = 1 and rejects values <= 0. */
  positive(): ZodNumber;
  min(value: number): ZodNumber;
  max(value: number): ZodNumber;
}

export interface ZodBoolean extends ZodType<boolean, ZodTypeDef, boolean> {}

export interface ZodArray<T extends ZodTypeAny> extends ZodType<Array<Infer<T>>, ZodTypeDef, Array<Infer<T>>> {
  min(count: number): ZodArray<T>;
  max(count: number): ZodArray<T>;
}

export interface ZodEnum<Values extends string = string> extends ZodType<Values, ZodTypeDef, Values> {
  /** The accepted string values, exactly as passed to z.enum(). */
  readonly enum: string[];
}

export interface ZodLiteral<T extends string | number | boolean> extends ZodType<T, ZodTypeDef, T> {}

export interface ZodAny extends ZodType<unknown, ZodTypeDef, unknown> {}

export interface ZodRecord<T extends ZodTypeAny = ZodAny> extends ZodType<Record<string, Infer<T>>, ZodTypeDef, Record<string, Infer<T>>> {}

/** The shape argument of z.object({...}). */
export type ZodRawShape = Record<string, ZodTypeAny>;

/**
 * An object schema. Unlike the scalar builders it also carries parse()
 * (which throws E_SCHEMA) and the materialised JSON Schema keywords.
 */
export interface ZodObject<Shape extends ZodRawShape = ZodRawShape>
  extends ZodType<InferObject<Shape>, ZodTypeDef, InferObject<Shape>> {
  readonly shape: Shape;
  readonly properties: Record<string, JSONSchema>;
  readonly required: string[];
  parse(value: unknown): InferObject<Shape>;
  extend<Extra extends ZodRawShape>(extra: Extra): ZodObject<Shape & Extra>;
  pick<Keys extends keyof Shape>(keys: Record<Keys, true>): ZodObject<Pick<Shape, Keys>>;
  omit<Keys extends keyof Shape>(keys: Record<Keys, true>): ZodObject<Omit<Shape, Keys>>;
}

/** Keys whose schema is an optional(): omitted from the required list. */
export type OptionalKeys<Shape extends ZodRawShape> = {
  [K in keyof Shape]: Shape[K] extends { readonly _optional: true } ? K : never;
}[keyof Shape];

/** Keys whose schema is required. */
export type RequiredKeys<Shape extends ZodRawShape> = Exclude<keyof Shape, OptionalKeys<Shape>>;

/** The object type z.infer produces for a shape. */
export type InferObject<Shape extends ZodRawShape> = {
  [K in RequiredKeys<Shape>]: Infer<Shape[K]>;
} & {
  [K in OptionalKeys<Shape>]?: Infer<Shape[K]>;
};

/** The value type a schema validates to. Equivalent to zod z.infer. */
export type Infer<T extends ZodTypeAny> = T extends ZodType<infer Output, ZodTypeDef, unknown> ? Output : never;

/**
 * The z value: the micro-Zod builders. Declared as a namespace so both forms
 * work - z.string() (value) and z.infer<typeof schema> (type), matching how
 * zod itself is consumed.
 */
export interface MicroZod {
  string(): ZodString;
  number(): ZodNumber;
  boolean(): ZodBoolean;
  array<T extends ZodTypeAny>(item?: T): ZodArray<T>;
  enum<Values extends string>(values: ReadonlyArray<Values>): ZodEnum<Values>;
  literal<T extends string | number | boolean>(expected: T): ZodLiteral<T>;
  any(): ZodAny;
  record<T extends ZodTypeAny = ZodAny>(valueType?: T): ZodRecord<T>;
  record<TKey extends ZodTypeAny, TVal extends ZodTypeAny>(keyType: TKey, valueType: TVal): ZodRecord<TVal>;
  object<Shape extends ZodRawShape>(shape: Shape): ZodObject<Shape>;
}

/**
 * The `z` value: the micro-Zod builders.
 *
 * Declared as a const (the value) merged with a namespace (the types), so
 * both zod idioms work: `z.string()` and `z.infer<typeof schema>`.
 */
export declare const z: MicroZod;

export declare namespace z {
  /** The validated type of a schema. */
  type infer<T extends ZodTypeAny> = Infer<T>;
  /** The validated type of an object shape (what z.object returns). */
  type inferObject<Shape extends ZodRawShape> = InferObject<Shape>;
  /** Any schema-shaped value (alias of ZodTypeAny). */
  type Type = ZodTypeAny;
}

/* ================================================================== 
 * Tool plugins (Category 1)
 * ================================================================== */

/**
 * The jail ctx.fs exposes. Every path goes through the plugins.js resolvePath:
 * dot-dot and dot-slash segments, .env/.ssh/.aws/.git and anything outside cwd
 * throw E_DENIED. The handle is null when sofuu.fs is not registered.
 */
export interface JailedFs {
  readFile(path: string, options?: { encoding?: string }): Promise<string>;
  writeFile(path: string, data: string | Uint8Array, options?: { encoding?: string }): Promise<void>;
  exists(path: string): Promise<boolean>;
  readdir(path: string): Promise<string[]>;
  listDir(path: string): Promise<string[]>;
}

/** Network and filesystem intent a tool declares up front. */
export interface ToolPermissions {
  /**
   * Allowed hosts. When present the sandboxed fetch permits ONLY these
   * (exact host or a dot-suffix match) and skips the private-IP guard, so a
   * loopback tool must name its host here. When absent, every RFC1918,
   * link-local, loopback and metadata host is rejected with E_DENIED.
   */
  net?: string[];
  /**
   * Filesystem intent. workspace keeps the cwd jail; off declares that the
   * tool must not touch disk. Today the jail is always applied to ctx.fs;
   * this field documents intent for policy evaluators.
   */
  fs?: 'workspace' | 'off';
  [extension: string]: unknown;
}

/** Shield 3 configuration. Defaults: 5 failures, 30 s cool-down. */
export interface CircuitBreakerOptions {
  failureThreshold?: number;
  resetTimeoutMs?: number;
}

/** Circuit breaker states plugins.js transitions through. */
export type CircuitState = 'CLOSED' | 'OPEN' | 'HALF_OPEN';

/** Per-invocation context handed to ToolSpec.run as its second argument. */
export interface ToolContext {
  /** The tool registered name. */
  readonly name: string;
  /**
   * Sandboxed fetch (Shield 2). Applies permissions.net or the private-IP
   * guard, and inherits the watchdog AbortSignal unless the call passes its
   * own. Falls back to the host fetch only when the build has no sandboxed
   * wrapper.
   */
  fetch(input: string, init?: RequestInit): Promise<Response>;
  /** Jailed filesystem view rooted at cwd; null when sofuu.fs is absent. */
  readonly fs: JailedFs | null;
  /** Aborted when the watchdog fires (timeoutMs elapsed) or the host cancels. */
  readonly signal?: AbortSignal;
  /** Alias of signal, kept because the runtime sets both names. */
  readonly abortSignal?: AbortSignal;
  /** process.env, read-only by convention. */
  readonly secrets: Record<string, string | undefined>;
  /** process.env, same object as secrets. */
  readonly env: Record<string, string | undefined>;
  /** process.cwd() at call time; the jail root. */
  readonly cwd: string;
  /** Model name the host supplied for this run (empty when unknown). */
  readonly model: string;
  /** Mutable per-run scratch space shared by the host ({} when absent). */
  readonly state: Record<string, unknown>;
  /** Prefixed with the tool name and routed to the host logger. */
  log(...parts: unknown[]): void;
  /** Prefixed with the tool name and written to stderr. */
  error(...parts: unknown[]): void;
}

/** The ctx overrides a host may pass to Tool.run/execute. */
export interface ToolContextOverrides {
  model?: string;
  state?: Record<string, unknown>;
  log?(message: string): void;
}

/**
 * What Tool.run/execute resolves to. data carries whatever the plugin
 * returned; the runtime also passes a plugin-returned object through
 * untouched when it already has a boolean ok member.
 */
export type ToolResult<TOutput = unknown> =
  | { ok: true; source: string; data: TOutput; text: string; duration_ms: number }
  | { ok: false; source: string; error: ToolErrorInfo; text: string; duration_ms?: number };

/**
 * The spec handed to defineTool.
 *
 * TSchema drives argument validation (Shield 1) and the JSON Schema the model
 * sees. TOutput is a typing/documentation aid only: Shield 1 validates
 * inputs, and the runtime never inspects the return value.
 */
export interface ToolSpec<TSchema extends ZodTypeAny = ZodTypeAny, TOutput = unknown> {
  /** Registered tool name; also the circuit breaker key. Required, non-empty. */
  name: string;
  /** Shown to the model. The runtime also accepts the summary alias. */
  description?: string;
  /** micro-Zod object schema (or any schema-shaped value). */
  schema: TSchema;
  /**
   * Advisory: the declared result shape. The runtime does not validate
   * output yet, so this is documentation for readers and future shields.
   */
  output?: ZodTypeAny;
  /** Deadline enforced by Shield 4. Default 30000. */
  timeoutMs?: number;
  /** Forwarded to the host so it can gate the call behind approval. */
  requiresApproval?: boolean;
  /** Network/fs intent, enforced by Shield 2. */
  permissions?: ToolPermissions;
  /** Shield 3 tuning. */
  circuitBreaker?: CircuitBreakerOptions;
  /** Executes the tool. The spec object is bound as this. */
  run(args: Infer<TSchema>, ctx: ToolContext): TOutput | Promise<TOutput>;
  /** Runtime-accepted alias of run. */
  execute?(args: Infer<TSchema>, ctx: ToolContext): TOutput | Promise<TOutput>;
  /** Runtime-accepted alias of description. */
  summary?: string;
}

/**
 * The object defineTool returns (and registers in sofuu.plugins.TOOLS and
 * sofuu.tools.TOOLS).
 */
export interface Tool<TSchema extends ZodTypeAny = ZodTypeAny, TOutput = unknown> {
  readonly name: string;
  readonly description: string;
  /** Materialised JSON Schema (zodToJSONSchema of schema). */
  readonly schema: JSONSchema;
  /** Same object as schema; the name the model-side tool loop reads. */
  readonly parameters: JSONSchema;
  readonly timeoutMs: number;
  readonly requiresApproval?: boolean;
  readonly permissions: ToolPermissions;
  readonly category: 'tool';
  /** Runs the 5 shields, then the plugin body. */
  run(args: Infer<TSchema>, ctx?: ToolContextOverrides): Promise<ToolResult<TOutput>>;
  /** Same function as run. */
  execute(args: Infer<TSchema>, ctx?: ToolContextOverrides): Promise<ToolResult<TOutput>>;

  /** Exports standard JSON Schema (draft-07) definition. */
  toJSONSchema(): ToolJSONSchema;
  /** Exports OpenAI Function Calling format. */
  toOpenAI(): OpenAIToolSpec;
  /** Exports Anthropic Claude Tool Specification format. */
  toAnthropic(): AnthropicToolSpec;
  /** Exports Model Context Protocol (MCP) Tool Schema format. */
  toMCP(): MCPToolSpec;

  readonly openAIFunction: OpenAIToolSpec;
  readonly anthropicTool: AnthropicToolSpec;
  readonly mcpTool: MCPToolSpec;
  readonly inputSchema: JSONSchema;
  readonly input_schema: JSONSchema;
}

/** JSON Schema (draft-07) tool definition. */
export interface ToolJSONSchema {
  $schema?: string;
  name: string;
  description: string;
  parameters: JSONSchema;
}

/** OpenAI Function Definition format. */
export interface OpenAIToolSpec {
  type: 'function';
  function: {
    name: string;
    description: string;
    parameters: JSONSchema;
  };
}

/** Anthropic Claude Tool Specification format. */
export interface AnthropicToolSpec {
  name: string;
  description: string;
  input_schema: JSONSchema;
}

/** Model Context Protocol (MCP) Tool Schema format. */
export interface MCPToolSpec {
  name: string;
  description: string;
  inputSchema: JSONSchema;
}

/* ================================================================== 
 * Inference providers (Category 2)
 * ================================================================== */

/** One chat turn, in the shape every provider adapter receives. */
export interface ProviderMessage {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string;
  /** Tool name, for role tool. */
  name?: string;
  /** Correlates a tool result with the call that produced it. */
  toolCallId?: string;
  /** Assistant turns may carry the calls the model requested. */
  toolCalls?: ProviderToolCall[];
  [extension: string]: unknown;
}

/** A model-requested tool invocation. */
export interface ProviderToolCall {
  id?: string;
  name: string;
  /** JSON-encoded arguments as the model emitted them. */
  arguments: string | Record<string, unknown>;
}

/** A tool the model may call, in JSON Schema form. */
export interface ProviderToolDef {
  name: string;
  description?: string;
  parameters?: JSONSchema;
}

/** Token accounting for one completion. */
export interface ProviderUsage {
  promptTokens: number;
  completionTokens: number;
  totalTokens?: number;
}

/** One request as the host hands it to ProviderSpec.complete/stream. */
export interface ProviderRequest {
  messages: ProviderMessage[];
  model?: string;
  /** True when the host expects incremental events. */
  stream?: boolean;
  tools?: ProviderToolDef[];
  temperature?: number;
  maxTokens?: number;
  /** Convenience: the system prompt, when the host split it out. */
  system?: string;
  /** Aborted when the turn is cancelled. */
  signal?: AbortSignal;
  [extension: string]: unknown;
}

/** What a completion resolves to. */
export interface ProviderResult {
  text: string;
  toolCalls?: ProviderToolCall[];
  usage?: ProviderUsage;
  model?: string;
  finishReason?: string;
  [extension: string]: unknown;
}

/**
 * One streamed increment. type is open: adapters emit their own kinds and the
 * host forwards unknown ones to listeners.
 */
export interface ProviderEvent {
  type: 'text' | 'thinking' | 'tool_call' | 'usage' | 'done' | 'error' | (string & {});
  text?: string;
  toolCall?: ProviderToolCall;
  usage?: ProviderUsage;
  error?: ToolErrorInfo;
  [extension: string]: unknown;
}

/** Callback a streaming provider pushes increments into. */
export type ProviderEventSink = (event: ProviderEvent) => void;

/** Context handed to a provider adapter (same env and logs as a tool). */
export interface ProviderContext {
  readonly name: string;
  fetch(input: string, init?: RequestInit): Promise<Response>;
  readonly env: Record<string, string | undefined>;
  readonly cwd: string;
  readonly signal?: AbortSignal;
  /** Endpoint override handed to the adapter (completeVia/streamVia opts). */
  readonly baseUrl?: string;
  /** API key handed to the adapter; adapters never read host secrets directly. */
  readonly apiKey?: string;
  log(...parts: unknown[]): void;
  error(...parts: unknown[]): void;
}

/** Result of an adapter-defined health probe; the runtime never calls it. */
export interface ProviderHealth {
  ok: boolean;
  models?: string[];
  version?: string;
  latencyMs?: number;
  error?: string;
}

/**
 * The spec handed to defineProvider. defineProvider registers it in
 * sofuu.plugins.PROVIDERS and returns the same object tagged category
 * provider.
 *
 * Wiring an adapter into the CLI is separate: sofuu -p NAME only accepts
 * known wire names or names saved with /provider, and a custom endpoint is
 * reached with --base-url.
 */
export interface ProviderSpec {
  name: string;
  /** Which wire dialect the adapter speaks. */
  kind: 'ollama' | 'llamacpp' | 'openai' | 'custom';
  /** Endpoint root, e.g. http://127.0.0.1:11434. */
  baseUrl?: string;
  /** Default model for this adapter. */
  model?: string;
  description?: string;
  /** Non-streaming completion; a bare string is also accepted. */
  complete(req: ProviderRequest, ctx: ProviderContext): Promise<ProviderResult> | Promise<string>;
  /** Streaming completion; push increments into onEvent, then resolve. */
  stream?(req: ProviderRequest, ctx: ProviderContext, onEvent: ProviderEventSink): Promise<ProviderResult>;
  /**
   * Adapter-defined probe (e.g. GET /api/tags). The runtime does not call
   * it; it rides along on the registered object for CLI use and scripts.
   */
  health?(): Promise<ProviderHealth>;
  [extension: string]: unknown;
}

/** The registered provider object. */
export interface Provider extends ProviderSpec {
  readonly category: 'provider';
}

/* ================================================================== 
 * Storage and vector stores (Category 3)
 * ================================================================== */

/**
 * Configuration handed to StorageSpec.init. Nothing in the shipped drivers
 * constructs one yet; adapters should treat every field as optional.
 */
export interface StorageInit {
  path?: string;
  password?: string;
  [extension: string]: unknown;
}

/**
 * A key-value storage adapter.
 *
 * Honest status: defineStorage registers the adapter in sofuu.plugins.STORES
 * and 'sofuu plugin list' reports it, but no shipped driver calls these
 * methods yet - the local QTSQ store (sofuu.storage) backs sessions and
 * memory today. Implement the contract so a future mirror/dual-write path
 * can adopt it without a rewrite.
 */
export interface StorageSpec {
  name: string;
  description?: string;
  init?(options?: StorageInit): Promise<void> | void;
  get?(key: string): Promise<unknown> | unknown;
  set?(key: string, value: unknown): Promise<void> | void;
  delete?(key: string): Promise<boolean> | boolean;
  keys?(): Promise<string[]> | string[];
  [extension: string]: unknown;
}

/** The registered storage object. */
export interface Storage extends StorageSpec {
  readonly category: 'store';
}

/** One record in a vector store. */
export interface VectorRecord {
  id: string;
  vector: number[];
  text?: string;
  metadata?: Record<string, unknown>;
}

/** A similarity query. */
export interface VectorQuery {
  vector: number[];
  /** Maximum hits to return. */
  limit?: number;
  /** Metadata equality filter, applied by the adapter. */
  filter?: Record<string, unknown>;
  [extension: string]: unknown;
}

/** One similarity hit. */
export interface VectorQueryResult {
  id: string;
  /** Higher is closer; adapters normalise to 0..1 where they can. */
  score: number;
  text?: string;
  metadata?: Record<string, unknown>;
}

/**
 * A semantic vector store adapter. upsert/query are the members the discovery
 * duck-type looks for (plugins.js checks upsert/query).
 */
export interface VectorStoreSpec {
  name: string;
  description?: string;
  init?(options?: StorageInit): Promise<void> | void;
  upsert(record: VectorRecord | VectorRecord[]): Promise<void> | void;
  query(query: VectorQuery): Promise<VectorQueryResult[]>;
  delete?(id: string): Promise<boolean> | boolean;
  count?(): Promise<number> | number;
  [extension: string]: unknown;
}

/** The registered vector store object. */
export interface VectorStore extends VectorStoreSpec {
  readonly category: 'store';
}

/* ================================================================== 
 * Lifecycle services (Category 4)
 * ================================================================== */

/** Emitted at the start of one agent turn. */
export interface TurnEvent {
  turnId: string;
  prompt: string;
  agent: string;
  /** 0 for the top-level agent, 1+ for a sub-agent. */
  depth: number;
  [extension: string]: unknown;
}

/** Emitted when the model requests a tool call. */
export interface ToolCallEvent {
  tool: string;
  args: Record<string, unknown>;
  agent?: string;
  turnId?: string;
  /** 0 for the top-level agent, 1+ for a sub-agent. */
  depth?: number;
}

/** Emitted after a tool call returns. */
export interface ToolResultEvent {
  tool: string;
  /**
   * The settled tool payload as the run recorded it. Built-in tools emit
   * `{ text, ok, ... }`; plugin tools emit their own object shape.
   */
  result: unknown;
  /** The exact arguments the tool ran with (after onToolCall mutation). */
  args?: Record<string, unknown>;
  /** Whether the tool succeeded. Present on every real agent-loop call. */
  ok?: boolean;
  /** Milliseconds the tool took, when the host measured it. */
  durationMs?: number;
  agent?: string;
  turnId?: string;
}

/** Emitted at the end of one turn, with the response and its cost. */
export interface TurnEndEvent {
  response: string;
  usage?: ProviderUsage;
  agent?: string;
  turnId?: string;
  /** Wall-clock duration of the run. */
  durationMs?: number;
  /** Completion tokens accounted for the run. */
  tokensUsed?: number;
  /** Non-null when the run stopped instead of answering normally. */
  error?: Error | null;
  [extension: string]: unknown;
}

/** Context handed to onStart/onStop. */
export interface ServiceContext {
  readonly env: Record<string, string | undefined>;
  log(...parts: unknown[]): void;
  [extension: string]: unknown;
}

/**
 * The lifecycle hooks a service may implement.
 *
 * Dispatch status: the generated Service wrapper (plugins.js) forwards
 * start/stop and emits turnStart/turnEnd via sofuu.plugins.emitTurnStart and
 * emitTurnEnd. onToolCall/onToolResult are declared for hosts that emit tool
 * events; if your host never emits them the hooks simply never fire.
 *
 * A hook that throws is caught and logged by the wrapper for turnStart and
 * turnEnd; onStart/onStop propagate so a failed start is visible.
 */
export interface ServiceSpec {
  name: string;
  description?: string;
  onStart?(ctx: ServiceContext): Promise<void> | void;
  /** May return `{ prompt }` to rewrite the prompt before dispatch. */
  onTurnStart?(event: TurnEvent): Promise<Partial<TurnEvent> | void> | Partial<TurnEvent> | void;
  onToolCall?(event: ToolCallEvent): Promise<void> | void;
  onToolResult?(event: ToolResultEvent): Promise<void> | void;
  onTurnEnd?(event: TurnEndEvent): Promise<void> | void;
  onStop?(ctx: ServiceContext): Promise<void> | void;
  [extension: string]: unknown;
}

/** The registered service object. */
export interface Service {
  readonly name: string;
  readonly description: string;
  readonly category: 'service';
  /** The original spec, so hooks can reach their own state. */
  readonly spec: ServiceSpec;
  readonly started: boolean;
  start(ctx?: ServiceContext): Promise<void>;
  stop(ctx?: ServiceContext): Promise<void>;
  turnStart(event: TurnEvent): Promise<void>;
  turnEnd(event: TurnEndEvent): Promise<void>;
}

/* ================================================================== 
 * Protocol bridging (Category 5)
 * ================================================================== */

/** Options accepted by useOpenAPI. */
export interface OpenAPIOptions {
  /** Prefix every generated tool name (e.g. github -> github_list_issues). */
  namespace?: string;
  /** Endpoint root; else servers[0].url, the spec URL origin, or localhost. */
  baseUrl?: string;
  /** Extra headers sent with every generated call. */
  headers?: Record<string, string>;
  /** Keep only the operations this predicate accepts. */
  filter?(operation: Record<string, unknown>): boolean;
}

/* ================================================================== 
 * The runtime namespaces plugins can touch
 * ================================================================== */

/** Chunk yielded by sofuu.ai.stream. */
export interface AiStreamChunk {
  text?: string;
  think?: string;
}

/** Async stream with a cancel handle (agent.js aborts it on cancel). */
export interface AiStream extends AsyncIterable<AiStreamChunk> {
  abort(): void;
}

/** Options for sofuu.ai.complete and sofuu.ai.stream. */
export interface AiCompleteOptions {
  messages: ProviderMessage[];
  provider?: string;
  model?: string;
  tools?: ProviderToolDef[];
  temperature?: number;
  max_tokens?: number;
  api_key?: string;
  base_url?: string;
  profile?: string;
  effort?: 'off' | 'low' | 'medium' | 'high' | 'max';
  ctx_window?: number;
  [extension: string]: unknown;
}

/** What sofuu.ai.complete resolves to. */
export interface AiCompleteResult {
  text?: string;
  toolCalls?: ProviderToolCall[];
  usage?: ProviderUsage;
  model?: string;
  [extension: string]: unknown;
}

/**
 * The inference surface. Model capability lookups return JSON strings (the
 * drivers JSON.parse them), so they are typed as string, not object.
 */
export interface SofuuAi {
  complete(options: AiCompleteOptions): Promise<AiCompleteResult>;
  stream(options: AiCompleteOptions): AiStream;
  /** Approximate token count using the runtime estimator. */
  estimateTokens(text: string): number;
  /** JSON string of the built-in capability table for a model. */
  modelCaps(model: string, baseUrl?: string): string;
  /** JSON string of the resolved capability ladder for a model. */
  resolveCaps(model: string, baseUrl?: string): string;
  /** Remote embedding; a flat number[] or a one-row number[][]. */
  embed(text: string, options?: { provider?: string; model?: string }): Promise<number[] | number[][]>;
  /** Offline trigram-hash embedding. */
  embedLocal(text: string): number[];
  /** Offline learned projector embedding. */
  embedLocalSemantic(text: string): number[];
  /** JSON string describing the embedding backends and dimensions. */
  embedInfo(): string;
  [extension: string]: unknown;
}

/** One entry in sofuu.tools.TOOLS. */
export interface ToolDescriptor {
  name: string;
  description?: string;
  parameters?: JSONSchema;
  execute?(args: unknown, ctx?: unknown): Promise<unknown>;
  source?: string;
  selfTimed?: boolean;
  requiresApproval?: boolean;
  [extension: string]: unknown;
}

/** Outcome of sofuu.tools.validateArgs. */
export interface ValidateArgsResult {
  ok: boolean;
  error?: string;
  path?: string;
  data?: unknown;
  [extension: string]: unknown;
}

/** The tool registry shared by built-in and plugin tools. */
export interface SofuuTools {
  TOOLS: Record<string, ToolDescriptor>;
  /** Names the agent loop exposes to the model. */
  GROUP: string[];
  ENABLED?: string[];
  /** Domain toolpacks: coding / web / memory / system. */
  PACKS?: Record<string, string[]>;
  VERSION?: string;
  list?(): ToolDescriptor[];
  describe?(name: string): unknown;
  define<TSchema extends ZodTypeAny, TOutput = unknown>(spec: ToolSpec<TSchema, TOutput>): Tool<TSchema, TOutput>;
  validateArgs?(schema: JSONSchema, args: unknown): ValidateArgsResult;
  execute?(name: string, args: unknown, options?: unknown): Promise<unknown>;
  /**
   * AGP-015: the one result envelope every dispatcher normalizes to.
   * `{ ok, text, data?, error?, meta }`. A plain string becomes `{ok:true,text}`.
   */
  envelope?(result: unknown, meta?: Record<string, unknown>): ToolResultEnvelope;
  /** `execute` with the result run through `envelope`, preserving typed errors. */
  executeEnvelope?(name: string, args: unknown, options?: unknown): Promise<ToolResultEnvelope>;
  /** Normalises an MCP tool result into the agent text/data envelope. */
  mcpResult?(result: unknown, options?: { maxChars?: number }): unknown;
  endRunScope?(runId: string): void;
  killActive?(): void;
  [extension: string]: unknown;
}

/** A handle on one on-device memory container. */
export interface MemoryHandle {
  remember(vector: number[], text: string, role?: string, turn?: number): number;
  recall(query: unknown): unknown;
  search(query: unknown): unknown;
  count?(): number;
  close?(): void;
  /** Backend identity: 'qtsq' for the embedded engine. */
  readonly __adapter?: string;
  [extension: string]: unknown;
}

/* ── Pluggable memory adapters (PLAN-PLUGGABLE-MEMORY-ADAPTERS) ──────
 *
 * `memory.open()` also accepts a remote backend or the developer's own
 * adapter. Those handles are asynchronous: every method returns a promise,
 * so `await brain.remember(...)` reads the same on every backend and the
 * native handle (synchronous) still satisfies the same `await`.
 */

/** One recalled fact. */
export interface MemoryHit {
  id: string | number | null;
  text: string;
  /**
   * RANKING score, for ordering only. It is relevance multiplied by the
   * engagement/recency/tier boosts, so it is **not** a cosine and it is
   * **not** bounded by 1: an exact vector hit settles near 0.92 and a boosted
   * text-mode hit has been observed at 1.242. Do not threshold on it.
   */
  score: number;
  /** Index distance: 0 on an exact match, sqrt(2) between orthogonal unit
   *  vectors. Stable across recalls (the boosts do not touch it) — threshold
   *  on this, or on `similarity`. */
  distance?: number;
  /** 1 / (1 + distance): 1.0 exactly on an exact match, strictly inside
   *  (0, 1], monotone in `distance`. Use this for threshold-based retrieval. */
  similarity?: number;
  metadata?: Record<string, any>;
  timestamp?: number | null;
}

/** What `remember` accepts (the adapter contract; the flat API also takes
 *  the positional `(vector, text, role, page, source)` form). */
export interface MemoryRecordInput {
  text: string;
  vector?: Float32Array | number[];
  metadata?: Record<string, any>;
  tags?: string[];
  pinned?: boolean;
}

/** What `recall` accepts. `filter` is flat equality on metadata keys. */
export interface MemoryQueryInput {
  query?: string;
  text?: string;
  vector?: Float32Array | number[];
  limit?: number;
  /** In normalized score space, filtered client-side on every backend. */
  threshold?: number;
  filter?: Record<string, any>;
}

/** The 4-method backend contract. Optional hooks are used when present. */
export interface MemoryAdapter {
  readonly id: string;
  open?(uri: string, options?: MemoryOpenOptions): void | Promise<void>;
  remember(record: MemoryRecordInput): { id: string | number; success?: boolean } | Promise<{ id: string | number; success?: boolean }>;
  recall(query: MemoryQueryInput): MemoryHit[] | Promise<MemoryHit[]>;
  delete?(id: string | number): boolean | Promise<boolean>;
  count?(): number | Promise<number>;
  flush?(): { ok: boolean; recordsWritten: number } | Promise<{ ok: boolean; recordsWritten: number }>;
  close?(): void | Promise<void>;
  /** Set to a function (or any embedder option) when the adapter stores
   *  vectors and wants the router to embed text for it. */
  embed?: (text: string) => number[] | Float32Array | Promise<number[] | Float32Array>;
  dimensions?: number;
  [extension: string]: unknown;
}

export type MemoryAdapterId = 'qtsq' | 'native' | 'qdrant' | 'pinecone' | 'pgvector';

/** Options for `memory.open()`. All adapter keys are optional. */
export interface MemoryOpenOptions {
  /** 'qtsq'/'native' keep the embedded engine; the rest pick a REST backend
   *  or a factory `(uri, options) => MemoryAdapter`. */
  adapter?: MemoryAdapterId | ((uri: string, options: MemoryOpenOptions) => MemoryAdapter);
  uri?: string;
  /** Vector width. Required by the built-in vector backends. */
  dimensions?: number;
  /** Shared-lock, write-nothing open (no repair, backup or manifest publish). */
  readonly?: boolean;
  /** Read and digest every segment at open instead of deferring the load. */
  verifyFull?: boolean;
  verify_full?: boolean;
  /** Zero-KDF plaintext store for edge/IoT storage with hardware protection.
   *  Persisted in the manifest; skips the 64 MiB Argon2id derivation. */
  plaintext?: boolean;
  directKey?: boolean;
  direct_key?: boolean;
  /** Inline key (harnesses). Prefer apiKeyEnv/apiKeySecret under R7. */
  apiKey?: string;
  /** Secret NAME, resolved through `sofuu.policy.secret()` then process.env. */
  apiKeyEnv?: string;
  apiKeySecret?: string;
  /** Custom embedder; otherwise embedSpace / embedProvider / local hash. */
  embed?: (text: string) => number[] | Float32Array | Promise<number[] | Float32Array>;
  embedSpace?: 'hash' | 'semantic' | 'semantic-v2';
  embedProvider?: string;
  embedModel?: string;
  timeoutMs?: number;
  /* qdrant */
  collection?: string;
  create?: boolean;
  distance?: 'Cosine' | 'Dot' | 'Euclid';
  /* pinecone */
  namespace?: string;
  /* pgvector / PostgREST */
  restPath?: string;
  table?: string;
  rpc?: string;
  columns?: { text?: string; embedding?: string; metadata?: string; id?: string };
  result?: { text?: string; score?: string; metadata?: string };
  [extension: string]: unknown;
}

/** The async handle a remote/custom adapter returns. */
export interface MemoryAdapterHandle {
  readonly __adapter: string;
  readonly __async: true;
  /** The adapter's open(); rejects when the endpoint is unusable. */
  readonly ready: Promise<void>;
  remember(text: string, options?: MemoryRecordInput): Promise<{ id: string | number | null; success: boolean }>;
  remember(vector: Float32Array | number[], text: string, role?: string, page?: number, source?: string): Promise<{ id: string | number | null; success: boolean }>;
  recall(query: string, limit?: number): Promise<MemoryHit[]>;
  recall(query: string, options?: MemoryQueryInput): Promise<MemoryHit[]>;
  recall(query: MemoryQueryInput): Promise<MemoryHit[]>;
  search: MemoryAdapterHandle['recall'];
  forget(id: string | number): Promise<boolean>;
  delete: MemoryAdapterHandle['forget'];
  count(): Promise<number>;
  flush(): Promise<{ ok: boolean; recordsWritten: number }>;
  close(): Promise<boolean>;
  [extension: string]: unknown;
}

/** The on-device vector memory surface (and the adapter router). */
export interface SofuuMemory {
  /** Opens (or creates) a .qtsq container. */
  open(path: string, dim?: number, backend?: string): MemoryHandle | null;
  /** Opens the developer's own backend. */
  open(adapter: MemoryAdapter, options?: MemoryOpenOptions): MemoryAdapterHandle;
  /** Opens a built-in REST backend (qdrant | pinecone | pgvector). */
  open(uri: string, options: MemoryOpenOptions & { adapter: MemoryAdapterId | ((uri: string, options: MemoryOpenOptions) => MemoryAdapter) }): MemoryAdapterHandle;
  /** Object form of either. */
  open(options: MemoryOpenOptions & { path: string }): MemoryAdapterHandle | MemoryHandle | null;
  remember?(input: unknown): unknown;
  recall?(input: unknown): unknown;
  search?(input: unknown): unknown;
  learn?(input: unknown): unknown;
  inspect?(input: unknown): unknown;
  [extension: string]: unknown;
}

/** Capabilities a client is willing to serve (AGP-035). */
export interface McpClientCapabilities {
  sampling?: boolean;
  elicitation?: boolean;
  roots?: boolean;
  /** True when the host's JS handler owns roots/list; false = native policy. */
  rootsHandler?: boolean;
}

/** A connected MCP client. */
export interface McpClient {
  listTools?(): Promise<unknown>;
  callTool?(name: string, args?: Record<string, unknown>): Promise<unknown>;
  close?(): void | Promise<void>;
  /** Server→client requests (AGP-035). Install once; the handler answers
   * with respond()/respondError() when it is ready. */
  onServerRequest?: (id: number, method: string, paramsJson: string) => void;
  respond?(id: number, result: unknown): boolean;
  respondError?(id: number, code: number, message: string): boolean;
  capabilities?(): McpClientCapabilities;
  onNotification?: ((method: string, paramsJson: string) => void) | ((method: string, handler: (method: string, paramsJson: string) => void) => () => void);
  [extension: string]: unknown;
}

/** The in-process MCP server (direct transport) can ask its clients. */
export interface McpServer {
  request?(method: string, params?: unknown): Promise<unknown>;
  requestSampling?(params: unknown): Promise<unknown>;
  requestElicitation?(params: unknown): Promise<unknown>;
  listRoots?(): Promise<unknown>;
  [extension: string]: unknown;
}

/** MCP ingestion. */
export interface SofuuMcp {
  connect(spec: Record<string, unknown>, options?: { server?: string; transport?: string; capabilities?: McpClientCapabilities }): Promise<McpClient>;
  serve?(options: { name: string; version?: string }): McpServer;
  loadConfig?(options?: unknown): unknown;
  [extension: string]: unknown;
}

/** The policy evaluator (Shield 2 reads the deny decision). */
export interface SofuuPolicy {
  /** JSON string: { decision: 'allow' | 'deny' | 'ask', rule, reason }. */
  evaluate(request: Record<string, unknown>): string;
  get?(): string;
  set?(json: string): boolean;
  load?(file: string): boolean;
  secret?(name: string): string | undefined;
  [extension: string]: unknown;
}

/**
 * The policy document one evaluator reads on every surface (SPEC R7).
 * Every key is optional; an absent key means "no rule", never "deny" —
 * except where noted. Each refusal carries the rule id it fired on.
 *
 * Profiles: `sofuu policy init --profile default|strict|offline`.
 * Audit a script against the document: `sofuu policy check <script>`.
 */
export interface SofuuPolicyDocument {
  tools?: {
    /** Empty/absent = all allowed. Glob patterns accepted. R7.6/tools.allow */
    allow?: string[];
    /** Deny wins over allow. R7.6/tools.deny */
    deny?: string[];
  };
  shell?: {
    /** false blocks every shell interpreter on every surface. R7.6/shell.enabled */
    enabled?: boolean;
    /** Full-command globs; checked before allow. R7.6/shell.deny */
    deny?: string[];
    /** When non-empty, only matching commands run. R7.6/shell.allow */
    allow?: string[];
  };
  fs?: {
    /** Read and write are confined here (canonicalised). R7.6/fs.roots */
    roots?: string[];
    /** 'off' | 'any' | 'workspace' | 'allowlist'. R7.6/fs.read */
    read?: string | string[] | boolean;
    /** 'off' makes the tree read-only. R7.6/fs.write */
    write?: string | string[] | boolean;
  };
  net?: {
    /** false denies every outbound request (`--no-net`). R7.1/net.enabled */
    enabled?: boolean;
    /** Host suffix patterns; deny wins. R7.1/net.allow / R7.1/net.deny */
    allow?: string[];
    deny?: string[];
  };
  http?: {
    /** Path prefixes refused by `sofuu serve` with 403. R7.6/http.deny */
    deny?: string[];
  };
  mcp?: {
    servers?: {
      /** When non-empty, only these servers may connect. R7.7/mcp.allow */
      allow?: string[];
    };
  };
  approval?: {
    /** 'always' asks for every tool call; 'never' runs unprompted. R7.4/approval.mode */
    mode?: 'always' | 'never' | 'per-run';
  };
  /** Coordination policy read by the built-in `collab` plugin. */
  collab?: {
    enabled?: boolean;
    /** 'strict_lease' | 'auto_claim' | 'advisory' | 'off' */
    enforcement?: 'strict_lease' | 'auto_claim' | 'advisory' | 'off';
    maxLeaseTtlMs?: number;
    defaultLeaseTtlMs?: number;
    autoClaimTtlMs?: number;
    injectMaxBytes?: number;
    injectSubAgents?: boolean;
    boardMaxBytes?: number;
    autoPublish?: boolean;
    allowWorktrees?: boolean;
  };
  [extension: string]: unknown;
}

/** The filesystem driver, adding the host primitives the jail wraps. */
export interface SofuuFs extends JailedFs {
  appendFile(path: string, data: string): Promise<void>;
  /** Raw bytes (images, audio, archives) without a UTF-8 round trip. */
  readFileBytes(path: string): Promise<Uint8Array>;
  mkdir(path: string, options?: { recursive?: boolean }): Promise<void>;
  realpath(path: string): Promise<string>;
  /**
   * Atomic replace: both ends are jailed as writes, and the move is the
   * POSIX rename syscall. Callers write a sibling temp file first, then
   * rename it over the target, so a crash can never expose a half-written
   * document.
   */
  renameSync(from: string, to: string): void;
  readFileSync(path: string, options?: { encoding?: string }): string | Uint8Array;
  writeFileSync(path: string, data: string | Uint8Array): void;
  existsSync(path: string): boolean;
  mkdirSync(path: string): void;
  unlinkSync(path: string): void;
  statSync(path: string): { size: number; mtimeMs: number; is_dir: boolean; is_file: boolean };
  chmod?(path: string, mode: number): Promise<void>;
  rm?(path: string, options?: { recursive?: boolean; force?: boolean }): Promise<void>;
  isSymlink?(path: string): Promise<boolean>;
}

/** Query options for sofuu.storage. */
export interface StorageQueryOptions {
  filterCol?: string;
  filterVal?: string;
  limit?: number;
  offset?: number;
  orderDesc?: boolean;
  minTimestamp?: number;
  maxTimestamp?: number;
  [extension: string]: unknown;
}

/** One table/collection in the structured store. */
export interface DatabaseTable {
  readonly name: string;
  insert(row: Record<string, unknown>): string | number;
  query(options?: StorageQueryOptions): Promise<Array<Record<string, unknown>>>;
  count(): number;
}

/** Key-value facade over the structured store. */
export interface StorageKeyValue {
  set(key: string, value: unknown): Promise<boolean>;
  get(key: string): Promise<unknown>;
  del(key: string): Promise<boolean>;
}

/** An open structured store (src/js/storage.js). */
export interface SofuuDatabase {
  readonly path: string;
  readonly messages: DatabaseTable;
  readonly traces: DatabaseTable;
  readonly kv: StorageKeyValue;
  insert(table: string, row: Record<string, unknown>): string | number;
  query(table: string, options?: StorageQueryOptions): Promise<Array<Record<string, unknown>>>;
  count(table: string): number;
  table(name: string): DatabaseTable;
  collection(name: string): DatabaseTable;
  flush(): boolean;
  close(): void;
  readonly activeSegment: string | null;
}

/** The structured store factory. */
export interface SofuuStorage {
  open(path: string, options?: { password?: string }): SofuuDatabase;
  Database: new (options?: string | { path?: string; file?: string; password?: string }) => SofuuDatabase;
}

/** A registered circuit breaker. */
export interface CircuitRecord {
  state: CircuitState;
  failures: number;
  lastFailure: number;
  lastTripped: number;
  failureThreshold: number;
  resetTimeoutMs: number;
}

/** One row of 'sofuu plugin list'. */
export interface PluginListing {
  name: string;
  category: 'tool' | 'provider' | 'store' | 'service';
  circuit: CircuitState;
  timeoutMs: number;
  description: string;
  requiresApproval?: boolean | null;
}

/** Result of one directory discovery pass. */
export interface DiscoveryResult {
  loaded: Array<{ file: string; items: string[] }>;
  broken: Array<{ file: string; error: string }>;
}

/** Result of the three-way discovery (local, global, manifest). */
export interface DiscoveryReport {
  local: DiscoveryResult | null;
  global: DiscoveryResult | null;
  manifest: { loaded: number; error?: string } | null;
}

/** Counters for one write-behind mirror queue (vector store or storage). */
export interface MirrorQueueStats {
  queued: number;
  written: number;
  failed: number;
  lastError: string;
  enqueued: number;
  batch: number;
  flushMs: number;
}

/** Result of one `sofuu.plugins.ingestMcp()` call. */
export type IngestMcpResult =
  | { ok: true; server: string; tools: string[]; count: number; source: 'mcp' }
  | { ok: false; error: { code: SofuuErrorCode; message: string } };

/** What this engine build can actually do — feature detection for plugins. */
export interface PluginCapabilities {
  categories: {
    tool: boolean;
    provider: boolean;
    store: boolean;
    service: boolean;
    openapi: boolean;
    mcp: boolean;
  };
  shields: string[];
  zod: boolean;
  [extra: string]: unknown;
}

/** A provider as reported by listProviders() (no callables). */
export interface ProviderListing {
  name: string;
  kind: 'ollama' | 'llamacpp' | 'openai' | 'custom' | string;
  baseUrl: string;
  model: string;
  description: string;
  hasStream: boolean;
  circuit: CircuitState;
}

/**
 * The plugin engine (sofuu.plugins). Every member is callable from a plugin
 * at runtime; the CLI helpers are also the entry points main.rs evaluates.
 */
export interface SofuuPlugins {
  readonly VERSION: string;
  readonly _loaded: true;
  TOOLS: Record<string, Tool>;
  PROVIDERS: Record<string, Provider>;
  STORES: Record<string, Storage | VectorStore>;
  SERVICES: Record<string, Service>;
  CIRCUITS: Record<string, CircuitRecord>;
  defineTool: SofuuSdk['defineTool'];
  defineProvider: SofuuSdk['defineProvider'];
  defineStorage: SofuuSdk['defineStorage'];
  defineVectorStore: SofuuSdk['defineVectorStore'];
  defineService: SofuuSdk['defineService'];
  useOpenAPI: SofuuSdk['useOpenAPI'];
  emitTurnStart(event: TurnEvent): Promise<void>;
  emitTurnEnd(event: TurnEndEvent): Promise<void>;
  discover(dir?: string): Promise<DiscoveryResult>;
  loadManifest(manifestPath?: string): Promise<{ loaded: number; error?: string }>;
  discoverAll(): Promise<DiscoveryReport>;
  list(): PluginListing[];
  invoke(name: string, args?: Record<string, unknown>, ctx?: ToolContextOverrides): Promise<ToolResult>;
  cliList(wantJson?: boolean): Promise<void>;
  cliValidate(file: string): Promise<void>;
  cliRun(toolName: string, rawArgs?: string): Promise<void>;
  /**
   * Isolated single-tool execution for 'sofuu plugin test'. Optional because
   * it ships with the plugin-driver refresh: the CLI falls back to cliRun
   * when the loaded bytecode does not define it yet.
   */
  cliTest?(toolName: string, rawArgs?: string): Promise<void>;
  cliInit(name: string, category?: 'tool' | 'service' | 'provider' | 'store' | 'vectorstore' | 'openapi'): Promise<void>;

  /* ── provider runtime (category 2) ──────────────────────────────────── */
  registerProvider(spec: ProviderSpec): ProviderSpec & Provider;
  getProvider(name: string): Provider | null;
  /** Alias of getProvider(); resolves by exact, then case- and
   *  punctuation-insensitive name, then sofuu.providers. */
  resolveProvider(name: string): Provider | null;
  listProviders(): ProviderListing[];
  /** Run one completion through a registered provider adapter, with the
   *  provider's own breaker and watchdog applied. */
  completeVia(name: string, req: ProviderRequest, ctx?: ProviderContext): Promise<ToolResult<ProviderResult>>;
  /** Buffered replay of a streaming provider: the adapter emits deltas in
   *  order and one terminal done event (no incremental host delivery). */
  streamVia(
    name: string,
    req: ProviderRequest,
    ctx?: ProviderContext,
    onEvent?: ProviderEventSink,
  ): Promise<ToolResult<ProviderResult & { buffered?: boolean; streamed?: boolean }>>;

  /* ── storage + dual-write mirror (category 3) ────────────────────────── */
  /** Mirror every QTSQ memory write into a registered vector store.
   *  Local writes stay synchronous; the remote write is write-behind. */
  attachVectorStore(
    brain: MemoryHandle,
    storeName: string,
    opts?: { namespace?: string; sync?: boolean; batch?: number; flushMs?: number },
  ): unknown;
  attachStorage(
    storeName: string,
    opts?: { namespace?: string; sync?: boolean; batch?: number; flushMs?: number },
  ): unknown;
  mirrorStats(): Record<string, MirrorQueueStats>;
  flushMirror(): Promise<Record<string, MirrorQueueStats>>;

  /* ── service hooks (category 4) ──────────────────────────────────────── */
  /** Called by the agent loop before a tool runs. A service that throws
   *  blocks the call (E_DENIED / E_TOOL travels back as a tool result). */
  emitToolCall(event: ToolCallEvent): Promise<unknown>;
  emitToolResult(event: ToolResultEvent): Promise<unknown>;
  startServices(ctx?: ServiceContext): Promise<unknown[]>;
  stopServices(ctx?: ServiceContext): Promise<unknown[]>;

  /* ── MCP ingestion (category 5b) ─────────────────────────────────────── */
  ingestMcp(server: string, opts?: {
    /** stdio transport. */
    command?: string;
    args?: string[];
    env?: Record<string, string>;
    cwd?: string;
    /** HTTP/SSE transport (mutually exclusive with command). */
    url?: string;
    transport?: 'auto' | 'http' | 'stdio';
    /** Prefix tool names with the server name (default true). */
    prefix?: boolean;
    timeoutMs?: number;
    requiresApproval?: string;
  }): Promise<IngestMcpResult>;

  /* ── introspection and circuit control ───────────────────────────────── */
  capabilities(): PluginCapabilities;
  /** Reset one breaker, or every breaker when called with no argument. */
  resetCircuit(name?: string): true;
  circuitState(name: string): CircuitRecord & { grown?: number; trialInFlight?: boolean };

  /* ── internals (tooling only; not part of the authoring surface) ─────── */
  readonly modules: readonly string[];
  /** The textual TypeScript -> JavaScript stripper used by discovery. */
  _stripTs?(src: string): string;
  _yaml?: { parse(src: string): unknown };
}

/* ================================================================== 
 * Observability (rt/observability.rs + src/js/observability.js)
 * ================================================================== */

/**
 * The terminal-failure policy a run uses when something throws
 * (OBSERVABILITY-SPEC §3). "interactive" prompts [r]etry/[s]kip/[i]nspect/
 * [h]alt on a TTY and falls back to "fail-stop" when there is none.
 */
export type OnErrorMode = 'auto-retry' | 'fail-stop' | 'interactive';

/**
 * One classified failure: the taxonomy code the agent loop acts on, plus the
 * operation that produced it. classifyError never throws - an unknown throw
 * comes back as E_INTERNAL carrying the original message.
 */
export interface SofuuClassifiedError {
  /** A code from the normative taxonomy; never invented by the classifier. */
  code: ErrorCodeLike;
  /** True when retrying the same operation is worth another attempt. */
  retryable?: boolean;
  /** What failed: provider, tool:<name>, memory, ... */
  op?: string;
  message: string;
  /** The classified value, when it was not already an Error. */
  cause?: unknown;
}

/**
 * The agent driver's error-policy surface (src/js/agent.js).
 *
 * Advisory: run() already accepts opts.onError, and the two helpers below
 * ship with the agent driver's observability refresh (OBSERVABILITY-SPEC §3)
 * - until then they are absent, which is why they are declared optional.
 */
export interface AgentTuiOptions {
  color?: boolean;
  quiet?: boolean;
  json?: boolean;
  headless?: boolean;
}

export interface AgentTui {
  onStep(event: { kind: string; payload?: Record<string, unknown>; [k: string]: unknown }): void;
  onApproval(name: string, args: unknown, apId?: string): boolean | { allow: boolean; always: boolean };
  renderAnswer(answer?: string): void;
  renderSummary(res?: unknown): void;
  colors: Record<string, string>;
}

export interface AgentInteractOptions extends AgentTuiOptions {
  task?: string;
  initialTask?: string;
  model?: string;
  provider?: string;
  memory?: 'on' | 'off' | 'agent' | 'user';
  budget?: { maxSteps?: number; maxDepth?: number; maxTokens?: number; maxWallMs?: number };
  [k: string]: unknown;
}

/**
 * Structured codes introduced by the autonomous reactive runtime. They ride
 * normal `Error.code` (RULES.md §3.5) and are included in `ErrorCodeLike`
 * through its open string arm.
 */
export type ReactiveErrorCode =
  | 'E_TRIGGER_INVALID'
  | 'E_EVALUATOR_CONTRACT'
  | 'E_STATE_IO'
  | 'E_APPROVAL_EXPIRED'
  | 'E_APPROVAL_TOKEN_INVALID'
  | 'E_BUDGET_EXCEEDED'
  /* PLAN-MULTI-AGENT-COLLAB-PLUGIN §5 — coordination taxonomy. */
  | 'E_LEASE_CONFLICT'
  | 'E_LEASE_REQUIRED'
  | 'E_BOARD_IO'
  | 'E_MERGE_CONFLICT';

/**
 * How a run handles a tool that asks for approval. 'deny' (the default) and
 * 'interactive' preserve the existing fail-closed / tty paths; 'async' must
 * be opted into explicitly and parks the run without holding a socket.
 */
export type ApprovalMode = 'interactive' | 'async' | 'deny';
export type ApprovalDecision = 'allow' | 'deny';

/** Delivered to `opts.onApprovalRequest` when an async run parks. */
export interface AsyncApprovalRequest {
  runId: string;
  approvalId: string;
  /** 32 random bytes, hex. Never log it; send it over an authenticated channel. */
  approvalToken: string;
  tool: string;
  args: Record<string, unknown>;
  /** Epoch milliseconds after which the checkpoint is refused and consumed. */
  expiresAt: number;
  step: number;
  risky: boolean;
  mode: string;
}

/** The crash-safe checkpoint behind `sofuu.agent.resume(runId, ...)`. */
export interface AsyncApprovalCheckpoint {
  schema: 'sofuu-approval@1';
  status: 'awaiting_approval';
  runId: string;
  approvalId: string;
  approvalToken: string;
  createdAt: number;
  expiresAt: number;
  agentName: string;
  task: string;
  model?: string;
  provider?: string;
  step: number;
  tokens?: { prompt?: number; completion?: number };
  permissionProfile?: string;
  policySnapshot?: string | null;
  pending: { id: string; name: string; args: Record<string, unknown>; risky: boolean };
  messages: unknown[];
  baseMessages: unknown[];
}

export interface AgentRunOptions {
  approvalMode?: ApprovalMode;
  /** TTL of a parked approval (default 24h). */
  approvalTimeoutMs?: number;
  /** Override the operational state root for the approval checkpoint. */
  approvalStateRoot?: string;
  /** Override the `agent-approvals` state namespace. */
  approvalNamespace?: string;
  /** The only notification hook for a parked run; must be explicit. */
  onApprovalRequest?(request: AsyncApprovalRequest): void | Promise<void>;
  onStep?(event: { kind: string; payload?: Record<string, unknown>; [k: string]: unknown }): void;
  onError?: OnErrorMode;
  /** AGP-033: journal every tool effect (intent → committed) so a resumed
   * attempt can tell "never ran" from "may have applied". Off by default. */
  durable?: boolean;
  /** AGP-034: OTLP/HTTP JSON export; `true` uses SOFUU_OTEL_ENDPOINT. */
  otel?: boolean | AgentOtelOptions;
  [extension: string]: unknown;
}

export interface AgentResumeOptions extends AgentRunOptions {
  approvalId?: string;
  approvalToken?: string;
  decision?: ApprovalDecision;
  /** Legacy `{allow:true}` shorthand, accepted by the driver. */
  allow?: boolean;
}

export interface AgentRunResult {
  ok?: boolean;
  answer: string;
  runId?: string;
  steps: number;
  stopped?: string | null;
  approvalId?: string;
  expiresAt?: number;
  usage?: Record<string, number>;
  trace?: Array<{ kind: string; payload?: Record<string, unknown>; [k: string]: unknown }>;
  /** AGP-031: present when control was handed to another agent. */
  handoff?: HandoffInfo;
  /** AGP-033: journal summary when the run was durable. */
  effects?: { intent: number; committed: number; aborted: number; path: string };
  /** AGP-034: what the export attempt did (absent when not enabled). */
  otel?: OtelExportInfo;
}

export interface SofuuAgent {
  classifyError?(err: unknown): SofuuClassifiedError;
  /** The mode a run defaults to: interactive on a TTY, auto-retry otherwise. */
  onErrorMode?(opts?: { tty?: boolean }): OnErrorMode;
  /** Create a focused Agent Interaction TUI handler. */
  createTUI?(opts?: AgentTuiOptions): AgentTui;
  /** Alias for createTUI. */
  tui?(opts?: AgentTuiOptions): AgentTui;
  /** Execute an interactive multi-turn terminal shell or single-task agent run. */
  interact?(target: unknown, opts?: AgentInteractOptions): Promise<any>;
  /** Run a named/defined agent. With approvalMode:'async' a sensitive tool parks the run. */
  run?(target: unknown, task: string, opts?: AgentRunOptions): Promise<AgentRunResult>;
  /**
   * Resume from a trace checkpoint, or from a parked async approval when the
   * run has an `agent-approvals` checkpoint. The token is compared in constant
   * time, single-use, and checked for expiry and R7 policy drift.
   */
  resume?(runId: string, opts?: AgentResumeOptions): Promise<AgentRunResult>;
  /* ── AGP platform additions (2026-11-30) ─────────────────────────── */
  /** Register a definition and (when `source` is given) persist it. */
  register?(def: unknown, opts?: AgentLifecycleOptions): Promise<AgentRegisterResult>;
  /** Patch a registered definition. Renaming is refused (remove + register). */
  update?(name: string, patch: Record<string, unknown>, opts?: AgentLifecycleOptions): Promise<AgentRegisterResult>;
  /** Remove a definition; the persisted file moves to .trash by default. */
  remove?(name: string, opts?: AgentLifecycleOptions): Promise<{ name: string; removed: boolean; trashed: boolean }>;
  /** Definition metadata with no prompt text — a hash and a byte count only. */
  describe?(name: string): AgentDescription;
  /** Deterministic combination of sub-agent results. No model call. */
  synthesize?(results: Array<Record<string, unknown>>, opts?: SynthesisOptions): SynthesisResult;
  /** Run index derived from the real JSONL traces. */
  runs?(opts?: RunsQuery): Promise<RunSummary[]>;
  runInfo?(runId: string, opts?: { logDir?: string }): Promise<RunSummary>;
  /** AGP-037: one page of a trace's events; corrupt lines surface, never vanish. */
  runEvents?(runId: string, opts?: { logDir?: string; offset?: number; limit?: number }): Promise<RunEventPage>;
  pruneRuns?(opts?: { logDir?: string; olderThanMs?: number; keepFailed?: boolean }): Promise<{ removed: string[]; count: number }>;
  /** Subscribe to a run's live event fan-out. Returns an unsubscribe function. */
  onEvent?(runId: string, listener: (ev: AgentSinkEvent) => boolean | void): () => void;
  drainEvents?(runId: string, max?: number): number;
  sinkStats?(runId: string): AgentSinkStats | null;
  /** Content parts (text/image/audio) and the capability gate. */
  validateParts?(content: string | ContentPart[]): { ok: boolean; parts?: NormalizedPart[]; code?: string; error?: string };
  requireParts?(content: string | ContentPart[], model: string): NormalizedPart[];
  /** Guardrails: off | mask | deny. Off by default. */
  guard?: AgentGuard;
  /** Score real runs against declared expectations. */
  evalSuite?(cases: AgentEvalCase[], opts?: AgentEvalOptions): Promise<AgentEvalReport>;
  scoreCase?(res: Record<string, unknown>, expect: AgentExpectation): string | null;
  /** AGP-014: normalize a run/provider usage object into the one envelope. */
  canonicalUsage?(usage: Record<string, unknown>): UsageEnvelope;
  /** AGP-017: the versioned prompt registry. */
  prompts?: AgentPromptRegistry;
  /** AGP-018: the pure routing planner and its budget gate. */
  routePlan?(def: Record<string, unknown>, opts?: Record<string, unknown>): RoutePlanEntry[];
  routeBustsBudget?(def: Record<string, unknown>, usage: Record<string, unknown>, route: RoutePlanEntry): boolean;
  routeFallbackCodes?(): string[];
  /** AGP-031: pure handoff plan + the executor used by the `handoff` tool. */
  handoffPlan?(from: string | Record<string, unknown>, to: string | Record<string, unknown>,
    chain?: string[], depth?: number): AgentHandoffPlan;
  handoff?(from: string, to: string, task: string, opts?: Record<string, unknown>): Promise<unknown>;
  /** AGP-032: the deterministic workflow/DAG engine. */
  workflow?: AgentWorkflowApi;
  /** AGP-033: append-only effect journal and durable timers. */
  effects?: AgentEffects;
  timers?: AgentTimers;
  /** AGP-034: pure span mapping and best-effort OTLP export. */
  otel?: AgentOtel;
  /** Internal: the executor-facing receipt check (src/js/tools.js calls it). */
  _approvalAllows?(tool: string, args: unknown): boolean;
  approvalStats?(): ApprovalReceiptStats;
  mintApproval?(tool: string, args: unknown, runId?: string): ApprovalReceipt;
  [extension: string]: unknown;
}

/** AGP-015: the one tool result envelope, shared by every dispatcher. */
export interface ToolResultEnvelope {
  ok: boolean;
  text: string;
  data?: unknown;
  error?: { code: string; message: string; details?: unknown };
  meta: Record<string, unknown>;
}

/**
 * AGP-014: the one usage envelope. Provider-reported values win; `estimated`
 * is true when a count was derived rather than reported.
 *
 * The `in`/`out`/`cost_usd` aliases are the trace-event contract (T6.3 render
 * reads them); they always equal `promptTokens`/`completionTokens`/`costUsd`.
 */
export interface UsageEnvelope {
  promptTokens: number;
  completionTokens: number;
  totalTokens: number;
  costUsd: number;
  llmCalls: number;
  toolCalls: number;
  wallMs: number;
  estimated: boolean;
  cacheReadTokens?: number;
  cacheWriteTokens?: number;
  model?: string;
  provider?: string;
  finishReason?: string;
  in?: number;
  out?: number;
  cost_usd?: number;
}

/** AGP-004: a single-use capability minted after a real human decision. */
export interface ApprovalReceipt {
  v: 1;
  runId: string;
  tool: string;
  /** sha256 of the canonical JSON args — key order does not matter. */
  argsHash: string;
  issuedAt: number;
  expiresAt: number;
  nonce: string;
}

export interface ApprovalReceiptStats {
  pending: number;
  minted: number;
  consumed: number;
  expired: number;
  mismatched: number;
  refused: number;
}

export interface AgentLifecycleOptions {
  /** Directory for the persisted agent + manifest. Default ~/.sofuu/agents. */
  dir?: string;
  /** The source text to persist. Without it the agent is memory-only. */
  source?: string;
}

export interface AgentRegisterResult {
  name: string;
  version: string;
  persisted: boolean;
  dir: string;
  reason: string;
}

export interface AgentDescription {
  name: string;
  version: string;
  /** AGP-017: the resolved prompt provenance, or null for a literal system. */
  prompt: { ref: string; version: string; hash: string; path: string } | null;
  provider: string | null;
  model: string | null;
  memory: string;
  approve: string;
  guard: string;
  systemBytes: number;
  systemHash: string;
  tools: { inline: number; web: number; code: number; plugin: number; memory: number };
  agents: string[];
  budget: Record<string, unknown>;
  /** AGP-018: the declared fallback ladder (empty when none was declared). */
  models: Array<{ provider: string; model: string }>;
  routing: { order: 'declared' | 'cost'; maxCostUsd: number };
}

/** AGP-017: one resolved prompt version. */
export interface ResolvedPrompt {
  name: string;
  version: string;
  text: string;
  /** sha256 hex of the bytes served. */
  hash: string;
  path: string;
}

/** AGP-017: the prompt registry surface (`sofuu.agent.prompts`). */
export interface AgentPromptRegistry {
  resolve(ref: string, version: string, opts?: { dir?: string }): ResolvedPrompt;
  resolveSpec(spec: AgentPromptRef | string, opts?: { dir?: string }): ResolvedPrompt & { ab?: Array<{ version: string; text: string; hash: string; weight: number }> };
  put(name: string, version: string, text: string, opts?: { dir?: string; ab?: Array<{ version: string; weight: number }> }): { name: string; version: string; hash: string; path: string };
  list(opts?: { dir?: string }): Array<{ name: string; current: string; versions: string[]; invalid?: boolean }>;
  dir(opts?: { dir?: string }): string;
}

/** AGP-017: a prompt reference on a definition. */
export interface AgentPromptRef {
  ref: string;
  version?: string;
  /** Deterministic A/B split by sha256(runId) against the manifest's `ab` list. */
  ab?: boolean;
  dir?: string;
}

/** AGP-018: one entry in the resolved routing ladder. */
export interface RoutePlanEntry {
  provider: string;
  model: string;
  baseUrl: string;
  apiKey: string;
  effort: string;
  costUsdPer1k: number;
  source: 'def' | 'models';
  index: number;
  when?: Record<string, unknown>;
}

export interface SynthesisOptions {
  mode?: 'auto' | 'concat' | 'rank' | 'llm';
  maxChars?: number;
  truncate?: boolean;
  schema?: Record<string, unknown>;
  /** Required for mode 'llm': this layer never picks a model itself. */
  merge?: (results: Array<Record<string, unknown>>, prompt: string) => string | Promise<string>;
}

export interface SynthesisResult {
  text: string;
  mode: string;
  used: number;
  dropped: Array<{ index: number; reason: string }>;
  confidence: number;
}

export interface RunSummary {
  runId: string;
  agent: string;
  status: 'complete' | 'halted' | 'error' | 'unknown' | (string & {});
  startedAt: string | null;
  endedAt: string | null;
  steps: number;
  events: number;
  usage: unknown;
  tracePath: string | null;
}

/** AGP-037: a page over the run's JSONL trace. */
export interface RunEventPage {
  runId: string;
  tracePath: string;
  total: number;
  offset: number;
  limit: number;
  hasMore: boolean;
  nextOffset: number | null;
  data: Array<Record<string, unknown> & { invalid?: boolean; line?: number; error?: string }>;
}

export interface RunsQuery {
  logDir?: string;
  status?: string;
  agent?: string;
  since?: string;
  limit?: number;
}

export interface AgentSinkEvent {
  kind: string;
  runId: string;
  ts: number;
  payload: Record<string, unknown>;
}

export interface AgentSinkStats {
  cap: number;
  queued: number;
  observers: number;
  emitted: number;
  delivered: number;
  coalesced: number;
  dropped: number;
  full: number;
  observer_errors: number;
}

export interface ContentPart {
  type: 'text' | 'image' | 'audio';
  text?: string;
  mime?: string;
  data?: Uint8Array | string;
  path?: string;
}

export interface NormalizedPart {
  type: 'text' | 'image' | 'audio';
  text?: string;
  mime?: string;
  bytes?: number;
  path?: string;
}

export interface GuardFinding {
  id: string;
  index: number;
  length: number;
}

export interface GuardScanResult {
  mode: string;
  found: GuardFinding[];
  clean: boolean;
}

export interface AgentGuard {
  scan(text: string, opts?: { mode?: string }): GuardScanResult;
  mask(text: string, hits?: GuardFinding[]): string;
  apply(text: string, opts?: { mode?: string }): { text: string; scan: GuardScanResult };
  redactObject(obj: Record<string, unknown>, opts?: { mode?: string }): number;
  setMode(mode: 'off' | 'mask' | 'deny'): { ok: boolean; mode: string };
  getMode(): string;
  detectors(): string[];
  /* AGP-036 hooks; same detector table, four boundaries. */
  beforeModel(text: string, opts?: { mode?: string }): string;
  afterModel(text: string, opts?: { mode?: string }): string;
  beforeTool(args: Record<string, unknown>, opts?: { mode?: string }): { args: Record<string, unknown>; masked: number; scan: GuardScanResult };
  afterTool<T>(result: T, opts?: { mode?: string }): T;
  /** Explicitly configured moderation; no endpoint is E_CAP_MISSING. */
  moderate(text: string, opts: { endpoint: string; apiKey?: string; model?: string }): Promise<{
    flagged: boolean;
    categories: string[];
    results: Array<Record<string, unknown>>;
  }>;
}

export interface AgentExpectation {
  exact?: string;
  contains?: string;
  regex?: string;
  schema?: Record<string, unknown>;
  tools?: string[];
}

export interface AgentEvalCase {
  id?: string;
  agent?: string;
  task: string;
  expect: AgentExpectation;
  budget?: Record<string, unknown>;
}

export interface AgentEvalOptions {
  agent?: string;
  model?: string;
  runOpts?: Record<string, unknown>;
}

export interface AgentEvalReport {
  total: number;
  passed: number;
  failed: number;
  invalid: number;
  ok: boolean;
  model: string;
  results: Array<{ id: string; status: string; reason: string; answer: string; steps: number }>;
}

/* ── AGP-031: handoff ──────────────────────────────────────────────── */

export interface AgentHandoffPlan {
  ok: boolean;
  code?: string;
  error?: string;
  from?: string;
  to?: string;
  chain?: string[];
  depth?: number;
}

export interface HandoffInfo {
  from: string;
  to: string;
  reason?: string;
  runId?: string;
  chain: string[];
}

/* ── AGP-032: workflow / DAG ──────────────────────────────────────── */

export interface AgentWorkflowStep {
  id: string;
  /** Exactly one of tool | agent. */
  tool?: string;
  agent?: string;
  /** Values may be `{ from: 'stepId.path' }` references. */
  input?: Record<string, unknown>;
  when?: { step: string; ok?: boolean; equals?: unknown };
  retry?: { max: number; delayMs?: number };
  timeoutMs?: number;
}

export interface AgentWorkflowSpec {
  name: string;
  version?: string;
  steps: AgentWorkflowStep[];
}

export interface AgentWorkflowStepRecord {
  stepId: string;
  ok: boolean;
  skipped?: boolean;
  blocked?: boolean;
  output?: unknown;
  error?: string;
  code?: string;
  attempts: number;
  ms?: number;
  reason?: string;
}

export interface AgentWorkflowRun {
  runId: string;
  name: string;
  status: 'ok' | 'failed';
  steps: Record<string, AgentWorkflowStepRecord>;
  output?: unknown;
  trace: Array<Record<string, unknown>>;
  plan: string[][];
  error?: AgentWorkflowStepRecord;
}

export interface AgentWorkflowHandle {
  spec: AgentWorkflowSpec;
  plan: { levels: string[][]; deps: Record<string, string[]> };
  validate(): { ok: boolean; errors: string[] };
}

export interface AgentWorkflowApi {
  define(spec: AgentWorkflowSpec): AgentWorkflowHandle;
  validate(spec: AgentWorkflowSpec): { ok: boolean; errors: string[]; plan?: unknown };
  run(spec: AgentWorkflowSpec | AgentWorkflowHandle,
    opts?: {
      runId?: string;
      task?: string;
      tools?: Record<string, (args: Record<string, unknown>) => unknown>;
      agents?: Record<string, unknown>;
      executors?: { agent?: (name: string, task: string, input: Record<string, unknown>) => unknown };
      budget?: Record<string, unknown>;
      onEvent?: (event: Record<string, unknown>) => void;
      store?: { get(k: string): unknown; set(k: string, v: unknown): void };
    }): Promise<AgentWorkflowRun>;
  resume(runId: string, opts?: Record<string, unknown>): Promise<AgentWorkflowRun>;
}

/* ── AGP-033: durable execution ───────────────────────────────────── */

export interface EffectJournalRecord {
  t: string;
  kind: 'intent' | 'committed' | 'aborted';
  runId: string;
  effectId?: string;
  stepId?: string;
  tool?: string;
  argsHash?: string;
  resultRef?: string;
  resultInline?: string;
  error?: string;
  idempotencyKey?: string;
}

export interface EffectJournal {
  runId: string;
  path: string;
  records: EffectJournalRecord[];
  byEffect: Record<string, { intent: EffectJournalRecord | null; commit: EffectJournalRecord | null; abort: EffectJournalRecord | null }>;
  intents: EffectJournalRecord[];
  unknown: EffectJournalRecord[];
  corruptLines: number;
}

export interface AgentEffects {
  journalPath(runId: string): string;
  intent(runId: string, rec: Partial<EffectJournalRecord>): Promise<{ ok: boolean; path: string }>;
  commit(runId: string, rec: Partial<EffectJournalRecord>): Promise<{ ok: boolean; path: string }>;
  abort(runId: string, rec: Partial<EffectJournalRecord>): Promise<{ ok: boolean; path: string }>;
  read(runId: string): Promise<EffectJournal>;
  /** Resolve every intent without a commit; unresolved ones fail closed. */
  reconcile(runId: string,
    resolvers: Record<string, (intent: EffectJournalRecord) => { status: 'committed'; resultRef?: string } | { status: 'aborted'; error?: string } | null>):
    Promise<{ runId: string; resolved: Array<Record<string, unknown>>; unknown: [] }>;
  replay(runId: string, opts?: { fromStep?: string; execute?: (step: Record<string, unknown>) => unknown }):
    Promise<{ runId: string; steps: Array<Record<string, unknown>>; unknown: EffectJournalRecord[] }>;
  hash(tool: string, args: unknown): string;
}

export interface DurableTimer {
  name: string;
  at: number;
  action?: unknown;
  createdAt: number;
  idempotencyKey?: string;
}

export interface AgentTimers {
  set(name: string, atMs: number, action?: unknown, opts?: { idempotencyKey?: string }): DurableTimer;
  list(): DurableTimer[];
  due(nowMs?: number): DurableTimer[];
  fire(name: string, nowMs?: number): DurableTimer | null;
  cancel(name: string): boolean;
}

/* ── AGP-034: OpenTelemetry ───────────────────────────────────────── */

export interface AgentOtelOptions {
  endpoint?: string;
  timeoutMs?: number;
}

export interface OtelSpan {
  traceId: string;
  spanId: string;
  parentSpanId?: string;
  name: string;
  kind: number;
  startTimeUnixNano: string;
  endTimeUnixNano: string;
  attributes: Array<{ key: string; value: Record<string, unknown> }>;
  status?: { code: number };
}

export interface OtelExportInfo {
  traceId?: string;
  spans?: number;
  sampled?: boolean;
  exported?: boolean;
  skipped?: boolean;
  error?: string;
}

export interface AgentOtel {
  enabled(opts?: AgentOtelOptions | boolean): boolean;
  spans(trace: Array<Record<string, unknown>>, meta: Record<string, unknown>):
    { traceId: string; spans: OtelSpan[]; sampled: boolean };
  payload(spans: OtelSpan[], meta?: Record<string, unknown>): Record<string, unknown>;
  export(spans: { traceId: string; spans: OtelSpan[]; sampled: boolean }, opts?: AgentOtelOptions):
    Promise<{ ok: boolean; status?: number; spans?: number; skipped?: boolean; sampled?: boolean; error?: string }>;
  sampleRate(): number;
  sampled(runId: string, rate: number): boolean;
}

/** One row of sofuu.observability.runs(). */
export interface ObservabilityRun {
  run_id: string;
  /** .sofuu/logs/agent-<run_id>.jsonl, or a session's events.ndjson. */
  path: string;
  /** agent = a headless agent run, session = a chat session. */
  kind: 'agent' | 'session' | (string & {});
  bytes: number;
  /** Epoch seconds or milliseconds, whichever the host reports. */
  mtime: number;
  steps: number;
  /** OBSERVABILITY-SPEC §5: OK | HALTED | RETRYING | RUNNING. */
  status: string;
}

/** The rehydration unit a resume seeds the loop from (OBSERVABILITY-SPEC §3). */
export interface AgentCheckpoint {
  step: number;
  messages: unknown[];
  task: string;
  model?: string;
  provider?: string;
  tokens?: number;
  last_tool?: string;
}

/** sofuu.observability.lastCheckpoint(...), parsed. */
export interface LastCheckpointResult {
  ok: boolean;
  found: boolean;
  step?: number;
  seq?: number;
  ts?: string;
  checkpoint?: AgentCheckpoint;
}

/** The post-mortem card sofuu.observability.postmortem writes. */
export interface CrashCard {
  crash_id: string;
  run_id: string;
  timestamp: string;
  failed_step?: number;
  error: { code?: string; message?: string; details?: unknown; stack?: string };
  context_snapshot?: {
    model?: string;
    provider?: string;
    context_tokens?: number;
    last_user_message?: string;
    last_tool?: string;
  };
  recovery_hint?: string;
  trace_path?: string;
}

/**
 * The observability surface.
 *
 * The four host functions (runs / lastCheckpoint / postmortem / crashCard)
 * take ONE JSON string and answer with JSON TEXT, the convention
 * sofuu.events.append and sofuu.policy.evaluate already use - parse the
 * answer, or go through the renderer. cli/renderRun are the shipped JS
 * renderer (src/js/observability.js); both are pure formatting, so neither
 * writes or validates anything.
 */
export interface SofuuObservability {
  /** { ok, runs: ObservabilityRun[] } as JSON text. Args: { project?, path? }. */
  runs(args?: string | Record<string, unknown>): string;
  /** { ok, found, step, seq, ts, checkpoint } as JSON text. */
  lastCheckpoint(args?: string | Record<string, unknown>): string;
  /** Writes .sofuu/crashes/<crash_id>.json: { ok, crash_id, path, card }. */
  postmortem(args?: string | Record<string, unknown>): string;
  /** The newest crash card as JSON text: { ok, card }. */
  crashCard(args?: string | Record<string, unknown>): string;
  /**
   * The `sofuu logs` renderer. argv[0] is the subcommand: list |
   * show <run_id> | follow [run_id] | last-error. Resolves to the process
   * exit code (0 ok, 1 the named run is missing or unreadable, 2 usage).
   * Prints through the host console and never throws.
   */
  cli(argv: string[]): Promise<number>;
  /**
   * One run rendered as a fixed-width trace (clock, kind, step, payload
   * summary, duration). Accepts envelope objects or raw JSONL text.
   */
  renderRun(events: unknown[] | string): string;
  readonly VERSION?: string;
}

/* ==================================================================
 * sofuu.diagnostics — PLAN-UNIFIED-DIAGNOSTICS
 * ================================================================== */

/**
 * One failure in the versioned diagnostic shape (rt/diag_contract.rs).
 * Every field beyond `code`, `severity` and `message` is optional: an absent
 * field means "not available", never "guessed".
 */
export interface DiagnosticLocation {
  /** The original source identity, when the runtime observed one. */
  source?: string;
  /** 1-based; absent when the front end did not track it. */
  line?: number;
  column?: number;
  end_line?: number;
  end_column?: number;
  /** True when this names generated/transformed code, not the user source. */
  generated?: boolean;
  /** E.g. "type-stripped source". */
  label?: string;
}

export type DiagnosticSeverity = 'error' | 'warning' | 'rejection' | 'cancellation';

export interface Diagnostic {
  diagnostic_version: 1;
  /** The surface's existing stable code; never silently renamed. */
  code: string;
  severity: DiagnosticSeverity;
  message: string;
  operation?: string;
  subsystem?: string;
  location?: DiagnosticLocation;
  /** A known explanation, separate from observed causality. */
  reason?: string;
  hints?: string[];
  /** Bounded, sanitized frames from the reported stack, when available. */
  frames?: string[];
}

/**
 * The unified diagnostic surface. Every function takes ONE JSON string and
 * answers with JSON TEXT, matching sofuu.events / sofuu.observability.
 * Rendering never changes exit status, retries or authorization.
 */
export interface SofuuDiagnostics {
  /** The diagnostic shape version (currently 1). */
  version(): number;
  /**
   * Human text: concise by default (one hint). SOFUU_DIAGNOSTICS=full or
   * verbose shows every hint and available reported stack frames. Takes one
   * JSON string, like the rest.
   */
  render(input: string): string;
  /** Build the shape from a live Error (values in this realm, not serialized). */
  fromError(err: unknown): string;
  /** The shared text sanitizer: ANSI, control characters, secret-shaped strings. */
  redact(text: string): string;
  /**
   * Look up the known explanation and safe next step for a taxonomy code.
   * Returns null when the code is unclassified.
   */
  classify(code: string): { subsystem: string; reason: string; hint: string; severity: 'error' | 'warning' | 'rejection' | 'cancellation' } | null;
  /**
   * Construct a diagnostic in the versioned shape with optional details.
   */
  make(code: string, message: string, options?: { operation?: string; subsystem?: string; location?: DiagnosticLocation; hints?: string[]; reason?: string }): string;
  /**
   * Format an error into a standardized event payload with diagnostic details.
   */
  event(err: unknown): string;
}

/* ================================================================== 
 * sofuu.state — operational KV, atomic cooldowns, rolling windows
 * (PLAN-AUTONOMOUS-REACTIVE-RUNTIME P1)
 * ================================================================== */

export interface SofuuStateOptions {
  /** Override the state root (defaults to SOFUU_STATE_ROOT or .sofuu/state). */
  root?: string;
}

export interface SofuuStateSetOptions {
  /** Entry expires after this many milliseconds. */
  ttlMs?: number;
}

export interface SofuuStateCooldownOptions {
  /** Answer without taking the cooldown slot. */
  dryRun?: boolean;
}

export interface SofuuStateWindowResult {
  count: number;
  allowed: boolean;
}

/**
 * One operational namespace, persisted as `<root>/<namespace>.json` with
 * atomic temp-write + rename and `0600` permissions on Unix.
 */
export interface SofuuStateStore {
  readonly namespace: string;
  get<T = unknown>(key: string): T | null;
  set(key: string, value: unknown, opts?: SofuuStateSetOptions): boolean;
  delete(key: string): boolean;
  keys(prefix?: string): string[];
  /** Atomic check-and-stamp; only one racing caller can receive true. */
  allowAfterCooldown(key: string, cooldownMs: number, opts?: SofuuStateCooldownOptions): boolean;
  resetCooldown(key: string): boolean;
  /** Rolling-window counter; with maxAllowed the count saturates at the cap. */
  incrementWindow(key: string, windowMs: number, maxAllowed?: number): SofuuStateWindowResult;
  close(): boolean;
}

export interface SofuuState {
  open(namespace?: string, opts?: SofuuStateOptions): SofuuStateStore;
  StateStore: new (namespace?: string, opts?: SofuuStateOptions) => SofuuStateStore;
}

/* ================================================================== 
 * sofuu.triggers — reactive loops with pre-LLM gates
 * (PLAN-AUTONOMOUS-REACTIVE-RUNTIME P2)
 * ================================================================== */

export type TriggerKind = 'interval' | 'cron' | 'watch' | 'stream' | 'event';

export interface TriggerWatchEvent {
  path: string;
  mtimeMs: number;
  size: number;
  isDir: boolean;
}

export interface TriggerSignal {
  kind: TriggerKind | 'once';
  triggerId: string;
  tick: number;
  nowMs: number;
  /** kind: 'watch' — the watched roots for this tick. */
  paths?: string[];
  /** kind: 'watch' — debounced changed paths. */
  events?: TriggerWatchEvent[];
  /** kind: 'stream' — the pushed payload. */
  event?: unknown;
}

export interface TriggerContext {
  triggerId: string;
  tick: number;
  nowMs: number;
  /** The runner's operational state store (null only when unavailable). */
  state: SofuuStateStore | null;
  signal: TriggerSignal;
  runner: SofuuTriggerRunner;
}

export interface TriggerBackoff {
  initialMs?: number;
  maxMs?: number;
  multiplier?: number;
}

export interface TriggerBudget {
  maxTriggersPerHour?: number;
  maxRunsPerHour?: number;
  maxAiCallsPerDay?: number;
  maxAiCallsPerHour?: number;
  /** Throw E_BUDGET_EXCEEDED instead of skipping quietly. */
  throwOnExceed?: boolean;
}

export interface TriggerSpec<TPayload = unknown> {
  id?: string;
  kind: TriggerKind;
  /** interval: duration such as '30s', '5m', or 30000 (ms). */
  every?: string | number;
  /** cron: standard five fields, evaluated in `timezone`. */
  cron?: string;
  expression?: string;
  timezone?: 'utc' | 'local' | (string & {});
  /** watch: one root or a list of roots. */
  paths?: string | string[];
  watch?: string | string[];
  pollMs?: string | number;
  debounceMs?: string | number;
  depth?: number;
  emitInitial?: boolean;
  /** Default true: a tick during an in-flight onTrigger is skipped. */
  nonOverlapping?: boolean;
  /** Randomize interval ticks by ± this percentage (0–100). */
  jitterPct?: number;
  /** interval: fire once at start (default true). */
  immediate?: boolean;
  backoff?: TriggerBackoff;
  budget?: TriggerBudget;
  /** Supply an already-open store instead of the default `triggers` namespace. */
  state?: SofuuStateStore;
  /**
   * Stage 1, deterministic and token-free. Return null/false/undefined to
   * skip the tick; any other value is passed to onTrigger.
   */
  gate?(ctx: TriggerContext): TPayload | null | false | undefined | Promise<TPayload | null | false | undefined>;
  /** Stage 2, the only place a model should be called. */
  onTrigger(payload: TPayload, ctx: TriggerContext): void | Promise<void>;
  onError?(err: unknown, ctx: TriggerContext): void;
  onSkip?(info: { reason: string; triggerId: string; payload: TPayload }, ctx: TriggerContext): void;
}

export interface TriggerStats {
  id: string;
  kind: TriggerKind;
  running: boolean;
  ticks: number;
  gateSkips: number;
  gateHits: number;
  aiCalls: number;
  overlapSkips: number;
  budgetSkips: number;
  errors: number;
  lastError: { stage: string; code: string; message: string; at: number } | null;
  lastRunAt: number;
  nextRunAt: number;
  lastDurationMs: number;
  failures: number;
  stopped: string;
}

export interface TriggerFireResult {
  fired?: boolean;
  skipped?: 'gate' | 'overlap' | 'budget' | 'stopped' | 'error' | (string & {});
  payload?: unknown;
  tick?: number;
  error?: string;
}

export interface SofuuTriggerRunner {
  readonly id: string;
  readonly kind: TriggerKind;
  /** Resolves when the loop stops (signal, stop(), or a fatal cron error). */
  start(): Promise<{ id: string; stopped: string; stats: TriggerStats }>;
  stop(reason?: string): Promise<{ id: string; stopped: string; stats: TriggerStats }>;
  /** Feed a `kind: 'stream'` runner (webhook/channel events). */
  push(payload: unknown): Promise<TriggerFireResult>;
  emit(payload: unknown): Promise<TriggerFireResult>;
  stats(): TriggerStats;
}

export interface SofuuTriggers {
  register<TPayload = unknown>(spec: TriggerSpec<TPayload>): SofuuTriggerRunner;
  get(id: string): SofuuTriggerRunner | null;
  stats(id: string): TriggerStats | null;
  stats(): TriggerStats[];
  stopAll(reason?: string): void;
  emit(id: string, payload: unknown): Promise<TriggerFireResult>;
  /** One gate/trigger pass without starting a loop (uses stream semantics). */
  runOnce<TPayload = unknown>(spec: TriggerSpec<TPayload>): Promise<TriggerFireResult>;
  parseCron(expr: string): unknown;
  nextCronMs(expr: string, fromMs?: number, tz?: string): number;
  parseDuration(value: string | number, name?: string): number;
  TriggerRunner: new (spec: TriggerSpec) => SofuuTriggerRunner;
}

/* ================================================================== 
 * sofuu.evaluators — deterministic rule contract + composite scorer
 * (PLAN-AUTONOMOUS-REACTIVE-RUNTIME P3)
 * ================================================================== */

/** The normalized envelope every evaluator is reduced to. */
export interface EvaluatedSignal {
  id: string;
  name: string;
  signal: string;
  /** Clamped to [-100, 100]. */
  score: number;
  /** Clamped to [0, 1]. */
  confidence: number;
  metrics: Record<string, number | string | boolean>;
  reason: string;
  /** Composite weight (default 1), present in `score()` results. */
  weight?: number;
  error?: { code: string; message: string };
}

/** The contract a module dropped into an evaluator directory must satisfy. */
export interface EvaluatorContract<TInput = unknown> {
  id: string;
  name?: string;
  weight?: number;
  evaluate(input: TInput): Partial<EvaluatedSignal> | Promise<Partial<EvaluatedSignal>>;
}

export interface EvaluatorLoadError {
  file: string;
  id: string;
  error: { code: string; message: string };
}

export interface EvaluatorLoadResult {
  dir: string;
  evaluators: Array<EvaluatorContract & { file: string }>;
  /** Broken modules are reported here; they never reject the load. */
  errors: EvaluatorLoadError[];
  timeoutMs: number;
}

export interface EvaluatorScoreOptions {
  threshold?: number;
  timeoutMs?: number;
  includeNeutral?: boolean;
}

export interface EvaluatorScoreResult {
  signals: EvaluatedSignal[];
  errors: Array<{ id: string; error: { code: string; message: string } }>;
  compositeScore: number;
  maxAbsScore: number;
  confidence: number;
  threshold: number;
  /** Deterministic pre-LLM gate flag. */
  triggered: boolean;
}

export interface SofuuEvaluators {
  loadDir(dirPath: string, opts?: { timeoutMs?: number; extensions?: string[] }): Promise<EvaluatorLoadResult>;
  score<TInput = unknown>(
    input: TInput,
    evaluators: Array<EvaluatorContract<TInput> & { weight?: number }>,
    opts?: EvaluatorScoreOptions
  ): Promise<EvaluatorScoreResult>;
  normalize(output: unknown, evaluator?: Partial<EvaluatorContract>): EvaluatedSignal;
  candidateOf(mod: unknown): EvaluatorContract | null;
  validate(list: EvaluatorContract[]): EvaluatorContract[];
}

/* ================================================================== 
 * sofuu.crypto — hashing, HMAC and constant-time comparison
 * ================================================================== */

export type CryptoDigestAlgorithm = 'sha256' | 'sha1' | 'md5' | 'sha512' | (string & {});

export interface SofuuCrypto {
  /** Hex SHA-256 of the UTF-8 input. */
  sha256(text: string): string;
  /** Hex digest; the algorithm name is resolved against the real primitive. */
  digest(alg: CryptoDigestAlgorithm, dataHex: string): string;
  /** RFC 2104 HMAC. `keyHex` and `dataHex` are hex-encoded bytes; returns hex. */
  hmac(alg: CryptoDigestAlgorithm, keyHex: string, dataHex: string): string;
  /**
   * Constant-time equality for equal-length strings. The length itself is
   * folded into the comparison, so a mismatch never short-circuits early.
   * Used by the channel HMAC/verify-token checks.
   */
  timingSafeEqual(a: string, b: string): boolean;
  base64urlEncode(text: string): string;
  /** Decodes base64url and returns the decoded UTF-8 text. */
  base64urlDecode(text: string): string;
  verifyJWT(token: string, jwks: unknown, options?: Record<string, unknown>): unknown;
  randomUUID(): string;
  /** Fills a TypedArray/DataView in place from the OS CSPRNG. */
  randomFill<T extends ArrayBufferView>(buffer: T): T;
}

/* ================================================================== 
 * sofuu.channels — generalized messaging channels
 * ================================================================== */

/** Inline action rendered as a Telegram/WhatsApp button. */
export interface ChannelAction {
  id: string;
  label: string;
}

export interface OutboundMessage {
  /** Profile name in channels.json (defaults to the active profile). */
  channel?: string;
  /** Override the profile's default_recipient. */
  to?: string;
  title?: string;
  text: string;
  severity?: 'info' | 'warn' | 'critical' | (string & {});
  actions?: ChannelAction[];
  /** Return before touching the network (configuration validation only). */
  dryRun?: boolean;
}

export interface ChannelSendResult {
  ok: boolean;
  channel: string;
  type: 'telegram' | 'whatsapp' | 'webhook' | 'desktop' | (string & {});
  messageId: string;
  status?: number;
  dryRun?: boolean;
}

export interface InboundMessage {
  channel: string;
  type: 'telegram' | 'whatsapp' | 'webhook' | (string & {});
  /** Verified Telegram chat id or WhatsApp phone number. */
  senderId: string;
  senderName: string;
  text: string;
  /**
   * Prompt-injection-tagged form of `text`. Use this as the agent task; the
   * tag tells the model the message is untrusted external input.
   */
  prompt: string;
  messageId: string;
  timestamp: number;
  raw: unknown;
  /** Reply through the same channel profile and sender. */
  reply(text: string, opts?: Partial<OutboundMessage>): Promise<ChannelSendResult>;
  /** Run an agent with this message's tagged prompt and per-sender session. */
  run(agent: string, opts?: Record<string, unknown>): Promise<unknown>;
}

export interface ChannelActionEvent {
  channel: string;
  type: string;
  id: string;
  data: string;
  label: string;
  text: string;
  senderId: string;
  senderName: string;
  messageId: string;
  timestamp: number;
  raw: unknown;
  reply(text: string, opts?: Partial<OutboundMessage>): Promise<ChannelSendResult>;
}

export interface ChannelSubscription {
  closed: boolean;
  channel: string | null;
  channels: string[];
  polling: number;
  close(): void;
}

export interface ChannelListenOptions {
  channel?: string | string[];
  onMessage?(msg: InboundMessage): void | string | Promise<void | string>;
  onAction?(action: ChannelActionEvent): void | Promise<void>;
  /** Zero-boilerplate route: run this agent and reply with its answer. */
  agent?: string;
  agentOptions?: Record<string, unknown>;
  /** Permission profile for `agent` (default: 'plan'). */
  permissionProfile?: 'full' | 'edit' | 'plan';
  /** Keep a bounded per-sender history in sofuu.state (default: true). */
  sessionHistory?: boolean;
  autoReply?: boolean;
  actionAck?: string;
  /** Telegram getUpdates long-poll seconds (default: 25). */
  pollTimeout?: number;
}

export interface ChannelProfileInfo {
  name: string;
  type: string;
  active: boolean;
  defaultRecipient: string | null;
  allowedSenders: string[];
  allowAnonymous: boolean;
  networkMode: string;
}

export interface ChannelGatewayOptions {
  host?: string;
  port?: number;
}

export interface SofuuChannels {
  VERSION: string;
  types: string[];
  send(msg: OutboundMessage): Promise<ChannelSendResult>;
  listen(opts: ChannelListenOptions): ChannelSubscription;
  configure(cfg: unknown): ChannelProfileInfo[];
  load(path: string): Promise<ChannelProfileInfo[]>;
  reload(cfg?: unknown): ChannelProfileInfo[];
  list(): ChannelProfileInfo[];
  profile(name?: string): { name: string; p: Record<string, unknown> };
  /** HTTP handler shared by `sofuu serve` and `sofuu gateway`. */
  handleWebhook(req: unknown, res: unknown, path: string): Promise<boolean>;
  /** Returns a bound webhook handler for a host's own HTTP server. */
  createWebhookHandler(): (req: unknown, res: unknown, path?: string) => Promise<boolean>;
  startGateway(opts?: ChannelGatewayOptions): {
    ok: boolean;
    host: string;
    port: number;
    channels: ChannelProfileInfo[];
  };
  stop(): { ok: boolean; closed: number };
  state(): Record<string, unknown>;
}

/**
 * The Sofuu runtime as a plugin sees it. Only namespaces the drivers actually
 * install are listed; anything else is undefined at runtime.
 */
export interface SofuuRuntime {
  plugins: SofuuPlugins;
  ai: SofuuAi;
  tools: SofuuTools;
  z: MicroZod;
  defineTool: SofuuSdk['defineTool'];
  memory: SofuuMemory;
  /** Present when the MCP driver is loaded. */
  mcp?: SofuuMcp;
  fs: SofuuFs;
  /** Present when a policy file has been loaded or the driver is built in. */
  policy?: SofuuPolicy;
  /** The QTSQ structured store (src/js/storage.js). */
  storage?: SofuuStorage;
  /**
   * Operational state — atomic cooldowns, cursors, counters and rate
   * windows (src/js/state.js, PLAN-AUTONOMOUS-REACTIVE-RUNTIME P1). This is
   * deliberately separate from QTSQ/CMA semantic memory.
   */
  state?: SofuuState;
  /** Reactive loops with pre-LLM gates (src/js/triggers.js, P2). */
  triggers?: SofuuTriggers;
  /** Deterministic evaluator plugins + composite scoring (P3). */
  evaluators?: SofuuEvaluators;
  /** The agent runtime (src/js/agent.js) and its error policy. */
  agent?: SofuuAgent;
  /** Generalized messaging channels (src/js/channels.js). */
  channels?: SofuuChannels;
  /** Hashing, HMAC, JWT verification and constant-time comparison. */
  crypto: SofuuCrypto;
  /** Run logs, checkpoints and crash cards (src/js/observability.js). */
  observability?: SofuuObservability;
  /** The versioned diagnostic view over every surface's existing codes. */
  diagnostics: SofuuDiagnostics;
  /** The deterministic in-process execution sandbox (rt/sandbox.rs). */
  sandbox: SofuuSandbox;
  /** Real-time mathematical context & brain health scouter (PLAN-SCOUTER). */
  scouter?: SofuuScouter;
  /** Declarative custom 2D GPU UI builders & live window bridge (`--ui`). */
  ui?: SofuuUi;
  /** Opt-in GPU effects & choreography layered on top of `sofuu.ui`. */
  fx?: SofuuFx;
  /** Tier-2 composable app kit (`sofuu.uiKit`), loaded with `sofuu.ui`. */
  uiKit?: SofuuUiKit;
  /** Headless emulator verification & bounded AI repair surface (`sofuu.emu`). */
  emu?: SofuuEmu;
  /**
   * The manifest's `build` block, registered at startup: exactly
   * `capabilities().build`, without building the whole manifest (which probes
   * the GPU and pays a Metal device creation).
   */
  build: SofuuBuild;
  /** Runtime semver, e.g. 0.3.0-beta. */
  version: string;
  /**
   * The transformer KV cache (GL-01b).
   *
   * This is NOT a string key/value store — `sofuu.storage`'s `db.kv` is the
   * one with `set`/`get`/`del`. `sofuu.kv` stores the per-layer attention
   * key/value tensors a model produced for a prompt, so a follow-up turn can
   * be answered without re-running the prefill: open a cache at the model's
   * embedding width, `save` what a generation returned, then `search` it
   * with a query vector to get the closest stored entries back.
   *
   * ```ts
   * const cache = sofuu.kv.open("/tmp/conv.kv", 768);
   * cache.save(keyVec, valueVec, "turn-1");
   * const hits = cache.search(queryVec, 4);  // nearest entries, best first
   * cache.flush();                            // publish to disk
   * ```
   */
  kv?: SofuuKvCache;
}

/**
 * One open transformer KV cache (GL-01b) — dense vectors at a fixed width.
 * Writes land in memory and become durable on `flush()`; entries are recalled
 * by vector similarity, not by key string.
 */
export interface SofuuKvCache {
  /** Embedding width this cache was opened with; every vector must match. */
  readonly dim: number;
  /** Store one entry (a transformer key/value pair) under a label. */
  save(key: Float32Array | number[], value: Float32Array | number[], label?: string): boolean;
  /** The `topK` entries closest to `query`, best first. */
  search(query: Float32Array | number[], topK?: number): Array<{ label: string; score: number }>;
  /** Make everything written since the last flush durable. */
  flush(): boolean;
}

/** The KV-cache factory: `sofuu.kv.open(path, dimension)`. */
export interface SofuuKvFactory {
  open(path: string, dimension: number): SofuuKvCache;
}

/* ==================================================================
 * Native 2D GPU UI (`sofuu.ui`, enabled with `--ui`)
 * ================================================================== */

export type UiThemeMode = 'light' | 'dark';
export type UiTone = 'neutral' | 'info' | 'ok' | 'warn' | 'danger';
export type UiKeyboardHint =
  | 'text' | 'email' | 'number' | 'phone' | 'url' | 'search' | 'password' | 'decimal';
export type UiStackAlign =
  | 'top_left' | 'top' | 'top_right'
  | 'left' | 'center' | 'right'
  | 'bottom_left' | 'bottom' | 'bottom_right';
export type UiImageFit = 'cover' | 'contain' | 'fill' | 'scale_down';
export type UiDragAxis = 'both' | 'horizontal' | 'vertical';

/** Optional edge pinning inside a `Stack`/`Overlay`. */
export interface UiInsetHint {
  left?: number;
  right?: number;
  top?: number;
  bottom?: number;
}

/** Opt-in per-node layout constraints (`Node.layout`). */
export interface UiLayoutHints {
  max_width?: number;
  max_height?: number;
  aspect_ratio?: number;
  flex_shrink?: number;
  align_self?: UiAlign;
  inset?: UiInsetHint;
  z?: number;
}

/** One inline styled run in a `RichText` node. */
export interface UiTextSpan {
  text: string;
  color?: number | null;
  weight?: number;
  mono?: boolean;
  size?: number | null;
}

export interface UiNavRoute {
  id: string;
  title?: string;
  child: UiNode;
}

export interface UiListItem {
  id: string;
  height?: number | null;
  child: UiNode;
}
export type UiSizeSpec = 'auto' | number | { px: number } | { fill: number };
export type UiInsets = number | { top?: number; right?: number; bottom?: number; left?: number };
export type UiAxis = 'row' | 'column';
export type UiAlign = 'start' | 'center' | 'end' | 'stretch';
export type UiStatVariant = 'compact' | 'sparkline' | 'range_bar';
export type UiPlotSeriesKind = 'line' | 'area' | 'stacked_area' | 'band' | 'candles' | 'histogram';
export type UiReadoutMode = 'header_bar' | 'floating';
export type UiTableAlign = 'left' | 'center' | 'right';
export type UiTableSortDir = 'asc' | 'desc';

/** Visual surface style (borders/shadows are opt-in; omitted fields fall back). */
export interface UiBoxStyle {
  bg?: number | null;
  bg_bottom?: number | null;
  hover_bg?: number | null;
  border?: number | null;
  border_width?: number;
  radius?: number | [number, number, number, number];
  shadow_color?: number | null;
  shadow_blur?: number;
  shadow_offset_y?: number;
  opacity?: number;
}

export interface UiNodeBaseOptions {
  /** Explicit node id; omit to receive a deterministic auto id (`_u1`, …). */
  id?: string;
  visible?: boolean;
  priority?: number;
  width?: UiSizeSpec;
  height?: UiSizeSpec;
  /** Shorthand for `width` / `height`. */
  w?: UiSizeSpec;
  h?: UiSizeSpec;
  fill?: boolean | number;
  /** Shorthand for `width`/`height` `{ fill }` (`flex` and `grow` are aliases). */
  flex?: number;
  grow?: number;
  minWidth?: number;
  minHeight?: number;
  padding?: UiInsets;
  /** Opt-in constraints / `Stack` positioning hints. */
  layout?: UiLayoutHints;
  /** Maximum size (aliases for `layout.max_*`). */
  maxWidth?: number;
  maxHeight?: number;
  aspectRatio?: number;
  flexShrink?: number;
  alignSelf?: UiAlign;
  /** Stack paint/hit order hint (lower paints first). */
  z?: number;
  /** Edge pinning inside a `Stack`/`Overlay`. */
  inset?: UiInsetHint;
}

/* ------------------------------------------------------------------
 * Exact serialized IR (`kind.type` discriminates `NodeKind`)
 * ------------------------------------------------------------------ */

export interface UiTabItem {
  label: string;
  child: UiNode;
}

export interface UiContainerKind {
  type: 'container';
  axis: UiAxis;
  align: UiAlign;
  gap: number;
  fold_width: number | null;
  scrollable: boolean;
  /** The container itself is a click target (`ui.row(..., {onClick})`). */
  interactive?: boolean;
  style: UiBoxStyle | null;
  children: UiNode[];
}

export interface UiGridKind {
  type: 'grid';
  columns: number;
  min_col_width: number;
  gap: number;
  style: UiBoxStyle | null;
  children: UiNode[];
}

export interface UiTabsKind {
  type: 'tabs';
  active: number;
  items: UiTabItem[];
}

export interface UiSurfaceKind {
  type: 'surface';
  style: UiBoxStyle;
  interactive: boolean;
  child: UiNode | null;
}

export interface UiTextKind {
  type: 'text';
  content: string;
  size: number;
  color: number | null;
  mono: boolean;
  wrap: boolean;
}

export interface UiRuleKind {
  type: 'rule';
  thickness: number;
  color: number | null;
}

export interface UiSpacerKind {
  type: 'spacer';
}

export interface UiThemeToggleKind {
  type: 'theme_toggle';
  size: number;
}

export interface UiSegmentedKind {
  type: 'segmented';
  active: number;
  options: string[];
}

export interface UiButtonKind {
  type: 'button';
  label: string;
  tone: UiTone;
}

export interface UiSwitchKind {
  type: 'switch';
  checked: boolean;
  label: string | null;
  tone: UiTone;
}

export interface UiCheckboxKind {
  type: 'checkbox';
  checked: boolean;
  label: string | null;
  tone: UiTone;
  disabled: boolean;
}

export interface UiRadioKind {
  type: 'radio';
  checked: boolean;
  label: string | null;
  tone: UiTone;
  disabled: boolean;
}

export interface UiDisclosureKind {
  type: 'disclosure';
  open: boolean;
  header: UiNode;
  body: UiNode;
}

export interface UiSelectKind {
  type: 'select';
  options: Array<{ label: string; value?: string | null }>;
  selected: number;
  open: boolean;
  placeholder: string;
  tone: UiTone;
}

export interface UiInputKind {
  type: 'input';
  value: string;
  placeholder: string;
  tone: UiTone;
  keyboard: UiKeyboardHint;
  prefix_icon: string | null;
  clearable: boolean;
  error: string | null;
}

export interface UiStatKind {
  type: 'stat';
  label: string;
  badge: string | null;
  variant: UiStatVariant;
  value: number;
  value_text: string | null;
  prefix: string;
  suffix: string;
  precision: number | null;
  delta: string | null;
  tone: UiTone;
  caption: string | null;
  sparkline: number[];
  range_bounds: [number, number] | null;
  animate_value: boolean;
  interactive: boolean;
  border_width: number;
  border_color: number | null;
  shadow_blur: number;
  shadow_offset_y: number;
  update_seq: number;
}

export interface UiPlotKind {
  type: 'plot';
  title: string | null;
  subtitle: string | null;
  series: UiPlotSeries[];
  panes: UiPlotPane[];
  thresholds: UiPlotThreshold[];
  show_grid: boolean;
  show_legend: boolean;
  crosshair: boolean;
  readout_mode: UiReadoutMode;
  stacked_percent: boolean;
  y_prefix: string;
  y_suffix: string;
  y_precision: number | null;
  view_range: [number, number] | null;
  empty_text: string | null;
  border_width: number;
  border_color: number | null;
  shadow_blur: number;
  shadow_offset_y: number;
}

export interface UiTableKind {
  type: 'table';
  title: string | null;
  columns: UiTableColumn[];
  rows: UiTableRow[];
  sort_col: number | null;
  sort_dir: UiTableSortDir;
  selected_row: string | null;
  row_height: number;
  striped: boolean;
  empty_text: string | null;
  border_width: number;
  border_color: number | null;
  shadow_blur: number;
  shadow_offset_y: number;
}

export interface UiFeedKind {
  type: 'feed';
  title: string | null;
  items: UiFeedItem[];
  max_items: number;
  newest_first: boolean;
  empty_text: string | null;
  border_width: number;
  border_color: number | null;
  shadow_blur: number;
  shadow_offset_y: number;
  update_seq: number;
}

export interface UiGraphKind {
  type: 'graph';
  title: string | null;
  nodes: UiGraphNode[];
  edges: UiGraphEdge[];
  selected_node: string | null;
  empty_text: string | null;
  border_width: number;
  border_color: number | null;
  shadow_blur: number;
  shadow_offset_y: number;
}

export interface UiCodeKind {
  type: 'code_text';
  title: string | null;
  language: string | null;
  content: string;
  show_line_numbers: boolean;
  highlights: UiCodeHighlight[];
  border_width: number;
  border_color: number | null;
  shadow_blur: number;
  shadow_offset_y: number;
}

export interface UiRichTextKind {
  type: 'rich_text';
  spans: UiTextSpan[];
  size: number;
  wrap: boolean;
  line_height: number | null;
}

export interface UiIconKind {
  type: 'icon';
  name: string;
  size: number;
  color: number | null;
}

export interface UiImageKind {
  type: 'image';
  src: string;
  fit: UiImageFit;
  radius: [number, number, number, number];
  tint: number | null;
  placeholder: number | null;
  alt: string;
}

export interface UiStackKind {
  type: 'stack';
  align: UiStackAlign;
  gap: number;
  style: UiBoxStyle | null;
  children: UiNode[];
}

export interface UiSafeAreaKind {
  type: 'safe_area';
  insets: { top: number; right: number; bottom: number; left: number };
  keyboard_avoidance: boolean;
  keyboard_height: number;
  child: UiNode | null;
}

export interface UiOverlayKind {
  type: 'overlay';
  scrim: number | null;
  dismissable: boolean;
  align: UiStackAlign;
  style: UiBoxStyle | null;
  child: UiNode | null;
}

export interface UiNavStackKind {
  type: 'nav_stack';
  routes: UiNavRoute[];
  active: number;
  progress: number;
  swipe_back: boolean;
}

export interface UiListViewKind {
  type: 'list_view';
  items: UiListItem[];
  estimated_height: number;
  spacing: number;
  overscan: number;
  style: UiBoxStyle | null;
}

export interface UiTextAreaKind {
  type: 'text_area';
  value: string;
  placeholder: string;
  rows: number;
  tone: UiTone;
  secure: boolean;
  max_len: number;
  keyboard: UiKeyboardHint;
}

export interface UiSliderKind {
  type: 'slider';
  value: number;
  min: number;
  max: number;
  step: number;
  tone: UiTone;
  label: string | null;
  show_value: boolean;
}

export interface UiRangeSliderKind {
  type: 'range_slider';
  low: number;
  high: number;
  min: number;
  max: number;
  step: number;
  tone: UiTone;
  label: string | null;
  show_value: boolean;
}

export type UiProgressVariant = 'linear' | 'circular';

export interface UiProgressKind {
  type: 'progress';
  value: number;
  variant: UiProgressVariant;
  tone: UiTone;
  label: string | null;
  indeterminate: boolean;
}

export interface UiPressableKind {
  type: 'pressable';
  hit_slop: number;
  disabled: boolean;
  child: UiNode | null;
}

export interface UiDraggableKind {
  type: 'draggable';
  axis: UiDragAxis;
  offset: [number, number];
  inertia: boolean;
  child: UiNode | null;
}

/** Exact serialized `NodeKind` union (matches `sofuu-ui/src/ir.rs`). */
export type UiNodeKind =
  | UiContainerKind
  | UiGridKind
  | UiTabsKind
  | UiSurfaceKind
  | UiTextKind
  | UiRuleKind
  | UiSpacerKind
  | UiThemeToggleKind
  | UiSegmentedKind
  | UiButtonKind
  | UiSwitchKind
  | UiCheckboxKind
  | UiRadioKind
  | UiDisclosureKind
  | UiSelectKind
  | UiInputKind
  | UiStatKind
  | UiPlotKind
  | UiTableKind
  | UiFeedKind
  | UiGraphKind
  | UiCodeKind
  | UiRichTextKind
  | UiIconKind
  | UiImageKind
  | UiStackKind
  | UiSafeAreaKind
  | UiOverlayKind
  | UiNavStackKind
  | UiListViewKind
  | UiTextAreaKind
  | UiSliderKind
  | UiRangeSliderKind
  | UiProgressKind
  | UiPressableKind
  | UiDraggableKind;

export interface UiNode {
  id: string;
  priority: number;
  visible: boolean;
  width: 'auto' | { px: number } | { fill: number };
  height: 'auto' | { px: number } | { fill: number };
  min_width: number;
  min_height: number;
  padding: { top: number; right: number; bottom: number; left: number };
  /** Opt-in `sofuu.fx` specs attached by the decorator builders. */
  fx?: UiFxSpec[];
  /** Extra constraints / `Stack` positioning hints. */
  layout?: UiLayoutHints;
  kind: UiNodeKind;
  /** Present on builder-returned handles; returns the plain serializable node. */
  toNode?(): UiNode;
  setVisible?(visible: boolean): UiNode;
}

export interface UiScene {
  title: string;
  theme: UiThemeMode;
  root: UiNode;
}

/* ------------------------------------------------------------------
 * Component data shapes (exact wire form)
 * ------------------------------------------------------------------ */

export interface UiPlotPoint {
  x: number;
  y: number;
  y2?: number | null;
  label?: string | null;
}

export interface UiCandlePoint {
  x: number;
  open: number;
  high: number;
  low: number;
  close: number;
  label?: string | null;
}

export interface UiPlotThreshold {
  value: number;
  label?: string | null;
  color?: number | null;
}

/** Exact serialized series (the builder fills `name`/`kind` defaults). */
export interface UiPlotSeries {
  id: string;
  name: string;
  kind: UiPlotSeriesKind;
  color: number | null;
  secondary_color: number | null;
  visible: boolean;
  dashed: boolean;
  stroke_width: number | null;
  points: UiPlotPoint[];
  candles: UiCandlePoint[];
}

/** Builder-friendly series input (`secondaryColor`/`strokeWidth` accepted). */
export interface UiPlotSeriesInput {
  id: string;
  name?: string;
  kind?: UiPlotSeriesKind;
  color?: number | null;
  secondaryColor?: number | null;
  secondary_color?: number | null;
  visible?: boolean;
  dashed?: boolean;
  strokeWidth?: number | null;
  stroke_width?: number | null;
  points?: UiPlotPoint[];
  candles?: UiCandlePoint[];
}

export interface UiPlotPane {
  id: string;
  label: string | null;
  height_weight: number;
  series: UiPlotSeries[];
  thresholds: UiPlotThreshold[];
  stacked_percent: boolean;
  y_prefix: string;
  y_suffix: string;
  y_precision: number | null;
}

export interface UiPlotPaneInput {
  id?: string;
  label?: string | null;
  heightWeight?: number;
  weight?: number;
  series?: UiPlotSeriesInput[];
  thresholds?: UiPlotThreshold[];
  percent?: boolean;
  yPrefix?: string;
  ySuffix?: string;
  yPrecision?: number | null;
}

export interface UiTableColumn {
  key: string;
  label: string;
  width: number | null;
  align: UiTableAlign;
  sortable: boolean;
}

export interface UiTableColumnInput {
  key: string;
  label?: string;
  width?: number | null;
  align?: UiTableAlign;
  sortable?: boolean;
}

export interface UiTableCell {
  text: string;
  tone: UiTone | null;
  badge: boolean;
}

/** Builder-friendly cell input (tone/badge optional). */
export interface UiTableCellInput {
  text: string;
  tone?: UiTone | null;
  badge?: boolean;
}

export interface UiTableRow {
  id: string;
  tone: UiTone | null;
  cells: UiTableCell[];
}

/** Builder input: cells may be plain strings/numbers and are normalized. */
export interface UiTableRowInput {
  id: string;
  tone?: UiTone | null;
  cells: Array<string | number | UiTableCellInput>;
}

export interface UiFeedItem {
  id: string;
  time?: string;
  badge?: string | null;
  tone?: UiTone;
  title: string;
  body?: string | null;
}

export interface UiGraphNode {
  id: string;
  label: string;
  subtitle?: string | null;
  tone?: UiTone;
  pos?: [number, number] | null;
}

export interface UiGraphEdge {
  from: string;
  to: string;
  label?: string | null;
  active?: boolean;
  tone?: UiTone | null;
}

export interface UiCodeHighlight {
  line: number;
  tone: UiTone;
}

export type UiEvent =
  | { type: 'click'; id: string }
  | { type: 'tab_changed'; id: string; index: number }
  | { type: 'segmented_changed'; id: string; index: number }
  | { type: 'theme_changed'; id: string; mode: UiThemeMode }
  | { type: 'switch_toggled'; id: string; checked: boolean }
  | { type: 'checkbox_toggled'; id: string; checked: boolean }
  | { type: 'radio_selected'; id: string; checked: boolean }
  | { type: 'disclosure_toggled'; id: string; open: boolean }
  | { type: 'select_changed'; id: string; index: number }
  | { type: 'text_changed'; id: string; value: string }
  | { type: 'input_submitted'; id: string; value: string }
  | { type: 'table_sorted'; id: string; col_index: number; asc: boolean }
  | { type: 'row_selected'; id: string; row_id: string }
  | { type: 'feed_item_clicked'; id: string; item_id: string }
  | { type: 'graph_node_clicked'; id: string; node_id: string }
  | { type: 'series_toggled'; id: string; series_index: number }
  | { type: 'scrolled'; id: string; offset_y: number }
  | { type: 'value_changed'; id: string; value: number }
  | { type: 'range_changed'; id: string; low: number; high: number }
  | { type: 'list_item_clicked'; id: string; index: number; item_id: string }
  | { type: 'back_requested'; id: string; route: string }
  | { type: 'refresh_requested'; id: string }
  | { type: 'dragged'; id: string; dx: number; dy: number }
  | { type: 'copy_requested'; id: string; text: string }
  | { type: 'window_closed' };

/* ------------------------------------------------------------------
 * Exact serialized `ScenePatch` union (`op` discriminates)
 * ------------------------------------------------------------------ */

export type UiScenePatch =
  | ({ op: 'replace_scene' } & UiScene)
  | { op: 'set_theme'; mode: UiThemeMode }
  | { op: 'set_text'; id: string; content: string }
  | { op: 'set_visible'; id: string; visible: boolean }
  | { op: 'set_tab'; id: string; active: number }
  | { op: 'set_segmented'; id: string; active: number }
  | { op: 'set_switch'; id: string; checked: boolean }
  | { op: 'set_checked'; id: string; checked: boolean }
  | { op: 'set_disclosure_open'; id: string; open: boolean }
  | { op: 'set_select'; id: string; selected: number; open?: boolean }
  | { op: 'set_input'; id: string; value: string }
  | { op: 'sort_table'; id: string; col_index: number }
  | { op: 'select_table_row'; id: string; row_id: string | null }
  | { op: 'append_feed_item'; id: string; item: UiFeedItem; max_items?: number }
  | { op: 'select_graph_node'; id: string; node_id: string | null }
  | { op: 'set_graph_node_tone'; id: string; node_id: string; tone: UiTone }
  | { op: 'set_graph_edge_active'; id: string; from: string; to: string; active: boolean }
  | { op: 'set_code'; id: string; content: string; highlights?: UiCodeHighlight[] }
  | { op: 'replace_node'; id: string; node: UiNode }
  | { op: 'set_table_rows'; id: string; rows: UiTableRow[]; selected_row?: string | null }
  | {
      op: 'set_plot_data';
      id: string;
      title?: string | null;
      subtitle?: string | null;
      series?: UiPlotSeries[];
      panes?: UiPlotPane[];
      thresholds?: UiPlotThreshold[];
    }
  | {
      op: 'set_graph';
      id: string;
      title?: string | null;
      nodes: UiGraphNode[];
      edges: UiGraphEdge[];
      selected_node?: string | null;
    }
  | { op: 'set_children'; id: string; children: UiNode[] }
  | { op: 'set_list_items'; id: string; items: UiListItem[] }
  | { op: 'set_rich_text'; id: string; spans: UiTextSpan[] }
  | { op: 'set_icon'; id: string; name: string; color?: number | null }
  | { op: 'set_image'; id: string; src: string }
  | { op: 'set_slider'; id: string; value: number }
  | { op: 'set_range_slider'; id: string; low: number; high: number }
  | { op: 'set_progress'; id: string; value: number; indeterminate?: boolean }
  | { op: 'set_text_area'; id: string; value: string }
  | { op: 'set_draggable'; id: string; offset: [number, number] }
  | { op: 'set_nav_progress'; id: string; progress: number }
  | { op: 'nav_push'; id: string; route: UiNavRoute }
  | { op: 'nav_pop'; id: string }
  | { op: 'nav_replace'; id: string; route: UiNavRoute }
  | { op: 'nav_pop_to_root'; id: string }
  | {
      op: 'update_stat';
      id: string;
      value?: number;
      value_text?: string | null;
      delta?: string | null;
      tone?: UiTone;
      caption?: string | null;
      push_sparkline?: number;
      sparkline_max_len?: number;
    }
  | { op: 'append_plot_point'; id: string; series_id: string; point: UiPlotPoint; max_points?: number }
  | { op: 'upsert_candle'; id: string; series_id: string; candle: UiCandlePoint; max_candles?: number }
  | { op: 'toggle_plot_series'; id: string; series_index: number }
  | { op: 'zoom_plot'; id: string; delta_y: number; anchor_frac: number }
  | { op: 'pan_plot'; id: string; delta_frac: number }
  | { op: 'reset_plot_view'; id: string };

/* ------------------------------------------------------------------
 * Builder options
 * ------------------------------------------------------------------ */

export interface UiContainerOptions extends UiNodeBaseOptions {
  align?: UiAlign;
  gap?: number;
  foldBelow?: number | null;
  scrollable?: boolean;
  style?: UiBoxStyle | null;
  columns?: number;
  minColWidth?: number;
}

export interface UiTabsOptions extends UiNodeBaseOptions {
  active?: number;
  onChange?: (index: number, label: string, event: UiEvent) => void;
}

export interface UiTextOptions extends UiNodeBaseOptions {
  size?: number;
  color?: number | null;
  mono?: boolean;
  wrap?: boolean;
}

export interface UiRuleOptions extends UiNodeBaseOptions {
  thickness?: number;
  color?: number | null;
}

export interface UiThemeToggleOptions extends UiNodeBaseOptions {
  size?: number;
}

export interface UiSegmentedOptions extends UiNodeBaseOptions {
  onChange?: (index: number, label: string, event: UiEvent) => void;
}

export interface UiButtonOptions extends UiNodeBaseOptions {
  tone?: UiTone;
  onClick?: (event: UiEvent) => void;
}

export interface UiSwitchOptions extends UiNodeBaseOptions {
  tone?: UiTone;
  onChange?: (checked: boolean, event: UiEvent) => void;
}

export interface UiInputOptions extends UiNodeBaseOptions {
  value?: string;
  tone?: UiTone;
  keyboard?: UiKeyboardHint;
  inputMode?: UiKeyboardHint;
  inputType?: UiKeyboardHint;
  /** Leading SDF icon name (`search`, `mail`, …). */
  prefixIcon?: string;
  /** Show a `×` affordance that clears the field. */
  clearable?: boolean;
  /** Inline validation caption under the field (danger tone). */
  error?: string | null;
  onChange?: (value: string, event: UiEvent) => void;
  onSubmit?: (value: string, event: UiEvent) => void;
}

export interface UiRichTextOptions extends UiNodeBaseOptions {
  size?: number;
  wrap?: boolean;
  lineHeight?: number;
  onChange?: (event: UiEvent) => void;
}

export interface UiIconOptions extends UiNodeBaseOptions {
  size?: number;
  color?: number | null;
}

export interface UiImageOptions extends UiNodeBaseOptions {
  fit?: UiImageFit;
  radius?: number | [number, number] | [number, number, number, number];
  tint?: number | null;
  placeholder?: number | null;
  alt?: string;
}

export interface UiStackOptions extends UiNodeBaseOptions {
  align?: UiStackAlign;
  gap?: number;
  style?: UiBoxStyle | null;
  z?: number;
}

export interface UiSafeAreaOptions extends UiNodeBaseOptions {
  insets?: UiInsetHint;
  keyboardAvoidance?: boolean;
  keyboardHeight?: number;
}

export interface UiOverlayOptions extends UiNodeBaseOptions {
  scrim?: number | null;
  dismissable?: boolean;
  align?: UiStackAlign;
  style?: UiBoxStyle | null;
  onClick?: (event: UiEvent) => void;
}

export interface UiNavStackOptions extends UiNodeBaseOptions {
  active?: number;
  swipeBack?: boolean;
  onBack?: (route: string, event: UiEvent) => void;
}

export interface UiListViewOptions extends UiNodeBaseOptions {
  estimatedHeight?: number;
  spacing?: number;
  overscan?: number;
  style?: UiBoxStyle | null;
  onItemClick?: (index: number, itemId: string, event: UiEvent) => void;
  onRefresh?: (event: UiEvent) => void;
}

export interface UiTextAreaOptions extends UiNodeBaseOptions {
  value?: string;
  rows?: number;
  tone?: UiTone;
  secure?: boolean;
  maxLen?: number;
  keyboard?: UiKeyboardHint;
  inputMode?: UiKeyboardHint;
  inputType?: UiKeyboardHint;
  /** Leading SDF icon name (`search`, `mail`, …). */
  prefixIcon?: string;
  /** Show a `×` affordance that clears the field. */
  clearable?: boolean;
  /** Inline validation caption under the field (danger tone). */
  error?: string | null;
  onChange?: (value: string, event: UiEvent) => void;
  onSubmit?: (value: string, event: UiEvent) => void;
}

export interface UiSliderOptions extends UiNodeBaseOptions {
  value?: number;
  min?: number;
  max?: number;
  step?: number;
  tone?: UiTone;
  label?: string | null;
  showValue?: boolean;
  onChange?: (value: number, event: UiEvent) => void;
}

export interface UiRangeSliderOptions extends UiNodeBaseOptions {
  low?: number;
  high?: number;
  min?: number;
  max?: number;
  step?: number;
  tone?: UiTone;
  label?: string | null;
  showValue?: boolean;
  onChange?: (low: number, high: number, event: UiEvent) => void;
}

export interface UiProgressOptions extends UiNodeBaseOptions {
  /** Fraction `0..1`, or `0..100` when greater than 1. */
  value?: number;
  variant?: UiProgressVariant;
  tone?: UiTone;
  label?: string | null;
  indeterminate?: boolean;
}

export interface UiPressableOptions extends UiNodeBaseOptions {
  hitSlop?: number;
  disabled?: boolean;
  onClick?: (event: UiEvent) => void;
}

export interface UiDraggableOptions extends UiNodeBaseOptions {
  axis?: UiDragAxis;
  offset?: [number, number];
  inertia?: boolean;
  onDrag?: (dx: number, dy: number, event: UiEvent) => void;
}

export interface UiStatOptions extends UiNodeBaseOptions {
  variant?: UiStatVariant;
  valueText?: string | null;
  prefix?: string;
  suffix?: string;
  precision?: number | null;
  badge?: string | null;
  delta?: string | null;
  caption?: string | null;
  tone?: UiTone;
  sparkline?: number[];
  range?: [number, number];
  interactive?: boolean;
  onClick?: (event: UiEvent) => void;
}

export interface UiStatUpdate {
  value?: number;
  valueText?: string | null;
  delta?: string | null;
  tone?: UiTone;
  caption?: string | null;
  pushSparkline?: number;
  sparklineMaxLen?: number;
}

export interface UiPlotOptions extends UiNodeBaseOptions {
  title?: string | null;
  subtitle?: string | null;
  panes?: UiPlotPane[];
  series?: UiPlotSeriesInput[];
  thresholds?: UiPlotThreshold[];
  showGrid?: boolean;
  showCrosshair?: boolean;
  crosshair?: boolean;
  showLegend?: boolean;
  readoutMode?: UiReadoutMode;
  percent?: boolean;
  yPrefix?: string;
  ySuffix?: string;
  yPrecision?: number | null;
  emptyText?: string | null;
}

export interface UiPlotDataInput {
  title?: string | null;
  subtitle?: string | null;
  series?: UiPlotSeriesInput[];
  panes?: UiPlotPane[];
  thresholds?: UiPlotThreshold[];
}

export interface UiTableOptions extends UiNodeBaseOptions {
  title?: string | null;
  columns?: UiTableColumnInput[];
  rows?: UiTableRowInput[];
  selectedRow?: string | null;
  rowHeight?: number;
  striped?: boolean;
  emptyText?: string | null;
  onSelect?: (rowId: string, event: UiEvent) => void;
  onSort?: (colIndex: number, asc: boolean, event: UiEvent) => void;
}

export interface UiFeedOptions extends UiNodeBaseOptions {
  title?: string | null;
  items?: UiFeedItem[];
  maxItems?: number;
  newestFirst?: boolean;
  emptyText?: string | null;
  onItemClick?: (itemId: string, event: UiEvent) => void;
}

export interface UiGraphOptions extends UiNodeBaseOptions {
  title?: string | null;
  nodes?: UiGraphNode[];
  edges?: UiGraphEdge[];
  selectedNode?: string | null;
  emptyText?: string | null;
  onNodeClick?: (nodeId: string, event: UiEvent) => void;
}

export interface UiGraphDataInput {
  title?: string | null;
  nodes?: UiGraphNode[];
  edges?: UiGraphEdge[];
  selectedNode?: string | null;
}

export interface UiCodeOptions extends UiNodeBaseOptions {
  title?: string | null;
  language?: string | null;
  lineNumbers?: boolean;
  highlights?: UiCodeHighlight[];
}

/* ------------------------------------------------------------------
 * Component handles (the returned node, augmented with methods)
 * ------------------------------------------------------------------ */

export interface UiNodeHandle extends UiNode {
  toNode(): UiNode;
  setVisible(visible: boolean): this;
}

export interface UiTextHandle extends UiNodeHandle {
  kind: UiTextKind;
  toNode(): UiTextHandle;
  set(content: string): this;
}

export interface UiContainerHandle extends UiNodeHandle {
  kind: UiContainerKind | UiGridKind;
  toNode(): UiContainerHandle;
  setChildren(children: UiNode[]): this;
}

export interface UiTabsHandle extends UiNodeHandle {
  kind: UiTabsKind;
  toNode(): UiTabsHandle;
  setActive(index: number): this;
}

export interface UiSegmentedHandle extends UiNodeHandle {
  kind: UiSegmentedKind;
  toNode(): UiSegmentedHandle;
  setActive(index: number): this;
}

export interface UiButtonHandle extends UiNodeHandle {
  kind: UiButtonKind;
  toNode(): UiButtonHandle;
}

export interface UiSwitchHandle extends UiNodeHandle {
  kind: UiSwitchKind;
  readonly checked: boolean;
  toNode(): UiSwitchHandle;
  setChecked(checked: boolean): this;
}

export interface UiInputHandle extends UiNodeHandle {
  kind: UiInputKind;
  toNode(): UiInputHandle;
  setValue(value: string): this;
}

export interface UiStatHandle extends UiNodeHandle {
  kind: UiStatKind;
  toNode(): UiStatHandle;
  update(fields: UiStatUpdate): this;
}

export interface UiPlotHandle extends UiNodeHandle {
  kind: UiPlotKind;
  toNode(): UiPlotHandle;
  append(seriesId: string, point: UiPlotPoint, maxPoints?: number): this;
  upsertCandle(seriesId: string, candle: UiCandlePoint, maxCandles?: number): this;
  setData(data: UiPlotDataInput): this;
}

export interface UiTableHandle extends UiNodeHandle {
  kind: UiTableKind;
  toNode(): UiTableHandle;
  setRows(rows: UiTableRowInput[], selectedRow?: string | null): this;
  selectRow(rowId: string | null): this;
}

export interface UiFeedHandle extends UiNodeHandle {
  kind: UiFeedKind;
  toNode(): UiFeedHandle;
  append(item: UiFeedItem, maxItems?: number): this;
}

export interface UiGraphHandle extends UiNodeHandle {
  kind: UiGraphKind;
  toNode(): UiGraphHandle;
  setGraph(data: UiGraphDataInput): this;
  selectNode(nodeId: string | null): this;
}

export interface UiCodeHandle extends UiNodeHandle {
  kind: UiCodeKind;
  toNode(): UiCodeHandle;
  setContent(content: string, highlights?: UiCodeHighlight[]): this;
}

export interface UiRichTextHandle extends UiNodeHandle {
  kind: UiRichTextKind;
  toNode(): UiRichTextHandle;
  setSpans(spans: Array<string | UiTextSpan>): this;
}

export interface UiIconHandle extends UiNodeHandle {
  kind: UiIconKind;
  toNode(): UiIconHandle;
  setIcon(name: string, color?: number | null): this;
}

export interface UiImageHandle extends UiNodeHandle {
  kind: UiImageKind;
  toNode(): UiImageHandle;
  setSrc(src: string): this;
}

export interface UiStackHandle extends UiNodeHandle {
  kind: UiStackKind;
  toNode(): UiStackHandle;
  setChildren(children: UiNode[]): this;
}

export interface UiNavStackHandle extends UiNodeHandle {
  kind: UiNavStackKind;
  toNode(): UiNavStackHandle;
  push(route: UiNavRoute): this;
  pop(): this;
  replace(route: UiNavRoute): this;
  popToRoot(): this;
  setProgress(progress: number): this;
}

export interface UiListViewHandle extends UiNodeHandle {
  kind: UiListViewKind;
  toNode(): UiListViewHandle;
  setItems(items: UiListItem[]): this;
}

export interface UiTextAreaHandle extends UiNodeHandle {
  kind: UiTextAreaKind;
  toNode(): UiTextAreaHandle;
  setValue(value: string): this;
}

export interface UiSliderHandle extends UiNodeHandle {
  kind: UiSliderKind;
  toNode(): UiSliderHandle;
  setValue(value: number): this;
}

export interface UiRangeSliderHandle extends UiNodeHandle {
  kind: UiRangeSliderKind;
  toNode(): UiRangeSliderHandle;
  setValue(low: number, high?: number): this;
}

export interface UiProgressHandle extends UiNodeHandle {
  kind: UiProgressKind;
  toNode(): UiProgressHandle;
  setValue(value: number, indeterminate?: boolean): this;
}

export interface UiDraggableHandle extends UiNodeHandle {
  kind: UiDraggableKind;
  toNode(): UiDraggableHandle;
  setOffset(x: number, y: number): this;
}

/* ------------------------------------------------------------------
 * View / scene
 * ------------------------------------------------------------------ */

export interface UiTriggerLike {
  start(): Promise<unknown>;
  stop(reason?: string): void;
  gate?(payload: unknown, ctx?: unknown): boolean;
}

export type UiBindTriggerResult = Promise<Array<PromiseSettledResult<unknown>>> & {
  isPaused(): boolean;
};

export interface UiView {
  readonly id: string;
  mount(sceneOrNode: UiScene | UiNode | { toNode(): UiNode }): UiView;
  patch(patch: UiScenePatch): number;
  setTheme(mode: UiThemeMode): number;
  setText(nodeId: string, content: string): number;
  setVisible(nodeId: string, visible: boolean): number;
  updateStat(
    nodeId: string,
    fields: {
      value?: number;
      valueText?: string | null;
      delta?: string | null;
      tone?: UiTone;
      caption?: string | null;
      pushSparkline?: number;
      sparklineMaxLen?: number;
    },
  ): number;
  appendPlot(plotId: string, seriesId: string, point: UiPlotPoint, maxPoints?: number): number;
  upsertCandle(plotId: string, seriesId: string, candle: UiCandlePoint, maxCandles?: number): number;
  appendFeed(feedId: string, item: UiFeedItem, maxItems?: number): number;
  setCode(codeId: string, content: string, highlights?: UiCodeHighlight[]): number;
  setSwitch(switchId: string, checked: boolean): number;
  setInput(inputId: string, value: string): number;
  /** Replace a node's complete effect list (low-level bridge for `sofuu.fx`). */
  setFx(nodeId: string, specs: UiFxSpec[]): number;
  /** Fire a one-shot impulse (`confetti`, `spark_burst`, `shake`). */
  triggerFx(
    kind: UiFxKind,
    opts?: { target?: UiNode | string; x?: number; y?: number; count?: number; seed?: number },
  ): number;
  /** Reactive `voice_orb` amplitude without rebuilding the scene. */
  setFxAmplitude(nodeId: string, value: number): number;
  setSegmented(nodeId: string, active: number): number;
  setTab(nodeId: string, active: number): number;
  selectTableRow(tableId: string, rowId: string | null): number;
  setTableRows(tableId: string, rows: UiTableRowInput[], selectedRow?: string | null): number;
  setPlotData(plotId: string, data: UiPlotDataInput): number;
  setGraph(graphId: string, data: UiGraphDataInput): number;
  setChildren(nodeId: string, children: UiNode[]): number;
  /**
   * Wire a reactive trigger loop to the window lifecycle: stops the runner on
   * `window_closed`, optionally pauses/resumes the gate from a live switch,
   * and resolves once both `runner.start()` and the window settle.
   */
  bindTrigger(
    runner: UiTriggerLike,
    binds?: { liveSwitch?: UiSwitchHandle },
  ): UiBindTriggerResult;
  onEvent(listener: (event: UiEvent) => void): UiView;
  waitUntilClosed(): Promise<void>;
}

export interface UiAppBuilder {
  dark(): UiAppBuilder;
  light(): UiAppBuilder;
  header(node: UiNode): UiAppBuilder;
  stats(list: UiNode[]): UiAppBuilder;
  add(node: UiNode): UiAppBuilder;
  build(): UiScene;
  mount(): UiView;
}

/** Dependency-free observable cell returned by `ui.signal`. */
export interface UiSignal<T> {
  get(): T;
  set(next: T): T;
  update(fn: (prev: T) => T): T;
  /** Returns an unsubscribe function. `immediate` fires once with the current value. */
  subscribe(fn: (value: T) => void, immediate?: boolean): () => void;
}

/* ------------------------------------------------------------------
 * GPU UI effects & choreography (`sofuu.fx`)
 * ------------------------------------------------------------------ */

export type UiFxSpring = 'snappy' | 'default' | 'gentle';

export type UiFxKind =
  | 'enter'
  | 'fade'
  | 'slide'
  | 'scale_pop'
  | 'shake'
  | 'number_roll'
  | 'shared'
  | 'shimmer'
  | 'touch_ripple'
  | 'border_beam'
  | 'cursor_glow'
  | 'aurora'
  | 'pulse_ring'
  | 'voice_orb'
  | 'backdrop_blur'
  | 'text_shimmer'
  | 'text_scramble'
  | 'typewriter'
  | 'confetti'
  | 'spark_burst'
  | 'caret_blink'
  | 'float'
  | 'breathe'
  | 'draw_in'
  | 'marquee'
  | 'parallax'
  | 'hover_lift'
  | 'press_compress'
  | 'exit'
  | 'sequence'
  | 'tween'
  | 'layout_animation'
  | 'scroll_driven'
  | 'magnetic'
  | 'tilt'
  | 'drag'
  | 'snap'
  | 'rubber_band'
  | 'inertia'
  | 'view_transition'
  | 'morph'
  | 'reorder'
  | 'flip'
  | 'crossfade'
  | 'accordion_expand'
  | 'rotate'
  | 'orbit'
  | 'follow_cursor'
  | 'scroll_reveal'
  | 'page_transition'
  | 'odometer'
  | 'reveal'
  | 'mask_reveal'
  | 'ticker'
  | 'countdown'
  | 'clock'
  | 'relative_time'
  | 'sparkles'
  | 'snow'
  | 'rain'
  | 'fire'
  | 'smoke'
  | 'lightning'
  | 'magic'
  | 'dust'
  | 'bubbles'
  | 'stars'
  | 'hearts'
  | 'emoji_burst'
  | 'ribbon'
  | 'trails'
  | 'vortex'
  | 'explosion'
  | 'gravity'
  | 'wind'
  | 'turbulence'
  | 'collision'
  | 'flocking'
  | 'fluid'
  | 'metaballs'
  | 'flash'
  | 'haptic_light'
  | 'haptic_medium'
  | 'haptic_heavy'
  | 'success_pattern'
  | 'error_pattern'
  | 'warning_pattern'
  | 'selection_tick'
  | 'long_press_ring'
  | 'drag_handle_wiggle'
  | 'focus_flash'
  | 'noise_field'
  | 'particles'
  | 'waves'
  | 'grid_pulse'
  | 'ambient_glow'
  | 'chart_transition'
  | 'heatmap_pulse'
  | 'graph_edge_flow'
  | 'timeline_playhead'
  | 'map_fly_to'
  | 'camera3_d'
  | 'live_pulse'
  | 'threshold_flash'
  | 'thinking_orb'
  | 'token_pulse'
  | 'tool_call_beam'
  | 'citation_highlight'
  | 'approval_glow'
  | 'agent_status_beacon'
  | 'voice_waveform'
  | 'reasoning_trace'
  | 'generative_morph'
  | 'plan_step_check'
  | 'budget_meter'
  | 'frosted'
  | 'glass'
  | 'liquid_glass'
  | 'refraction'
  | 'chromatic_aberration'
  | 'fresnel'
  | 'specular'
  | 'inner_rim'
  | 'noise'
  | 'grain'
  | 'mesh_gradient'
  | 'iridescent'
  | 'holographic'
  | 'foil'
  | 'emboss'
  | 'neumorphism'
  | 'claymorphism'
  | 'vignette'
  | 'scanlines'
  | 'grid_background'
  | 'spotlight'
  | 'beacon'
  | 'gradient_stroke'
  | 'gradient_fill'
  | 'stroke_outline'
  | 'neon'
  | 'text3_d'
  | 'engraved'
  | 'gold_foil'
  | 'chrome'
  | 'selection_highlight'
  | 'link_underline'
  | 'kinetic_type'
  | 'variable_weight'
  | 'squircle'
  | 'blob'
  | 'metaball_field'
  | 'water'
  | 'lava'
  | 'plasma'
  | 'nebula'
  | 'galaxy'
  | 'starfield'
  | 'hologram'
  | 'scan'
  | 'glitch'
  | 'c_r_t'
  | 'v_h_s'
  | 'pixelate'
  | 'halftone'
  | 'dither'
  | 'a_s_c_i_i'
  | 'blueprint'
  | 'x_ray'
  | 'thermal'
  | 'night_vision'
  | 'toon'
  | 'sketch'
  | 'watercolor'
  | 'mosaic'
  | 'stained_glass'
  | 'kaleidoscope'
  | 'lens_flare'
  | 'bounce';

/** Exact wire shape of one opt-in effect (`Node.fx`). */
export interface UiFxSpec {
  kind: UiFxKind;
  preset?: string;
  spring?: UiFxSpring;
  delay_ms?: number;
  duration_ms?: number;
  slide_x?: number;
  slide_y?: number;
  scale?: number;
  from?: number;
  to?: number;
  precision?: number;
  prefix?: string;
  suffix?: string;
  tone?: UiTone;
  color0?: number;
  color1?: number;
  color2?: number;
  speed?: number;
  intensity?: number;
  radius?: number;
  width?: number;
  amplitude?: number;
  active?: boolean;
  count?: number;
  auto?: boolean;
  shared_key?: string | null;
  blur?: number;
  rim?: number;
  seed?: number;
  exit?: boolean;
}

/** Camel-case authoring options accepted by the `sofuu.fx` decorators. */
export interface UiFxOptions {
  preset?: string;
  spring?: UiFxSpring;
  delayMs?: number;
  durationMs?: number;
  slideX?: number;
  slideY?: number;
  scale?: number;
  from?: number;
  to?: number;
  precision?: number;
  prefix?: string;
  suffix?: string;
  tone?: UiTone;
  color0?: number;
  color1?: number;
  color2?: number;
  speed?: number;
  intensity?: number;
  radius?: number;
  width?: number;
  amplitude?: number;
  active?: boolean;
  count?: number;
  auto?: boolean;
  sharedKey?: string;
  blur?: number;
  rim?: number;
  seed?: number;
  exit?: boolean;
  /** `voiceOrb` convenience: rendered node edge in logical px. */
  size?: number;
  baseDelayMs?: number;
}

export interface SofuuFx {
  spec(kind: UiFxKind, opts?: UiFxOptions): UiFxSpec;
  /** Attach any catalog effect by wire id (generic escape hatch). */
  apply<T extends UiNode>(node: T, kind: UiFxKind, opts?: UiFxOptions): T;

  enter<T extends UiNode>(node: T, opts?: UiFxOptions): T;
  fade<T extends UiNode>(node: T, opts?: UiFxOptions): T;
  slide<T extends UiNode>(node: T, opts?: UiFxOptions): T;
  scalePop<T extends UiNode>(node: T, opts?: UiFxOptions): T;
  stagger<T extends UiNode>(items: T[], opts?: UiFxOptions): T[];
  shared<T extends UiNode>(key: string, node: T): T;
  shared<T extends UiNode>(node: T, key: string): T;
  shake<T extends UiNode>(node: T): T;

  numberRoll<T extends UiNode>(node: T, opts?: UiFxOptions): T;
  typewriter<T extends UiNode>(node: T, opts?: UiFxOptions): T;
  scramble<T extends UiNode>(node: T, opts?: UiFxOptions): T;
  textShimmer<T extends UiNode>(node: T, opts?: UiFxOptions): T;

  shimmer<T extends UiNode>(node: T, opts?: UiFxOptions): T;
  caretBlink<T extends UiNode>(node: T, opts?: UiFxOptions): T;
  float<T extends UiNode>(node: T, opts?: UiFxOptions): T;
  breathe<T extends UiNode>(node: T, opts?: UiFxOptions): T;
  drawIn<T extends UiNode>(node: T, opts?: UiFxOptions): T;
  marquee<T extends UiNode>(node: T, opts?: UiFxOptions): T;
  parallax<T extends UiNode>(node: T, opts?: UiFxOptions): T;
  hoverLift<T extends UiNode>(node: T, opts?: UiFxOptions): T;
  pressCompress<T extends UiNode>(node: T, opts?: UiFxOptions): T;
  touchRipple<T extends UiNode>(node: T, opts?: UiFxOptions): T;
  borderBeam<T extends UiNode>(node: T, opts?: UiFxOptions): T;
  cursorGlow<T extends UiNode>(node: T, opts?: UiFxOptions): T;
  aurora<T extends UiNode>(node: T, opts?: UiFxOptions): T;
  pulseRing<T extends UiNode>(node: T, opts?: UiFxOptions): T;
  backdropBlur<T extends UiNode>(node: T, opts?: UiFxOptions): T;
  voiceOrb(opts: UiFxOptions & { amplitude?: number }): UiNode;
  voiceOrb<T extends UiNode>(node: T, opts?: UiFxOptions): T;

  burst(
    kind: 'confetti' | 'spark_burst' | 'sparkBurst' | 'shake' | UiFxKind,
    opts?: {
      origin?: UiNode | { x: number; y: number };
      target?: UiNode | string;
      x?: number;
      y?: number;
      count?: number;
      seed?: number;
    },
  ): unknown;
  trigger: SofuuFx['burst'];
  confetti(origin?: UiNode | { x: number; y: number }, opts?: UiFxOptions): unknown;
  sparkBurst(origin?: UiNode | { x: number; y: number }, opts?: UiFxOptions): unknown;

  set<T extends UiNode>(node: T, specs: UiFxSpec[]): T;
  clear<T extends UiNode>(node: T): T;

  motion: {
    fade: SofuuFx['fade'];
    slide: SofuuFx['slide'];
    scalePop: SofuuFx['scalePop'];
    enter: SofuuFx['enter'];
    stagger: SofuuFx['stagger'];
    shake: SofuuFx['shake'];
    shared: SofuuFx['shared'];
    drawIn: SofuuFx['drawIn'];
    parallax: SofuuFx['parallax'];
    hoverLift: SofuuFx['hoverLift'];
    pressCompress: SofuuFx['pressCompress'];
  };
  text: {
    numberRoll: SofuuFx['numberRoll'];
    typewriter: SofuuFx['typewriter'];
    scramble: SofuuFx['scramble'];
    shimmer: SofuuFx['textShimmer'];
  };
  surface: {
    shimmer: SofuuFx['shimmer'];
    borderBeam: SofuuFx['borderBeam'];
    cursorGlow: SofuuFx['cursorGlow'];
    aurora: SofuuFx['aurora'];
    backdropBlur: SofuuFx['backdropBlur'];
    caretBlink: SofuuFx['caretBlink'];
    float: SofuuFx['float'];
    breathe: SofuuFx['breathe'];
    marquee: SofuuFx['marquee'];
  };
  bursts: {
    ripple: SofuuFx['touchRipple'];
    pulseRing: SofuuFx['pulseRing'];
    confetti: SofuuFx['confetti'];
    sparkBurst: SofuuFx['sparkBurst'];
    voiceOrb: SofuuFx['voiceOrb'];
  };
}

/** One catalog action plate: `Dialog`, `Section`, `Artifact`, … */
export interface UiKitAction {
  label: string;
  tone?: UiTone;
  icon?: string;
  width?: UiSizeSpec;
  onClick?: (event: UiEvent) => void;
}

/**
 * Shared options for the neutral catalog (`sofuu.uiKit.Heading`, `Field`, …).
 * Every builder also accepts its own snake_case/camelCase IR props; this
 * interface only names the cross-component ones so editors complete them.
 */
export interface UiKitCatalogOptions {
  tone?: UiTone;
  title?: string;
  subtitle?: string;
  text?: string;
  label?: string;
  value?: string | number;
  items?: unknown[];
  lines?: unknown[];
  actions?: UiKitAction[];
  density?: 'compact' | 'default' | 'comfortable';
  width?: UiSizeSpec;
  gap?: number;
  padding?: number;
  active?: number;
  onClick?: (index: number | undefined, event: UiEvent) => void;
  onSelect?: (index: number | undefined, event: UiEvent) => void;
  onChange?: (index: number | undefined, event: UiEvent) => void;
  onDismiss?: (event: UiEvent) => void;
  [key: string]: unknown;
}

/** Body argument accepted by catalog widgets with a primary content slot. */
export type UiKitBody = string | UiNode | UiNode[] | UiKitCatalogOptions;

/** Job payload accepted by `sofuu.emu.verify` (`ui-contract-v1`). */
export interface EmuVerifyJob {
  app: Record<string, unknown>;
  config?: Record<string, unknown>;
  patches?: Array<Record<string, unknown>>;
  max_attempts?: number;
  auto_fix?: boolean;
  out?: string;
  annotated_out?: string;
  backend?: 'auto' | 'software' | 'metal' | 'egl' | 'wgl' | 'vulkan';
}

/** Optional CLI overrides for `sofuu.emu.verify(job, opts)`. */
export interface EmuVerifyOptions {
  autoFix?: boolean;
  maxAttempts?: number;
  backend?: 'auto' | 'software' | 'metal' | 'egl' | 'wgl' | 'vulkan';
  out?: string;
  annotatedOut?: string;
}

/** Per-attempt trace recorded inside `EmuVerifyReport.history`. */
export interface EmuVerifyAttemptTrace {
  attempt: number;
  ok: boolean;
  code?: string;
  errors: number;
  warnings: number;
  audit_errors: number;
  audit_warnings: number;
  signatures?: string[];
  diagnostics?: Array<Record<string, unknown>>;
  suggested_patches?: Array<Record<string, unknown>>;
}

/** Structured report returned by `sofuu.emu.verify` (`ui-contract-v1`). */
export interface EmuVerifyReport {
  contract: 'ui-contract-v1' | string;
  ok: boolean;
  outcome: 'clean' | 'fixed' | 'non_retryable' | 'cycle' | 'exhausted' | string;
  code?: string;
  attempt: number;
  attempts: number;
  max_attempts: number;
  restored_lkg: boolean;
  committed: boolean;
  frame_id: number;
  renderer: string;
  requested_backend: string;
  degraded: boolean;
  profile: string;
  viewport: [number, number];
  dpr: number;
  diagnostics: Array<Record<string, unknown>>;
  errors: number;
  warnings: number;
  audit_errors: number;
  audit_warnings: number;
  history: EmuVerifyAttemptTrace[];
  suggested_patches?: Array<Record<string, unknown>>;
  screenshot_path?: string;
  annotated_path?: string;
  hits_current: boolean;
}

/** Headless UI emulator verification surface (`src/js/emu.js`). */
export interface SofuuEmu {
  /** Run the bounded AI repair loop (`sofuu ui verify`, `ui-contract-v1`). */
  verify(job: EmuVerifyJob, opts?: EmuVerifyOptions): Promise<EmuVerifyReport>;
  [key: string]: unknown;
}

export interface SofuuUiKit {
  tokens: {
    tones: Record<string, number>;
    light: Record<string, number>;
    dark: Record<string, number>;
    type: Record<string, number>;
    density: Record<string, { control: number; row: number }>;
    color(rgb: number, alpha?: number): number;
    tone(name: string, alpha?: number): number;
    radius(value?: number | number[]): [number, number, number, number];
    modes: string[];
  };
  Card(id: string, body: UiNode | UiNode[] | null, opts?: UiStackOptions & {
    title?: string;
    titleSize?: number;
    padding?: number;
    gap?: number;
    action?: UiNode;
  }): UiNodeHandle;
  ListTile(id: string, opts: UiPressableOptions & {
    title: string;
    subtitle?: string;
    icon?: string;
    leading?: UiNode;
    trailing?: UiNode;
    chevron?: boolean;
    titleSize?: number;
    subtitleSize?: number;
    padding?: number;
    iconColor?: number;
  }): UiNodeHandle;
  Badge(id: string, text: string, opts?: UiNodeBaseOptions & {
    tone?: UiTone; bg?: number; color?: number; size?: number; padding?: number;
  }): UiNodeHandle;
  Chip(id: string, text: string, opts?: UiPressableOptions & {
    selected?: boolean; tone?: UiTone; padding?: number;
  }): UiNodeHandle;
  Avatar(id: string, opts?: UiNodeBaseOptions & {
    src?: string; name?: string; initials?: string; size?: number; tone?: UiTone; alt?: string;
  }): UiNodeHandle;
  Dialog(id: string, opts?: UiOverlayOptions & {
    title?: string; body?: UiNode | UiNode[] | null;
    actions?: Array<{ label: string; tone?: UiTone; width?: UiSizeSpec; onClick?: (event: UiEvent) => void }>;
    visible?: boolean; width?: number; radius?: number; onDismiss?: (event: UiEvent) => void;
  }): UiNodeHandle;
  Toast(id: string, text: string, opts?: UiNodeBaseOptions & {
    tone?: UiTone; bg?: number; color?: number; duration?: number; visible?: boolean; width?: number;
  }): UiNodeHandle;
  Sheet(id: string, body: UiNode | UiNode[] | null, opts?: UiOverlayOptions & {
    title?: string; visible?: boolean; width?: number; onDismiss?: (event: UiEvent) => void;
  }): UiNodeHandle;
  Accordion(id: string, items: Array<{ title: string; body?: UiNode | UiNode[]; open?: boolean }>, opts?: {
    gap?: number;
  }): UiContainerHandle;
  BottomNav(id: string, items: Array<{ icon?: string; label?: string }>, opts?: {
    active?: number; activeTone?: UiTone; inactiveColor?: number | null; height?: number;
    bg?: number; border?: number; radius?: number[];
    onChange?: (index: number, item: { icon?: string; label?: string }, event: UiEvent) => void;
  }): UiContainerHandle;
  Sidebar(id: string, items: Array<{ label: string; icon?: string; active?: boolean; badge?: UiNode }>, opts?: {
    width?: number; bg?: number; border?: number; radius?: number[]; iconColor?: number;
    onSelect?: (index: number, item: { label: string; icon?: string; active?: boolean }, event: UiEvent) => void;
  }): UiContainerHandle;
  AppBar(id: string, opts?: {
    title?: string; titleSize?: number; leading?: UiNode; back?: boolean; actions?: UiNode[];
    height?: number; bg?: number; border?: number; radius?: number[]; shadowBlur?: number;
    onBack?: (event: UiEvent) => void;
  }): UiContainerHandle;
  Checkbox(id: string, label?: string, opts?: UiPressableOptions & {
    checked?: boolean; tone?: UiTone; radius?: number; onChange?: (checked: boolean, event: UiEvent) => void;
  }): UiNodeHandle & { checked(): boolean; setChecked(value: boolean): UiNodeHandle };
  Radio(id: string, label?: string, opts?: UiPressableOptions & {
    checked?: boolean; tone?: UiTone; onChange?: (checked: boolean, event: UiEvent) => void;
  }): UiNodeHandle & { checked(): boolean };
  Slider(id: string, opts?: UiSliderOptions): UiSliderHandle;
  RangeSlider(id: string, opts?: UiRangeSliderOptions): UiRangeSliderHandle;
  Progress(id: string, opts?: UiProgressOptions): UiProgressHandle;
  Spinner(id: string, opts?: UiNodeBaseOptions & { tone?: UiTone; size?: number }): UiProgressHandle;
  Select(id: string, options: Array<{ label: string; value?: string }>, opts?: {
    active?: number; placeholder?: string; width?: number; radius?: number; menuWidth?: number;
    bg?: number; border?: number; menuBg?: number;
    onChange?: (index: number, option: { label: string; value?: string }, event: UiEvent) => void;
  }): UiNodeHandle & { setValue(index: number): UiNodeHandle };
  Skeleton(id: string, opts?: UiNodeBaseOptions & {
    width?: UiSizeSpec; height?: number; radius?: number; bg?: number; intensity?: number;
  }): UiNodeHandle;
  /* ── Typography & content ─────────────────────────────────────── */
  Heading(id: string, props?: UiKitBody): UiNodeHandle;
  Section(id: string, body?: UiKitBody, opts?: UiKitCatalogOptions): UiNodeHandle;
  Label(id: string, text?: string | UiKitCatalogOptions, opts?: UiKitCatalogOptions): UiNodeHandle;
  Caption(id: string, text?: string | UiKitCatalogOptions, opts?: UiKitCatalogOptions): UiNodeHandle;
  CodeText(id: string, text?: string | UiKitCatalogOptions, opts?: UiKitCatalogOptions): UiNodeHandle;
  Kbd(id: string, text?: string | UiKitCatalogOptions, opts?: UiKitCatalogOptions): UiNodeHandle;
  Blockquote(id: string, text?: string | UiKitCatalogOptions, opts?: UiKitCatalogOptions): UiNodeHandle;
  Callout(id: string, text?: string | UiKitCatalogOptions, opts?: UiKitCatalogOptions): UiNodeHandle;

  /* ── Layout ───────────────────────────────────────────────────── */
  Page(id: string, body?: UiKitBody, opts?: UiKitCatalogOptions): UiContainerHandle;
  Cluster(id: string, items?: UiNode[] | UiKitCatalogOptions, opts?: UiKitCatalogOptions): UiContainerHandle;
  SplitPane(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  StickyHeader(id: string, body?: UiKitBody, opts?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` token field: removable chips above a text entry. */
  TagInput(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` swatch grid; the ring marks the selected color. */
  ColorPicker(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` mono clock; each segment is a stepper. */
  TimePicker(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` month grid; days report `select`, arrows `click`. */
  DatePicker(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` filtered suggestion list; rows report `select`. */
  Autocomplete(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` field + option list; the chevron toggles the list. */
  Combobox(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` value that becomes its own editor; host owns the mode. */
  InlineEdit(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` structural group: legend, rule, body. */
  Fieldset(id: string, body?: UiKitBody, opts?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` secret field; redacted unless the host reveals it. */
  MaskedInput(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` body + validation panel + submit plate. */
  Form(id: string, body?: UiKitBody, opts?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` two-pane transfer; rows select, seam buttons move. */
  Transfer(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` narrowing columns; the path is the value. */
  Cascader(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` clamped, step-snapped numeric field with a track. */
  StepperField(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` chip filters; chips select, Clear clicks. */
  FilterGroup(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` money input; the symbol is part of the value. */
  CurrencyField(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` phone input; the dial plate is a separate control. */
  PhoneField(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` URL input; the scheme renders as a plate. */
  UrlField(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` one-month grid with a start/end band. */
  DateRangePicker(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` input with an inline save-state LED and retry. */
  AutosaveField(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` multi-value select; the trigger summarizes. */
  MultiSelect(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` icon grid; filtering keeps source-index handles. */
  IconPicker(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` primary action + menu joined by a 1px notch. */
  SplitButton(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` floating action plate; extended shows a label. */
  Fab(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` checkbox with a drawn indeterminate state. */
  TriStateCheckbox(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` inline link; the glyph marks external destinations. */
  Link(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` copy affordance with an in-place confirmation. */
  CopyButton(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` repeated loading placeholders (list/card/media/table). */
  SkeletonGroup(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` two-exit confirmation plate. */
  Popconfirm(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` one-line tone message with optional action. */
  InlineMessage(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` pressable star row; each star is a click handle. */
  RatingInput(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` file rows with mono sizes and optional removal. */
  FileList(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` both-axis centering; `full` fills the viewport. */
  Center(id: string, body?: UiKitBody, opts?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` fill-the-parent box with a minimum height. */
  Cover(id: string, body?: UiKitBody, opts?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` mono log tail with level glyphs. */
  LogViewer(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` shell transcript with a prompt gutter and caret. */
  Terminal(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` indented JSON ledger with depth/row caps. */
  JsonViewer(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` author/time header, body, reaction chips, replies. */
  Comment(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` structural Markdown reader (no HTML). */
  MarkdownView(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` follow-up prompt chips; each reports a click. */
  SuggestionChips(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` source plate with open and dismiss. */
  CitationInspector(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` step ledger with status LEDs and mono durations. */
  AgentTrace(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` spend-vs-limit meter; the bar clamps, the numbers do not. */
  BudgetMeter(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` single-choice model list with context stamps. */
  ModelPicker(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` prompt/completion counts against the context window. */
  TokenUsage(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` approve/reject plate for a risky action. */
  ApprovalCard(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` saved prompts with filtering and source indices. */
  PromptLibrary(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` editable key/value pairs with per-row removal. */
  KeyValueEditor(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` read-only value with a copy affordance. */
  CopyField(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` onboarding step plate with next and skip. */
  Coachmark(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` notification rows with unread marks and clear-all. */
  NotificationCenter(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` grouped settings rows with one trailing control each. */
  SettingsList(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` identity card with stats and actions. */
  ProfileCard(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` offline bar with retry, dismiss and a queued count. */
  OfflineBanner(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` compact sync state with one LED. */
  SyncStatus(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` screen masthead with overline, title and actions. */
  PageHeader(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` table controls: search, filter chips, sort/columns/density. */
  DataGridToolbar(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` one-step-at-a-time flow with Back/Next. */
  Wizard(id: string, body?: UiKitBody, opts?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` mono-numbered anchor list with an active rail. */
  TableOfContents(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` grouped keyboard shortcuts with mono keycaps. */
  HelpPanel(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` failure plate with code, trace and retry. */
  ErrorBoundary(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` value segments; the host owns the selected value. */
  SegmentedField(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` search field plus its empty state and suggestions. */
  EmptySearch(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` column visibility/order list. */
  ColumnPicker(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` transcript of `agent_message` rows, newest kept. */
  ChatThread(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` list of approval cards with namespaced exits. */
  ApprovalQueue(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` per-file +/- counts with a shared bar. */
  DiffStat(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` feedback / regenerate / stop row under an answer. */
  ChatControls(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` table range stamp, page arrows and size options. */
  TableFooter(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` code-block bar: filename, language, lines, copy. */
  CodeHeader(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` bottom action menu with a structural cancel. */
  ActionSheet(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` one-number tile with delta, caption and bar. */
  MetricTile(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` emoji grid; filtering keeps source-index handles. */
  EmojiPicker(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` A-size ladder with mono numbers. */
  FontSizePicker(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` dial-code list; matches code, name or dial. */
  CountryPicker(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` zone list with mono signed offsets. */
  TimezonePicker(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` people plates; initials are derived. */
  AvatarPicker(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` breadcrumb + selectable file rows. */
  FilePicker(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` keyboard-only focus rail around a body. */
  FocusRing(id: string, body?: UiKitBody, opts?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` first-tab-stop link that is quiet until focused. */
  SkipLink(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` code header + mono body + optional line gutter. */
  CodeBlock(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` breadcrumb that collapses its middle. */
  BreadcrumbOverflow(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` removable value chip; click on the pill, dismiss on the close. */
  InputChip(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` button with a remembered pressed state. */
  ToggleButton(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` icon spine with an ink rail on the active row. */
  NavRail(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` tab row underlined only when active. */
  TabStrip(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` one-line mono metadata with truncation. */
  MetaStrip(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` person row: initials, handle, presence LED. */
  AvatarLabel(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` work item with stamps, tags and assignee. */
  KanbanCard(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` lane of namespaced kanban cards with an add plate. */
  KanbanColumn(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` intensity grid scaled to the data's maximum. */
  HeatmapRow(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` several shares of one total, one line each. */
  ProgressSegments(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` unified-diff line with both gutters. */
  DiffLine(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` five-step signal strength. */
  SignalBars(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` minimal line/area chart on the real plot node. */
  Sparkline(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` circular progress ring with its percentage. */
  Gauge(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` minimal histogram on the real plot node. */
  BarRow(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` series key: tone dots or dashed rules. */
  LegendRow(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` grabber + title + close for a sheet. */
  SheetHeader(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` right-aligned dialog action row. */
  DialogFooter(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` template textarea with insertable variable chips. */
  PromptEditor(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` model / context / cost pill strip. */
  ContextBadges(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` tool output plate: status, duration and body. */
  ToolResult(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` numbered plan with per-step status. */
  AgentPlan(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` composer field with an @-mention list. */
  MentionInput(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` attachment row with size, kind and upload progress. */
  ChatAttachment(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` sortable column header with its caret. */
  SortHeader(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` selection bar: count, actions, clear. */
  BulkActionBar(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` checkbox whose whole card is the target. */
  CheckboxCard(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` full-width tone message with action/dismiss. */
  NoticeBar(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` run identity row: id, status, clock, actions. */
  RunHeader(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` team roster with per-member status. */
  AgentTeam(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` independent toggles on one plate. */
  ToggleGroup(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` onboarding tour with the active step expanded. */
  TourSteps(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` palette row with keycap shortcuts. */
  CommandItem(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` shortcut as keycaps plus an action name. */
  KbdCombo(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` slider with a mono playhead, marks and ticks. */
  TimelineScrubber(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` condition rows joined by AND/OR. */
  RuleBuilder(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` source quote with index, domain and score. */
  ClipBadge(id: string, props?: UiKitCatalogOptions): UiContainerHandle;
  /** `kit-r2-ai-desktop` eval row: percent, delta and toned bar. */
  EvalScore(id: string, props?: UiKitCatalogOptions): UiContainerHandle;

  /* ── Data display ─────────────────────────────────────────────── */
  StatRow(id: string, props?: UiKitCatalogOptions): UiNodeHandle;
  Delta(id: string, value?: string | UiKitCatalogOptions, opts?: UiKitCatalogOptions): UiNodeHandle;
  KeyValue(id: string, props?: UiKitCatalogOptions): UiNodeHandle;
  DescriptionList(id: string, props?: UiKitCatalogOptions): UiNodeHandle;
  EmptyState(id: string, text?: string | UiKitCatalogOptions, opts?: UiKitCatalogOptions): UiNodeHandle;
  ErrorState(id: string, text?: string | UiKitCatalogOptions, opts?: UiKitCatalogOptions): UiNodeHandle;
  LoadingState(id: string, text?: string | UiKitCatalogOptions, opts?: UiKitCatalogOptions): UiNodeHandle;
  Presence(id: string, label?: string | UiKitCatalogOptions, opts?: UiKitCatalogOptions): UiNodeHandle;
  Meter(id: string, props?: UiKitCatalogOptions): UiNodeHandle;
  Rating(id: string, props?: UiKitCatalogOptions): UiNodeHandle;
  AvatarGroup(id: string, names?: string[] | UiKitCatalogOptions, opts?: UiKitCatalogOptions): UiNodeHandle;
  Timeline(id: string, items?: UiKitCatalogOptions['items'], opts?: UiKitCatalogOptions): UiContainerHandle;

  /* ── Forms ────────────────────────────────────────────────────── */
  Field(id: string, props?: UiKitCatalogOptions): UiNodeHandle;
  FormActions(id: string, props?: UiKitCatalogOptions): UiNodeHandle;
  SearchField(id: string, props?: UiKitCatalogOptions): UiNodeHandle;
  NumberField(id: string, props?: UiKitCatalogOptions): UiNodeHandle;
  PasswordField(id: string, props?: UiKitCatalogOptions): UiNodeHandle;
  OtpField(id: string, props?: UiKitCatalogOptions): UiNodeHandle;
  CheckboxGroup(id: string, items?: UiKitCatalogOptions['items'], opts?: UiKitCatalogOptions): UiContainerHandle;
  RadioGroup(id: string, items?: UiKitCatalogOptions['items'], opts?: UiKitCatalogOptions): UiContainerHandle;
  SwitchRow(id: string, props?: UiKitCatalogOptions): UiNodeHandle;
  SliderRow(id: string, props?: UiKitCatalogOptions): UiNodeHandle;
  ValidationSummary(id: string, errors?: string[] | UiKitCatalogOptions, opts?: UiKitCatalogOptions): UiNodeHandle;
  FileDrop(id: string, props?: UiKitCatalogOptions): UiNodeHandle;

  /* ── Navigation ───────────────────────────────────────────────── */
  Breadcrumb(id: string, items?: UiKitCatalogOptions['items'], opts?: UiKitCatalogOptions): UiNodeHandle;
  Pagination(id: string, props?: UiKitCatalogOptions): UiNodeHandle;
  Steps(id: string, items?: UiKitCatalogOptions['items'], opts?: UiKitCatalogOptions): UiContainerHandle;
  Toolbar(id: string, items?: UiKitCatalogOptions['items'], opts?: UiKitCatalogOptions): UiNodeHandle;
  Menu(id: string, items?: UiKitCatalogOptions['items'], opts?: UiKitCatalogOptions): UiContainerHandle;
  Tree(id: string, items?: UiKitCatalogOptions['items'], opts?: UiKitCatalogOptions): UiContainerHandle;
  Footer(id: string, links?: string[] | UiKitCatalogOptions, opts?: UiKitCatalogOptions): UiNodeHandle;

  /* ── Overlays ─────────────────────────────────────────────────── */
  ConfirmDialog(id: string, body?: UiKitBody, opts?: UiKitCatalogOptions): UiNodeHandle;
  Drawer(id: string, body?: UiKitBody, opts?: UiKitCatalogOptions): UiNodeHandle;
  Popover(id: string, body?: UiKitBody, opts?: UiKitCatalogOptions): UiNodeHandle;
  Tooltip(id: string, text?: string | UiKitCatalogOptions, opts?: UiKitCatalogOptions): UiNodeHandle;
  Banner(id: string, text?: string | UiKitCatalogOptions, opts?: UiKitCatalogOptions): UiNodeHandle;
  CommandPalette(id: string, props?: UiKitCatalogOptions): UiNodeHandle;
  ContextMenu(id: string, items?: UiKitCatalogOptions['items'], opts?: UiKitCatalogOptions): UiNodeHandle;

  /* ── Feedback & status ────────────────────────────────────────── */
  Alert(id: string, text?: string | UiKitCatalogOptions, opts?: UiKitCatalogOptions): UiNodeHandle;
  StatusBar(id: string, label?: string | UiKitCatalogOptions, opts?: UiKitCatalogOptions): UiNodeHandle;
  ProgressLine(id: string, label?: string | UiKitCatalogOptions, opts?: UiKitCatalogOptions): UiNodeHandle;
  ToastStack(id: string, items?: UiKitCatalogOptions['items'], opts?: UiKitCatalogOptions): UiContainerHandle;
  Checklist(id: string, items?: UiKitCatalogOptions['items'], opts?: UiKitCatalogOptions): UiContainerHandle;
  NotificationBell(id: string, props?: UiKitCatalogOptions): UiNodeHandle;
  ConnectionState(id: string, label?: string | UiKitCatalogOptions, opts?: UiKitCatalogOptions): UiNodeHandle;

  /* ── Assistant / agent ────────────────────────────────────────── */
  AgentMessage(id: string, text?: string | UiKitCatalogOptions, opts?: UiKitCatalogOptions): UiNodeHandle;
  ToolCall(id: string, props?: UiKitCatalogOptions): UiNodeHandle;
  Reasoning(id: string, steps?: string[] | UiKitCatalogOptions, opts?: UiKitCatalogOptions): UiNodeHandle;
  Composer(id: string, props?: UiKitCatalogOptions): UiNodeHandle;
  Citation(id: string, props?: UiKitCatalogOptions): UiNodeHandle;
  DiffBlock(id: string, lines?: UiKitCatalogOptions['lines'], opts?: UiKitCatalogOptions): UiNodeHandle;
  AgentStatus(id: string, label?: string | UiKitCatalogOptions, opts?: UiKitCatalogOptions): UiNodeHandle;
  Artifact(id: string, props?: UiKitCatalogOptions): UiNodeHandle;

  breakpoint(width: number): 'mobile' | 'tablet' | 'desktop';
  AdaptiveShell(id: string, opts?: UiNodeBaseOptions & {
    width?: number; mode?: 'mobile' | 'tablet' | 'desktop'; title?: string;
    body?: UiNode | UiNode[]; appBar?: UiNode; bottomNav?: UiNode; sidebar?: UiNode; rail?: UiNode;
    nav?: Array<{ label: string; icon?: string; active?: boolean }>;
    tabs?: Array<{ icon?: string; active?: boolean }>;
    actions?: UiNode[]; back?: boolean; onBack?: (event: UiEvent) => void;
    sidebarWidth?: number;
  }): UiContainerHandle;
}

export interface SofuuUi {
  isAttached(): boolean;
  /** Theme of the active scene ("light" | "dark"); component kits use it to pick readable colors. */
  theme(): UiThemeMode;
  app(title?: string, opts?: { theme?: UiThemeMode; padding?: number; gap?: number }): UiAppBuilder;
  surface(id?: string, opts?: { title?: string; theme?: UiThemeMode }): UiView;

  row(children: UiNode[], opts?: UiContainerOptions): UiContainerHandle;
  row(id: string, children: UiNode[], opts?: UiContainerOptions): UiContainerHandle;
  col(children: UiNode[], opts?: UiContainerOptions): UiContainerHandle;
  col(id: string, children: UiNode[], opts?: UiContainerOptions): UiContainerHandle;
  grid(children: UiNode[], opts?: UiContainerOptions): UiContainerHandle;
  grid(id: string, children: UiNode[], opts?: UiContainerOptions): UiContainerHandle;

  tabs(items: Array<{ label: string; child: UiNode }>, opts?: UiTabsOptions): UiTabsHandle;
  tabs(id: string, items: Array<{ label: string; child: UiNode }>, opts?: UiTabsOptions): UiTabsHandle;

  text(content: string, opts?: UiTextOptions): UiTextHandle;
  text(id: string, content: string, opts?: UiTextOptions): UiTextHandle;
  title(content: string, opts?: UiTextOptions): UiTextHandle;

  rule(opts?: UiRuleOptions): UiNodeHandle;
  rule(id?: string, opts?: UiRuleOptions): UiNodeHandle;
  spacer(opts?: UiNodeBaseOptions): UiNodeHandle;
  spacer(id?: string, opts?: UiNodeBaseOptions): UiNodeHandle;
  themeToggle(opts?: UiThemeToggleOptions): UiNodeHandle;
  themeToggle(id?: string, opts?: UiThemeToggleOptions): UiNodeHandle;

  segmented(options: string[], opts?: UiSegmentedOptions): UiSegmentedHandle;
  segmented(options: string[], active?: number, opts?: UiSegmentedOptions): UiSegmentedHandle;
  segmented(
    id: string,
    options: string[],
    active?: number,
    opts?: UiSegmentedOptions,
  ): UiSegmentedHandle;

  button(label: string, opts?: UiButtonOptions): UiButtonHandle;
  button(id: string, label: string, opts?: UiButtonOptions): UiButtonHandle;

  switch(checked?: boolean, opts?: UiSwitchOptions): UiSwitchHandle;
  switch(checked: boolean, label?: string | null, opts?: UiSwitchOptions): UiSwitchHandle;
  switch(
    id: string,
    checked?: boolean,
    label?: string | null,
    opts?: UiSwitchOptions,
  ): UiSwitchHandle;

  input(placeholder?: string, opts?: UiInputOptions): UiInputHandle;
  input(id: string, placeholder?: string, opts?: UiInputOptions): UiInputHandle;

  richText(spans: Array<string | UiTextSpan>, opts?: UiRichTextOptions): UiRichTextHandle;
  richText(id: string, spans: Array<string | UiTextSpan>, opts?: UiRichTextOptions): UiRichTextHandle;

  icon(name: string, opts?: UiIconOptions): UiIconHandle;
  icon(id: string, name: string, opts?: UiIconOptions): UiIconHandle;

  image(src: string, opts?: UiImageOptions): UiImageHandle;
  image(id: string, src: string, opts?: UiImageOptions): UiImageHandle;

  stack(children: UiNode[], opts?: UiStackOptions): UiStackHandle;
  stack(id: string, children: UiNode[], opts?: UiStackOptions): UiStackHandle;

  safeArea(child: UiNode | null, opts?: UiSafeAreaOptions): UiNodeHandle;
  safeArea(id: string, child: UiNode | null, opts?: UiSafeAreaOptions): UiNodeHandle;

  overlay(child: UiNode | null, opts?: UiOverlayOptions): UiNodeHandle;
  overlay(id: string, child: UiNode | null, opts?: UiOverlayOptions): UiNodeHandle;

  navStack(routes: UiNavRoute[], opts?: UiNavStackOptions): UiNavStackHandle;
  navStack(id: string, routes: UiNavRoute[], opts?: UiNavStackOptions): UiNavStackHandle;

  listView(items: UiListItem[], opts?: UiListViewOptions): UiListViewHandle;
  listView(id: string, items: UiListItem[], opts?: UiListViewOptions): UiListViewHandle;

  textArea(placeholder?: string, opts?: UiTextAreaOptions): UiTextAreaHandle;
  textArea(id: string, placeholder?: string, opts?: UiTextAreaOptions): UiTextAreaHandle;

  slider(opts?: UiSliderOptions): UiSliderHandle;
  slider(id: string, opts?: UiSliderOptions): UiSliderHandle;

  rangeSlider(opts?: UiRangeSliderOptions): UiRangeSliderHandle;
  rangeSlider(id: string, opts?: UiRangeSliderOptions): UiRangeSliderHandle;

  progress(opts?: UiProgressOptions): UiProgressHandle;
  progress(id: string, opts?: UiProgressOptions): UiProgressHandle;

  pressable(child: UiNode | null, opts?: UiPressableOptions): UiNodeHandle;
  pressable(id: string, child: UiNode | null, opts?: UiPressableOptions): UiNodeHandle;

  draggable(child: UiNode | null, opts?: UiDraggableOptions): UiDraggableHandle;
  draggable(id: string, child: UiNode | null, opts?: UiDraggableOptions): UiDraggableHandle;

  stat(label: string, value: number, opts?: UiStatOptions): UiStatHandle;
  stat(id: string, label: string, value: number, opts?: UiStatOptions): UiStatHandle;

  pane(id: string, opts?: UiPlotPaneInput): UiPlotPane;

  plot(opts?: UiPlotOptions): UiPlotHandle;
  plot(id: string, opts?: UiPlotOptions): UiPlotHandle;

  table(opts?: UiTableOptions): UiTableHandle;
  table(id: string, opts?: UiTableOptions): UiTableHandle;

  feed(opts?: UiFeedOptions): UiFeedHandle;
  feed(id: string, opts?: UiFeedOptions): UiFeedHandle;

  graph(opts?: UiGraphOptions): UiGraphHandle;
  graph(id: string, opts?: UiGraphOptions): UiGraphHandle;

  code(content: string, opts?: UiCodeOptions): UiCodeHandle;
  code(id: string, content: string, opts?: UiCodeOptions): UiCodeHandle;

  /** Dependency-free observable cell (`get` / `set` / `update` / `subscribe`). */
  signal<T>(initial: T): UiSignal<T>;
  /** Derived cell, recomputed when any dependency changes. */
  computed<T>(compute: () => T, deps?: Array<UiSignal<unknown>>): UiSignal<T>;
  /** Run now and on every dependency change; the returned function disposes. */
  effect(run: () => void | (() => void), deps?: Array<UiSignal<unknown>>): () => void;

  enableAuto(enabled: boolean): void;
  onPrompt(handler: ((prompt: string, composer: UiAutoComposer) => void) | null): void;
  autoComposer(opts?: {
    title?: string;
    theme?: UiThemeMode;
    agentName?: string;
    profile?: string;
  }): UiAutoComposer;
}

export interface UiAutoComposer {
  readonly view: UiView;
  buildScene(): UiScene;
  mount(): UiAutoComposer;
  ingestEvent(event: Record<string, unknown>): void;
  updateTriggers(stats: Array<Record<string, unknown>>): void;
  updateStateRows(rows: UiTableRow[]): void;
  clearApproval(id: string): void;
}

/** What the running binary was compiled with — the probe-free half of the manifest. */
export interface SofuuBuild {
  /** Features this build carries (e.g. `simd`, `qtsq`, `metal`). */
  features: string[];
  /** Features this build dropped. */
  missing: string[];
  /** Features the target platform cannot provide at all (e.g. `metal` off Apple). */
  platform_absent: string[];
  /** Source revision stamped by build.rs, e.g. `8d899ef69-dirty`. */
  revision: string;
}

/* ================================================================== 
 * sofuu.sandbox — in-process deterministic execution (SANDBOX_UPGRADE_PLAN)
 * ================================================================== */

/**
 * Machine-readable sandbox failure codes carried on a failed result (`code`)
 * and on the Error thrown by `eval` / `throwOnError: true`.
 *   E_TIMEOUT  the wall-clock budget ran out (also `SandboxTimeoutError`)
 *   E_FUEL     the instruction meter ran out
 *   E_OOM      the memory ceiling was hit
 *   E_STACK    the call stack ceiling was hit
 *   E_SYNTAX   the source did not parse (after the TypeScript retry)
 *   E_GLOBALS  the `globals` payload could not be injected
 *   E_BUSY     a stateful session still has a run parked on an async bridge
 *   E_BRIDGE   a run parked on a host bridge that can never be resumed here
 *   E_SANDBOX_CLOSED  the session was closed
 *   E_SANDBOX  any other sandbox failure
 */
export type SandboxErrorCode =
  | 'E_TIMEOUT'
  | 'E_FUEL'
  | 'E_OOM'
  | 'E_STACK'
  | 'E_SYNTAX'
  | 'E_GLOBALS'
  | 'E_BUSY'
  | 'E_BRIDGE'
  | 'E_SANDBOX_CLOSED'
  | 'E_SANDBOX';

/** Where captured `console.*` output goes. */
export type SandboxConsoleMode = 'capture' | 'inherit' | 'ignore';

/** Presets from the plan table; explicit options always override them. */
export type SandboxPreset = 'strict' | 'standard' | 'compute' | 'worker';

/** TypeScript ingestion: 'auto' parses as JS first and retries stripped. */
export type SandboxTsMode = 'auto' | 'always' | 'never' | true | false;

/** Console levels passed to a custom `console` callback. */
export type SandboxConsoleLevel = 'log' | 'info' | 'warn' | 'error' | 'debug';

export interface SandboxOptions {
  /** strict | standard | compute | worker — see docs/SANDBOX.md. */
  preset?: SandboxPreset;
  /**
   * Instruction budget. Default 5,000,000. `'unlimited'`, `0` or `null`
   * disables the meter entirely. There is no upper clamp.
   */
  fuel?: number | 'unlimited' | null;
  /**
   * Wall-clock budget in ms. Default 2000. `0` or `null` disables the
   * deadline. There is no upper clamp.
   */
  timeoutMs?: number | null;
  /** Memory ceiling in MB. Default 64. No upper clamp. */
  maxMemoryMB?: number;
  /** Call-stack ceiling in KB. Default 512. No upper clamp. */
  maxStackKB?: number;
  /**
   * Console routing. Default 'capture' (into `result.logs`). A function
   * receives (level, ...stringifiedArgs) and runs on the host.
   */
  console?: SandboxConsoleMode | ((level: SandboxConsoleLevel, ...args: string[]) => void);
  /** 0.2 alias: false is the same as console: 'ignore'. */
  captureConsole?: boolean;
  /** Max captured log lines. Default 512; 0 = unbounded (8 MB byte cap). */
  maxLogs?: number;
  /** Freeze Object/Array/Function/... and their prototypes at realm creation. */
  freezePrototypes?: boolean;
  /** TypeScript ingestion. Default 'auto'. */
  ts?: SandboxTsMode;
  /** Transpile JSX to `h()` calls and install `h`/`Fragment` in the realm. */
  jsx?: boolean;
  /** Pump the returned promise before returning. Default true. */
  allowAsync?: boolean;
  /** Throw (or reject) instead of returning a failed result object. */
  throwOnError?: boolean;
  /**
   * Values installed as globals in the realm. A top-level *function* is a
   * callable host bridge: it runs on the host, its arguments and result cross
   * the boundary as JSON, and a promise-returning function is awaited.
   */
  globals?: { [name: string]: unknown };
}

export interface SandboxResult<T = unknown> {
  success: boolean;
  /** JSON round-trip of the value the script produced (undefined when none). */
  result?: T;
  error?: string;
  /** 'timeout' | 'fuel' | 'oom' | 'stack' | 'syntax' | 'runtime' | ... */
  errorType?: string;
  code?: SandboxErrorCode;
  interrupted: boolean;
  fuelUsed: number;
  elapsedMs: number;
  logs: string[];
}

/**
 * A stateful sandbox realm. Declarations persist across `run` calls, except
 * that code using top-level `await` executes inside an async wrapper (see
 * docs/SANDBOX.md) and therefore returns a value only via `return`.
 */
export interface SandboxSession {
  /**
   * A result object normally; a Promise only when the run parked on a
   * promise-returning host bridge. `await` handles both shapes.
   */
  run<T = unknown>(code: string, options?: SandboxOptions): SandboxResult<T> | Promise<SandboxResult<T>>;
  /** The value itself (or a Promise of it); throws on failure. */
  eval<T = unknown>(code: string, options?: SandboxOptions): T | Promise<T>;
  /** Close the realm. A parked run defers teardown to its completion. */
  close(): void;
}

export interface SofuuSandbox {
  /** One-shot realm: create, run, destroy. */
  run<T = unknown>(code: string, options?: SandboxOptions): SandboxResult<T> | Promise<SandboxResult<T>>;
  /** One-shot realm returning the value itself; throws on failure. */
  eval<T = unknown>(code: string, options?: SandboxOptions): T | Promise<T>;
  /** Stateful realm for multi-step work. */
  create(options?: SandboxOptions): SandboxSession;
}

export interface ScouterThreat {
  kind: string;
  source: string;
  score_impact: number;
  detail: string;
}

export interface ContextHealthReport {
  score: number;
  grade: string;
  max_entropy: number;
  zipf_dev: number;
  efficiency_ratio: number;
  threats: ScouterThreat[];
}

export interface BrainHealthReport {
  score: number;
  grade: string;
  cluster_variance: number;
  contradiction_count: number;
  gravity_traps: number;
  threats: ScouterThreat[];
}

export interface ScouterStatus {
  contextScore: number;
  brainScore: number;
  totalAlerts: number;
  recentThreats: ScouterThreat[];
}

export interface SofuuScouter {
  contextHealth(messages: Array<{ role: string; content: string }>, lastToolOutput?: string | null, totalTokens?: number): string;
  brainHealth(items: Array<{ text: string; vector: number[]; hits?: number; age?: number }>): string;
  status(): string;
  sanitizeAnsi(text: string): string;
}

/* ================================================================== 
 * The SDK factories
 * ================================================================== */

/** Shape of the five define* factories plus useOpenAPI. */
export interface SofuuSdk {
  defineTool<TSchema extends ZodTypeAny, TOutput = unknown>(spec: ToolSpec<TSchema, TOutput>): Tool<TSchema, TOutput>;
  defineProvider<TSpec extends ProviderSpec>(spec: TSpec): TSpec & Provider;
  defineStorage<TSpec extends StorageSpec>(spec: TSpec): TSpec & Storage;
  defineVectorStore<TSpec extends VectorStoreSpec>(spec: TSpec): TSpec & VectorStore;
  defineService<TSpec extends ServiceSpec>(spec: TSpec): Service;
  /**
   * Auto-bridges an OpenAPI 3.x document into 5-Shield tools. Reached as
   * sofuu.plugins.useOpenAPI (it is not a global), and re-exported here so
   * plugin files can import it.
   */
  useOpenAPI(spec: string | Record<string, unknown>, options?: OpenAPIOptions): Promise<Array<Tool>>;
}

/* ================================================================== 
 * Module exports (what 'import { ... } from sofuu' binds)
 * ================================================================== */

/** Action-plugin factory. */
export declare const defineTool: SofuuSdk['defineTool'];
/** Inference-adapter factory. */
export declare const defineProvider: SofuuSdk['defineProvider'];
/** Storage-adapter factory. */
export declare const defineStorage: SofuuSdk['defineStorage'];
/** Vector-store factory. */
export declare const defineVectorStore: SofuuSdk['defineVectorStore'];
/** Lifecycle-service factory. */
export declare const defineService: SofuuSdk['defineService'];
/** OpenAPI bridge (sofuu.plugins.useOpenAPI). */
export declare const useOpenAPI: SofuuSdk['useOpenAPI'];

/* ================================================================== 
 * Globals the runtime installs
 * ================================================================== */

declare global {
  /** The runtime namespace. */
  const sofuu: SofuuRuntime;
  /** The micro-Zod builders registered by src/js/plugins.js. */
  const z: MicroZod;
  /** Type side of the global z, so global-only files can still write z.infer. */
  namespace z {
    type infer<T extends ZodTypeAny> = Infer<T>;
  }
  /** Global aliases installed by plugins.js (usable without an import). */
  const defineTool: SofuuSdk['defineTool'];
  const defineProvider: SofuuSdk['defineProvider'];
  const defineStorage: SofuuSdk['defineStorage'];
  const defineVectorStore: SofuuSdk['defineVectorStore'];
  const defineService: SofuuSdk['defineService'];
}


