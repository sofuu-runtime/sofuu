package com.sofuu.engine

import com.sofuu.render.SofuuUiNative

// Intentional v2 app-surface differences from bindings/android/…/SofuuBridge.kt
// (kept in sync by scripts/check_mobile_sdk_sync.sh):
//   * embeddings are stateless companion calls over sofuu_embed_* (no runtime
//     argument); the canonical class methods pass rtPtr explicitly.
//   * callStream(method, args, listener) installs a process-global listener and
//     returns the cancel id (Long); canonical takes a per-call listener that
//     returns Boolean and exposes cancel(id) separately.
//   * evalNb / nativeRtEvalNb exist only here (one-tick non-blocking eval for
//     the chat pump). callResult/sha256/verifyJWT match the canonical helpers.

/// S2 (mirrored from bindings/android/…/SofuuBridge.kt): strongly typed
/// execution ceilings for `"strict": true`.
data class ExecutionBudget(
    val heapLimitMb: Int,
    val maxWallMs: Int,
    val fetchTimeoutMs: Int,
    val maxReqBodyMb: Int,
) {
    init {
        require(heapLimitMb > 0) { "heapLimitMb must be > 0" }
        require(maxWallMs > 0) { "maxWallMs must be > 0" }
        require(fetchTimeoutMs > 0) { "fetchTimeoutMs must be > 0" }
        require(maxReqBodyMb > 0) { "maxReqBodyMb must be > 0" }
    }
}

/// S2 (mirrored from bindings/android/…/SofuuBridge.kt): strongly typed
/// strict runtime contract matching C ABI `"strict": true`.
data class StrictConfig(
    val configRoot: String,
    val budget: ExecutionBudget,
    val policyJson: String,
    val brainPath: String? = null,
    val brainDim: Int? = null,
    val brainSpace: String? = null,
    val apiKeys: Map<String, String> = emptyMap(),
    val embedded: Boolean = true,
) {
    fun toJson(): String {
        val obj = org.json.JSONObject()
        obj.put("strict", true)
        obj.put("embedded", embedded)
        obj.put("config_root", configRoot)
        obj.put("heapLimitMb", budget.heapLimitMb)
        obj.put("maxWallMs", budget.maxWallMs)
        obj.put("fetchTimeoutMs", budget.fetchTimeoutMs)
        obj.put("maxReqBodyMb", budget.maxReqBodyMb)
        obj.put("policy", org.json.JSONObject(policyJson))
        if (brainPath != null) obj.put("brain_path", brainPath)
        if (brainDim != null || brainSpace != null) {
            val b = org.json.JSONObject()
            if (brainDim != null) b.put("dim", brainDim)
            if (brainSpace != null) b.put("space", brainSpace)
            obj.put("brain", b)
        }
        if (apiKeys.isNotEmpty()) obj.put("api_keys", org.json.JSONObject(apiKeys))
        return obj.toString()
    }
}

/// S2 (mirrored from bindings/android/…/SofuuBridge.kt): a dedicated
/// single-thread executor confining a SofuuBridge to one OS thread.
class SofuuSingleThreadExecutor private constructor(
    factory: () -> SofuuBridge,
) : AutoCloseable {
    constructor(configJson: String? = null) : this({ SofuuBridge.create(configJson) })
    constructor(strictConfig: StrictConfig) : this({ SofuuBridge.openStrict(strictConfig) })

    private val executor = java.util.concurrent.Executors.newSingleThreadExecutor { r ->
        Thread(r, "sofuu-runtime").apply { isDaemon = true }
    }
    private val bridge: SofuuBridge = submitRaw(factory)

    fun <T> submit(block: (SofuuBridge) -> T): T = submitRaw { block(bridge) }

    fun eval(source: String): String? = submit { it.eval(source) }

    fun call(method: String, argsJson: String? = null): String? = submit { it.call(method, argsJson) }

    override fun close() {
        try {
            submitRaw { bridge.close() }
        } finally {
            executor.shutdown()
        }
    }

    private fun <T> submitRaw(task: java.util.concurrent.Callable<T>): T {
        return try {
            executor.submit(task).get()
        } catch (e: java.util.concurrent.ExecutionException) {
            throw (e.cause ?: e)
        }
    }
}

/**
 * Kotlin/JNI wrapper around the libsofuu C ABI (v2).
 *
 * One SofuuRuntime per thread; create and use it ONLY on the thread that
 * will drive it (the engine worker). The app funnels every call through
 * [SofuuEngine], which owns that thread — this class is intentionally
 * thin: raw calls, no state.
 *
 * Ported from bindings/android/sofuu/…/SofuuBridge.kt (the public AAR
 * wrapper), extended for the chat app's needs: HOME pinning, streaming
 * with a host listener, and cancel.
 */
class SofuuBridge private constructor(rtPtr: Long) : AutoCloseable {

    /// Flipped to 0 by close(); every native entry point treats 0 as "gone".
    @Volatile
    private var rtPtr: Long = rtPtr

    /// true once close() has run.
    val isClosed: Boolean
        get() = rtPtr == 0L

    /** The ABI version this library implements. */
    val abiVersion: Int
        get() = nativeAbiVersion()

    /**
     * Raw `SofuuRuntime *` for the embedded UI session bridge
     * (`SofuuUiNative.nativeAttachRuntime`). Engine thread only — the UI
     * session remembers which context it is attached to.
     */
    internal fun handle(): Long = rtPtr

    /** Evaluate arbitrary JS — the eval escape hatch. Returns the
     *  JSON-stringified completion value, or null on failure.
     *  DRAINS the loop: an eval that starts async work holds the runtime
     *  thread until everything settles. Only for bounded one-shot calls. */
    fun eval(source: String): String? = nativeRtEval(rtPtr, source)

    /** Non-blocking eval: identical JS semantics, but the loop ticks ONCE
     *  (UV_RUN_NOWAIT) instead of draining until idle. Use for anything
     *  that may run while an async feature (a chat turn) is in flight —
     *  a turn progresses across repeated ticks, and this call never
     *  waits for it. */
    fun evalNb(source: String): String? = nativeRtEvalNb(rtPtr, source)

    /** Call a funnel method (e.g. "ai.complete", "agent.run").
     *  Returns the JSON envelope, or null on failure. */
    fun call(method: String, argsJson: String? = null): String? =
        nativeRtCall(rtPtr, method, argsJson)

    /** Call a funnel method and return only its `result` value as JSON text.
     *  `call` keeps the raw envelope for when error details matter. */
    fun callResult(method: String, argsJson: String? = null): String? =
        funnelResult(method, validatedArgs(argsJson))

    // MARK: - M4.7 typed inspection APIs (session / memory / model / tool)

    data class UsageEnvelope(
        val promptTokens: Int = 0,
        val completionTokens: Int = 0,
        val totalTokens: Int = 0,
        val costUsd: Double = 0.0,
        val model: String = "",
        val provider: String = "",
        val llmCalls: Int = 0,
        val toolCalls: Int = 0,
    )
    data class SessionTurnInspection(
        val id: String = "",
        val index: Int = 0,
        val status: String = "",
        val promptChars: Int = 0,
        val answerChars: Int = 0,
        val toolPairs: Int = 0,
        val usage: UsageEnvelope? = null,
    )
    data class SessionInspection(
        val ok: Boolean = true,
        val id: String = "",
        val title: String = "",
        val model: String = "",
        val provider: String = "",
        val kind: String = "",
        val status: String = "",
        val turns: List<SessionTurnInspection> = emptyList(),
        val usage: UsageEnvelope? = null,
    )
    data class SessionSummary(
        val id: String,
        val title: String = "",
        val updated: String = "",
        val turns: Int = 0,
    )
    data class MemoryInspection(
        val ok: Boolean = true,
        val available: Boolean = false,
        val count: Int = 0,
        val backend: String = "",
        val brainPath: String = "",
    )
    data class ModelInspection(
        val ok: Boolean = true,
        val model: String,
        val baseUrl: String = "",
        val contextWindow: Double? = null,
        val maxOutput: Double? = null,
    )
    private fun parseUsage(o: org.json.JSONObject): UsageEnvelope = UsageEnvelope(
        promptTokens = o.optInt("promptTokens", 0),
        completionTokens = o.optInt("completionTokens", 0),
        totalTokens = o.optInt("totalTokens", 0),
        costUsd = o.optDouble("costUsd", 0.0),
        model = o.optString("model", ""),
        provider = o.optString("provider", ""),
        llmCalls = o.optInt("llmCalls", 0),
        toolCalls = o.optInt("toolCalls", 0),
    )
    private fun parseUsage(raw: String?): UsageEnvelope? {
        if (raw.isNullOrEmpty()) return null
        return try { parseUsage(org.json.JSONObject(raw)) } catch (e: Throwable) { null }
    }
    fun canonicalUsage(usageJson: String): UsageEnvelope? =
        parseUsage(callResult("agent.canonicalUsage", usageJson))
    fun inspectSession(id: String? = null, project: String = "."): SessionInspection? {
        val args = org.json.JSONObject().put("project", project)
        if (!id.isNullOrEmpty()) args.put("id", id)
        val raw = callResult("agent.inspectSession", args.toString()) ?: return null
        val o = org.json.JSONObject(raw)
        val turns = ArrayList<SessionTurnInspection>()
        val arr = o.optJSONArray("turns")
        if (arr != null) {
            for (i in 0 until arr.length()) {
                val t = arr.optJSONObject(i) ?: continue
                turns.add(SessionTurnInspection(
                    id = t.optString("id", ""), index = t.optInt("index", i),
                    status = t.optString("status", ""),
                    promptChars = t.optInt("promptChars", 0),
                    answerChars = t.optInt("answerChars", 0),
                    toolPairs = t.optInt("toolPairs", 0),
                    usage = t.optJSONObject("usage")?.let { parseUsage(it) },
                ))
            }
        }
        return SessionInspection(
            ok = o.optBoolean("ok", true),
            id = o.optString("id", ""), title = o.optString("title", ""),
            model = o.optString("model", ""), provider = o.optString("provider", ""),
            kind = o.optString("kind", ""), status = o.optString("status", ""),
            turns = turns,
            usage = o.optJSONObject("usage")?.let { parseUsage(it) },
        )
    }
    fun inspectSessions(project: String = "."): List<SessionSummary> {
        val raw = callResult("agent.inspectSession",
            org.json.JSONObject().put("project", project).toString()) ?: return emptyList()
        val arr = org.json.JSONObject(raw).optJSONArray("sessions") ?: return emptyList()
        val out = ArrayList<SessionSummary>(arr.length())
        for (i in 0 until arr.length()) {
            val s = arr.optJSONObject(i) ?: continue
            out.add(SessionSummary(
                id = s.optString("id", ""), title = s.optString("title", ""),
                updated = s.optString("updated", ""), turns = s.optInt("turns", 0),
            ))
        }
        return out
    }
    fun inspectMemory(brainPath: String? = null): MemoryInspection? {
        val args = org.json.JSONObject()
        if (!brainPath.isNullOrEmpty()) args.put("brainPath", brainPath)
        val raw = callResult("agent.inspectMemory", args.toString()) ?: return null
        val o = org.json.JSONObject(raw)
        return MemoryInspection(
            ok = o.optBoolean("ok", true),
            available = o.optBoolean("available", false),
            count = o.optInt("count", 0),
            backend = o.optString("backend", ""),
            brainPath = o.optString("brainPath", ""),
        )
    }
    fun inspectModel(model: String, baseUrl: String? = null): ModelInspection? {
        val args = org.json.JSONObject().put("model", model)
        if (!baseUrl.isNullOrEmpty()) args.put("baseUrl", baseUrl)
        val raw = callResult("agent.inspectModel", args.toString()) ?: return null
        val o = org.json.JSONObject(raw)
        return ModelInspection(
            ok = o.optBoolean("ok", true),
            model = o.optString("model", model),
            baseUrl = o.optString("baseUrl", ""),
            contextWindow = if (o.isNull("contextWindow")) null else o.optDouble("contextWindow"),
            maxOutput = if (o.isNull("maxOutput")) null else o.optDouble("maxOutput"),
        )
    }
    fun inspectTool(name: String): String? =
        callResult("agent.inspectTool", org.json.JSONObject().put("name", name).toString())
    fun inspectTools(): String? = callResult("agent.inspectTool", "{}")

    /** Lowercase SHA-256 hex digest through `sofuu.crypto`. */
    fun sha256(text: String): String? =
        callResult("crypto.sha256", "[${org.json.JSONObject.quote(text)}]")

    /** Unpadded base64url encoding through `sofuu.crypto`. */
    fun base64urlEncode(text: String): String? =
        callResult("crypto.base64urlEncode", "[${org.json.JSONObject.quote(text)}]")

    /** Decode unpadded base64url to a UTF-8 string through `sofuu.crypto`. */
    fun base64urlDecode(text: String): String? =
        callResult("crypto.base64urlDecode", "[${org.json.JSONObject.quote(text)}]")

    /** Verify an RS256 JWT against a JWKS object and optional claims options.
     *  Returns `{"ok":true,"payload":{...},"kid":...}` on success or a
     *  structured error object. Synchronous: the host fetches the JWKS. */
    fun verifyJWT(token: String, jwksJson: String, optionsJson: String? = null): String? {
        val options = if (optionsJson.isNullOrBlank()) "{}" else optionsJson
        val args = "[${org.json.JSONObject.quote(token)}, $jwksJson, $options]"
        return callResult("crypto.verifyJWT", args)
    }

    private fun funnelResult(method: String, argsJson: String): String? {
        val envelope = nativeRtCall(rtPtr, method, argsJson) ?: return null
        return try {
            val obj = org.json.JSONObject(envelope)
            if (!obj.optBoolean("ok", false)) return null
            val value = obj.opt("result")
            if (value == null || value === org.json.JSONObject.NULL) null
            else value.toString()
        } catch (_: org.json.JSONException) {
            null
        }
    }

    /** JSON text the ABI accepts (object or array), or "{}" for null/blank. */
    private fun validatedArgs(argsJson: String?): String {
        if (argsJson.isNullOrBlank()) return "{}"
        return try {
            when (org.json.JSONTokener(argsJson).nextValue()) {
                is org.json.JSONObject, is org.json.JSONArray -> argsJson
                else -> throw IllegalArgumentException(
                    "argsJson must be a JSON object or array, got: $argsJson")
            }
        } catch (e: org.json.JSONException) {
            throw IllegalArgumentException("argsJson is not valid JSON: $argsJson", e)
        }
    }

    /**
     * Run a streamable funnel call (agent.run / ai.stream).
     *
     * The ABI hands events to a single process-global listener rather than
     * a per-call one, so [listener] is installed here rather than ignored.
     * The C side used to drop it on the floor, which made the promise below
     * untrue and the call silently returned 0 (no listener installed).
     *
     * Returns the cancel id; 0 means the dispatch failed.
     */
    fun callStream(method: String, argsJson: String?, listener: StreamListener): Long {
        nativeSetStreamListener(listener)
        return nativeRtCallStream(rtPtr, method, argsJson)
    }

    /** Cancel a streaming call by its id. */
    fun cancel(cancelId: Long): Boolean = nativeRtCancel(rtPtr, cancelId)

    /** Space manifest JSON (default space, model ids, dims, hashes). */
    fun embedInfo(): String? = nativeEmbedInfo()

    /** Transcribe base64 audio via the configured provider. Returns the
     *  JSON envelope (read `ok` / `result` / `error`). Engine thread only. */
    fun voiceTranscribe(audioBase64: String, optsJson: String? = null): String? =
        nativeVoiceTranscribe(rtPtr, audioBase64, optsJson)

/** Synthesize speech. Resolves {audio, format}; over JSON transport the
         *  audio bytes travel as an indexed-byte object the host reassembles.
         *  Engine thread only. */
    fun voiceSpeak(text: String, optsJson: String? = null): String? =
            nativeVoiceSpeak(rtPtr, text, optsJson)

    // ── Host tools ───────────────────────────────────────────────

    /**
     * Expose a native capability to the agent as a tool.
     *
     * [parametersJson] is the JSON Schema the model sees, so an accurate
     * one is the difference between the model using the tool correctly and
     * guessing. It must be a JSON **object** — the runtime rejects
     * anything else as an argument error rather than surfacing it later as
     * a confusing model failure.
     *
     * Engine thread only, and only while this bridge is alive. Re-using a
     * name replaces the earlier registration.
     */
    fun registerHostTool(
        name: String,
        description: String,
        parametersJson: String,
        tool: HostTool,
    ): Boolean = nativeRegisterHostTool(rtPtr, name, description, parametersJson, tool)

    /**
     * Settle a call whose [HostTool.invoke] returned null.
     *
     * Safe from ANY thread — the completion is marshalled onto the runtime
     * thread through its event loop. Pass a message in [error] to fail the
     * call instead; [resultJson] must itself be valid JSON.
     */
    fun resolveHostTool(callId: Long, resultJson: String? = null, error: String? = null): Boolean =
            nativeHostToolResolve(rtPtr, callId, resultJson, error)

    /** Free the runtime. Idempotent; never call native methods after. */
    override fun close() {
        val ptr = synchronized(this) {
            val p = rtPtr
            rtPtr = 0L
            p
        }
        if (ptr != 0L) nativeRtFree(ptr)
    }

    protected fun finalize() {
        close()
    }

    // ── Embedded GPU UI (PLAN-EMBEDDED-NATIVE-HOST-C-ABI) ──────────────
    //
    // The UI session is created and rendered on the host's UI thread; only
    // this binding crosses onto the runtime thread. sofuu_rt_free unbinds
    // it automatically, and a session freed first is a safe tombstone.

    /** Bind a `SofuuUiSession *` to this runtime's QuickJS context. */
    fun attachUISession(session: Long): Int =
        SofuuUiNative.nativeAttachRuntime(rtPtr, session)

    /** Unbind the embedded UI session (safe to call twice). */
    fun detachUISession(): Int = SofuuUiNative.nativeDetachRuntime(rtPtr)

    /** Host for streaming events (runs on the engine thread). */
    interface StreamListener {
        fun onStreamEvent(eventJson: String)
    }

    /**
     * A native capability handed to the agent as a tool.
     *
     * This is the whole reason `sofuu_rt_register_host_tool` exists: the
     * QuickJS sandbox inside the runtime cannot reach the Android SDK, so
     * anything platform-specific — the share sheet, a vibration, the
     * device's own specs — has to be answered by the host.
     *
     * Runs on the ENGINE thread, inside the agent's tool round-trip, so
     * keep it fast and never block on it. Anything that needs a result
     * later returns null and calls [resolveHostTool] instead.
     */
    interface HostTool {
        /** @return a JSON value as a string, or null to settle asynchronously. */
        fun invoke(argsJson: String, callId: Long): String?
    }

    companion object {
        init {
            System.loadLibrary("sofuu_jni")
        }

        /** The ABI version this library implements (no runtime needed). */
        fun abiVersion(): Int = nativeAbiVersion()

        /** Pin $HOME for the process. MUST run before [create] — the
         *  runtime derives config/brain/session paths from it. */
        fun setHome(path: String) = nativeSetHome(path)

        /** Set the process working directory (tool-jail default + the
         *  cwd spawned MCP children inherit). Call before [create]. */
        fun chdir(path: String) = nativeChdir(path)

        /** Route engine console output to a file as well as logcat — on
         *  OEM phones whose logcat swallows app output this is the only
         *  engine-visibility channel. Call before [create]. */
        fun setEngineLogFile(path: String) = nativeSetEngineLogFile(path)

        /** Create the runtime on the calling thread. `configJson` is the
         *  sofuu_rt_new config (NULL-safe); the app passes the app files
         *  dir as config_root so ~/.sofuu lands in private storage. */
        fun create(configJson: String? = null): SofuuBridge {
            val ptr = nativeRtNew(configJson)
            require(ptr != 0L) { "sofuu_rt_new failed" }
            return SofuuBridge(ptr)
        }

        /** S2 (mirrored from bindings/android): create a strict-contract
         *  runtime and surface the structured `invalid_config` refusal. */
        fun openStrict(config: StrictConfig): SofuuBridge {
            val env = arrayOfNulls<String>(1)
            val ptr = nativeRtNewEx(config.toJson(), env)
            if (ptr == 0L) {
                throw IllegalArgumentException("strict config refused: ${env[0] ?: "invalid_config"}")
            }
            return SofuuBridge(ptr)
        }

        /** Route the engine's console output to logcat (tag `sofuu-js`).
         * Process-global per the ABI — call once, before any runtime is
         * created, so boot warnings are captured too. Pass false to send
         * output back to stdio. */
        fun setLogEnabled(enabled: Boolean) = nativeSetLogEnabled(enabled)

        fun setStreamListener(listener: StreamListener?) =
            nativeSetStreamListener(listener)

        // ── Vector embeddings ──────────────────────────────────────
        // Stateless pure functions in the ABI (sofuu_embed.h): these pass
        // a NULL rt, so they need no runtime and no thread affinity. The
        // default space is hash-768 — the same space the brain stores in,
        // so an embedded string can be remembered with no space argument.
        // Returns null when the space is unknown or the artifact is
        // unavailable, rather than a fake zero vector.

        /** Text → vector. `space` null/empty selects the default. */
        fun embedLocal(text: String, space: String? = null): FloatArray? =
            nativeEmbedLocal(text, space)

        /** Several texts at once → array of vectors. */
        fun embedBatch(texts: Array<String>, space: String? = null): Array<FloatArray>? =
            nativeEmbedBatch(texts, space)

        /** PNG/JPEG bytes → img1-64 vector (joint with sem2-64 geometry). */
        fun embedImage(bytes: ByteArray): FloatArray? = nativeEmbedImage(bytes)

        /** Space manifest: default space, per-space model ids/dims/hashes. */
        fun embedInfo(): String? = nativeEmbedInfo()

        @JvmStatic private external fun nativeSetHome(path: String)
        @JvmStatic private external fun nativeChdir(path: String)
        @JvmStatic private external fun nativeSetEngineLogFile(path: String)

        /**
         * Set (or, with a null value, unset) a process environment
         * variable.
         *
         * This is how the engine's own knobs get applied. The library reads
         * them with `std::env::var` — `SOFUU_NO_TOOLS`, `SOFUU_NO_SHELL`,
         * `SOFUU_MEMORY_BACKEND`, `SOFUU_WEB_ENGINE` and friends — so the
         * host has to put them in the environment before `sofuu_rt_new`.
         * Kotlin has no libc binding, hence the JNI hop.
         */
        @JvmStatic fun setEnv(name: String, value: String?) {
            nativeSetEnv(name, value)
        }

        @JvmStatic private external fun nativeSetEnv(name: String, value: String?)

        @JvmStatic private external fun nativeAbiVersion(): Int
        @JvmStatic private external fun nativeRtNew(config: String?): Long
        @JvmStatic private external fun nativeRtNewEx(config: String?, outEnvelope: Array<String?>): Long
        @JvmStatic private external fun nativeRtFree(rt: Long)
        @JvmStatic private external fun nativeRtEval(rt: Long, source: String): String?
        @JvmStatic private external fun nativeRtEvalNb(rt: Long, source: String): String?
        @JvmStatic private external fun nativeRtCall(rt: Long, method: String, args: String?): String?
        @JvmStatic private external fun nativeRtCallStream(rt: Long, method: String, args: String?): Long
        @JvmStatic private external fun nativeRtCancel(rt: Long, cancelId: Long): Boolean
        @JvmStatic private external fun nativeSetStreamListener(listener: StreamListener?)
        @JvmStatic private external fun nativeSetLogEnabled(enabled: Boolean)
        @JvmStatic private external fun nativeEmbedInfo(): String?
        @JvmStatic private external fun nativeEmbedLocal(text: String, space: String?): FloatArray?
        @JvmStatic private external fun nativeEmbedBatch(texts: Array<String>, space: String?): Array<FloatArray>?
        @JvmStatic private external fun nativeEmbedImage(bytes: ByteArray): FloatArray?
        @JvmStatic private external fun nativeVoiceTranscribe(rt: Long, audioBase64: String, opts: String?): String?
        @JvmStatic private external fun nativeVoiceSpeak(rt: Long, text: String, opts: String?): String?

        @JvmStatic private external fun nativeRegisterHostTool(
            rt: Long, name: String, description: String, paramsJson: String, listener: HostTool,
        ): Boolean

        @JvmStatic private external fun nativeHostToolResolve(
            rt: Long, callId: Long, resultJson: String?, error: String?,
        ): Boolean

        /**
         * Release every host-tool registration made in this process —
         * the C slot, the strdup'd name, and the JNI global ref pinning
         * the Kotlin receiver. Returns how many were freed.
         *
         * Must be called AFTER the runtime that used them has been freed.
         * Until then the ABI still holds its own pointers, so releasing
         * early would be a use-after-free.
         */
        @JvmStatic fun freeHostTools(): Int = nativeFreeHostTools()

        @JvmStatic private external fun nativeFreeHostTools(): Int
    }
}

// M3.4: PQC LAN tunnel convenience over the opt-in pqc-lan feature globals.
fun SofuuBridge.pqcLanServerHello(): String? =
    eval("(typeof __sofuu_pqc_server_hello === 'function') ? __sofuu_pqc_server_hello() : JSON.stringify({error:'E_CAP_MISSING: pqc-lan feature not enabled in this binary'})")

fun SofuuBridge.pqcLanClientHello(serverHybridPublicKeyHex: String): String? {
    val escaped = serverHybridPublicKeyHex.replace("\\", "\\\\").replace("\"", "\\\"")
    return eval("(typeof __sofuu_pqc_client_hello === 'function') ? __sofuu_pqc_client_hello(\"$escaped\") : JSON.stringify({error:'E_CAP_MISSING: pqc-lan feature not enabled in this binary'})")
}
