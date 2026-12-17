package com.sofuu.render

import android.Manifest
import android.app.Activity
import android.app.ActivityManager
import android.app.NotificationChannel
import android.app.NotificationManager
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.SharedPreferences
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.provider.OpenableColumns
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.core.app.NotificationManagerCompat
import androidx.core.content.ContextCompat
import androidx.security.crypto.EncryptedSharedPreferences
import androidx.security.crypto.MasterKey
import com.sofuu.engine.SofuuBridge
import com.sofuu.engine.Speech
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeoutOrNull
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.InetAddress
import java.net.URL

/**
 * Structured JSON host channel for the v2 GPU shell (V2-A3).
 *
 * JS actions are queued by `bridge.js` and drained here once per pump tick;
 * every answer is a typed envelope with `ok`/`code`, never a fabricated
 * success. OS work that needs an ActivityResult (SAF picker, permissions)
 * resolves the same queue entry later, so screens have exactly one async
 * shape on device and in `sofuu-emu`.
 *
 * The channel deliberately does not touch the runtime from a worker thread:
 * [poll] and [resolve] run on the UI thread, which owns the QuickJS context.
 * Slow I/O (HTTP, model listings) runs on [scope] and posts back.
 */
class AndroidBridge(
    private val activity: Activity,
    private val runtime: SofuuBridge,
    private val canvas: SofuuGpuSurfaceView,
    private val host: Host,
    private val insets: () -> Pair<Float, Float>,
) {
    /** ActivityResult orchestration lives in MainActivity, not here. */
    interface Host {
        fun pickFile(mimeTypes: Array<String>, onResult: (Uri?) -> Unit)
        fun createFile(name: String, mime: String, onResult: (Uri?) -> Unit)
        fun requestMicPermission(onResult: (Boolean) -> Unit)
        fun requestNotificationPermission(onResult: (Boolean) -> Unit)
    }

    private val main = Handler(Looper.getMainLooper())
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val speech = Speech { amplitude -> publishAmplitude(amplitude) }
    private val prefs = activity.applicationContext
        .getSharedPreferences("sofuu_v2_settings", Context.MODE_PRIVATE)
    /** Secrets (provider API keys, host device token) never go in plain prefs. */
    private val securePrefs: SharedPreferences by lazy {
        try {
            EncryptedSharedPreferences.create(
                activity.applicationContext,
                "sofuu_v2_secrets",
                MasterKey.Builder(activity.applicationContext)
                    .setKeyScheme(MasterKey.KeyScheme.AES256_GCM)
                    .build(),
                EncryptedSharedPreferences.PrefKeyEncryptionScheme.AES256_SIV,
                EncryptedSharedPreferences.PrefValueEncryptionScheme.AES256_GCM,
            )
        } catch (e: Exception) {
            Log.w(TAG, "secure store unavailable; using app-private fallback", e)
            activity.applicationContext.getSharedPreferences("sofuu_v2_secrets_fallback", Context.MODE_PRIVATE)
        }
    }
    private var closed = false
    /** The live SSE follower for the paired host, replaced by the next reconnect. */
    private var hostStreamJob: Job? = null

    init {
        createNotificationChannel()
    }

    // ── Queue drain ──────────────────────────────────────────────────

    /** Drain one batch of JS actions. UI thread only (runtime owner). */
    fun poll() {
        if (closed) return
        val raw = runtime.evalNb(TAKE_SCRIPT) ?: return
        val payload = try {
            JSONObject(raw).opt("result")
        } catch (e: Throwable) {
            Log.w(TAG, "host take envelope parse failed", e)
            return
        } ?: return
        val text = when (payload) {
            is String -> payload
            is JSONArray -> payload.toString()
            else -> return
        }
        val actions = try {
            JSONArray(text)
        } catch (e: Throwable) {
            Log.w(TAG, "host queue parse failed: $text", e)
            return
        }
        for (i in 0 until actions.length()) {
            val req = actions.optJSONObject(i) ?: continue
            dispatch(req)
        }
    }

    private fun dispatch(req: JSONObject) {
        val id = req.optString("id")
        val action = req.optString("action").trim().lowercase()
        val args = try {
            JSONObject(req.optString("args", "{}"))
        } catch (e: Throwable) {
            JSONObject()
        }
        when (action) {
            "clipboard.read", "clipboard.get", "device.readclipboard" -> clipboardRead(id, action)
            "clipboard.write", "clipboard.set", "device.copyclipboard" -> clipboardWrite(id, action, args)
            "file.pick", "device.pickfile" -> filePick(id, action, args)
            "file.save" -> fileSave(id, action, args)
            "mic.start", "device.startvoice" -> micStart(id, action)
            "mic.stop", "device.stopvoice" -> micStop(id, action)
            "notify" -> notify(id, action, args)
            "device.vibrate" -> vibrate(id, action, args)
            "device.sharetext" -> shareText(id, action, args)
            "ime.show", "ime.resize" -> imeShow(id, action)
            "ime.hide" -> imeHide(id, action)
            "memory.status" -> memoryStatus(id, action)
            "device.info" -> deviceInfo(id, action)
            "models.listlocal" -> listLocalModels(id, action)
            "http.request" -> http(id, action, args, lanOnly = false)
            "lan.request" -> http(id, action, args, lanOnly = true)
            "settings.get" -> settingsGet(id, action)
            "settings.set" -> settingsSet(id, action, args)
            "chat.send" -> chatSend(id, action, args)
            "chat.cancel" -> chatCancel(id, action)
            "chat.approve", "chat.resolveapproval" -> chatApprove(id, action, args)
            "chat.state" -> chatState(id, action)
            "chat.listsessions", "chat.sessions" -> chatSessions(id, action)
            "chat.loadsession", "chat.resume" -> chatLoadSession(id, action, args)
            "chat.newsession" -> chatNewSession(id, action)
            "host.pair" -> hostPair(id, action, args)
            "host.status", "host.switchprofile" -> hostStatus(id, action)
            "host.reconnect" -> hostReconnect(id, action)
            "host.disconnect" -> hostDisconnect(id, action)
            "models.importsaf" -> modelsImportSaf(id, action)
            "models.selectprofile" -> modelsSelectProfile(id, action, args)
            else -> resolve(id, envelope(action, false, "E_HOST_UNKNOWN")
                .put("message", "unknown host action: $action"))
        }
    }

    // ── OS services ─────────────────────────────────────────────────

    private fun clipboardRead(id: String, action: String) {
        val cm = activity.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
        if (cm == null) {
            resolve(id, envelope(action, false, "E_CLIPBOARD"))
            return
        }
        val clip = cm.primaryClip
        val text = if (clip != null && clip.itemCount > 0) {
            clip.getItemAt(0)?.coerceToText(activity)?.toString().orEmpty()
        } else {
            ""
        }
        resolve(id, envelope(action, true).put("text", text))
    }

    private fun clipboardWrite(id: String, action: String, args: JSONObject) {
        val cm = activity.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
        if (cm == null) {
            resolve(id, envelope(action, false, "E_CLIPBOARD"))
            return
        }
        cm.setPrimaryClip(ClipData.newPlainText("Sofuu", args.optString("text")))
        resolve(id, envelope(action, true).put("bytes", args.optString("text").length))
    }

    private fun filePick(id: String, action: String, args: JSONObject) {
        val types = args.optJSONArray("types")
        val mime = if (types != null && types.length() > 0) {
            Array(types.length()) { types.optString(it, "*/*") }
        } else {
            arrayOf("*/*")
        }
        host.pickFile(mime) { uri ->
            if (uri == null) {
                resolve(id, envelope(action, true).put("cancelled", true))
            } else {
                val name = displayName(uri) ?: "picked.txt"
                resolve(id, envelope(action, true)
                    .put("path", uri.toString())
                    .put("uri", uri.toString())
                    .put("name", name)
                    .put("cancelled", false))
            }
        }
    }

    private fun fileSave(id: String, action: String, args: JSONObject) {
        val name = args.optString("name", "sofUu.txt").ifBlank { "sofUu.txt" }
        val mime = args.optString("mime", "text/plain")
        val body = args.optString("text", "")
        host.createFile(name, mime) { uri ->
            if (uri == null) {
                resolve(id, envelope(action, true).put("cancelled", true))
                return@createFile
            }
            try {
                activity.contentResolver.openOutputStream(uri)?.use { out ->
                    out.write(body.toByteArray(Charsets.UTF_8))
                } ?: throw IllegalStateException("openOutputStream returned null")
                resolve(id, envelope(action, true)
                    .put("path", uri.toString())
                    .put("uri", uri.toString())
                    .put("name", name)
                    .put("cancelled", false))
            } catch (e: Throwable) {
                resolve(id, envelope(action, false, "E_FILE_WRITE")
                    .put("message", e.message ?: "write failed"))
            }
        }
    }

    private fun micStart(id: String, action: String) {
        if (speech.isRecording) {
            resolve(id, envelope(action, true)
                .put("format", "s16le")
                .put("sampleRate", 16000)
                .put("channels", 1)
                .put("streaming", true))
            return
        }
        val allowed = ContextCompat.checkSelfPermission(
            activity, Manifest.permission.RECORD_AUDIO,
        ) == PackageManager.PERMISSION_GRANTED
        if (allowed) {
            startMic(id, action)
            return
        }
        host.requestMicPermission { granted ->
            if (granted) startMic(id, action)
            else resolve(id, envelope(action, false, "E_MIC_DENIED")
                .put("message", "microphone permission denied"))
        }
    }

    private fun startMic(id: String, action: String) {
        if (speech.start()) {
            resolve(id, envelope(action, true)
                .put("format", "s16le")
                .put("sampleRate", 16000)
                .put("channels", 1)
                .put("streaming", true))
        } else {
            resolve(id, envelope(action, false, "E_MIC_UNAVAILABLE")
                .put("message", "AudioRecord could not start"))
        }
    }

    private fun micStop(id: String, action: String) {
        val env = speech.stop()
        val out = envelope(action, true)
        for (key in env.keys()) out.put(key, env.get(key))
        resolve(id, out)
    }

    private fun notify(id: String, action: String, args: JSONObject) {
        val deliver = {
            val title = args.optString("title", "Sofuu")
            val body = args.optString("body", "")
            val n = NotificationCompat.Builder(activity, CHANNEL_ID)
                .setSmallIcon(android.R.drawable.stat_notify_chat)
                .setContentTitle(title)
                .setContentText(body)
                .setAutoCancel(true)
                .setPriority(NotificationCompat.PRIORITY_DEFAULT)
                .build()
            if (NotificationManagerCompat.from(activity).areNotificationsEnabled()) {
                NotificationManagerCompat.from(activity).notify(NOTIFY_ID, n)
                resolve(id, envelope(action, true).put("delivered", true))
            } else {
                resolve(id, envelope(action, false, "E_NOTIFY_DENIED"))
            }
        }
        if (Build.VERSION.SDK_INT >= 33 &&
            ContextCompat.checkSelfPermission(activity, Manifest.permission.POST_NOTIFICATIONS) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            host.requestNotificationPermission { deliver() }
        } else {
            deliver()
        }
    }

    private fun vibrate(id: String, action: String, args: JSONObject) {
        val ms = args.optInt("ms", 200).coerceIn(1, 1000)
        @Suppress("DEPRECATION")
        val vib = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            (activity.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as? VibratorManager)?.defaultVibrator
        } else {
            activity.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
        }
        if (vib == null || !vib.hasVibrator()) {
            resolve(id, envelope(action, false, "E_VIBRATOR"))
            return
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            vib.vibrate(VibrationEffect.createOneShot(ms.toLong(), VibrationEffect.DEFAULT_AMPLITUDE))
        } else {
            @Suppress("DEPRECATION")
            vib.vibrate(ms.toLong())
        }
        resolve(id, envelope(action, true).put("ms", ms))
    }

    private fun shareText(id: String, action: String, args: JSONObject) {
        val text = args.optString("text")
        if (text.isEmpty()) {
            resolve(id, envelope(action, false, "E_INVALID_ARG"))
            return
        }
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_TEXT, text)
            args.optString("subject").takeIf { it.isNotEmpty() }?.let { putExtra(Intent.EXTRA_SUBJECT, it) }
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        try {
            activity.startActivity(Intent.createChooser(intent, "Share"))
            resolve(id, envelope(action, true))
        } catch (e: Throwable) {
            resolve(id, envelope(action, false, "E_SHARE").put("message", e.message ?: "no share target"))
        }
    }

    private fun imeShow(id: String, action: String) {
        canvas.showIme()
        val (_, bottom) = insets()
        resolve(id, envelope(action, true)
            .put("visible", true)
            .put("height", bottom))
    }

    private fun imeHide(id: String, action: String) {
        canvas.hideIme()
        resolve(id, envelope(action, true)
            .put("visible", false)
            .put("height", 0.0))
    }

    private fun memoryStatus(id: String, action: String) {
        val am = activity.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        if (am == null) {
            resolve(id, envelope(action, false, "E_MEMORY"))
            return
        }
        val info = ActivityManager.MemoryInfo()
        am.getMemoryInfo(info)
        resolve(id, envelope(action, true)
            .put("lowMemory", info.lowMemory)
            .put("availMem", info.availMem)
            .put("totalMem", info.totalMem)
            .put("threshold", info.threshold))
    }

    private fun deviceInfo(id: String, action: String) {
        val dm = activity.resources.displayMetrics
        resolve(id, envelope(action, true)
            .put("model", "${Build.MANUFACTURER} ${Build.MODEL}".trim())
            .put("android", Build.VERSION.RELEASE)
            .put("sdk", Build.VERSION.SDK_INT)
            .put("abi", Build.SUPPORTED_ABIS.firstOrNull() ?: "?")
            .put("density", dm.density)
            .put("width", canvas.width / dm.density)
            .put("height", canvas.height / dm.density))
    }

    private fun listLocalModels(id: String, action: String) {
        val dir = File(activity.filesDir, "models")
        if (!dir.isDirectory) {
            resolve(id, envelope(action, true)
                .put("items", JSONArray())
                .put("dir", dir.absolutePath)
                .put("note", "models directory does not exist yet"))
            return
        }
        val items = JSONArray()
        dir.listFiles()
            ?.filter { it.isFile && MODEL_EXT.any { ext -> it.name.endsWith(ext, ignoreCase = true) } }
            ?.sortedBy { it.name }
            ?.take(200)
            ?.forEach { file ->
                items.put(JSONObject()
                    .put("name", file.name)
                    .put("path", file.absolutePath)
                    .put("size", file.length()))
            }
        resolve(id, envelope(action, true)
            .put("items", items)
            .put("dir", dir.absolutePath))
    }

    private fun http(id: String, action: String, args: JSONObject, lanOnly: Boolean) {
        val raw = args.optString("url")
        if (raw.isEmpty()) {
            resolve(id, envelope(action, false, "E_INVALID_ARG"))
            return
        }
        scope.launch {
            val env = try {
                request(action, raw, args, lanOnly)
            } catch (e: Throwable) {
                envelope(action, false, "E_NETWORK")
                    .put("message", e.message ?: "network request failed")
            }
            resolve(id, env)
        }
    }

    private fun request(
        action: String,
        raw: String,
        args: JSONObject,
        lanOnly: Boolean,
    ): JSONObject {
        val url = URL(raw)
        if (url.protocol != "http" && url.protocol != "https") {
            return envelope(action, false, "E_CAP_DENIED")
                .put("message", "only http(s) URLs are allowed")
        }
        if (lanOnly) {
            val address = InetAddress.getByName(url.host)
            val private = address.isSiteLocalAddress || address.isLoopbackAddress ||
                address.isLinkLocalAddress
            if (!private) {
                return envelope(action, false, "E_CAP_DENIED")
                    .put("message", "lan.request only reaches private/LAN addresses")
            }
        }
        val method = args.optString("method", "GET").uppercase()
        val conn = (url.openConnection() as HttpURLConnection).apply {
            requestMethod = method
            connectTimeout = args.optInt("timeoutMs", 10_000)
            readTimeout = args.optInt("timeoutMs", 10_000)
            instanceFollowRedirects = true
        }
        val headers = args.optJSONObject("headers")
        headers?.keys()?.forEach { key -> conn.setRequestProperty(key, headers.optString(key)) }
        val body = when {
            args.has("json") -> args.get("json").toString().also {
                conn.setRequestProperty("content-type", "application/json")
            }
            args.has("body") -> args.optString("body")
            else -> null
        }
        if (body != null && method != "GET") {
            conn.doOutput = true
            conn.outputStream.use { it.write(body.toByteArray(Charsets.UTF_8)) }
        }
        val status = conn.responseCode
        val stream = if (status in 200..299) conn.inputStream else conn.errorStream
        val text = stream?.bufferedReader(Charsets.UTF_8)?.use { reader ->
            val sb = StringBuilder()
            var line = reader.readLine()
            while (line != null && sb.length < MAX_BODY) {
                sb.append(line)
                if (sb.length < MAX_BODY) sb.append('\n')
                line = reader.readLine()
            }
            sb.toString().take(MAX_BODY)
        }.orEmpty()
        val out = envelope(action, status in 200..299)
        out.put("status", status)
        out.put("url", raw)
        out.put("body", text)
        out.put("headers", JSONObject().put("content-type", conn.contentType ?: ""))
        if (status !in 200..299) {
            out.put("code", if (status == 401) "E_HTTP_401" else "E_HTTP_$status")
        }
        conn.disconnect()
        return out
    }

    private fun isSecretKey(key: String): Boolean {
        val k = key.lowercase()
        return k.contains("secret") || k.contains("token") || k.contains("password") ||
            k.contains("passwd") || k.contains("api_key") || k.contains("apikey") ||
            k.contains("private_key") || k.contains("credential")
    }

    private fun settingsGet(id: String, action: String) {
        val all = JSONObject()
        for ((k, v) in prefs.all) {
            if (!isSecretKey(k)) all.put(k, v)
        }
        val secrets = JSONObject()
        for (k in securePrefs.all.keys) secrets.put(k, true)
        resolve(id, envelope(action, true).put("settings", all).put("secrets", secrets))
    }

    private fun settingsSet(id: String, action: String, args: JSONObject) {
        val editor = prefs.edit()
        val secureEditor = securePrefs.edit()
        val secretsStored = JSONArray()
        fun put(key: String, value: Any?) {
            if (isSecretKey(key)) {
                secureEditor.putString(key, value?.toString() ?: "")
                secretsStored.put(key)
                return
            }
            when (value) {
                is Boolean -> editor.putBoolean(key, value)
                is Int -> editor.putInt(key, value)
                is Long -> editor.putLong(key, value)
                is Number -> editor.putFloat(key, value.toFloat())
                else -> editor.putString(key, value?.toString() ?: "")
            }
        }
        args.optJSONObject("settings")?.let { settings ->
            settings.keys().forEach { key -> put(key, settings.opt(key)) }
        }
        args.optString("key").takeIf { it.isNotEmpty() }?.let { key ->
            put(key, args.opt("value"))
        }
        editor.apply()
        secureEditor.apply()
        resolve(id, envelope(action, true).put("secretsStored", secretsStored))
    }

    // ── chat.* (live SofuuRuntime chat contract) ─────────────────────

    private fun evalResultText(script: String): String? {
        val raw = runtime.evalNb(script) ?: return null
        val env = try { JSONObject(raw) } catch (e: Throwable) { return null }
        if (!env.optBoolean("ok", false)) return null
        val r = env.opt("result") ?: return null
        return r.toString()
    }

    /**
     * Make sure `sofuu.chat` has a project attached before a chat.* action
     * uses it: a fresh runtime answers `chat.state` with `project:null` and
     * `chat.sessions()` with `[]` until `chat.init` runs. Returns null when
     * the engine is ready, or a typed E_CHAT envelope to resolve with.
     */
    private fun ensureChatInitialized(action: String): JSONObject? {
        val script = "(function(){try{var g=globalThis;" +
            "if(!g.sofuu||!g.sofuu.chat)return JSON.stringify({__err:'sofuu.chat is not loaded'});" +
            "var c=g.sofuu.chat,st=null;try{st=(typeof c.state==='function')?c.state():null;}catch(_){}" +
            "if(g.__sofuu_host_chat_ready===true||(st&&st.project)){g.__sofuu_host_chat_ready=true;" +
            "return JSON.stringify({ok:true,ready:true,initialized:false});}" +
            "if(typeof c.init!=='function')return JSON.stringify({__err:'sofuu.chat.init is not available'});" +
            "var r=c.init({host:'android',permissions:'prompt',toolTimeoutMs:3600000,pastTurns:40});" +
            "if(r&&r.ok===false)return JSON.stringify({__err:String(r.error||r.message||'chat.init failed')});" +
            "g.__sofuu_host_chat_ready=true;" +
            "return JSON.stringify({ok:true,ready:true,initialized:true});" +
            "}catch(e){return JSON.stringify({__err:String((e&&e.message)||e)});}})()"
        val text = evalResultText(script)
        val body = try { text?.let { JSONObject(it) } } catch (e: Throwable) { null }
        if (body == null) {
            return envelope(action, false, "E_CHAT")
                .put("message", "sofuu.chat could not be initialized")
        }
        if (body.has("__err")) {
            return envelope(action, false, "E_CHAT").put("message", body.optString("__err"))
        }
        if (!body.optBoolean("ok", false)) {
            return envelope(action, false, "E_CHAT")
                .put("message", "sofuu.chat could not be initialized")
        }
        return null
    }

    /** Evaluate a `sofuu.chat.*` expression and resolve with its object fields. */
    private fun chatEval(id: String, action: String, expr: String) {
        val initError = ensureChatInitialized(action)
        if (initError != null) {
            resolve(id, initError)
            return
        }
        val script = "(function(){try{var g=globalThis;" +
            "if(!g.sofuu||!g.sofuu.chat)return JSON.stringify({__err:'sofuu.chat is not loaded'});" +
            "return JSON.stringify(" + expr + ");}catch(e){return JSON.stringify({__err:String((e&&e.message)||e)});}})()"
        val text = evalResultText(script)
        if (text == null) {
            resolve(id, envelope(action, false, "E_CHAT").put("message", "sofuu.chat did not answer"))
            return
        }
        val parsed = try {
            org.json.JSONTokener(text).nextValue()
        } catch (e: Throwable) {
            text
        }
        if (parsed is JSONObject && parsed.has("__err")) {
            resolve(id, envelope(action, false, "E_CHAT").put("message", parsed.optString("__err")))
            return
        }
        val out = envelope(action, true)
        if (parsed is JSONObject) {
            val it = parsed.keys()
            while (it.hasNext()) {
                val k = it.next()
                if (k != "ok") out.put(k, parsed.get(k))
            }
        } else {
            out.put("value", parsed)
        }
        resolve(id, out)
    }

    private fun chatState(id: String, action: String) = chatEval(id, action, "sofuu.chat.state()")
    private fun chatSessions(id: String, action: String) = chatEval(id, action, "sofuu.chat.sessions()")
    private fun chatCancel(id: String, action: String) = chatEval(id, action, "sofuu.chat.cancel()")
    private fun chatNewSession(id: String, action: String) = chatEval(id, action, "sofuu.chat.newSession()")

    private fun chatApprove(id: String, action: String, args: JSONObject) {
        val approvalId = args.optString("id").ifBlank { args.optString("approvalId") }
        if (approvalId.isBlank()) {
            resolve(id, envelope(action, false, "E_INVALID_ARG")
                .put("message", "chat.approve needs an approval id"))
            return
        }
        val allow = if (args.has("allow")) args.optBoolean("allow") else args.optBoolean("approved")
        val always = args.optBoolean("always", false)
        chatEval(id, action,
            "sofuu.chat.resolveApproval(${JSONObject.quote(approvalId)},$allow,$always)")
    }

    private fun chatLoadSession(id: String, action: String, args: JSONObject) {
        val sid = args.optString("id").ifBlank { args.optString("sessionId") }
            .ifBlank { args.optString("session") }
        if (sid.isBlank()) {
            resolve(id, envelope(action, false, "E_INVALID_ARG")
                .put("message", "chat.loadsession needs a session id"))
            return
        }
        chatEval(id, action, "sofuu.chat.resume(${JSONObject.quote(sid)})")
    }

    /** Async: the chat promise resolves the queue entry through __sofuu_host_resolve. */
    private fun chatSend(id: String, action: String, args: JSONObject) {
        val text = args.optString("text").ifBlank { args.optString("prompt") }
            .ifBlank { args.optString("message") }.trim()
        if (text.isEmpty()) {
            resolve(id, envelope(action, false, "E_INVALID_ARG").put("message", "chat.send needs text"))
            return
        }
        val initError = ensureChatInitialized(action)
        if (initError != null) {
            resolve(id, initError)
            return
        }
        val noTools = args.optBoolean("noTools", false)
        val qa = JSONObject.quote(action)
        val qi = JSONObject.quote(id)
        val qt = JSONObject.quote(text)
        val script = "(function(){var g=globalThis;" +
            "function done(e){try{if(g.__sofuu_host_resolve)g.__sofuu_host_resolve($qi,JSON.stringify(e));}catch(_){}}" +
            "try{if(!g.sofuu||!g.sofuu.chat||typeof g.sofuu.chat.submit!=='function'){" +
            "done({ok:false,action:$qa,host:'android',code:'E_CHAT',message:'sofuu.chat is not loaded'});return 'nochat';}" +
            "var p=g.sofuu.chat.submit($qt,{noTools:$noTools,onEvent:function(ev){try{" +
            "if(g.__sofuu_host_event)g.__sofuu_host_event('chat.event',JSON.stringify(ev||{}));}catch(_){}}});" +
            "Promise.resolve(p).then(function(r){r=r||{};done({ok:true,action:$qa,host:'android'," +
            "answer:String(r.answer||''),usage:r.usage||null,stopped:!!r.stopped});}," +
            "function(e){done({ok:false,action:$qa,host:'android',code:'E_CHAT'," +
            "message:String((e&&e.message)||e)});});" +
            "}catch(e){done({ok:false,action:$qa,host:'android',code:'E_CHAT'," +
            "message:String((e&&e.message)||e)});}return 'started';})()"
        runtime.evalNb(script)
    }

    // ── host.* (sofuu host pairing HTTP API) ────────────────────────

    private fun hostState(): JSONObject? {
        val raw = securePrefs.getString("host_state", null) ?: return null
        return try { JSONObject(raw) } catch (e: Throwable) { null }
    }

    private fun saveHostState(state: JSONObject) {
        securePrefs.edit().putString("host_state", state.toString()).apply()
    }

    private fun deviceName(): String {
        return "${Build.MANUFACTURER} ${Build.MODEL}".trim().ifBlank { "Android device" }
    }

    private fun hostBase(address: String): String {
        var a = address.trim()
        if (a.isEmpty()) return ""
        if (!a.startsWith("http://") && !a.startsWith("https://")) a = "http://$a"
        return a.trimEnd('/')
    }

    private suspend fun hostCall(
        action: String,
        method: String,
        url: String,
        token: String?,
        json: JSONObject?,
    ): Pair<JSONObject, JSONObject?> {
        val args = JSONObject().put("method", method)
        if (!token.isNullOrEmpty()) {
            args.put("headers", JSONObject().put("Authorization", "Bearer $token"))
        }
        if (json != null) args.put("json", json)
        val env = try {
            request(action, url, args, lanOnly = false)
        } catch (e: Throwable) {
            envelope(action, false, "E_NETWORK").put("message", e.message ?: "host request failed")
        }
        val body = if (env.optBoolean("ok")) {
            try { JSONObject(env.optString("body", "{}")) } catch (e: Throwable) { null }
        } else null
        return env to body
    }

    private fun hostFailure(action: String, env: JSONObject, body: JSONObject?): JSONObject {
        val code = if (!env.optBoolean("ok")) {
            env.optString("code").ifBlank { "E_NETWORK" }
        } else {
            "E_HOST_" + env.optString("status", "?")
        }
        val detail = body?.optJSONObject("error")?.optString("message")
        val message = detail?.ifBlank { null }
            ?: env.optString("message").ifBlank { "host request failed" }
        return envelope(action, false, code).put("message", message)
    }

    private fun hostPair(id: String, action: String, args: JSONObject) {
        val address = args.optString("address").ifBlank { args.optString("url") }
            .ifBlank { args.optString("ip") }
        val pin = args.optString("pin")
        if (address.isBlank() || pin.isBlank()) {
            resolve(id, envelope(action, false, "E_INVALID_ARG")
                .put("message", "host.pair needs an address and pin"))
            return
        }
        val base = hostBase(address)
        val body = JSONObject().put("pin", pin).put("name", deviceName()).put("platform", "android")
        scope.launch {
            val (env, parsed) = hostCall(action, "POST", "$base/v1/pair", null, body)
            if (!env.optBoolean("ok") || parsed == null) {
                resolve(id, hostFailure(action, env, parsed))
                return@launch
            }
            val token = parsed.optString("token")
            if (token.isBlank()) {
                resolve(id, envelope(action, false, "E_HOST_PAIR")
                    .put("message", "the host did not return a device token"))
                return@launch
            }
            val hostObj = parsed.optJSONObject("host")
            val device = parsed.optJSONObject("device")
            val saved = JSONObject()
                .put("address", base)
                .put("token", token)
                .put("hostName", hostObj?.optString("name")?.ifBlank { null } ?: deviceName())
                .put("deviceId", device?.optString("id") ?: "")
                .put("cursor", 0)
                .put("epoch", "")
                .put("replay", 0)
                .put("sessionId", "")
                .put("model", "")
            saveHostState(saved)
            stopHostStream()
            resolve(id, envelope(action, true)
                .put("paired", true).put("connected", true)
                .put("address", base)
                .put("hostName", saved.optString("hostName"))
                .put("deviceId", saved.optString("deviceId"))
                .put("cursor", 0).put("epoch", "").put("replay", 0))
        }
    }

    private fun hostStatus(id: String, action: String) {
        val saved = hostState()
        if (saved == null) {
            resolve(id, envelope(action, true)
                .put("paired", false).put("connected", false)
                .put("address", "").put("hostName", "").put("model", "")
                .put("cursor", 0).put("epoch", "").put("replay", 0)
                .put("streaming", false))
            return
        }
        scope.launch {
            val (env, parsed) = hostCall(
                action, "GET", "${saved.optString("address")}/v1/host", saved.optString("token"), null)
            if (env.optBoolean("ok") && parsed != null) {
                resolve(id, envelope(action, true)
                    .put("paired", true).put("connected", true)
                    .put("address", saved.optString("address"))
                    .put("hostName", parsed.optString("name").ifBlank { saved.optString("hostName") })
                    .put("model", parsed.optString("model"))
                    .put("streaming", parsed.optBoolean("streaming", false))
                    .put("cursor", saved.optLong("cursor"))
                    .put("epoch", saved.optString("epoch"))
                    .put("replay", saved.optLong("replay")))
            } else {
                val out = hostFailure(action, env, parsed)
                out.put("paired", true).put("connected", false)
                    .put("address", saved.optString("address"))
                    .put("hostName", saved.optString("hostName"))
                    .put("cursor", saved.optLong("cursor"))
                    .put("epoch", saved.optString("epoch"))
                    .put("replay", saved.optLong("replay"))
                resolve(id, out)
            }
        }
    }

    private fun hostReconnect(id: String, action: String) {
        val saved = hostState()
        if (saved == null) {
            resolve(id, envelope(action, false, "E_HOST_NOT_PAIRED")
                .put("message", "pair with a host before reconnecting"))
            return
        }
        val token = saved.optString("token")
        val base = saved.optString("address")
        scope.launch {
            val (listEnv, listBody) = hostCall(action, "GET", "$base/v1/sessions", token, null)
            if (!listEnv.optBoolean("ok") || listBody == null) {
                resolve(id, hostFailure(action, listEnv, listBody))
                return@launch
            }
            val arr = listBody.optJSONArray("sessions") ?: listBody.optJSONArray("items")
            val first = arr?.optJSONObject(0)
            if (first == null) {
                resolve(id, envelope(action, false, "E_HOST_NO_SESSION")
                    .put("message", "the paired host has no sessions yet"))
                return@launch
            }
            val sid = first.optString("id").ifBlank { first.optString("sessionId") }
            val (snapEnv, snap) = hostCall(
                action, "GET", "$base/v1/sessions/$sid/snapshot", token, null)
            if (!snapEnv.optBoolean("ok") || snap == null) {
                resolve(id, hostFailure(action, snapEnv, snap))
                return@launch
            }
            val latest = snap.optLong("latestSeq", 0L)
            val epoch = snap.optString("epoch")
            val prev = saved.optLong("cursor", 0L)
            val priorEpoch = saved.optString("epoch")
            val sameEpoch = priorEpoch.isBlank() || epoch.isBlank() || epoch == priorEpoch
            val replay = if (sameEpoch) maxOf(0L, latest - prev) else latest
            saved.put("cursor", latest).put("epoch", epoch).put("replay", replay)
                .put("sessionId", sid)
            snap.optJSONObject("config")?.let { cfg ->
                val m = cfg.optString("model")
                if (m.isNotBlank()) saved.put("model", m)
            }
            saveHostState(saved)
            val streaming = snap.optBoolean("streaming", false)
            val afterSeq = if (sameEpoch) prev else 0L
            val ready = startHostStream(token, base, sid, afterSeq, epoch)
            val sync = withTimeoutOrNull(4000) { ready.await() }
            if (sync == null) {
                stopHostStream()
                resolve(id, envelope(action, false, "E_SSE_DROP")
                    .put("message", "host event stream did not start within 4s")
                    .put("paired", true).put("address", base)
                    .put("sessionId", sid).put("cursor", latest).put("epoch", epoch))
                return@launch
            }
            resolve(id, envelope(action, true)
                .put("paired", true).put("connected", true).put("transport", "sse")
                .put("address", base)
                .put("cursor", latest).put("epoch", epoch).put("replay", replay)
                .put("sessionId", sid)
                .put("model", saved.optString("model"))
                .put("streaming", streaming))
        }
    }

    private fun hostDisconnect(id: String, action: String) {
        stopHostStream()
        securePrefs.edit().remove("host_state").apply()
        resolve(id, envelope(action, true).put("paired", false).put("connected", false))
    }

    // ── host SSE follower (live replay + approvals) ─────────────────

    private fun stopHostStream() {
        hostStreamJob?.cancel()
        hostStreamJob = null
    }

    /** Persist a streamed frame's seq/epoch so a later reconnect replays only the gap. */
    private fun applyHostFrame(frame: JSONObject) {
        val saved = hostState() ?: return
        if (frame.optString("kind") == "sync") {
            val payload = frame.optJSONObject("payload") ?: JSONObject()
            val epoch = payload.optString("epoch")
            if (epoch.isNotBlank()) saved.put("epoch", epoch)
            if (payload.has("latestSeq")) {
                val latest = payload.optLong("latestSeq", 0L)
                if (payload.optString("type") == "reset") saved.put("cursor", latest)
                else saved.put("cursor", maxOf(saved.optLong("cursor", 0L), latest))
            }
        } else if (frame.has("seq")) {
            val seq = frame.optLong("seq", 0L)
            if (seq > 0L) saved.put("cursor", maxOf(saved.optLong("cursor", 0L), seq))
        }
        saveHostState(saved)
    }

    private fun postHostEvent(text: String) {
        if (closed) return
        main.post {
            if (!closed) runtime.evalNb("__sofuu_host_event('host.event',${JSONObject.quote(text)});0")
        }
    }

    private fun postHostDrop(message: String) {
        val payload = JSONObject().put("kind", "stream")
            .put("payload", JSONObject().put("type", "drop").put("code", "E_SSE_DROP").put("message", message))
        postHostEvent(payload.toString())
    }

    /**
     * Follow `/v1/sessions/{sid}/events?follow=1` on [scope] and hand each
     * frame to v2_ui as `host.event`. Returns a signal that completes with
     * the first `sync` frame, or null if the stream ended/failed first.
     */
    private fun startHostStream(
        token: String,
        base: String,
        sid: String,
        cursor: Long,
        epoch: String,
    ): CompletableDeferred<JSONObject?> {
        stopHostStream()
        val ready = CompletableDeferred<JSONObject?>()
        hostStreamJob = scope.launch {
            var conn: HttpURLConnection? = null
            try {
                val url = URL("$base/v1/sessions/${java.net.URLEncoder.encode(sid, "UTF-8")}/events" +
                    "?after_seq=$cursor&epoch=${java.net.URLEncoder.encode(epoch, "UTF-8")}&follow=1")
                conn = (url.openConnection() as HttpURLConnection).apply {
                    requestMethod = "GET"
                    connectTimeout = 10_000
                    readTimeout = 0
                    setRequestProperty("Accept", "text/event-stream")
                    setRequestProperty("Authorization", "Bearer $token")
                }
                val status = conn.responseCode
                if (status != 200) {
                    if (!ready.isCompleted) ready.complete(null)
                    if (isActive) postHostDrop("host event stream answered HTTP $status")
                    return@launch
                }
                conn.inputStream.bufferedReader(Charsets.UTF_8).use { reader ->
                    val data = StringBuilder()
                    while (true) {
                        val line = reader.readLine() ?: break
                        if (line.isEmpty()) {
                            if (data.isNotEmpty()) {
                                val text = data.toString()
                                data.setLength(0)
                                val frame = try { JSONObject(text) } catch (e: Throwable) { null }
                                if (frame != null) {
                                    applyHostFrame(frame)
                                    postHostEvent(text)
                                    if (frame.optString("kind") == "sync" && !ready.isCompleted) {
                                        ready.complete(frame)
                                    }
                                }
                            }
                            continue
                        }
                        if (line.startsWith(":")) continue
                        if (line.startsWith("data:")) {
                            if (data.isNotEmpty()) data.append('\n')
                            data.append(line.substring(5).removePrefix(" "))
                        }
                    }
                }
                if (!ready.isCompleted) ready.complete(null)
                if (isActive) postHostDrop("host event stream closed")
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                if (!ready.isCompleted) ready.complete(null)
                if (isActive) postHostDrop("host event stream failed: ${e.message ?: e.javaClass.simpleName}")
            } finally {
                try { conn?.disconnect() } catch (_: Throwable) {}
            }
        }
        return ready
    }

    private fun modelsSelectProfile(id: String, action: String, args: JSONObject) {
        val profile = args.optString("profile").ifBlank { args.optString("profileId") }
            .ifBlank { args.optString("id") }
            .ifBlank { args.optString("name") }
        if (profile.isBlank()) {
            resolve(id, envelope(action, false, "E_INVALID_ARG")
                .put("message", "models.selectprofile needs a profile id"))
            return
        }
        val model = args.optString("model").trim()
        val edit = prefs.edit().putString("models.profile", profile)
        if (model.isNotEmpty()) edit.putString("models.model", model)
        edit.apply()
        val out = envelope(action, true).put("profile", profile).put("activeProfile", profile)
        if (model.isNotEmpty()) out.put("model", model)
        resolve(id, out)
    }

    private fun modelsImportSaf(id: String, action: String) {
        resolve(id, envelope(action, false, "E_HOST_UNSUPPORTED")
            .put("message", "SAF model import is not wired; copy GGUF files into the app models directory"))
    }

    // ── Plumbing ─────────────────────────────────────────────────────

    private fun publishAmplitude(value: Float) {
        if (closed) return
        val payload = JSONObject().put("amplitude", value.coerceIn(0f, 1f))
        main.post {
            if (!closed) {
                runtime.evalNb("__sofuu_host_event('voice_amplitude',${JSONObject.quote(payload.toString())});0")
            }
        }
    }

    private fun resolve(id: String, env: JSONObject) {
        if (id.isEmpty() || closed) return
        val json = env.toString()
        main.post {
            if (closed) return@post
            runtime.evalNb(
                "__sofuu_host_resolve(${JSONObject.quote(id)},${JSONObject.quote(json)});0",
            )
        }
    }

    private fun envelope(action: String, ok: Boolean, code: String? = null): JSONObject {
        val out = JSONObject()
            .put("ok", ok)
            .put("action", action)
            .put("host", "android")
        if (!ok && code != null) out.put("code", code)
        return out
    }

    private fun displayName(uri: Uri): String? {
        var name: String? = null
        try {
            activity.contentResolver.query(
                uri,
                arrayOf(OpenableColumns.DISPLAY_NAME),
                null,
                null,
                null,
            )?.use { cursor ->
                if (cursor.moveToFirst()) {
                    val index = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    if (index >= 0) name = cursor.getString(index)
                }
            }
        } catch (e: Throwable) {
            Log.w(TAG, "display name query failed for $uri", e)
        }
        return name ?: uri.lastPathSegment
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return
        val nm = activity.getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager ?: return
        if (nm.getNotificationChannel(CHANNEL_ID) != null) return
        nm.createNotificationChannel(
            NotificationChannel(CHANNEL_ID, "Sofuu", NotificationManager.IMPORTANCE_DEFAULT).apply {
                description = "Agent notifications and approvals"
            },
        )
    }

    /** Stop capture and drop queued work; call before the runtime is freed. */
    fun close() {
        if (closed) return
        closed = true
        speech.cancel()
        scope.cancel()
    }

    private companion object {
        const val TAG = "sofuu-host"
        const val CHANNEL_ID = "sofuu_v2"
        const val NOTIFY_ID = 7
        const val MAX_BODY = 1_048_576
        val MODEL_EXT = listOf(".gguf", ".safetensors", ".bin")
        const val TAKE_SCRIPT =
            "(typeof __sofuu_host_take==='function'?__sofuu_host_take():'[]')"
    }
}
