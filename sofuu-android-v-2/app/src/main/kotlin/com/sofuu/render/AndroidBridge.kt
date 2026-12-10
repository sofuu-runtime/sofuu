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
import com.sofuu.engine.SofuuBridge
import com.sofuu.engine.Speech
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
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
    private var closed = false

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
            "chat.send", "chat.cancel", "chat.approve", "chat.loadsession",
            "chat.listsessions", "chat.newsession",
            "host.pair", "host.switchprofile", "host.reconnect", "host.status",
            "models.importsaf", "models.selectprofile" ->
                resolve(id, envelope(action, false, "E_CHAT_BACKEND_UNAVAILABLE")
                    .put("message", "the v2 engine backend is not wired yet; use the local session store"))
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

    private fun settingsGet(id: String, action: String) {
        val all = JSONObject()
        for ((k, v) in prefs.all) all.put(k, v)
        resolve(id, envelope(action, true).put("settings", all))
    }

    private fun settingsSet(id: String, action: String, args: JSONObject) {
        val editor = prefs.edit()
        args.optJSONObject("settings")?.let { settings ->
            settings.keys().forEach { key ->
                val value = settings.get(key)
                when (value) {
                    is Boolean -> editor.putBoolean(key, value)
                    is Int -> editor.putInt(key, value)
                    is Long -> editor.putLong(key, value)
                    is Number -> editor.putFloat(key, value.toFloat())
                    else -> editor.putString(key, value.toString())
                }
            }
        }
        args.optString("key").takeIf { it.isNotEmpty() }?.let { key ->
            editor.putString(key, args.optString("value"))
        }
        editor.apply()
        resolve(id, envelope(action, true))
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
