package com.sofuu.engine

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.util.Log
import org.json.JSONObject
import kotlin.math.sqrt

/**
 * Microphone capture for the v2 VoiceOrb.
 *
 * The composer wants a live `0.0..1.0` amplitude, not a file: this records
 * 16 kHz mono PCM16 and reports the RMS of every read chunk at ~30 Hz. The
 * samples stay in memory only; nothing is uploaded and nothing is written
 * to disk. `stop()` returns the measured duration/peak so the UI can prove
 * the orb fell back to 0% instead of pretending the mic kept running.
 *
 * Format is deliberately the same one `EmuHostBridge` reports
 * (`s16le`, 16 kHz, mono) so a screen written against the emulator behaves
 * identically on a device.
 */
class Speech(private val onAmplitude: (Float) -> Unit) {

    private var record: AudioRecord? = null
    private var thread: Thread? = null

    @Volatile private var running = false
    @Volatile private var startedAt = 0L
    @Volatile private var peak = 0.0

    val isRecording: Boolean get() = running

    /** Start capture. The caller must already hold RECORD_AUDIO. */
    @SuppressLint("MissingPermission")
    fun start(): Boolean {
        if (running) return false
        val min = AudioRecord.getMinBufferSize(
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        )
        if (min <= 0) return false
        val bufferBytes = maxOf(min, SAMPLE_RATE / 10 * 2) // ≥100 ms
        val recorder = try {
            AudioRecord(
                MediaRecorder.AudioSource.MIC,
                SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
                bufferBytes,
            )
        } catch (e: Throwable) {
            Log.w(TAG, "AudioRecord unavailable: ${e.message}")
            return false
        }
        if (recorder.state != AudioRecord.STATE_INITIALIZED) {
            runCatching { recorder.release() }
            return false
        }
        return try {
            recorder.startRecording()
            record = recorder
            running = true
            startedAt = System.currentTimeMillis()
            peak = 0.0
            thread = Thread({ pump(recorder, bufferBytes) }, "sofuu-mic").apply {
                isDaemon = true
                start()
            }
            true
        } catch (e: Throwable) {
            Log.w(TAG, "startRecording failed: ${e.message}")
            runCatching { recorder.release() }
            record = null
            running = false
            false
        }
    }

    private fun pump(recorder: AudioRecord, bufferBytes: Int) {
        val buf = ShortArray(bufferBytes / 2)
        var lastReport = 0L
        try {
            while (running) {
                val read = recorder.read(buf, 0, buf.size)
                if (read <= 0) {
                    if (read == AudioRecord.ERROR_INVALID_OPERATION ||
                        read == AudioRecord.ERROR_BAD_VALUE
                    ) {
                        break
                    }
                    continue
                }
                var sum = 0.0
                for (i in 0 until read) {
                    val v = buf[i] / 32768.0
                    sum += v * v
                }
                val rms = sqrt(sum / read) * 3.2
                val amp = rms.coerceIn(0.0, 1.0)
                if (amp > peak) peak = amp
                val now = System.currentTimeMillis()
                if (now - lastReport >= REPORT_MS) {
                    lastReport = now
                    onAmplitude(amp.toFloat())
                }
            }
        } catch (e: Throwable) {
            Log.w(TAG, "mic pump stopped: ${e.message}")
        } finally {
            onAmplitude(0f)
        }
    }

    /** Stop capture and return the measured envelope. */
    fun stop(): JSONObject {
        running = false
        val recorder = record
        record = null
        if (recorder != null) {
            runCatching { recorder.stop() }
            runCatching { recorder.release() }
        }
        thread?.let { runCatching { it.join(350) } }
        thread = null
        onAmplitude(0f)
        val ms = if (startedAt == 0L) 0L else (System.currentTimeMillis() - startedAt)
        startedAt = 0L
        return JSONObject()
            .put("stopped", true)
            .put("durationMs", ms)
            .put("peak", peak)
            .put("format", "s16le")
            .put("sampleRate", SAMPLE_RATE)
            .put("channels", 1)
    }

    fun cancel() {
        stop()
    }

    private companion object {
        const val TAG = "sofuu-voice"
        const val SAMPLE_RATE = 16_000
        const val REPORT_MS = 33L
    }
}
