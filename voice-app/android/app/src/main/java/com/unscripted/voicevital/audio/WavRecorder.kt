package com.unscripted.voicevital.audio

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.util.Log
import java.io.File
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.sqrt

/** One live meter update, sent about 10 times per second while recording. */
data class LevelUpdate(
    val elapsedSec: Double,
    val levelDb: Float,
    val noiseDb: Float,
    val noiseFloorDb: Float,
    val clipping: Boolean
)

/** What one finished recording measured, used for the on-device quality gate. */
data class RecordingStats(
    val file: File,
    val durationSec: Double,
    val loudnessDb: Double,
    val noiseFloorDb: Double,
    val snrDb: Double,
    val clippingRatio: Double,
    val peak: Double
)

/**
 * Records 16 kHz mono 16-bit PCM straight to a .wav file, the format the WavLM backend expects.
 * The audio is also monitored live so the user can see clipping, a quiet signal and noise.
 */
class WavRecorder(private val sampleRate: Int = 16000) {

    @Volatile
    private var stopRequested = false

    fun stop() {
        stopRequested = true
    }

    @SuppressLint("MissingPermission")
    fun record(outFile: File, maxSeconds: Int, onUpdate: (LevelUpdate) -> Unit): RecordingStats {
        stopRequested = false
        val minBuffer = AudioRecord.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        )
        if (minBuffer <= 0) throw IllegalStateException("This phone cannot record 16 kHz mono audio.")

        val record = AudioRecord(
            MediaRecorder.AudioSource.MIC,
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            max(minBuffer * 2, sampleRate * 2)
        )
        if (record.state != AudioRecord.STATE_INITIALIZED) {
            record.release()
            throw IllegalStateException("Microphone is not available. Close other recording apps.")
        }

        val frames = ArrayList<Float>(maxSeconds * 10)
        var peak = 0.0
        var clippedSamples = 0L
        var totalSamples = 0L
        var zeroReads = 0
        var finalizedBytes = 0L
        var writeError: Exception? = null

        val chunkSamples = (sampleRate / 10).coerceAtLeast(320)
        val buffer = ShortArray(chunkSamples)

        try {
            WavUtils.WavPcmStream(outFile, sampleRate).use { stream ->
                record.startRecording()
                var waitTries = 0
                while (record.recordingState != AudioRecord.RECORDSTATE_RECORDING && waitTries < 20 && !stopRequested) {
                    Thread.sleep(10)
                    waitTries++
                }
                if (record.recordingState != AudioRecord.RECORDSTATE_RECORDING && !stopRequested) {
                    throw IllegalStateException("Microphone did not start recording. Close other audio apps and try again.")
                }

                val start = System.currentTimeMillis()
                var lastEmit = 0L
                while (!stopRequested) {
                    val read = record.read(buffer, 0, buffer.size)
                    if (read < 0) {
                        throw IllegalStateException("Microphone read failed (code $read).")
                    }
                    val now = System.currentTimeMillis()
                    val elapsed = (now - start) / 1000.0
                    if (read == 0) {
                        zeroReads++
                        if (totalSamples == 0L && elapsed >= 3.0) {
                            throw IllegalStateException(
                                "Microphone produced no audio samples. Check mic access or close other recording apps."
                            )
                        }
                        if (elapsed >= maxSeconds) break
                        Thread.sleep(10)
                        continue
                    }

                    var sumSquares = 0.0
                    var blockClipped = 0
                    for (i in 0 until read) {
                        val s = buffer[i].toInt()
                        sumSquares += (s * s).toDouble()
                        val a = if (s == Int.MIN_VALUE) Int.MAX_VALUE else kotlin.math.abs(s)
                        if (a > peak) peak = a.toDouble()
                        if (a >= 32440) {
                            clippedSamples++ // ~0.99 * 32767
                            blockClipped++
                        }
                    }
                    stream.writeSamples(buffer, read)
                    totalSamples += read
                    val rms = sqrt(sumSquares / read)
                    val db = (20.0 * log10(max(rms, 1e-7) / 32768.0)).toFloat()
                    frames.add(db)

                    if (now - lastEmit >= 100) {
                        lastEmit = now
                        val sorted = frames.sorted()
                        val quietCount = max(1, sorted.size / 10)
                        val noiseFloor = sorted.take(quietCount).average().toFloat()
                        val noise = if (frames.size > 5) noiseFloor else -90f
                        val clipRatio = clippedSamples.toDouble() / totalSamples.toDouble()
                        onUpdate(
                            LevelUpdate(
                                elapsedSec = elapsed,
                                levelDb = db,
                                noiseDb = noise,
                                noiseFloorDb = noiseFloor,
                                clipping = blockClipped > 0 || clipRatio > 0.002
                            )
                        )
                    }
                    if (elapsed >= maxSeconds) break
                }
                finalizedBytes = stream.finish()
            }
        } catch (e: Exception) {
            writeError = e
        } finally {
            try {
                if (record.recordingState == AudioRecord.RECORDSTATE_RECORDING) {
                    record.stop()
                }
            } catch (_: Exception) {
            }
            record.release()
        }

        if (writeError != null) {
            outFile.delete()
            throw writeError
        }
        if (totalSamples == 0L) {
            outFile.delete()
            throw IllegalStateException("No audio was captured.")
        }
        val expectedBytes = WavUtils.HEADER_BYTES.toLong() + totalSamples * 2L
        val actualLen = if (outFile.exists()) outFile.length() else 0L
        if (actualLen < expectedBytes || finalizedBytes < expectedBytes) {
            outFile.delete()
            throw IllegalStateException(
                "Recording file was incomplete on disk (expected=$expectedBytes, actual=$actualLen)."
            )
        }

        Log.i(
            "VoiceVital",
            "WavRecorder saved ${outFile.name}: samples=$totalSamples bytes=$actualLen zeroReads=$zeroReads"
        )

        val sortedFrames = frames.sorted()
        val quiet = sortedFrames.take(max(1, sortedFrames.size / 10)).average()
        val loud = sortedFrames.drop((sortedFrames.size * 0.05).toInt()).average()
        val duration = totalSamples.toDouble() / sampleRate
        return RecordingStats(
            file = outFile,
            durationSec = duration,
            loudnessDb = loud,
            noiseFloorDb = quiet,
            snrDb = loud - quiet,
            clippingRatio = clippedSamples.toDouble() / totalSamples.toDouble(),
            peak = peak / 32768.0
        )
    }
}
