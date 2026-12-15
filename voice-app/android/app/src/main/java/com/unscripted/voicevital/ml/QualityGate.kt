package com.unscripted.voicevital.ml

import kotlin.math.abs
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sqrt

/** Result of the audio quality check, same shape as the server answer. */
data class QualityReport(
    val passed: Boolean,
    val durationSec: Double,
    val peak: Double,
    val loudnessDb: Double,
    val noiseFloorDb: Double,
    val snrDb: Double,
    val clippingRatio: Double,
    val issues: List<String>,
    val advice: List<String>
)

/**
 * Port of check_audio_quality() in backend/api_server.py.
 * Bad audio makes false positives, so this runs before any model.
 */
object QualityGate {
    private const val CLIP_PEAK = 0.99

    fun check(y: FloatArray, sampleRate: Int = 16000, mode: String = "voice"): QualityReport {
        val quietLimit = if (mode == "voice") -45.0 else -40.0
        val noiseLimit = if (mode == "voice") -35.0 else -20.0
        val snrMin = if (mode == "voice") 8.0 else 5.0

        val duration = y.size.toDouble() / sampleRate
        var peak = 0.0
        var clipped = 0L
        for (v in y) {
            val a = abs(v.toDouble())
            if (a > peak) peak = a
            if (a >= CLIP_PEAK) clipped++
        }
        val clipRatio = if (y.isNotEmpty()) clipped.toDouble() / y.size else 0.0

        val frameDb = frameLoudnessDb(y)
        val sorted = frameDb.sortedArray()
        val loud = if (sorted.isNotEmpty()) Fft.percentile(sorted, 0.95) else -120.0
        val quietCount = max(1, sorted.size / 10)
        val noise = if (sorted.isEmpty()) -120.0 else {
            var sum = 0.0
            for (i in 0 until quietCount) sum += sorted[i]
            sum / quietCount
        }
        val snr = loud - noise

        val issues = ArrayList<String>()
        val advice = ArrayList<String>()

        if (duration < 1.0) {
            issues.add("duration_too_short")
            advice.add("Record at least 5 seconds. The full guided take is 30 seconds.")
        } else if (duration < 5.0) {
            issues.add("duration_short")
            advice.add("Aim for 10 to 30 seconds of steady sound for a stable estimate.")
        }
        if (peak < 1e-4) {
            issues.add("silent")
            advice.add("No sound was detected. Check the microphone and try again.")
        } else if (loud < quietLimit) {
            issues.add("too_quiet")
            advice.add("The recording is very quiet. Move closer or speak louder.")
        }
        if (clipRatio > 0.002) {
            issues.add("clipped")
            advice.add("The sound is too loud and distorted. Move a little further away.")
        } else if (peak >= CLIP_PEAK) {
            issues.add("peak_near_full_scale")
            advice.add("The level is at the maximum. Lower the input gain if the sound distorts.")
        }
        if (noise > noiseLimit) {
            issues.add("noisy_background")
            advice.add("Background noise is high. Move to a quiet room.")
        } else if (snr < snrMin) {
            issues.add("low_snr")
            advice.add("The signal is weak against background noise. Move to a quiet room.")
        }

        val blocking = issues.any {
            it in setOf("duration_too_short", "silent", "too_quiet", "clipped")
        }

        return QualityReport(
            passed = !blocking,
            durationSec = round(duration, 2),
            peak = round(peak.coerceAtMost(1.0), 4),
            loudnessDb = round(loud, 1),
            noiseFloorDb = round(noise, 1),
            snrDb = round(snr, 1),
            clippingRatio = round(clipRatio, 5),
            issues = issues,
            advice = if (advice.isEmpty()) listOf("Audio quality is good.") else advice
        )
    }

    private fun frameLoudnessDb(y: FloatArray): DoubleArray {
        val frame = 1024
        val hop = 256
        val count = 1 + y.size / hop
        val out = DoubleArray(count)
        for (i in 0 until count) {
            var acc = 0.0
            val base = i * hop - frame / 2
            for (k in max(0, base) until minOf(y.size, base + frame)) {
                val v = y[k].toDouble()
                acc += v * v
            }
            val rms = sqrt(acc / frame)
            out[i] = 20.0 * log10(max(rms, 1e-8))
        }
        return out
    }

    private fun round(value: Double, places: Int): Double {
        val factor = Math.pow(10.0, places.toDouble())
        return (value * factor).roundToInt() / factor
    }
}
