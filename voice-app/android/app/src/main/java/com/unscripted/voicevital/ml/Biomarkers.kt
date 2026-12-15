package com.unscripted.voicevital.ml

import kotlin.math.abs
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Acoustic biomarkers computed on the phone, following src/biomarkers.py from the
 * research repo (same frame sizes and formulas). Values are close to the laptop,
 * not bit-identical: the laptop uses librosa, this is a Kotlin port.
 */
data class Biomarkers(
    val durationSec: Double,
    val voicedRatio: Double,
    val pitchMedianHz: Double,
    val pitchRangeHz: Double,
    val pitchStdHz: Double,
    val jitterPct: Double,
    val shimmerPct: Double,
    val hnrDb: Double,
    val speechRateSps: Double,
    val pauseCount: Int,
    val avgPauseSec: Double,
    val spectralFlatness: Double
) {
    fun toMap(): Map<String, Double> = mapOf(
        "duration_sec" to round(durationSec, 2),
        "voiced_ratio" to round(voicedRatio, 3),
        "pitch_median_hz" to round(pitchMedianHz, 1),
        "pitch_range_hz" to round(pitchRangeHz, 1),
        "pitch_std_hz" to round(pitchStdHz, 1),
        "jitter_pct" to round(jitterPct, 2),
        "shimmer_pct" to round(shimmerPct, 2),
        "hnr_db" to round(hnrDb, 2),
        "speech_rate_sps" to round(speechRateSps, 2),
        "pause_count" to pauseCount.toDouble(),
        "avg_pause_sec" to round(avgPauseSec, 2),
        "spectral_flatness" to round(spectralFlatness, 4)
    )

    private fun round(value: Double, places: Int): Double {
        val factor = when (places) {
            1 -> 10.0
            2 -> 100.0
            3 -> 1000.0
            4 -> 10000.0
            else -> 1.0
        }
        return kotlin.math.round(value * factor) / factor
    }
}

object BiomarkerExtractor {
    private const val FRAME = 1024
    private const val HOP = 256
    private const val YIN_MIN_HZ = 55.0
    private const val YIN_MAX_HZ = 450.0
    private const val TOP_DB = 28.0
    private const val FLATNESS_FFT = 2048
    private const val FLATNESS_HOP = 512

    fun extract(y: FloatArray, sampleRate: Int = 16000): Biomarkers {
        val duration = if (sampleRate > 0) y.size.toDouble() / sampleRate else 0.0
        var peak = 0.0
        for (v in y) if (abs(v.toDouble()) > peak) peak = abs(v.toDouble())
        if (duration < 0.2 || peak < 1e-6) {
            return Biomarkers(duration, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0)
        }

        val rmsFrames = rmsFrames(y, FRAME, HOP)
        val f0 = pitchTrack(y, sampleRate)

        val n = min(rmsFrames.size, f0.size)
        val ampThreshold = max(
            Fft.percentile(rmsFrames.sortedArray(), 0.25) * 1.2,
            (rmsFrames.maxOrNull() ?: 0.0) * 0.06
        )
        val voiced = BooleanArray(n) { i ->
            rmsFrames[i] > ampThreshold && f0[i] > 60.0 && f0[i] < 430.0
        }
        val voicedRatio = if (n > 0) voiced.count { it }.toDouble() / n else 0.0

        val f0v = (0 until n).filter { voiced[it] }.map { f0[it] }.sorted()
        val pitchMedian = if (f0v.size >= 4) Fft.percentile(f0v.toDoubleArray(), 0.5) else 0.0
        val pitchRange = if (f0v.size >= 4) {
            Fft.percentile(f0v.toDoubleArray(), 0.9) - Fft.percentile(f0v.toDoubleArray(), 0.1)
        } else 0.0
        val pitchStd = if (f0v.size >= 4) std(f0v) else 0.0

        var jitterSum = 0.0
        var jitterN = 0
        for (i in 0 until n - 1) {
            if (voiced[i] && voiced[i + 1] && f0[i] > 0) {
                val diff = abs(f0[i + 1] - f0[i]) / ((f0[i] + f0[i + 1]) * 0.5)
                if (diff < 0.25) {
                    jitterSum += diff * 100.0
                    jitterN++
                }
            }
        }
        val jitter = if (jitterN > 0) jitterSum / jitterN else 0.0

        var shimmerSum = 0.0
        var shimmerN = 0
        for (i in 0 until n - 1) {
            if (voiced[i] && voiced[i + 1] && rmsFrames[i] > 0) {
                val diff = abs(rmsFrames[i + 1] - rmsFrames[i]) /
                    ((rmsFrames[i] + rmsFrames[i + 1]) * 0.5)
                if (diff < 0.5) {
                    shimmerSum += diff * 100.0
                    shimmerN++
                }
            }
        }
        val shimmer = if (shimmerN > 0) shimmerSum / shimmerN else 0.0

        val intervals = splitOnSilence(y, FRAME, HOP, TOP_DB)
        var activeSec = 0.0
        for ((start, end) in intervals) activeSec += (end - start).toDouble() / sampleRate
        val pauses = ArrayList<Double>()
        for (i in 0 until intervals.size - 1) {
            val gap = (intervals[i + 1].first - intervals[i].second).toDouble() / sampleRate
            if (gap >= 0.20) pauses.add(gap)
        }
        val onsets = countOnsets(y, sampleRate)
        val speechRate = if (activeSec > 0.2) onsets / activeSec else 0.0
        val flatness = meanFlatness(y)
        val hnr = hnrDb(y, sampleRate, FRAME, HOP)

        return Biomarkers(
            durationSec = duration,
            voicedRatio = voicedRatio,
            pitchMedianHz = pitchMedian,
            pitchRangeHz = pitchRange,
            pitchStdHz = pitchStd,
            jitterPct = jitter,
            shimmerPct = shimmer,
            hnrDb = hnr,
            speechRateSps = speechRate,
            pauseCount = pauses.size,
            avgPauseSec = if (pauses.isNotEmpty()) pauses.average() else 0.0,
            spectralFlatness = flatness
        )
    }

    // ---------------------------------------------------------------- frames

    private fun rmsFrames(y: FloatArray, frame: Int, hop: Int): DoubleArray {
        val count = 1 + y.size / hop
        val out = DoubleArray(count)
        val half = frame / 2
        for (i in 0 until count) {
            val start = i * hop - half
            var acc = 0.0
            for (k in 0 until frame) {
                val idx = start + k
                val v = if (idx in y.indices) y[idx].toDouble() else 0.0
                acc += v * v
            }
            out[i] = sqrt(acc / frame)
        }
        return out
    }

    private fun frameSlice(y: FloatArray, start: Int, length: Int): DoubleArray {
        val out = DoubleArray(length)
        for (k in 0 until length) {
            val idx = start + k
            if (idx in y.indices) out[k] = y[idx].toDouble()
        }
        return out
    }

    // ---------------------------------------------------------------- pitch

    // YIN cumulative mean normalized difference and parabolic lag refinement.
    private fun pitchTrack(y: FloatArray, sampleRate: Int): DoubleArray {
        val low = (sampleRate / YIN_MAX_HZ).toInt()
        val high = min(FRAME - 1, kotlin.math.ceil(sampleRate / YIN_MIN_HZ).toInt())
        return DoubleArray(1 + y.size / HOP) { i ->
            val frame = frameSlice(y, i * HOP - FRAME / 2, FRAME)
            val ac = Fft.autocorrelation(frame, high + 1)
            if (ac[0] < 1e-12) return@DoubleArray YIN_MAX_HZ
            val diff = DoubleArray(high + 1)
            var prefix = 0.0
            var total = 0.0
            for (lag in 1..high) {
                prefix += frame[lag - 1] * frame[lag - 1]
                val d = 2 * (ac[0] - ac[lag]) - if (lag == 1) 0.0 else prefix
                total += d
                diff[lag] = d * lag / max(1e-30, total)
            }
            var best = low
            for (lag in low..high) {
                if (diff[lag] < diff[best]) best = lag
                if (diff[lag] < .1 && (lag == low || diff[lag] < diff[lag-1]) &&
                    (lag == high || diff[lag] <= diff[lag+1])) {
                    best = lag
                    break
                }
            }
            var period = best.toDouble()
            if (best > low && best < high) {
                val left = diff[best-1]
                val right = diff[best+1]
                val shift = (left - right) / (2 * (left + right - 2 * diff[best]))
                if (abs(shift) <= 1.0) period += shift
            }
            sampleRate / period
        }
    }

    // ---------------------------------------------------------------- HNR

    /** Same estimator as biomarkers._estimate_hnr_db: median over voiced frames. */
    private fun hnrDb(y: FloatArray, sampleRate: Int, frame: Int, hop: Int): Double {
        if (y.size < frame) return 0.0
        val minLag = max(1, sampleRate / 450)
        val maxLag = min(frame / 2, sampleRate / 60)
        if (maxLag <= minLag) return 0.0
        val window = Fft.hann(frame)
        val values = ArrayList<Double>()
        var start = 0
        while (start + frame <= y.size) {
            val buf = DoubleArray(frame) { i -> y[start + i] * window[i] }
            var energy = 0.0
            for (v in buf) energy += v * v
            if (energy >= 1e-6) {
                val acf = Fft.autocorrelation(buf, frame)
                if (acf[0] > 0) {
                    var rMax = 0.0
                    for (lag in minLag..maxLag) {
                        val n = acf[lag] / acf[0]
                        if (n > rMax) rMax = n
                    }
                    if (rMax > 0.15 && rMax < 0.999) {
                        values.add(10.0 * log10(rMax / (1.0 - rMax)))
                    }
                }
            }
            start += hop
        }
        if (values.isEmpty()) return 0.0
        values.sort()
        return Fft.percentile(values.toDoubleArray(), 0.5)
    }

    // ---------------------------------------------------------------- pauses and rate

    /** Rough version of librosa.effects.split(top_db=28): energy intervals above the floor. */
    private fun splitOnSilence(
        y: FloatArray,
        frame: Int,
        hop: Int,
        topDb: Double
    ): List<Pair<Int, Int>> {
        val db = rmsFrames(y, frame, hop).map { 20 * log10(max(it, 1e-5)) }
        val count = db.size
        val maxDb = db.max()
        val threshold = maxDb - topDb
        val intervals = ArrayList<Pair<Int, Int>>()
        var i = 0
        while (i < count) {
            if (db[i] <= threshold) {
                i++
                continue
            }
            var j = i
            while (j < count && db[j] > threshold) j++
            val start = i * hop
            val end = min(y.size, j * hop)
            if (end > start) intervals.add(start to end)
            i = j
        }
        return intervals
    }

    // Positive spectral flux over Slaney-normalized mel bands, then local peak picking.
    private fun countOnsets(y: FloatArray, sampleRate: Int): Int {
        val fft = 2048
        val bands = 128
        val hop = HOP
        val count = 1 + y.size / hop
        val hzPerBin = sampleRate.toDouble() / fft
        val melStep = kotlin.math.ln(6.4) / 27
        val top = 15 + kotlin.math.ln(sampleRate / 2000.0) / melStep
        val edges = DoubleArray(bands + 2) { i ->
            val mel = top * i / (bands + 1)
            if (mel < 15) 1000 * mel / 15 else 1000 * kotlin.math.exp((mel - 15) * melStep)
        }
        val starts = IntArray(bands) { (edges[it] / hzPerBin).toInt() + 1 }
        val weights = Array(bands) { j ->
            val a = edges[j]
            val b = edges[j+1]
            val c = edges[j+2]
            DoubleArray((c / hzPerBin).toInt() - starts[j] + 1) { k ->
                val hz = (starts[j] + k) * hzPerBin
                2 * min((hz-a)/(b-a), (c-hz)/(c-b)) / (c-a)
            }
        }
        val window = Fft.hann(fft)
        var peak = -100.0
        val db = Array(count) { i ->
            val frame = frameSlice(y, i * hop - fft / 2, fft)
            for (j in frame.indices) frame[j] *= window[j]
            val power = Fft.powerSpectrum(frame)
            DoubleArray(bands) { j ->
                var sum = 0.0
                for (k in weights[j].indices) sum += weights[j][k] * power[starts[j]+k]
                val value = 10 * log10(max(1e-10, sum))
                peak = max(peak, value)
                value
            }
        }
        val env = DoubleArray(count)
        val offset = fft / (2 * hop)
        for (i in 1 until count - offset) {
            for (j in 0 until bands) env[i+offset] += max(0.0, db[i][j] - max(peak - 80, db[i-1][j]))
        }
        val delta = .07 * env.max()
        if (delta == 0.0) return 0
        val radius = (sampleRate * .1 / hop).toInt()
        val wait = (sampleRate * .03 / hop).toInt()
        var last = -wait - 1
        var peaks = 0
        for (i in env.indices) {
            if (i <= last + wait || (i > 0 && env[i] < env[i-1])) continue
            val start = max(0, i-radius)
            val end = min(count, i+radius+1)
            var sum = 0.0
            for (j in start until end) sum += env[j]
            if (env[i] >= sum / (end-start) + delta) {
                peaks++
                last = i
            }
        }
        return peaks
    }

    private fun meanFlatness(y: FloatArray): Double {
        if (y.size < FLATNESS_FFT) return 0.0
        val window = Fft.hann(FLATNESS_FFT)
        var sum = 0.0
        var frames = 0
        var start = -FLATNESS_FFT / 2
        while (start + FLATNESS_FFT / 2 <= y.size) {
            val buf = frameSlice(y, start, FLATNESS_FFT)
            for (i in buf.indices) buf[i] *= window[i]
            sum += Fft.flatness(Fft.powerSpectrum(buf))
            frames++
            start += FLATNESS_HOP
        }
        return if (frames > 0) sum / frames else 0.0
    }

    private fun std(values: List<Double>): Double {
        if (values.size < 2) return 0.0
        val mean = values.average()
        var acc = 0.0
        for (v in values) acc += (v - mean) * (v - mean)
        return sqrt(acc / values.size)
    }
}
