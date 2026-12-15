package com.unscripted.voicevital.ml

import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sin
import kotlin.math.sqrt

/** Small radix-2 FFT plus the few spectrum helpers the app needs. */
object Fft {

    fun fft(re: DoubleArray, im: DoubleArray) {
        val n = re.size
        require(n > 1 && n and (n - 1) == 0) { "FFT length must be a power of two" }
        var j = 0
        for (i in 1 until n) {
            var bit = n shr 1
            while (j and bit != 0) {
                j = j xor bit
                bit = bit shr 1
            }
            j = j or bit
            if (i < j) {
                val t = re[i]; re[i] = re[j]; re[j] = t
                val u = im[i]; im[i] = im[j]; im[j] = u
            }
        }
        var len = 2
        while (len <= n) {
            val angle = -2.0 * Math.PI / len
            val wRe = cos(angle)
            val wIm = sin(angle)
            var start = 0
            while (start < n) {
                var curRe = 1.0
                var curIm = 0.0
                for (k in 0 until len / 2) {
                    val a = start + k
                    val b = a + len / 2
                    val tRe = re[b] * curRe - im[b] * curIm
                    val tIm = re[b] * curIm + im[b] * curRe
                    re[b] = re[a] - tRe
                    im[b] = im[a] - tIm
                    re[a] += tRe
                    im[a] += tIm
                    val nextRe = curRe * wRe - curIm * wIm
                    curIm = curRe * wIm + curIm * wRe
                    curRe = nextRe
                }
                start += len
            }
            len = len shl 1
        }
    }

    fun powerSpectrum(frame: DoubleArray): DoubleArray {
        val re = frame.copyOf()
        val im = DoubleArray(frame.size)
        fft(re, im)
        val out = DoubleArray(frame.size / 2 + 1)
        for (i in out.indices) out[i] = re[i] * re[i] + im[i] * im[i]
        return out
    }

    /** Autocorrelation via FFT: same numbers as np.correlate(frame, frame, "full"). */
    fun autocorrelation(frame: DoubleArray, length: Int): DoubleArray {
        var n = 1
        while (n < frame.size * 2) n = n shl 1
        val re = DoubleArray(n)
        val im = DoubleArray(n)
        frame.copyInto(re)
        fft(re, im)
        for (i in 0 until n) {
            val p = re[i] * re[i] + im[i] * im[i]
            re[i] = p
            im[i] = 0.0
        }
        // inverse FFT: conjugate, forward, conjugate, scale
        for (i in 0 until n) im[i] = -im[i]
        fft(re, im)
        for (i in 0 until n) im[i] = -im[i]
        val out = DoubleArray(length.coerceAtMost(n))
        for (i in out.indices) out[i] = re[i] / n
        return out
    }

    /** Geometric mean / arithmetic mean of a power spectrum (librosa spectral_flatness). */
    fun flatness(power: DoubleArray): Double {
        if (power.isEmpty()) return 0.0
        var sum = 0.0
        var logSum = 0.0
        for (p in power) {
            val v = p.coerceAtLeast(1e-10)
            sum += v
            logSum += ln(v)
        }
        val arithmetic = sum / power.size
        val geometric = exp(logSum / power.size)
        return if (arithmetic <= 0.0) 0.0 else (geometric / arithmetic).coerceIn(0.0, 1.0)
    }

    fun hann(n: Int): DoubleArray = DoubleArray(n) { i ->
        0.5 - 0.5 * cos(2.0 * Math.PI * i / n)
    }

    fun rms(samples: DoubleArray): Double {
        if (samples.isEmpty()) return 0.0
        var acc = 0.0
        for (s in samples) acc += s * s
        return sqrt(acc / samples.size)
    }

    fun percentile(sorted: DoubleArray, p: Double): Double {
        if (sorted.isEmpty()) return 0.0
        if (sorted.size == 1) return sorted[0]
        val rank = p * (sorted.size - 1)
        val low = rank.toInt().coerceIn(0, sorted.size - 1)
        val high = (low + 1).coerceAtMost(sorted.size - 1)
        val frac = rank - low
        return sorted[low] * (1 - frac) + sorted[high] * frac
    }
}
