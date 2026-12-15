package com.unscripted.voicevital.audio

import java.io.File
import java.io.RandomAccessFile
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Reads a standard WAV file into 16 kHz mono float samples.
 * Handles 8/16/24/32-bit PCM, 32-bit float, and WAVE_FORMAT_EXTENSIBLE, mono or stereo.
 * Respects the data chunk size (ignoring trailing metadata chunks) and caps at maxSeconds.
 */
object WavReader {
    class WavFormat(val sampleRate: Int, val channels: Int, val bitsPerSample: Int, val isFloat: Boolean)

    private data class DataChunk(val offset: Long, val size: Long)

    fun readMono16k(file: File, targetRate: Int = 16000, maxSeconds: Double = 30.0): FloatArray {
        RandomAccessFile(file, "r").use { raf ->
            val fileLen = raf.length()
            if (fileLen < 44) {
                throw IllegalStateException("This is not a readable WAV file (size=$fileLen bytes).")
            }
            val riff = ByteArray(12)
            raf.readFully(riff)
            val riffTag = String(riff, 0, 4, Charsets.US_ASCII)
            val waveTag = String(riff, 8, 4, Charsets.US_ASCII)
            if (riffTag != "RIFF" || waveTag != "WAVE") {
                throw IllegalStateException(
                    "This is not a readable WAV file (header=${riffTag.replace(Regex("[^ -~]"), "?")}/${waveTag.replace(Regex("[^ -~]"), "?")})."
                )
            }

            var format: WavFormat? = null
            var unsupportedEncoding: Int? = null
            var data: DataChunk? = null
            val seenChunks = ArrayList<String>()
            var pos = 12L
            val hdr = ByteArray(8)
            while (pos + 8 <= fileLen) {
                raf.seek(pos)
                raf.readFully(hdr)
                val id = String(hdr, 0, 4, Charsets.US_ASCII)
                val rawSize = leInt(hdr, 4).toLong() and 0xFFFFFFFFL
                require(seenChunks.size < 1024) { "Too many WAV chunks." }
                seenChunks.add("$id:$rawSize")
                val payloadPos = pos + 8
                val available = (fileLen - payloadPos).coerceAtLeast(0L)
                val chunkSize = min(rawSize, available)

                if (id == "fmt " && chunkSize >= 16) {
                    val fmtBuf = ByteArray(chunkSize.toInt().coerceAtMost(64))
                    raf.readFully(fmtBuf)
                    val audioFormat = leShort(fmtBuf, 0)
                    val channels = leShort(fmtBuf, 2)
                    val rate = leInt(fmtBuf, 4)
                    val bits = leShort(fmtBuf, 14)
                    val subFormat = if (audioFormat == 0xFFFE && fmtBuf.size >= 26) leShort(fmtBuf, 24) else audioFormat
                    val supported = audioFormat == 1 || audioFormat == 3 ||
                        (audioFormat == 0xFFFE && fmtBuf.size >= 26 && (subFormat == 1 || subFormat == 3))
                    if (!supported) {
                        unsupportedEncoding = subFormat
                    } else if (rate > 0) {
                        format = WavFormat(rate, channels, bits, subFormat == 3)
                    }
                } else if (id == "data") {
                    data = DataChunk(payloadPos, chunkSize)
                }

                if (format != null && data != null) break
                val padded = rawSize + (rawSize % 2L)
                if (padded <= 0L && rawSize == 0L) {
                    pos = payloadPos
                } else {
                    pos = payloadPos + padded
                }
            }

            if (unsupportedEncoding != null) {
                throw IllegalStateException("Unsupported WAV audio encoding (format=$unsupportedEncoding).")
            }
            val fmt = format ?: throw IllegalStateException(
                "This is not a readable WAV file (missing fmt chunk; chunks=${seenChunks.joinToString(",")})."
            )
            val chunk = data ?: throw IllegalStateException(
                "No audio data in this WAV file (chunks=${seenChunks.joinToString(",")})."
            )
            require(fmt.channels in 1..8 && fmt.sampleRate in 1000..384000 &&
                (if (fmt.isFloat) fmt.bitsPerSample == 32 else fmt.bitsPerSample in listOf(8,16,24,32))) {
                "Unsupported WAV format."
            }
            val sampleBytes = fmt.bitsPerSample / 8
            val frameBytes = sampleBytes * fmt.channels
            if (sampleBytes <= 0 || frameBytes <= 0) {
                throw IllegalStateException("Unsupported WAV sample format (${fmt.bitsPerSample}-bit).")
            }

            val totalFrames = (chunk.size / frameBytes).coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
            if (totalFrames <= 0) {
                throw IllegalStateException("The WAV file has no samples (data=${chunk.size} bytes).")
            }
            val maxSrcFrames = (fmt.sampleRate * maxSeconds).roundToInt().coerceAtLeast(1)
            val frames = min(totalFrames, maxSrcFrames)

            require(frames.toLong() * frameBytes <= 25L * 1024 * 1024) { "WAV data exceeds 25 MB." }
            val bytes = ByteArray(frames * frameBytes)
            raf.seek(chunk.offset)
            raf.readFully(bytes)

            val mono = FloatArray(frames)
            var bytePos = 0
            for (i in 0 until frames) {
                var acc = 0f
                for (c in 0 until fmt.channels) {
                    acc += readSample(bytes, bytePos, fmt)
                    bytePos += sampleBytes
                }
                mono[i] = acc / fmt.channels
            }
            return if (fmt.sampleRate == targetRate) mono else resample(mono, fmt.sampleRate, targetRate)
        }
    }

    private fun readSample(bytes: ByteArray, offset: Int, format: WavFormat): Float {
        return when {
            format.isFloat && format.bitsPerSample == 32 -> {
                val bits = leInt(bytes, offset)
                val v = Float.fromBits(bits)
                require(v.isFinite()) { "Invalid WAV samples." }
                v
            }
            format.bitsPerSample == 16 -> {
                val raw = leShort(bytes, offset)
                val signed = if (raw >= 32768) raw - 65536 else raw
                signed / 32768f
            }
            format.bitsPerSample == 24 -> {
                val b0 = bytes[offset].toInt() and 0xFF
                val b1 = bytes[offset + 1].toInt() and 0xFF
                val b2 = bytes[offset + 2].toInt()
                val value = (b2 shl 16) or (b1 shl 8) or b0
                value / 8388608f
            }
            format.bitsPerSample == 32 -> leInt(bytes, offset) / 2147483648f
            format.bitsPerSample == 8 -> ((bytes[offset].toInt() and 0xFF) - 128) / 128f
            else -> 0f
        }
    }

    // Windowed sinc low-pass. Cache common fractional phases (e.g. 44.1 -> 16 kHz).
    internal fun resample(input: FloatArray, srcRate: Int, dstRate: Int): FloatArray {
        require(srcRate in 1000..384000 && dstRate > 0)
        val cutoff = minOf(1.0, dstRate.toDouble() / srcRate) * 0.96
        val radius = kotlin.math.ceil(20 / cutoff).toInt()
        val kernels = arrayOfNulls<DoubleArray>(1025)
        return FloatArray(kotlin.math.ceil(input.size.toDouble() * dstRate / srcRate).toInt()) { i ->
            val position = i.toLong() * srcRate
            val base = (position / dstRate).toInt()
            val phase = ((position % dstRate) * 1024.0 / dstRate).roundToInt()
            val weights = kernels[phase] ?: DoubleArray(2 * radius) { j ->
                val x = j - radius + 1 - phase / 1024.0
                val t = Math.PI * x
                val window = 0.42 + 0.5 * kotlin.math.cos(t / radius) + 0.08 * kotlin.math.cos(2 * t / radius)
                window * if (x == 0.0) cutoff else kotlin.math.sin(t * cutoff) / t
            }.also { kernels[phase] = it }
            var sum = 0.0
            val start = base - radius + 1
            for (j in maxOf(0, -start) until minOf(weights.size, input.size - start)) {
                sum += input[start + j] * weights[j]
            }
            sum.toFloat()
        }
    }

    private fun leShort(bytes: ByteArray, offset: Int): Int =
        (bytes[offset].toInt() and 0xFF) or ((bytes[offset + 1].toInt() and 0xFF) shl 8)

    private fun leInt(bytes: ByteArray, offset: Int): Int =
        (bytes[offset].toInt() and 0xFF) or
            ((bytes[offset + 1].toInt() and 0xFF) shl 8) or
            ((bytes[offset + 2].toInt() and 0xFF) shl 16) or
            ((bytes[offset + 3].toInt() and 0xFF) shl 24)
}
