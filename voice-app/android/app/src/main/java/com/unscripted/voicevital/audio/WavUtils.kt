package com.unscripted.voicevital.audio

import java.io.Closeable
import java.io.File
import java.io.RandomAccessFile

/** Minimal mono 16-bit PCM WAV writer: 44-byte header, then little-endian samples. */
object WavUtils {
    const val HEADER_BYTES = 44

    fun headerBytes(sampleRate: Int, dataBytes: Int): ByteArray {
        val channels = 1
        val bitsPerSample = 16
        val byteRate = sampleRate * channels * bitsPerSample / 8
        val blockAlign = channels * bitsPerSample / 8
        val header = ByteArray(HEADER_BYTES)
        writeAscii(header, 0, "RIFF")
        writeIntLe(header, 4, dataBytes + 36)
        writeAscii(header, 8, "WAVE")
        writeAscii(header, 12, "fmt ")
        writeIntLe(header, 16, 16)
        writeShortLe(header, 20, 1) // PCM
        writeShortLe(header, 22, channels)
        writeIntLe(header, 24, sampleRate)
        writeIntLe(header, 28, byteRate)
        writeShortLe(header, 32, blockAlign)
        writeShortLe(header, 34, bitsPerSample)
        writeAscii(header, 36, "data")
        writeIntLe(header, 40, dataBytes)
        return header
    }

    fun writePcm16Wav(file: File, samples: ShortArray, sampleRate: Int) {
        val bytes = ByteArray(samples.size * 2)
        var i = 0
        for (s in samples) {
            bytes[i] = (s.toInt() and 0xFF).toByte()
            bytes[i + 1] = ((s.toInt() shr 8) and 0xFF).toByte()
            i += 2
        }
        file.outputStream().use { out ->
            out.write(headerBytes(sampleRate, bytes.size))
            out.write(bytes)
        }
    }

    /** Writes the header of a file that already contains PCM data after byte 44. */
    fun patchHeader(file: File, sampleRate: Int, dataBytes: Int) {
        RandomAccessFile(file, "rw").use { raf ->
            raf.seek(0)
            raf.write(headerBytes(sampleRate, dataBytes))
        }
    }

    private fun writeAscii(target: ByteArray, offset: Int, text: String) {
        for ((i, c) in text.withIndex()) target[offset + i] = c.code.toByte()
    }

    private fun writeIntLe(target: ByteArray, offset: Int, value: Int) {
        target[offset] = (value and 0xFF).toByte()
        target[offset + 1] = ((value shr 8) and 0xFF).toByte()
        target[offset + 2] = ((value shr 16) and 0xFF).toByte()
        target[offset + 3] = ((value shr 24) and 0xFF).toByte()
    }

    private fun writeShortLe(target: ByteArray, offset: Int, value: Int) {
        target[offset] = (value and 0xFF).toByte()
        target[offset + 1] = ((value shr 8) and 0xFF).toByte()
    }

    /**
     * Streams 16-bit mono PCM chunks and patches the WAV header on the same open file descriptor
     * so the file never needs to be closed and reopened by path.
     */
    class WavPcmStream(
        private val file: File,
        private val sampleRate: Int,
        bufferBytes: Int = 16384
    ) : Closeable {
        private val raf: RandomAccessFile
        private val buf = ByteArray(bufferBytes.coerceAtLeast(2))
        private var bufPos = 0
        var totalSamples: Long = 0L
            private set
        private var finalized = false

        init {
            file.parentFile?.mkdirs()
            raf = RandomAccessFile(file, "rw")
            try {
                raf.setLength(0L)
                raf.write(headerBytes(sampleRate, 0))
            } catch (e: Exception) {
                runCatching { raf.close() }
                throw e
            }
        }

        fun writeSamples(samples: ShortArray, count: Int) {
            if (count <= 0) return
            for (i in 0 until count) {
                if (bufPos + 2 > buf.size) {
                    raf.write(buf, 0, bufPos)
                    bufPos = 0
                }
                val s = samples[i].toInt()
                buf[bufPos++] = (s and 0xFF).toByte()
                buf[bufPos++] = ((s shr 8) and 0xFF).toByte()
            }
            totalSamples += count
        }

        fun finish(): Long {
            if (bufPos > 0) {
                raf.write(buf, 0, bufPos)
                bufPos = 0
            }
            val dataBytesLong = totalSamples * 2L
            if (dataBytesLong <= 0L) {
                throw IllegalStateException("No audio samples were written to ${file.name}.")
            }
            if (dataBytesLong > Int.MAX_VALUE) {
                throw IllegalStateException("Recording exceeded maximum WAV size.")
            }
            val dataBytes = dataBytesLong.toInt()
            raf.seek(0L)
            raf.write(headerBytes(sampleRate, dataBytes))
            raf.fd.sync()
            val actualLen = raf.length()
            val expectedLen = HEADER_BYTES.toLong() + dataBytesLong
            if (actualLen < expectedLen) {
                throw IllegalStateException(
                    "WAV file is incomplete on disk (expected=$expectedLen, actual=$actualLen)."
                )
            }
            finalized = true
            return actualLen
        }

        override fun close() {
            try {
                if (!finalized && bufPos > 0) {
                    runCatching { raf.write(buf, 0, bufPos) }
                    bufPos = 0
                }
            } finally {
                raf.close()
            }
        }
    }
}
