package com.unscripted.voicevital

import com.unscripted.voicevital.audio.WavReader
import com.unscripted.voicevital.audio.WavUtils
import com.unscripted.voicevital.ml.QualityGate
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import kotlin.math.sin
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class WavRoundTripTest {
    @get:Rule
    val tmp = TemporaryFolder()

    @Test
    fun streamWriteAndPatchHeader_roundTrips30sThroughWavReader() {
        val sampleRate = 16000
        val totalSamples = sampleRate * 30
        val file = tmp.newFile("recorded_30s.wav")

        val byteBuf = ByteArray(1600 * 2)
        FileOutputStream(file, false).use { rawOut ->
            BufferedOutputStream(rawOut, 16384).use { out ->
                out.write(WavUtils.headerBytes(sampleRate, 0))
                var idx = 0
                while (idx < totalSamples) {
                    val count = minOf(1600, totalSamples - idx)
                    var b = 0
                    for (i in 0 until count) {
                        val s = (sin(2.0 * Math.PI * 220.0 * (idx + i) / sampleRate) * 10000.0).toInt()
                        byteBuf[b] = (s and 0xFF).toByte()
                        byteBuf[b + 1] = ((s shr 8) and 0xFF).toByte()
                        b += 2
                    }
                    out.write(byteBuf, 0, b)
                    idx += count
                }
                out.flush()
            }
        }
        WavUtils.patchHeader(file, sampleRate, totalSamples * 2)

        val loaded = WavReader.readMono16k(file, targetRate = 16000, maxSeconds = 30.0)
        assertEquals(totalSamples, loaded.size)

        val quality = QualityGate.check(loaded, sampleRate, "voice")
        assertTrue("Expected quality pass, got ${quality.issues}", quality.passed)
    }

    @Test
    fun readSelftestAsset_passesQualityGate() {
        val asset = File("src/main/assets/selftest.wav")
        if (!asset.exists()) return
        val loaded = WavReader.readMono16k(asset, targetRate = 16000, maxSeconds = 30.0)
        assertTrue(loaded.size > 16000)
        val quality = QualityGate.check(loaded, 16000, "voice")
        assertTrue("Expected selftest pass, got ${quality.issues}", quality.passed)
    }

    @Test
    fun wavPcmStream_singleFdWriteAndFinish_roundTrips30sThroughWavReader() {
        val sampleRate = 16000
        val totalSamples = sampleRate * 30
        val file = tmp.newFile("stream_30s.wav")
        val chunk = ShortArray(1600)

        val actualBytes = WavUtils.WavPcmStream(file, sampleRate).use { stream ->
            var idx = 0
            while (idx < totalSamples) {
                val count = minOf(chunk.size, totalSamples - idx)
                for (i in 0 until count) {
                    chunk[i] = (sin(2.0 * Math.PI * 220.0 * (idx + i) / sampleRate) * 10000.0)
                        .toInt()
                        .toShort()
                }
                stream.writeSamples(chunk, count)
                idx += count
            }
            stream.finish()
        }

        assertEquals(WavUtils.HEADER_BYTES.toLong() + totalSamples * 2L, actualBytes)
        assertEquals(actualBytes, file.length())

        val loaded = WavReader.readMono16k(file, targetRate = 16000, maxSeconds = 30.0)
        assertEquals(totalSamples, loaded.size)

        val quality = QualityGate.check(loaded, sampleRate, "voice")
        assertTrue("Expected quality pass, got ${quality.issues}", quality.passed)
    }

    @Test
    fun wavPcmStream_zeroSamples_throwsInsteadOfReturningEmptyWav() {
        val file = tmp.newFile("empty_stream.wav")
        val msg = runCatching {
            WavUtils.WavPcmStream(file, 16000).use { stream ->
                stream.finish()
            }
        }.exceptionOrNull()?.message ?: ""
        assertTrue("Expected no audio samples error, got: $msg", msg.contains("No audio samples"))
    }

    @Test
    fun empty44ByteWavFile_throwsNoSamplesMessage() {
        val empty = tmp.newFile("empty_44.wav")
        empty.writeBytes(WavUtils.headerBytes(16000, 0))
        val msg = runCatching { WavReader.readMono16k(empty) }.exceptionOrNull()?.message ?: ""
        assertTrue("Expected no samples diagnostic, got: $msg", msg.contains("has no samples"))
    }

    @Test
    fun invalidWavFile_throwsInformativeMessage() {
        val bad = tmp.newFile("bad.wav")
        bad.writeBytes("ftypM4A ".toByteArray() + ByteArray(64))
        val msg = runCatching { WavReader.readMono16k(bad) }.exceptionOrNull()?.message ?: ""
        assertTrue("Expected header diagnostic, got: $msg", msg.contains("header="))
    }
}
