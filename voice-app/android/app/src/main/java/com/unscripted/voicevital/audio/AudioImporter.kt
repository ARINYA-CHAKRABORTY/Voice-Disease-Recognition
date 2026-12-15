package com.unscripted.voicevital.audio

import android.content.Context
import android.media.AudioFormat
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import java.io.ByteArrayOutputStream
import java.io.File
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Turns a picked audio file into a 16 kHz mono WAV the backend/local engine can read.
 * Imported WAV files use the same conversion for both engines.
 * m4a / mp3 / 3gp files are decoded with MediaCodec, downmixed and resampled here.
 */
object AudioImporter {
    private const val TARGET_SR = 16000
    private const val MAX_DECODE_SECONDS = 32

    fun import(context: Context, uri: Uri, outFile: File): File {
        if (isSupportedPcmWav(context, uri)) {
            try {
                context.contentResolver.openInputStream(uri)?.use { input ->
                    outFile.outputStream().use { output ->
                        val buffer = ByteArray(65536)
                        var count = 0
                        while (true) {
                            val n = input.read(buffer)
                            if (n < 0) break
                            count += n
                            require(count <= 25 * 1024 * 1024) { "Choose a WAV file smaller than 25 MB." }
                            output.write(buffer, 0, n)
                        }
                    }
                } ?: throw IllegalStateException("Cannot open the selected file.")
                // Send the same 16 kHz PCM to either engine.
                val mono = WavReader.readMono16k(outFile)
                val pcm = ShortArray(mono.size) { (mono[it] * 32768f).roundToInt().coerceIn(-32768,32767).toShort() }
                WavUtils.writePcm16Wav(outFile, pcm, TARGET_SR)
                return outFile
            } catch (e: Exception) {
                outFile.delete()
                throw e
            }
        }
        return try {
            decodeToWav(context, uri, outFile)
        } catch (e: Exception) {
            outFile.delete()
            throw e
        }
    }

    private fun isSupportedPcmWav(context: Context, uri: Uri): Boolean = runCatching {
        val hdr = ByteArray(44)
        context.contentResolver.openInputStream(uri)?.use { input ->
            val n = input.read(hdr)
            if (n < 12) return@runCatching false
            if (String(hdr, 0, 4, Charsets.US_ASCII) != "RIFF" ||
                String(hdr, 8, 4, Charsets.US_ASCII) != "WAVE"
            ) return@runCatching false
            if (n >= 22 && String(hdr, 12, 4, Charsets.US_ASCII) == "fmt ") {
                val audioFormat = (hdr[20].toInt() and 0xFF) or ((hdr[21].toInt() and 0xFF) shl 8)
                audioFormat == 1 || audioFormat == 3 || audioFormat == 0xFFFE
            } else {
                true
            }
        } ?: false
    }.getOrDefault(false)

    private fun decodeToWav(context: Context, uri: Uri, outFile: File): File {
        val extractor = MediaExtractor()
        var codec: MediaCodec? = null
        try {
            extractor.setDataSource(context, uri, null)
            var trackIndex = -1
            var format: MediaFormat? = null
            for (i in 0 until extractor.trackCount) {
                val f = extractor.getTrackFormat(i)
                if (f.getString(MediaFormat.KEY_MIME)?.startsWith("audio/") == true) {
                    trackIndex = i
                    format = f
                    break
                }
            }
            if (trackIndex < 0 || format == null) throw IllegalStateException("No audio track in this file.")
            extractor.selectTrack(trackIndex)

            val mime = format.getString(MediaFormat.KEY_MIME)
                ?: throw IllegalStateException("Unknown audio format.")
            var srcRate = format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
            var srcChannels = format.getInteger(MediaFormat.KEY_CHANNEL_COUNT).coerceAtLeast(1)
            var pcmEncoding = if (format.containsKey(MediaFormat.KEY_PCM_ENCODING)) {
                format.getInteger(MediaFormat.KEY_PCM_ENCODING)
            } else {
                AudioFormat.ENCODING_PCM_16BIT
            }

            val decoder = MediaCodec.createDecoderByType(mime)
            codec = decoder
            decoder.configure(format, null, null, 0)
            decoder.start()

            val pcm = ByteArrayOutputStream()
            val info = MediaCodec.BufferInfo()
            var inputDone = false
            var outputDone = false
            var guard = 0
            while (!outputDone && guard < 1_000_000) {
                guard++
                if (!inputDone) {
                    val inIndex = decoder.dequeueInputBuffer(10_000)
                    if (inIndex >= 0) {
                        val buffer = decoder.getInputBuffer(inIndex)
                        if (buffer == null) {
                            inputDone = true
                        } else {
                            val size = extractor.readSampleData(buffer, 0)
                            if (size < 0) {
                                decoder.queueInputBuffer(
                                    inIndex, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM
                                )
                                inputDone = true
                            } else {
                                decoder.queueInputBuffer(inIndex, 0, size, extractor.sampleTime, 0)
                                extractor.advance()
                            }
                        }
                    }
                }
                val outIndex = decoder.dequeueOutputBuffer(info, 10_000)
                if (outIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    val outFmt = decoder.outputFormat
                    if (outFmt.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
                        srcRate = outFmt.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                    }
                    if (outFmt.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
                        srcChannels = outFmt.getInteger(MediaFormat.KEY_CHANNEL_COUNT).coerceAtLeast(1)
                    }
                    if (outFmt.containsKey(MediaFormat.KEY_PCM_ENCODING)) {
                        pcmEncoding = outFmt.getInteger(MediaFormat.KEY_PCM_ENCODING)
                    }
                } else if (outIndex >= 0) {
                    val buffer = decoder.getOutputBuffer(outIndex)
                    if (buffer != null && info.size > 0) {
                        buffer.position(info.offset)
                        buffer.limit(info.offset + info.size)
                        val chunk = ByteArray(info.size)
                        buffer.get(chunk)
                        pcm.write(chunk)
                    }
                    decoder.releaseOutputBuffer(outIndex, false)
                    val bytesPerSample = if (pcmEncoding == AudioFormat.ENCODING_PCM_FLOAT) 4 else 2
                    require(srcRate in 1000..384000 && srcChannels in 1..8)
                    val maxBytes = MAX_DECODE_SECONDS * srcRate * srcChannels * bytesPerSample
                    require(pcm.size() <= 32 * 1024 * 1024) { "Audio format requires too much memory." }
                    if (pcm.size() >= maxBytes || (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                        outputDone = true
                    }
                }
            }
            decoder.stop()

            val raw = pcm.toByteArray()
            val bytesPerSample = if (pcmEncoding == AudioFormat.ENCODING_PCM_FLOAT) 4 else 2
            val frameBytes = bytesPerSample * srcChannels
            val frameCount = raw.size / frameBytes
            if (frameCount <= 0) throw IllegalStateException("The file has no decodable audio.")

            val mono = FloatArray(frameCount)
            if (pcmEncoding == AudioFormat.ENCODING_PCM_FLOAT) {
                for (i in 0 until frameCount) {
                    var acc = 0f
                    for (c in 0 until srcChannels) {
                        val off = (i * srcChannels + c) * 4
                        val bits = (raw[off].toInt() and 0xFF) or
                            ((raw[off + 1].toInt() and 0xFF) shl 8) or
                            ((raw[off + 2].toInt() and 0xFF) shl 16) or
                            ((raw[off + 3].toInt() and 0xFF) shl 24)
                        val f = Float.fromBits(bits)
                        acc += if (f.isFinite()) f * 32767f else 0f
                    }
                    mono[i] = acc / srcChannels
                }
            } else {
                for (i in 0 until frameCount) {
                    var acc = 0f
                    for (c in 0 until srcChannels) {
                        val off = (i * srcChannels + c) * 2
                        val lo = raw[off].toInt() and 0xFF
                        val hi = raw[off + 1].toInt()
                        acc += ((hi shl 8) or lo).toShort().toFloat()
                    }
                    mono[i] = acc / srcChannels
                }
            }

            val samples = if (srcRate != TARGET_SR) WavReader.resample(mono, srcRate, TARGET_SR) else mono
            val shorts = ShortArray(samples.size) { samples[it].roundToInt().coerceIn(-32768, 32767).toShort() }

            WavUtils.writePcm16Wav(outFile, shorts, TARGET_SR)
            return outFile
        } finally {
            try {
                codec?.release()
            } catch (_: Exception) {
            }
            extractor.release()
        }
    }

}
