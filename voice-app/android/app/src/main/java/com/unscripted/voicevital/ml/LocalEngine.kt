package com.unscripted.voicevital.ml

import android.content.Context
import com.unscripted.voicevital.Symptoms
import com.unscripted.voicevital.audio.WavReader
import com.unscripted.voicevital.net.HeadResultDto
import com.unscripted.voicevital.net.QualityDto
import com.unscripted.voicevital.net.ScreenResponseDto
import com.unscripted.voicevital.net.Stage1Dto
import java.io.File
import kotlin.math.roundToInt

/**
 * Offline scoring: WAV -> quality gate -> WavLM (ONNX) -> biomarkers -> triage.
 * The answer has the same shape as the server JSON, so the UI and the Room
 * database handle both paths the same way.
 */
object LocalEngine {
    private const val MAX_SECONDS = 30.0
    private val lock = Any()
    private var scorer: OnnxScorer? = null
    private var meta: ModelMeta? = null

    fun modelReady(context: Context): Boolean =
        ModelFiles.available(context) && ModelMeta.load(context) != null

    fun isLoaded(): Boolean = synchronized(lock) { scorer != null && meta != null }

    /** Loads the model once and keeps it in memory. Call from a background thread. */
    fun prepare(context: Context): ModelMeta = synchronized(lock) {
        meta?.let { return it }
        val loaded = ModelMeta.load(context)
            ?: throw IllegalStateException("heads.json is missing from the app assets.")
        val file = ModelFiles.prepare(context, loaded.sha256)
            ?: error("Offline model missing. Use your configured laptop server or provision the model first.")
        scorer = OnnxScorer(file, loaded)
        meta = loaded
        return loaded
    }

    fun release() = synchronized(lock) {
        scorer?.close()
        scorer = null
        meta = null
    }

    fun analyze(context: Context, wavFile: File, mode: String, symptoms: Symptoms,
                inspectScores: ((Map<String, Double>) -> Unit)? = null): ScreenResponseDto {
        require(mode == "voice" || mode == "cardiac")
        val assetMeta = synchronized(lock) { meta } ?: ModelMeta.load(context)
            ?: throw IllegalStateException("heads.json is missing from the app assets.")
        val audio = WavReader.readMono16k(wavFile, assetMeta.sampleRate)
        if (audio.isEmpty()) throw IllegalStateException("The recording is empty.")
        val maxSamples = (assetMeta.sampleRate * MAX_SECONDS).toInt()
        val wav = if (audio.size > maxSamples) audio.copyOf(maxSamples) else audio

        val quality = QualityGate.check(wav, assetMeta.sampleRate, mode)
        if (!quality.passed) {
            return ScreenResponseDto(
                mode = mode,
                quality = quality.toDto(),
                stage1 = null,
                stage2 = emptyMap(),
                biomarkers = null,
                triage = Triage.retakeReport(quality, symptoms),
                disclaimer = Triage.DISCLAIMER
            )
        }

        val (loaded, scores) = synchronized(lock) {
            val readyMeta = prepare(context)
            val active = scorer ?: throw IllegalStateException("Model is not loaded.")
            readyMeta to active.score(wav)
        }

        inspectScores?.invoke(scores)
        val stage1Scores = LinkedHashMap<String, Double>()
        for (column in loaded.stage1Columns) {
            if ((column == "cardiac") != (mode == "cardiac")) continue
            val raw = scores.getValue("stage1:$column")
            stage1Scores[column] = round3(loaded.calibrateStage1(column, raw))
        }
        val passed = stage1Scores.filter { it.value >= 0.2 }.keys.sorted()

        val allowed = if (mode == "cardiac") ModelMeta.CARDIAC_TASKS else ModelMeta.VOICE_TASKS
        val stage2 = LinkedHashMap<String, HeadResultDto>()
        for (head in loaded.heads) {
            if (head.task !in allowed) continue
            val raw = scores.getValue("stage2:${head.task}")
            val score = round3(loaded.calibrateStage2(head, raw))
            stage2[head.task] = HeadResultDto(
                category = head.category,
                score = score,
                gatedIn = head.category in passed,
                evidence = head.evidence(),
                info = loaded.diseaseInfo[head.task]
            )
        }
        val sortedStage2 = stage2.entries.sortedByDescending { it.value.score }
            .associateTo(LinkedHashMap()) { it.key to it.value }

        val biomarkers = if (mode == "cardiac") emptyMap() else
            BiomarkerExtractor.extract(wav, loaded.sampleRate).toMap().filterValues { it.isFinite() }.let { values ->
                if (values.getValue("pitch_median_hz") > 0) values else values -
                    setOf("pitch_median_hz", "pitch_range_hz", "pitch_std_hz", "jitter_pct", "shimmer_pct")
            }
        val triage = Triage.build(
            stage1Scores = stage1Scores,
            stage2 = sortedStage2.mapValues { it.value.score },
            biomarkers = biomarkers,
            symptoms = symptoms,
            mode = mode
        )

        return ScreenResponseDto(
            mode = mode,
            quality = quality.toDto(),
            stage1 = Stage1Dto(
                scores = stage1Scores,
                categoriesPassed = passed,
                evidence = loaded.stage1Evidence
            ),
            stage2 = sortedStage2,
            biomarkers = biomarkers.takeIf { it.isNotEmpty() },
            triage = triage,
            disclaimer = Triage.DISCLAIMER
        )
    }

    private fun QualityReport.toDto() = QualityDto(
        passed = passed,
        durationSec = durationSec,
        peak = peak,
        loudnessDb = loudnessDb,
        noiseFloorDb = noiseFloorDb,
        snrDb = snrDb,
        clippingRatio = clippingRatio,
        issues = issues,
        advice = advice
    )

    private fun round3(value: Double): Double = (value * 1000).roundToInt() / 1000.0
}
