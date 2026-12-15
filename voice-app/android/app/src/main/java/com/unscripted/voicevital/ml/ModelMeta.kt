package com.unscripted.voicevital.ml

import android.content.Context
import com.google.gson.Gson
import com.google.gson.annotations.SerializedName
import com.unscripted.voicevital.net.DiseaseInfoDto
import com.unscripted.voicevital.net.EvidenceDto
import kotlin.math.exp
import kotlin.math.ln

data class CalibrationParams(
    val scale: Double = 1.0,
    val bias: Double = 0.0
) {
    /** Maps raw sigmoid probability to domain-calibrated probability: sigmoid(scale * logit(p) + bias). */
    fun apply(rawProb: Double): Double {
        if (scale == 1.0 && bias == 0.0) return rawProb.coerceIn(0.0, 1.0)
        val p = rawProb.coerceIn(1e-6, 1.0 - 1e-6)
        val logit = ln(p / (1.0 - p))
        val z = (scale * logit + bias).coerceIn(-30.0, 30.0)
        return 1.0 / (1.0 + exp(-z))
    }
}

data class HeadMeta(
    val task: String = "",
    val category: String = "",
    @SerializedName("val_auc") val valAuc: Double? = null,
    @SerializedName("baseline_auc") val baselineAuc: Double? = null,
    @SerializedName("external_auc") val externalAuc: Double? = null,
    val tier: String? = null,
    val calibration: CalibrationParams? = null
) {
    fun evidence() = EvidenceDto(
        valAuc = valAuc,
        baselineAuc = baselineAuc,
        externalAuc = externalAuc,
        tier = tier ?: "UNPROVEN (no external test)"
    )
}

/** Everything the app needs to know about the exported model, from assets/heads.json. */
data class ModelMeta(
    val sha256: String = "",
    @SerializedName("sample_rate") val sampleRate: Int = 16000,
    @SerializedName("stage1_columns") val stage1Columns: List<String> = emptyList(),
    @SerializedName("stage1_evidence") val stage1Evidence: EvidenceDto? = null,
    @SerializedName("stage1_calibration") val stage1Calibration: Map<String, CalibrationParams> = emptyMap(),
    val heads: List<HeadMeta> = emptyList(),
    val order: List<String> = emptyList(),
    @SerializedName("disease_info") val diseaseInfo: Map<String, DiseaseInfoDto> = emptyMap(),
    @SerializedName("size_mb") val sizeMb: Double = 0.0
) {
    fun calibrateStage1(column: String, rawProb: Double): Double =
        stage1Calibration[column]?.apply(rawProb) ?: rawProb.coerceIn(0.0, 1.0)

    fun calibrateStage2(head: HeadMeta, rawProb: Double): Double =
        head.calibration?.apply(rawProb) ?: rawProb.coerceIn(0.0, 1.0)

    val voiceTasks: List<HeadMeta>
        get() = heads.filter { it.task in VOICE_TASKS }

    val cardiacTasks: List<HeadMeta>
        get() = heads.filter { it.task in CARDIAC_TASKS }

    fun validate() {
        require(sampleRate == 16000 && stage1Columns == listOf("cardiac", "neuro", "respiratory"))
        require(heads.map { it.task } == (VOICE_TASKS + CARDIAC_TASKS).sorted())
        require(order == stage1Columns.map { "stage1:$it" } + heads.map { "stage2:${it.task}" })
        require(heads.all { it.category in stage1Columns && (it.task in CARDIAC_TASKS) == (it.category == "cardiac") })
        require(stage1Calibration.keys == stage1Columns.toSet())
        require((stage1Calibration.values + heads.map { requireNotNull(it.calibration) }).all {
            it.scale.isFinite() && it.scale > 0 && it.bias.isFinite()
        })
    }

    companion object {
        val VOICE_TASKS = setOf(
            "parkinsons", "dysarthria", "depression", "stuttering", "covid19",
            "asthma", "cld", "pneumonia", "chronic_bronchitis", "emphysema"
        )
        val CARDIAC_TASKS = setOf(
            "aortic_stenosis", "aortic_regurgitation", "mitral_regurgitation",
            "mitral_stenosis", "multi_valvular"
        )

        @Volatile
        private var cached: ModelMeta? = null

        fun load(context: Context): ModelMeta? {
            cached?.let { return it }
            return try {
                val json = context.assets.open("heads.json").bufferedReader().use { it.readText() }
                Gson().fromJson(json, ModelMeta::class.java)?.also { it.validate(); cached = it }
            } catch (e: Exception) {
                null
            }
        }
    }
}
