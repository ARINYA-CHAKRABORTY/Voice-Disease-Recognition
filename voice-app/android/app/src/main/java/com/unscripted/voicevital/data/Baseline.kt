package com.unscripted.voicevital.data

import com.google.gson.Gson
import com.unscripted.voicevital.net.ScreenResponseDto
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sqrt

/** A single biomarker or cluster score compared with the user's own 30-day history. */
data class BaselineMetric(
    val key: String,
    val label: String,
    val unit: String,
    val mean: Double,
    val sd: Double,
    val latest: Double,
    val samples: Int,
    val deltaPct: Double,
    val persistentShift: Boolean
)

/**
 * 30-day personal baseline.
 *
 * A single clip from an imbalanced research dataset can jump around, so a change is only
 * flagged when it is both large against the user's own spread (1.5 sd or 15%) and seen on
 * two consecutive checks.
 */
object BaselineCalculator {
    private const val WINDOW_MS = 30L * 24 * 60 * 60 * 1000
    private val gson = Gson()

    private data class Spec(val key: String, val label: String, val unit: String, val fromCluster: Boolean)

    private val specs = listOf(
        Spec("pitch_range_hz", "Pitch range", "Hz", false),
        Spec("jitter_pct", "Jitter", "%", false),
        Spec("shimmer_pct", "Shimmer", "%", false),
        Spec("hnr_db", "HNR", "dB", false),
        Spec("speech_rate_sps", "Acoustic onsets", "/s", false),
        Spec("pause_count", "Pauses", "count", false),
        Spec("cluster:neuro", "Neuro cluster score", "", true),
        Spec("cluster:respiratory", "Respiratory cluster score", "", true),
        Spec("cluster:cardiac", "Cardiac cluster score", "", true)
    )

    fun compute(records: List<RecordingEntity>, mode: String = "voice"): List<BaselineMetric> {
        val modeRecords = records.filter { it.mode == mode && it.qualityPassed }
        if (modeRecords.isEmpty()) return emptyList()
        val newest = modeRecords.maxOf { it.createdAt }
        val window = modeRecords.filter { it.createdAt >= newest - WINDOW_MS }
        // The calculator works oldest -> newest so the last value is the latest check.
        val ordered = window.sortedBy { it.createdAt }
        val parsed = ordered.map { runCatching { gson.fromJson(it.resultJson, ScreenResponseDto::class.java) }.getOrNull() }
        val activeSpecs = if (mode == "cardiac") {
            specs.filter { it.key == "cluster:cardiac" }
        } else {
            specs.filterNot { it.key == "cluster:cardiac" }
        }

        return activeSpecs.mapNotNull { spec ->
            val values = parsed.mapNotNull { resp -> readValue(resp, spec) }
            if (values.size < 3 || readValue(parsed.last(), spec) == null) return@mapNotNull null
            val mean = values.average()
            val sd = if (values.size > 1) sqrt(values.sumOf { (it - mean) * (it - mean) } / (values.size - 1)) else 0.0
            val latest = values.last()
            val threshold = max(1.5 * sd, abs(mean) * 0.15)
            val latestDev = latest - mean
            val prevDev = if (values.size >= 2) values[values.size - 2] - mean else 0.0
            val persistent = values.size >= 3 &&
                abs(latestDev) > threshold &&
                abs(prevDev) > threshold &&
                latestDev * prevDev > 0
            BaselineMetric(
                key = spec.key,
                label = spec.label,
                unit = spec.unit,
                mean = mean,
                sd = sd,
                latest = latest,
                samples = values.size,
                deltaPct = if (abs(mean) > 1e-9) (latest - mean) / abs(mean) * 100.0 else 0.0,
                persistentShift = persistent
            )
        }
    }

    private fun readValue(resp: ScreenResponseDto?, spec: Spec): Double? {
        if (resp == null) return null
        return if (spec.fromCluster) {
            resp.stage1?.scores?.get(spec.key.removePrefix("cluster:"))
        } else {
            resp.biomarkers?.get(spec.key)
        }
    }
}
