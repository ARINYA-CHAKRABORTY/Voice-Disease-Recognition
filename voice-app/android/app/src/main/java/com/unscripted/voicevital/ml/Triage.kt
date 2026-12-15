package com.unscripted.voicevital.ml

import com.unscripted.voicevital.Symptoms
import com.unscripted.voicevital.net.TriageDto
import kotlin.math.roundToInt

/**
 * Port of build_triage_summary() and apply_symptoms() from backend/api_server.py.
 * Same words, same levels, so a phone result reads exactly like a server result.
 */
object Triage {
    const val DISCLAIMER =
        "Early Screening Indicator - Not a Medical Diagnosis. Research prototype. " +
            "No clinical validation yet (external_auc is null for every head)."

    private val redFlags = listOf("chest_pain", "shortness_of_breath", "sudden_slurring")

    fun retakeReport(quality: QualityReport, symptoms: Symptoms = Symptoms()): TriageDto {
        val fired = firedRedFlags(symptoms)
        if (fired.isNotEmpty()) {
            return TriageDto(
                level = "urgent",
                headline = "Urgent red-flag symptom reported",
                action = "You reported a red-flag symptom. Do not wait for a screening result. " +
                    "Contact emergency services or go to the nearest urgent-care clinic now.",
                topCondition = null,
                topScore = 0.0,
                observations = listOf("Recording quality failed: " + quality.issues.joinToString(", ")),
                disclaimer = DISCLAIMER,
                redFlags = fired
            )
        }
        return TriageDto(
            level = "retake",
            headline = "Recording quality is not good enough to score",
            action = quality.advice.joinToString(" "),
            topCondition = null,
            topScore = 0.0,
            observations = listOf("Detected issues: " + quality.issues.joinToString(", ")),
            disclaimer = DISCLAIMER
        )
    }

    fun build(
        stage1Scores: Map<String, Double>,
        stage2: Map<String, Double>,
        biomarkers: Map<String, Double>,
        symptoms: Symptoms,
        mode: String = "voice"
    ): TriageDto {
        val allowed = if (mode == "cardiac") ModelMeta.CARDIAC_TASKS else ModelMeta.VOICE_TASKS
        val ranked = stage2.filterKeys { it in allowed }.entries.sortedByDescending { it.value }
        val topKey = ranked.firstOrNull()?.key
        val topScore = ranked.firstOrNull()?.value ?: 0.0

        val neuro = stage1Scores["neuro"] ?: 0.0
        val respiratory = stage1Scores["respiratory"] ?: 0.0
        val cardiac = stage1Scores["cardiac"] ?: 0.0
        // stage1:cardiac was trained strictly on 4 kHz stethoscope PCG clips and fires near 1.0 on human speech.
        // In voice mode only consider voice clusters; in cardiac mode only consider the cardiac cluster.
        val maxCluster = if (mode == "cardiac") cardiac else maxOf(neuro, respiratory)

        var level: String
        var headline: String
        var action: String
        val signal = if (ranked.isEmpty()) maxCluster else topScore
        if (signal >= 0.65) {
            level = "elevated"
            headline = "Elevated acoustic screening signal detected"
            action = "Repeat a 15-30 second recording in a quiet room to confirm consistency. " +
                "If elevated scores persist or match physical symptoms, consult a doctor or clinic."
        } else if (signal >= 0.35) {
            level = "moderate"
            headline = "Moderate acoustic model score"
            action = "Save this result to your personal baseline and re-check over the next few days. " +
                "Consider medical advice if you notice shortness of breath, cough, or speech fatigue."
        } else {
            level = "low"
            headline = "No strong model signal in this clip"
            action = "This research model can miss conditions. " +
                "A low score cannot establish that you are healthy."
        }

        val observations = ArrayList<String>()
        val duration = biomarkers["duration_sec"] ?: 0.0
        val pitchMedian = biomarkers["pitch_median_hz"] ?: 0.0
        val pitchRange = biomarkers["pitch_range_hz"] ?: 0.0
        val jitter = biomarkers["jitter_pct"] ?: 0.0
        val shimmer = biomarkers["shimmer_pct"] ?: 0.0
        val hnr = biomarkers["hnr_db"] ?: 0.0
        val pauses = (biomarkers["pause_count"] ?: 0.0).toInt()
        val avgPause = biomarkers["avg_pause_sec"] ?: 0.0

        if (duration < 3.0) {
            observations.add(
                "Clip is short (${fmt(duration)}s); 10-30 second samples give steadier estimates."
            )
        }
        if (mode != "cardiac") {
            if (pitchMedian > 0 && pitchRange < 25.0) {
                observations.add(
                    "Narrow pitch range (${fmt(pitchRange)} Hz) suggests relatively flat or monotone intonation."
                )
            }
            if (jitter >= 2.0) {
                observations.add(
                    "Elevated pitch perturbation (${fmt(jitter)}%) points to mild vocal-fold instability."
                )
            }
            if (shimmer >= 10.0) {
                observations.add(
                    "Amplitude variation (${fmt(shimmer)}%) suggests unsteady breath or loudness control."
                )
            }
            if (hnr > 0 && hnr < 8.0) {
                observations.add(
                    "Lower harmonics-to-noise ratio (${fmt(hnr)} dB) indicates increased breathiness or vocal roughness."
                )
            }
            if (pauses >= 4 && duration > 0) {
                observations.add("Detected $pauses breath/silence pauses (avg ${fmt(avgPause)}s).")
            }
            if (observations.isEmpty()) {
                observations.add("No additional acoustic observations.")
            }
        } else if (observations.isEmpty()) {
            observations.add("Audio passed basic level checks. Only stethoscope recordings are supported.")
        }

        var triage = TriageDto(
            level = level,
            headline = headline,
            action = action,
            topCondition = topKey,
            topScore = round3(topScore),
            observations = observations,
            disclaimer = DISCLAIMER,
            redFlags = emptyList()
        )

        // red flags always escalate
        val fired = firedRedFlags(symptoms)
        if (fired.isNotEmpty()) {
            return triage.copy(
                level = "urgent",
                headline = "Urgent red-flag symptom reported",
                action = "You reported a red-flag symptom. Do not wait for a screening result. " +
                    "Contact emergency services or go to the nearest urgent-care clinic now.",
                redFlags = fired
            )
        }

        if (symptoms.fever || symptoms.persistentCough) {
            val notes = ArrayList<String>()
            if (symptoms.fever) notes.add("fever")
            if (symptoms.persistentCough) notes.add("persistent cough")
            val extra = "You reported ${notes.joinToString(", ")}. Mention this to a clinician."
            val newObservations = observations + extra
            triage = if (triage.level == "low") {
                triage.copy(
                    level = "moderate",
                    headline = "Symptoms reported",
                    action = "Symptoms matter even when model scores are low. " +
                        "Re-test in 2 days, and see a doctor if symptoms get worse or last more than a week.",
                    observations = newObservations
                )
            } else {
                triage.copy(observations = newObservations)
            }
        }
        return triage
    }

    private fun firedRedFlags(symptoms: Symptoms): List<String> = redFlags.filter { flag ->
        when (flag) {
            "chest_pain" -> symptoms.chestPain
            "shortness_of_breath" -> symptoms.shortnessOfBreath
            "sudden_slurring" -> symptoms.suddenSlurring
            else -> false
        }
    }

    private fun fmt(value: Double): String =
        if (value == value.toInt().toDouble()) value.toInt().toString()
        else ((value * 100).roundToInt() / 100.0).toString()

    private fun round3(value: Double): Double = (value * 1000).roundToInt() / 1000.0
}
