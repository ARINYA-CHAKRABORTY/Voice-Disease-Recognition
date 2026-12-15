package com.unscripted.voicevital

import com.google.gson.Gson
import com.unscripted.voicevital.ml.ModelMeta
import com.unscripted.voicevital.ml.Triage
import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class CalibrationAndTriageTest {
    private fun loadAssetsMeta(): ModelMeta {
        val candidates = listOf(
            File("src/main/assets/heads.json"),
            File("app/src/main/assets/heads.json")
        )
        val file = candidates.firstOrNull { it.isFile }
            ?: error("Could not locate heads.json from ${File(".").absolutePath}")
        return Gson().fromJson(file.readText(), ModelMeta::class.java)
    }

    @Test
    fun headsJsonContainsCalibrationForAllHeads() {
        val meta = loadAssetsMeta()
        assertEquals(3, meta.stage1Columns.size)
        for (col in meta.stage1Columns) {
            val cal = meta.stage1Calibration[col]
            assertNotNull("Missing stage1 calibration for $col", cal)
            assertTrue("Non-positive scale for $col", cal!!.scale > 0.0)
        }
        assertEquals(15, meta.heads.size)
        for (head in meta.heads) {
            assertNotNull("Missing stage2 calibration for ${head.task}", head.calibration)
            assertTrue("Non-positive scale for ${head.task}", head.calibration!!.scale > 0.0)
        }
    }

    @Test
    fun normalPhoneSpeechRawScoresCalibrateToLowTriage() {
        val meta = loadAssetsMeta()
        val headsByTask = meta.heads.associateBy { it.task }

        // Exact raw ONNX outputs captured on phone during normal speech (Row 10 & Row 11)
        val row10Stage1 = mapOf(
            "cardiac" to meta.calibrateStage1("cardiac", 0.947),
            "neuro" to meta.calibrateStage1("neuro", 0.905),
            "respiratory" to meta.calibrateStage1("respiratory", 0.315)
        )
        val row10Stage2 = mapOf(
            "cld" to meta.calibrateStage2(headsByTask.getValue("cld"), 0.947),
            "asthma" to meta.calibrateStage2(headsByTask.getValue("asthma"), 0.688),
            "covid19" to meta.calibrateStage2(headsByTask.getValue("covid19"), 0.545),
            "pneumonia" to meta.calibrateStage2(headsByTask.getValue("pneumonia"), 0.426)
        )
        val row10Triage = Triage.build(row10Stage1, row10Stage2, emptyMap(), Symptoms(), mode = "voice")
        assertEquals("Row 10 normal speech should triage low, got ${row10Triage.level}", "low", row10Triage.level)
        row10Stage2.forEach { (task, score) ->
            assertTrue("Expected $task < 0.25 on healthy voice, got $score", score < 0.25)
        }

        val row11Stage1 = mapOf(
            "cardiac" to meta.calibrateStage1("cardiac", 0.990),
            "neuro" to meta.calibrateStage1("neuro", 0.928),
            "respiratory" to meta.calibrateStage1("respiratory", 0.550)
        )
        val row11Stage2 = mapOf(
            "cld" to meta.calibrateStage2(headsByTask.getValue("cld"), 0.725),
            "covid19" to meta.calibrateStage2(headsByTask.getValue("covid19"), 0.569),
            "pneumonia" to meta.calibrateStage2(headsByTask.getValue("pneumonia"), 0.501),
            "stuttering" to meta.calibrateStage2(headsByTask.getValue("stuttering"), 0.122)
        )
        val row11Triage = Triage.build(row11Stage1, row11Stage2, emptyMap(), Symptoms(), mode = "voice")
        assertEquals("Row 11 normal speech should triage low, got ${row11Triage.level}", "low", row11Triage.level)
        row11Stage2.forEach { (task, score) ->
            assertTrue("Expected $task < 0.25 on healthy voice, got $score", score < 0.25)
        }
    }

    @Test
    fun referencePositiveClipsKeepExpectedRanking() {
        val meta = loadAssetsMeta()
        val headsByTask = meta.heads.associateBy { it.task }

        // covid19.npy raw scores
        val covidStage2 = mapOf(
            "covid19" to meta.calibrateStage2(headsByTask.getValue("covid19"), 0.8797),
            "cld" to meta.calibrateStage2(headsByTask.getValue("cld"), 0.9505),
            "pneumonia" to meta.calibrateStage2(headsByTask.getValue("pneumonia"), 0.7544),
            "asthma" to meta.calibrateStage2(headsByTask.getValue("asthma"), 0.0080)
        )
        val covidTriage = Triage.build(
            stage1Scores = mapOf(
                "cardiac" to meta.calibrateStage1("cardiac", 0.9986),
                "neuro" to meta.calibrateStage1("neuro", 0.5760),
                "respiratory" to meta.calibrateStage1("respiratory", 0.8916)
            ),
            stage2 = covidStage2,
            biomarkers = emptyMap(),
            symptoms = Symptoms(),
            mode = "voice"
        )
        assertEquals("covid19", covidTriage.topCondition)
        assertTrue("Expected covid19 >= 0.40, got ${covidTriage.topScore}", covidTriage.topScore >= 0.40)
        assertEquals("moderate", covidTriage.level)

        // dysarthria / selftest raw score
        val dysScore = meta.calibrateStage2(headsByTask.getValue("dysarthria"), 0.99999976)
        assertTrue("Expected dysarthria >= 0.95, got $dysScore", dysScore >= 0.95)
    }

    @Test
    fun triageClusterRespectsActiveModality() {
        val voiceTriage = Triage.build(
            stage1Scores = mapOf("cardiac" to 0.999, "neuro" to 0.08, "respiratory" to 0.12),
            stage2 = mapOf("cld" to 0.09, "covid19" to 0.10),
            biomarkers = emptyMap(),
            symptoms = Symptoms(),
            mode = "voice"
        )
        assertEquals("Voice mode must ignore stage1:cardiac", "low", voiceTriage.level)

        val cardiacTriage = Triage.build(
            stage1Scores = mapOf("cardiac" to 0.15, "neuro" to 0.95, "respiratory" to 0.95),
            stage2 = mapOf("aortic_stenosis" to 0.12),
            biomarkers = emptyMap(),
            symptoms = Symptoms(),
            mode = "cardiac"
        )
        assertEquals("Cardiac mode must ignore voice stage1 clusters", "low", cardiacTriage.level)
    }
}
