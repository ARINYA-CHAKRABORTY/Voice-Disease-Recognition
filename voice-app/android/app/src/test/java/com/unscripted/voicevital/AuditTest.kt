package com.unscripted.voicevital

import com.google.gson.Gson
import com.unscripted.voicevital.ml.*
import com.unscripted.voicevital.audio.WavReader
import java.io.File
import kotlin.math.*
import org.junit.Assert.*
import org.junit.Test

class AuditTest {
    @Test fun sigmoidRoundoff() {
        assertEquals(0.0, checkedProbability(-5.96046447753906E-08), 0.0)
        assertEquals(1.0, checkedProbability(1.000000119), 0.0)
        for (bad in listOf(Double.NaN, Double.POSITIVE_INFINITY, -.01, 1.01))
            assertTrue(runCatching { checkedProbability(bad) }.isFailure)
    }
    @Test fun outputContract() {
        val meta = Gson().fromJson(File("src/main/assets/heads.json").readText(), ModelMeta::class.java)
        meta.validate()
        assertTrue(runCatching { meta.copy(order=meta.order.reversed()).validate() }.isFailure)
        assertTrue(runCatching { meta.copy(heads=meta.heads.dropLast(1)).validate() }.isFailure)
        assertTrue(runCatching { meta.copy(stage1Calibration=emptyMap()).validate() }.isFailure)
    }
    @Test fun modesAndBoundaries() {
        for ((p,expected) in listOf(.349 to "low",.35 to "moderate",.65 to "elevated")) {
            val result = Triage.build(mapOf("neuro" to .99),mapOf("cld" to p,"aortic_stenosis" to 1.0),emptyMap(),Symptoms())
            assertEquals(expected,result.level)
            assertEquals("cld",result.topCondition)
        }
    }
    @Test fun rejectInvalidClipsAndRetainUrgentFlag() {
        for (clip in listOf(FloatArray(0), FloatArray(16000), FloatArray(1000){.2f}, FloatArray(16000){1f},FloatArray(16000){.001f})) {
            val q = QualityGate.check(clip)
            assertFalse(q.passed)
            assertEquals("urgent", Triage.retakeReport(q, Symptoms(chestPain=true)).level)
        }
    }
    @Test fun downsamplingRejectsAliasedTones() {
        fun amplitude(hz: Int): Double {
            val wave = FloatArray(48000){ sin(2*PI*hz*it/48000).toFloat() }
            return WavReader.resample(wave,48000,16000).sliceArray(100..15899).map { abs(it) }.average()
        }
        assertTrue(amplitude(1200) > .6)
        assertTrue(amplitude(12000) < .01)
        assertEquals(16000, WavReader.resample(FloatArray(4000),4000,16000).size)
    }
}
