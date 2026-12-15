package com.unscripted.voicevital.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.Closeable
import java.io.File
import java.nio.FloatBuffer

/**
 * Runs the fused model (model/voice_vital.onnx) on the phone.
 * Input: 16 kHz mono float samples. Output: one probability per head, in meta.order.
 */
class OnnxScorer(
    modelFile: File,
    private val meta: ModelMeta
) : Closeable {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession

    init {
        meta.validate()
        require(ModelFiles.matches(modelFile, meta.sha256)) {
            "The installed model does not match this app. Install the matching model file."
        }
        val options = OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setIntraOpNumThreads(2)
            setCPUArenaAllocator(false)
            setMemoryPatternOptimization(false)
        }
        session = options.use { env.createSession(modelFile.absolutePath, it) }
        if (session.inputNames != setOf("input_values") || session.outputNames != setOf("scores")) {
            session.close()
            error("Unexpected model inputs or outputs.")
        }
    }

    /** Returns task/column name -> probability, exactly like the server JSON. */
    fun score(samples: FloatArray): Map<String, Double> {
        val shape = longArrayOf(1L, samples.size.toLong())
        OnnxTensor.createTensor(env, FloatBuffer.wrap(samples), shape).use { tensor ->
            session.run(mapOf("input_values" to tensor)).use { result ->
                val raw = result.get(0) as OnnxTensor
                val values = raw.floatBuffer
                val out = LinkedHashMap<String, Double>(meta.order.size)
                require(values.remaining() == meta.order.size) { "Model output count mismatch." }
                for (key in meta.order) {
                    val value = values.get().toDouble()
                    out[key] = checkedProbability(value)
                }
                return out
            }
        }
    }

    override fun close() {
        session.close()
    }
}

// ARM sigmoid can undershoot zero by half a float epsilon (observed -5.96e-8).
internal fun checkedProbability(value: Double): Double {
    require(value in -1.2e-7..1.00000012) { "Invalid model probability." }
    return value.coerceIn(0.0, 1.0)
}
