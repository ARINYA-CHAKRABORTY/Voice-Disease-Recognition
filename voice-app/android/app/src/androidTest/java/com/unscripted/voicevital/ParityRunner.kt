package com.unscripted.voicevital

import android.app.Instrumentation
import android.os.Bundle
import com.google.gson.Gson
import com.unscripted.voicevital.ml.*
import com.unscripted.voicevital.data.AppDatabase
import kotlinx.coroutines.runBlocking
import java.io.File

/** Separate instrumentation APK. No microphone input or writes to personal history. */
class ParityRunner : Instrumentation() {
    override fun onCreate(arguments: Bundle?) { super.onCreate(arguments); start() }
    override fun onStart() {
        val ctx = targetContext
        val output = Bundle()
        val file = File.createTempFile("fixture", ".wav", ctx.cacheDir)
        try {
            val db = AppDatabase.get(ctx).recordingDao()
            val count = runBlocking { db.allOnce().size }
            LocalEngine.prepare(ctx)
            val names = context.assets.list("parity")!!.toList()
            check(names.size == 6)
            try {
                for (name in names) {
                    context.assets.open("parity/$name").use { input -> file.outputStream().use { input.copyTo(it) } }
                    val mode = if (name.startsWith("aortic")) "cardiac" else "voice"
                    var raw = emptyMap<String, Double>()
                    val start = System.nanoTime()
                    val result = LocalEngine.analyze(ctx,file,mode,Symptoms()) { raw = it }
                    val record = mapOf("name" to name.substringBefore("."), "raw" to raw,
                        "seconds" to (System.nanoTime()-start)/1e9, "triage" to result.triage?.level,
                        "quality" to result.quality, "stage1" to result.stage1?.scores,
                        "stage2" to result.stage2?.mapValues { it.value.score }, "bio" to result.biomarkers)
                    sendStatus(1, Bundle().apply { putString("sample", Gson().toJson(record)) })
                }
            } finally { LocalEngine.release() }
            check(runBlocking { db.allOnce().size } == count)
            output.putString("summary", "6 clips, history unchanged")
            finish(-1,output)
        } catch (t: Throwable) {
            output.putString("error",t.stackTraceToString())
            finish(0,output)
        } finally { file.delete() }
    }
}
