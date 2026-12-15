package com.unscripted.voicevital

import android.content.Context
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import com.google.gson.Gson
import com.google.gson.JsonObject
import com.unscripted.voicevital.data.AppDatabase
import com.unscripted.voicevital.data.BaselineCalculator
import com.unscripted.voicevital.data.BaselineMetric
import com.unscripted.voicevital.data.Prefs
import com.unscripted.voicevital.data.RecordingEntity
import com.unscripted.voicevital.ml.LocalEngine
import com.unscripted.voicevital.ml.ModelFiles
import com.unscripted.voicevital.ml.ModelMeta
import com.unscripted.voicevital.net.ApiClient
import com.unscripted.voicevital.net.ScreenResponseDto
import com.unscripted.voicevital.ui.Appearance
import java.io.File
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import retrofit2.HttpException

enum class AppScreen { Home, Record, Result, History, Settings }

enum class RecordingMode(
    val apiValue: String,
    val title: String,
    val subtitle: String
) {
    Voice(
        apiValue = "voice",
        title = "Voice screening",
        subtitle = "30 s guided: vowel, counting, deep breath"
    ),
    Cardiac(
        apiValue = "cardiac",
        title = "Heart sound (stethoscope)",
        subtitle = "20 s of clear heart sounds from a stethoscope"
    );

    val headCount: Int
        get() = if (this == Voice) 10 else 5
}

data class Symptoms(
    val fever: Boolean = false,
    val persistentCough: Boolean = false,
    val shortnessOfBreath: Boolean = false,
    val chestPain: Boolean = false,
    val suddenSlurring: Boolean = false
) {
    val hasRedFlag: Boolean get() = shortnessOfBreath || chestPain || suddenSlurring
}

/** Holds screen state, scores a recording (on the phone or on the laptop) and saves the result. */
class AppController(private val context: Context) {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private val dao = AppDatabase.get(context).recordingDao()
    private val prefs = Prefs(context)
    private val gson = Gson()

    var screen by mutableStateOf(AppScreen.Home)
    var returnScreen by mutableStateOf(AppScreen.Home)
    var mode by mutableStateOf(RecordingMode.Voice)
    var symptoms by mutableStateOf(Symptoms())
    var busy by mutableStateOf(false)
    var busyLabel by mutableStateOf("")
    var error by mutableStateOf<String?>(null)
    var result by mutableStateOf<ScreenResponseDto?>(null)
    var demo by mutableStateOf(false)
    var resultTime by mutableStateOf(0L)
    var history by mutableStateOf<List<RecordingEntity>>(emptyList())
    var baseline by mutableStateOf<List<BaselineMetric>>(emptyList())
    var baseUrl by mutableStateOf(prefs.baseUrl)
    var connection by mutableStateOf("Not tested")
    var scoringMode by mutableStateOf(prefs.scoringMode)
    var appearance by mutableStateOf(runCatching { Appearance.valueOf(prefs.appearance) }.getOrDefault(Appearance.SYSTEM))
    var modelReady by mutableStateOf(false)
    var securingModel by mutableStateOf(false)
    var modelLoaded by mutableStateOf(false)

    val offline: Boolean get() = scoringMode == "ondevice"

    init {
        refresh()
        refreshModelAsync()
    }

    fun dismissError() {
        error = null
    }

    private var refreshId = 0
    fun refresh() {
        val id = ++refreshId
        scope.launch {
            val rows = dao.allOnce()
            val computed = withContext(Dispatchers.Default) {
                newBaseline(rows, mode.apiValue)
            }
            if (id == refreshId) {
                history = rows
                baseline = computed
            }
        }
    }

    fun selectMode(newMode: RecordingMode) {
        if (busy || mode == newMode) return
        mode = newMode
        baseline = emptyList()
        refresh()
    }

    fun refreshModelAsync() {
        if (securingModel) return
        securingModel = true
        scope.launch {
            try {
                val file = withContext(Dispatchers.IO) {
                    val meta = requireNotNull(ModelMeta.load(context)) { "Invalid model metadata." }
                    ModelFiles.prepare(context, meta.sha256)
                }
                modelReady = file != null
                modelLoaded = modelReady && withContext(Dispatchers.IO) { LocalEngine.isLoaded() }
            } catch (e: Exception) {
                modelReady = false
                error = e.message ?: "Could not secure the offline model. Check free storage and retry."
            } finally {
                securingModel = false
            }
        }
    }

    fun refreshModel() {
        modelReady = LocalEngine.modelReady(context)
        modelLoaded = modelReady && LocalEngine.isLoaded()
    }

    fun chooseScoringMode(newMode: String) {
        if (busy) return
        scoringMode = newMode
        prefs.scoringMode = newMode
        if (newMode != "ondevice") {
            LocalEngine.release()
            modelLoaded = false
        } else {
            refreshModel()
        }
    }

    fun chooseAppearance(newAppearance: Appearance) {
        appearance = newAppearance
        prefs.appearance = newAppearance.name
    }

    fun saveBaseUrl(url: String) {
        baseUrl = ApiClient.normalize(url)
        prefs.baseUrl = baseUrl
    }

    var helpText by mutableStateOf<String?>(null)

    fun setupHelp() {
        if (busy) return
        if (offline) {
            helpText = context.assets.open("setup.txt").bufferedReader().use { it.readText() }
            return
        }
        busy = true
        busyLabel = "Getting setup help"
        scope.launch {
            try {
                helpText = ApiClient.create(baseUrl).setupHelp().getValue("guide").take(600)
            } catch (e: Exception) {
                helpText = "Server unavailable. Saved guide\n\n" +
                    context.assets.open("setup.txt").bufferedReader().use { it.readText() }
            } finally { busy = false }
        }
    }

    fun testConnection() {
        if (busy) return
        busy = true
        busyLabel = "Checking connection…"
        scope.launch {
            connection = try {
                val health = withContext(Dispatchers.IO) { ApiClient.create(baseUrl).health() }
                require(health.status == "ok" && health.modes?.get("voice")?.toSet() == ModelMeta.VOICE_TASKS &&
                    health.modes["cardiac"]?.toSet() == ModelMeta.CARDIAC_TASKS) { "Incomplete server model set." }
                "Connected to laptop"
            } catch (e: Exception) {
                "Failed: ${friendlyError(e)}"
            }
            busy = false
        }
    }

    /** Loads the ONNX model into memory so the first real check is not slow. */
    fun warmUpModel() {
        if (busy || !modelReady || modelLoaded) return
        busy = true
        busyLabel = "Loading offline model…"
        scope.launch {
            try {
                withContext(Dispatchers.IO) { LocalEngine.prepare(context) }
                modelLoaded = true
            } catch (e: Exception) {
                Log.e("VoiceVital", "Model warm-up failed", e)
                error = e.message ?: "Could not load the model."
            } finally {
                busy = false
            }
        }
    }

    /** Scores one WAV: offline on the phone, or on the laptop server. */
    fun submit(file: File, selfTest: Boolean = false) {
        if (busy) return
        val requestMode = if (selfTest) "voice" else mode.apiValue
        val answers = if (selfTest) Symptoms() else symptoms
        val local = offline || selfTest
        val url = baseUrl
        busy = true
        error = null
        if (local) {
            refreshModel()
            if (!modelReady) {
                busy = false
                file.delete()
                error = "Offline model missing. Use your configured laptop server or provision the model first."
                return
            }
            busyLabel = "Scoring on the phone. Keep the app open."
            scope.launch {
                try {
                    Log.i("VoiceVital", "Submitting ${file.name} (${file.length()} bytes) mode=${mode.apiValue}")
                    val resp = withContext(Dispatchers.IO) {
                        LocalEngine.analyze(context, file, requestMode, answers)
                    }
                    modelLoaded = LocalEngine.isLoaded()
                    handleResult(resp, requestMode, answers, selfTest, "device")
                } catch (e: Exception) {
                    Log.e("VoiceVital", "Scoring failed for ${file.name} (exists=${file.exists()}, len=${file.length()})", e)
                    error = e.message ?: "Scoring failed on this phone."
                } finally {
                    busy = false
                    file.delete()
                }
            }
        } else {
            busyLabel = "Scoring on the laptop server. This can take 10-60 s."
            scope.launch {
                try {
                    val api = ApiClient.create(url)
                    val resp = withContext(Dispatchers.IO) {
                        api.screen(
                            ApiClient.audioPart(file),
                            ApiClient.textPart(requestMode),
                            ApiClient.textPart(symptomsJson(answers))
                        )
                    }
                    handleResult(resp, requestMode, answers, false, "server")
                } catch (e: Exception) {
                    Log.e("VoiceVital", "Server scoring failed for ${file.name}", e)
                    error = friendlyError(e)
                } finally {
                    busy = false
                    file.delete()
                }
            }
        }
    }

    private suspend fun handleResult(resp: ScreenResponseDto, requested: String, answers: Symptoms,
                                     selfTest: Boolean, source: String) {
        val meta = requireNotNull(ModelMeta.load(context))
        require(resp.mode == requested && resp.quality != null && resp.triage != null &&
            resp.triage.level in setOf("low", "moderate", "elevated", "urgent", "retake") &&
            resp.triage.headline.isNotBlank()) { "Incomplete response. No result saved." }
        if (source == "server") require(resp.modelId == meta.sha256) { "Update the laptop server to match this app." }
        if (answers.hasRedFlag) require(resp.triage.level == "urgent")
        if (resp.quality.passed) {
            val expected = if (requested == "voice") meta.voiceTasks else meta.cardiacTasks
            require(resp.stage2?.keys == expected.map { it.task }.toSet() &&
                expected.all { head -> resp.stage2.getValue(head.task).let {
                    it.category == head.category && it.score in 0.0..1.0
                } } && resp.stage1?.scores?.keys == expected.map { it.category }.toSet() &&
                resp.stage1.scores.values.all { it in 0.0..1.0 }) { "Invalid model scores. No result saved." }
        } else require(resp.triage.level in setOf("retake", "urgent") && resp.stage2.isNullOrEmpty())
        val checked = resp.copy(source = source, modelId = meta.sha256)
        if (!selfTest) saveResult(checked, answers)
        demo = selfTest
        result = checked
        resultTime = System.currentTimeMillis()
        returnScreen = AppScreen.Home
        screen = AppScreen.Result
    }

    /** Runs the bundled test clip so the whole offline path can be checked without a mic. */
    fun runSelfTest() {
        if (busy) return
        busy = true
        busyLabel = "Preparing demo"
        scope.launch {
            try {
                val out = File(context.cacheDir, "selftest.wav")
                withContext(Dispatchers.IO) {
                    context.assets.open("selftest.wav").use { input ->
                        out.outputStream().use { input.copyTo(it) }
                    }
                }
                busy = false
                submit(out, selfTest = true)
            } catch (e: Exception) {
                busy = false
                Log.e("VoiceVital", "Self-test could not start", e)
                error = "Self-test could not start: ${e.message}"
            }
        }
    }

    fun openRecord(entity: RecordingEntity) {
        val parsed = runCatching { gson.fromJson(entity.resultJson, ScreenResponseDto::class.java) }
            .getOrNull()
        if (parsed == null) {
            error = "This saved screening cannot be read."
            return
        }
        val targetMode = if (entity.mode == RecordingMode.Cardiac.apiValue) RecordingMode.Cardiac else RecordingMode.Voice
        val id = ++refreshId
        val snapshot = history.filter { it.createdAt <= entity.createdAt }
        baseline = emptyList()
        scope.launch {
            val metrics = withContext(Dispatchers.Default) { newBaseline(snapshot, targetMode.apiValue) }
            if (id == refreshId) baseline = metrics
        }
        demo = false
        result = parsed
        resultTime = entity.createdAt
        returnScreen = if (screen == AppScreen.History) AppScreen.History else AppScreen.Home
        screen = AppScreen.Result
    }

    fun deleteRecord(id: Long) {
        scope.launch {
            dao.deleteById(id)
            refresh()
        }
    }

    fun deleteHistory() {
        scope.launch {
            dao.clear()
            refresh()
        }
    }

    fun goHome() {
        screen = AppScreen.Home
    }

    fun goBackFromDetail() {
        baseline = emptyList()
        refresh()
        screen = returnScreen
    }

    private suspend fun saveResult(resp: ScreenResponseDto, answers: Symptoms) {
        val triage = resp.triage
        val top = resp.stage2?.entries?.maxByOrNull { it.value.score }
        val entity = RecordingEntity(
            createdAt = System.currentTimeMillis(),
            mode = resp.mode ?: mode.apiValue,
            qualityPassed = resp.quality?.passed ?: false,
            triageLevel = requireNotNull(triage).level,
            triageHeadline = triage?.headline ?: "",
            topCondition = top?.key ?: triage?.topCondition,
            topScore = top?.value?.score ?: triage?.topScore ?: 0.0,
            symptomsJson = symptomsJson(answers),
            resultJson = gson.toJson(resp)
        )
        dao.insert(entity)
        baseline = emptyList()
        refresh()
    }

    private fun newBaseline(records: List<RecordingEntity>, modeValue: String): List<BaselineMetric> =
        runCatching { BaselineCalculator.compute(records, modeValue) }.getOrDefault(emptyList())

    private fun symptomsJson(symptoms: Symptoms): String {
        val obj = JsonObject()
        obj.addProperty("fever", symptoms.fever)
        obj.addProperty("persistent_cough", symptoms.persistentCough)
        obj.addProperty("shortness_of_breath", symptoms.shortnessOfBreath)
        obj.addProperty("chest_pain", symptoms.chestPain)
        obj.addProperty("sudden_slurring", symptoms.suddenSlurring)
        return obj.toString()
    }

    private fun friendlyError(e: Exception): String {
        return when (e) {
            is HttpException -> {
                val body = e.response()?.errorBody()?.string()
                val detail = runCatching {
                    gson.fromJson(body, JsonObject::class.java)?.get("detail")?.asString
                }.getOrNull()
                detail ?: "Server error ${e.code()}. Check the backend log."
            }
            is java.net.ConnectException, is java.net.SocketTimeoutException ->
                "Cannot reach the backend at $baseUrl. Check the URL in Settings and that the server runs."
            is java.net.UnknownHostException ->
                "Unknown host. Check the backend URL in Settings."
            else -> e.message ?: "Something went wrong."
        }
    }
}
