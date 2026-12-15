package com.unscripted.voicevital.net

import com.google.gson.GsonBuilder
import com.google.gson.annotations.SerializedName
import java.io.File
import java.util.concurrent.TimeUnit
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.RequestBody.Companion.asRequestBody
import okhttp3.RequestBody.Companion.toRequestBody
import retrofit2.Retrofit
import retrofit2.converter.gson.GsonConverterFactory
import retrofit2.http.GET
import retrofit2.http.Multipart
import retrofit2.http.POST
import retrofit2.http.Part

// ----------------------------------------------------------------------------- response models

data class EvidenceDto(
    @SerializedName("val_auc") val valAuc: Double? = null,
    @SerializedName("baseline_auc") val baselineAuc: Double? = null,
    @SerializedName("external_auc") val externalAuc: Double? = null,
    @SerializedName("tier") val tier: String? = null
)

data class DiseaseInfoDto(
    val name: String? = null,
    val cluster: String? = null,
    val summary: String? = null,
    @SerializedName("vocal_cues") val vocalCues: List<String>? = null,
    @SerializedName("when_to_see_doctor") val whenToSeeDoctor: String? = null
)

data class HeadResultDto(
    val category: String? = null,
    val score: Double = Double.NaN,
    @SerializedName("gated_in") val gatedIn: Boolean = false,
    val evidence: EvidenceDto? = null,
    val info: DiseaseInfoDto? = null
)

data class Stage1Dto(
    val scores: Map<String, Double>? = null,
    @SerializedName("categories_passed") val categoriesPassed: List<String>? = null,
    val evidence: EvidenceDto? = null
)

data class QualityDto(
    val passed: Boolean = false,
    @SerializedName("duration_sec") val durationSec: Double = 0.0,
    val peak: Double = 0.0,
    @SerializedName("loudness_db") val loudnessDb: Double = 0.0,
    @SerializedName("noise_floor_db") val noiseFloorDb: Double = 0.0,
    @SerializedName("snr_db") val snrDb: Double = 0.0,
    @SerializedName("clipping_ratio") val clippingRatio: Double = 0.0,
    val issues: List<String>? = null,
    val advice: List<String>? = null
)

data class TriageDto(
    val level: String = "unavailable",
    val headline: String = "",
    val action: String = "",
    @SerializedName("top_condition") val topCondition: String? = null,
    @SerializedName("top_score") val topScore: Double = 0.0,
    val observations: List<String>? = null,
    val disclaimer: String? = null,
    @SerializedName("red_flags") val redFlags: List<String>? = null
)

data class ScreenResponseDto(
    val source: String? = null,
    val modelId: String? = null,
    val mode: String? = null,
    val quality: QualityDto? = null,
    val stage1: Stage1Dto? = null,
    val stage2: Map<String, HeadResultDto>? = null,
    val biomarkers: Map<String, Double>? = null,
    val triage: TriageDto? = null,
    val disclaimer: String? = null
)

data class HealthDto(
    val status: String? = null,
    val device: String? = null,
    val encoder: String? = null,
    val modes: Map<String, List<String>>? = null,
    val disclaimer: String? = null
)

// ----------------------------------------------------------------------------- api

interface VoiceVitalApi {
    @Multipart
    @POST("v1/screen")
    suspend fun screen(
        @Part audio: MultipartBody.Part,
        @Part("mode") mode: okhttp3.RequestBody,
        @Part("symptoms") symptoms: okhttp3.RequestBody
    ): ScreenResponseDto

    @GET("v1/setup-help")
    suspend fun setupHelp(): Map<String, String>

    @GET("v1/health")
    suspend fun health(): HealthDto
}

object ApiClient {
    fun create(baseUrl: String): VoiceVitalApi {
        val client = OkHttpClient.Builder()
            .followRedirects(false)
            .connectTimeout(20, TimeUnit.SECONDS)
            .readTimeout(300, TimeUnit.SECONDS) // CPU inference can be slow on a laptop
            .writeTimeout(60, TimeUnit.SECONDS)
            .build()

        val gson = GsonBuilder().create()
        return Retrofit.Builder()
            .baseUrl(normalize(baseUrl))
            .client(client)
            .addConverterFactory(GsonConverterFactory.create(gson))
            .build()
            .create(VoiceVitalApi::class.java)
    }

    fun normalize(baseUrl: String): String {
        val trimmed = baseUrl.trim()
        val withScheme = if (trimmed.startsWith("http://") || trimmed.startsWith("https://")) {
            trimmed
        } else {
            "http://$trimmed"
        }
        return if (withScheme.endsWith("/")) withScheme else "$withScheme/"
    }

    fun audioPart(file: File): MultipartBody.Part {
        val body = file.asRequestBody("audio/wav".toMediaType())
        return MultipartBody.Part.createFormData("audio", file.name, body)
    }

    fun textPart(value: String): okhttp3.RequestBody =
        value.toRequestBody("text/plain".toMediaType())
}
