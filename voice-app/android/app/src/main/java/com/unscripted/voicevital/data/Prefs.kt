package com.unscripted.voicevital.data

import android.content.Context

/** Small settings store: backend URL only. */
class Prefs(context: Context) {
    private val prefs = context.getSharedPreferences("voice_vital", Context.MODE_PRIVATE)

    var baseUrl: String
        get() = prefs.getString(KEY_BASE_URL, DEFAULT_BASE_URL) ?: DEFAULT_BASE_URL
        set(value) = prefs.edit().putString(KEY_BASE_URL, value).apply()

    /** "ondevice" (default, offline) or "server" (laptop). */
    var scoringMode: String
        get() = prefs.getString(KEY_SCORING_MODE, "ondevice") ?: "ondevice"
        set(value) = prefs.edit().putString(KEY_SCORING_MODE, value).apply()

    /** "SYSTEM", "DARK", or "LIGHT". */
    var appearance: String
        get() = prefs.getString(KEY_APPEARANCE, "SYSTEM") ?: "SYSTEM"
        set(value) = prefs.edit().putString(KEY_APPEARANCE, value).apply()

    companion object {
        // 10.0.2.2 is the host machine as seen from the Android emulator.
        const val DEFAULT_BASE_URL = "http://10.0.2.2:8000/"

        private const val KEY_BASE_URL = "base_url"
        private const val KEY_SCORING_MODE = "scoring_mode"
        private const val KEY_APPEARANCE = "appearance"
    }
}
