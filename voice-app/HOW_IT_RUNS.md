> **Version 1.0.5** See [current provisioning and signing instructions](RUN_UPDATED.md). External storage is only a temporary import location on trusted devices. Keep the model off devices you do not control. The demo build uses local development signing and is unsuitable for public release.

# How the app runs, minute by minute

This file explains what happens inside the phone from the moment you tap the icon,
and what each file and folder is for.

Offline means: no internet, no laptop. The model file sits on the phone's storage.
Only the optional "Laptop server" mode uses the network.

---

## Part 1 - Before the first run (one time)

| Step | What happens | Who does it |
|---|---|---|
| 1 | `tools/export_onnx.py` reads the trained checkpoints in `../speech-disease` and writes `model/voice_vital.onnx` (366.6 MB) and `model/heads.json`. | You, once on the laptop |
| 2 | `heads.json` is copied into `android/app/src/main/assets/` so the app can read the head order and the validation numbers. | Already done |
| 3 | `./gradlew.bat assembleDemo` builds the APK (about 51 MB). The model is **not** inside the APK. | Build |
| 4 | `adb install` puts the app on the phone. | Install |
| 5 | `adb push model/voice_vital.onnx` puts the model in the app's external files folder: `/sdcard/Android/data/com.unscripted.voicevital/files/voice_vital.onnx`. Start the app once before the push so the folder exists. | One time |

After step 5 the phone needs nothing else. No cable, no Wi-Fi, no server.

---

## Part 2 - Minute by minute during a check

Times are for a mid-range phone. The first load is the slow part.

### 0:00 - Tap the icon

1. Android starts `MainActivity` (`MainActivity.kt`).
2. `onCreate` reads the launch intent. If it contains `action=selftest`, the app
   will run the bundled test clip. Normal launch has no extra.
3. `setContent` starts Jetpack Compose and builds `AppController` once, then keeps it
   in `remember` for the life of the screen.

### 0:00-0:01 - AppController starts (`AppController.kt`)

1. Opens the Room database `voice_vital.db` (`data/Recording.kt`).
2. Reads the small settings from SharedPreferences (`data/Prefs.kt`): backend URL and
   scoring mode. The default scoring mode is `ondevice`.
3. `refresh()` loads all saved screenings from Room on a background thread, then runs
   `BaselineCalculator.compute()` over the last 30 days (`data/Baseline.kt`).
4. `refreshModel()` asks the disk two questions, with no model load yet:
   - Is `voice_vital.onnx` in the app's external files folder, or the internal one?
     (`ModelFiles.find` in `ml/ModelMeta.kt`)
   - Is `assets/heads.json` readable? (`ModelMeta.load`)
5. The answer becomes "found", "loaded" or "missing" on the Home screen.

### 0:01 - Home screen (`ui/HomeScreen.kt`)

You see: the disclaimer banner, the scoring line, the input type, the symptom list,
the record buttons and your baseline summary. Nothing heavy runs here. The model is
still only a file on disk.

### 0:01-0:03 - You choose the mode and the symptoms

1. **Voice screening** or **Heart sound (stethoscope)**. This sets `controller.mode`.
   Voice = 10 speech/breathing/neuro heads. Heart = 5 valve heads.
2. Tick any symptom. "Shortness of breath", "chest pain" and "sudden slurred speech"
   are red flags. `Symptoms.hasRedFlag` turns on a red warning box at once, before
   any recording or scoring.
3. Press **Start 30-second guided check** (or **Start 20-second heart-sound check**).
   `controller.screen` changes to `Record`, so Compose shows `RecordScreen`.

### 0:03 - Record screen and permission (`ui/RecordScreen.kt`)

1. The screen checks `RECORD_AUDIO` permission. If it is missing, Android shows the
   permission dialog and stops here.
2. With permission, `running = true` starts a `LaunchedEffect`, which runs
   `WavRecorder.record()` on `Dispatchers.IO` (`audio/WavRecorder.kt`).
3. The prompt list is fixed:
   - 10 s sustained "aaaa"
   - 10 s counting 1 to 20
   - 10 s slow deep breaths with one cough
   - Heart mode: one 20 s steady stethoscope take

### 0:03-0:33 - Recording and the live meter

`WavRecorder` does this 10 times per second:

1. `AudioRecord` captures the microphone at 16 kHz, mono, 16-bit PCM.
2. It writes a 44-byte WAV header with zero length, then appends every sample as two
   little-endian bytes to `cacheDir/screen_<time>.wav`.
3. It computes the loudness of each 100 ms block in dB, and the noise floor as the
   average of the quietest 10 % of blocks so far.
4. It sends a `LevelUpdate` to a `StateFlow`. Compose redraws the level bar, the
   CLIP / NOISY / TOO QUIET / GOOD label, the seconds left in this step and the
   overall progress bar.
5. It stops at the total length (30 s or 20 s), or when you press **Stop and score**.
6. It rewrites the header with the real data length (`WavUtils.patchHeader`), so the
   file is a valid WAV. It returns `RecordingStats`.
7. If the take is shorter than 1 s, the file is deleted and you get an error. No
   scoring happens on a take that short.

### 0:33 - Submit and score, all on the phone

`controller.submit(file)` runs (`AppController.kt`):

1. `busy = true`, so a full-screen spinner shows "Scoring on the phone. Keep the app
   open." The model file is checked again; if it is missing you get the exact `adb
   push` line instead of a score.
2. `LocalEngine.analyze()` runs on `Dispatchers.IO` (`ml/LocalEngine.kt`).

**First check only: about 20-30 s.** `LocalEngine.prepare()` loads `heads.json` and
builds one `OnnxScorer` session (`ml/OnnxScorer.kt`). That maps the 366 MB file into
memory with `ALL_OPT` and 2 threads. Later checks reuse it, so they take 1-3 s.

Then, every check:

| Step | Code | What it does |
|---|---|---|
| a | `audio/WavReader.kt` | Parses RIFF, `fmt ` and `data` chunks. Reads 8/16/24/32-bit PCM or 32-bit float, mixes stereo to mono, resamples linearly to 16 kHz. |
| b | `ml/LocalEngine.kt` | Caps the clip at 30 s (480 000 samples). |
| c | `ml/QualityGate.kt` | Duration, peak, clipping ratio, loudness (95th percentile of 1024-sample frames), noise floor (quietest 10 %), SNR. Voice limits: quiet -45 dB, noise -35 dB, SNR 8 dB. Heart limits: -40 / -20 / 5 dB. A hard fail (under 1 s, silent, too quiet, real clipping) returns a "retake" answer and **the model never runs**. |
| d | `ml/OnnxScorer.kt` | Makes a `[1, samples]` tensor, calls `session.run("input_values")`, and maps the 18 output numbers to names using `heads.json` `order`. |
| e | `ml/LocalEngine.kt` | Rounds stage 1 to 3 decimals, marks a category "gated in" when its score is 0.2 or more. Filters stage 2 by mode: `ModelMeta.VOICE_TASKS` or `CARDIAC_TASKS`. Sorts by score. |
| f | `ml/Biomarkers.kt` | 12 metrics: pitch median, pitch range, jitter, shimmer, HNR, speech rate, pauses, voiced ratio, spectral flatness. Pitch uses autocorrelation, so two numbers differ from the laptop (see README section 8). `ml/Fft.kt` supplies the FFT, Hann window, autocorrelation and percentile helpers. |
| g | `ml/Triage.kt` | Builds the triage card: elevated at 0.65 top score or 0.70 cluster, moderate at 0.35 / 0.40, else low. Adds plain observations. A red flag always changes the level to "urgent". Fever or a long cough lifts "low" to "moderate". |

3. The answer is a `ScreenResponseDto`, the same class the server mode uses
   (`net/Api.kt`), so the result screen and the database do not care which path ran.

### 0:34 - Save and show

1. `saveResult()` writes one row to Room: time, mode, quality pass, triage level,
   headline, top condition, top score, symptoms JSON, and the full answer as JSON.
2. `refresh()` recomputes the 30-day baseline: mean and standard deviation, a flagged
   shift only when it is larger than 1.5 sd or 15 % **and** it repeats on 2 checks.
3. The temp WAV is deleted in `finally`. Audio is not kept; only the numbers are.
4. `screen = Result` shows `ui/ResultScreen.kt`: triage card, audio quality, top 3
   patterns with score bars, voice biomarkers, baseline deltas, and an evidence
   drawer with val AUC, baseline AUC, external AUC and "when to see a doctor".

### Later - History and Settings

- **History** (`ui/HistoryScreen.kt`): reads the saved rows from `AppController.history`,
  draws the top-score trend with a Compose `Canvas`, lists the baseline metrics and
  the saved checks. Tap a row and `openRecord()` parses the stored JSON back into the
  result screen. "Delete all local history" clears the table.
- **Settings** (`ui/SettingsScreen.kt`): switch scoring mode, see the model path,
  **Load model now** (`warmUpModel()` loads the model before the first check),
  **Run model self-test**, and set and test the laptop server URL.

### Import a file instead of recording

Home > **Import a .wav or .m4a file** opens the Android picker.
`audio/AudioImporter.kt` copies WAV files unchanged. For m4a/mp3/3gp it decodes with
`MediaExtractor` + `MediaCodec`, mixes to mono, resamples to 16 kHz and writes a clean
PCM16 WAV. Then `submit()` runs exactly as above.

### Self-test without a microphone

`adb shell am start -n com.unscripted.voicevital/.MainActivity --es action selftest`
copies `assets/selftest.wav` to the cache and sends it through the normal path. It
proves the model, the quality gate, the database and the result screen all work. The
intent is read only in `onCreate`, so force-stop the app first.

### Laptop server mode (optional)

If Settings is set to "Laptop server", `submit()` sends a Retrofit multipart request
to `POST /v1/screen` with the WAV, the mode and the symptoms. `backend/api_server.py`
runs the same pipeline with PyTorch and returns the same JSON shape. The rest of the
app does not change.

---

## Part 3 - What each folder and file is for

```
unscripted voice app/
├── README.md              setup, build, install, verified numbers, known differences
├── HOW_IT_RUNS.md         this file
├── .gitignore             ignores the 366 MB model, build output, .deps, local paths
├── model/                 output of the export step (not the app)
├── tools/                 laptop scripts that build and check the model
├── backend/               optional FastAPI server (same answers, needs a laptop)
└── android/               the app itself
```

### `model/`
| File | Role |
|---|---|
| `voice_vital.onnx` | One fused graph: WavLM encoder (layers 6/9/12) + stage 1 (3 columns) + 15 disease heads. 366.6 MB. Built once, then pushed to the phone. Not in git, not in the APK. |
| `heads.json` | The map of that graph: `order` (which output number is which head), stage 1 columns, val/baseline/external AUC for each head, and the plain-language disease text. |
| `_verify/` | Laptop reference scores (gitignored) used by `verify_onnx.py`. |

### `tools/`
| File | Role |
|---|---|
| `export_onnx.py` | Reads the checkpoints in `../speech-disease` (read only) and exports the fused ONNX file plus `heads.json`. Keeps fp16 frame storage so the phone matches the laptop. |
| `make_reference.py` | Runs the PyTorch path on real clips and saves the laptop scores. Needs torch. |
| `verify_onnx.py` | Runs the ONNX file with onnxruntime and compares all 18 heads with the laptop. Last run: 6/6 clips same top finding, worst difference 0.0030. |

### `backend/`
| File | Role |
|---|---|
| `api_server.py` | FastAPI server: `GET /v1/health`, `POST /v1/screen` (audio + mode + symptoms). Quality gate, mode filter, red-flag escalation. Only used when the app is in server mode. It imports from `speech-disease` and never writes there. |
| `requirements.txt` | Server packages (FastAPI, uvicorn). |
| `.deps/` | Those packages installed next to the server, not in the research repo's venv. Gitignored. |

### `android/` - project level
| File | Role |
|---|---|
| `settings.gradle.kts`, `build.gradle.kts`, `gradle/` | Gradle project, plugin versions, wrapper. |
| `gradle.properties` | AndroidX and JVM flags for the build. |
| `local.properties` | Your SDK path. Machine-specific, gitignored. |
| `gradlew`, `gradlew.bat` | Build launchers. JDK 17 must be on `JAVA_HOME`. |

### `android/app/` - the app module
| File | Role |
|---|---|
| `build.gradle.kts` | App id `com.unscripted.voicevital`, minSdk 26, target 35, Compose, Room with KSP, Retrofit, and `onnxruntime-android 1.20.0`. `abiFilters` keeps only arm64-v8a and x86_64. |
| `src/main/AndroidManifest.xml` | Declares the microphone and internet permissions and the single portrait `MainActivity`. |
| `src/main/res/values/strings.xml` | App name and fixed text. |
| `src/main/res/values/themes.xml` | Base Android theme behind Compose. |
| `src/main/assets/heads.json` | Copy of `model/heads.json`. The app reads the head order and AUC numbers from here, so it works with no files beyond the model. |
| `src/main/assets/selftest.wav` | 9.3 s dysarthria clip, 16 kHz PCM16, used by the self-test. |
| `build/` | Build output. Generated, gitignored. The APK is `app/build/outputs/apk/demo/app-demo.apk`. |

### `src/main/java/com/unscripted/voicevital/`
| File | Role |
|---|---|
| `MainActivity.kt` | Entry point. Starts Compose, creates the controller, reads the self-test intent, switches between the five screens, shows the error dialog and the busy overlay. |
| `AppController.kt` | The brain of the UI. Holds screen state, mode, symptoms, history, baseline, model status. Runs `submit()`, `runSelfTest()`, `warmUpModel()`, `saveResult()` and `refresh()`. |

### `.../audio/`
| File | Role |
|---|---|
| `WavRecorder.kt` | 16 kHz mono PCM recording with a live level meter. Writes the WAV header and appends samples. Returns duration, loudness, noise floor, SNR and clipping. |
| `WavReader.kt` | Reads any standard WAV into 16 kHz mono floats. Handles 8/16/24/32-bit, float and stereo, and resamples. |
| `WavUtils.kt` | Writes and patches the 44-byte WAV header, and writes a PCM16 WAV. |
| `AudioImporter.kt` | Turns a picked `.wav`, `.m4a` or `.mp3` into a 16 kHz mono WAV with `MediaCodec`. |

### `.../ml/`
| File | Role |
|---|---|
| `Fft.kt` | Radix-2 FFT, power spectrum, autocorrelation, spectral flatness, Hann window, percentile. The math base for all biomarkers. |
| `Biomarkers.kt` | Computes the 12 voice metrics on the phone, close to `src/biomarkers.py`. |
| `QualityGate.kt` | Port of the server's `check_audio_quality()`. Blocks scoring on bad audio, with separate limits for voice and heart mode. |
| `Triage.kt` | Port of `build_triage_summary()` and `apply_symptoms()`. Levels, headlines, action text, observations, red-flag escalation, disclaimer text. |
| `ModelMeta.kt` | Reads `assets/heads.json` into data classes, holds the voice/cardiac head lists, and finds the ONNX file on disk (`ModelFiles`). |
| `OnnxScorer.kt` | Owns the onnxruntime session. One call in, 18 scores out. |
| `LocalEngine.kt` | The offline pipeline in one place: file -> WAV -> quality gate -> ONNX -> stage 1 -> mode filter -> biomarkers -> triage -> the same response class the server returns. |

### `.../data/`
| File | Role |
|---|---|
| `Recording.kt` | Room entity, DAO and database `voice_vital.db`. One row per saved screening, with the full answer kept as JSON. |
| `Baseline.kt` | The 30-day personal baseline: mean, sd, percent change, and the 1.5 sd / 15 % rule with 2 consecutive checks. |
| `Prefs.kt` | SharedPreferences: backend URL and scoring mode (`ondevice` by default). |

### `.../net/`
| File | Role |
|---|---|
| `Api.kt` | Retrofit client, multipart upload, and the data classes for the server JSON. Also used to hold the offline answer, so both paths share one shape. |

### `.../ui/`
| File | Role |
|---|---|
| `HomeScreen.kt` | Start screen: mode, symptoms, record or import, baseline summary. |
| `RecordScreen.kt` | Guided prompts, countdown, live level meter, start/stop. Calls the recorder, then `submit()`. |
| `ResultScreen.kt` | Triage card, quality numbers, top patterns, biomarkers, baseline deltas, evidence drawer. |
| `HistoryScreen.kt` | Trend chart, baseline list, saved screenings, delete history. |
| `SettingsScreen.kt` | Scoring mode, model path, load model, self-test, backend URL and connection test. |
| `Components.kt` | Shared cards, key-value rows, score bar and the disclaimer banner that must stay on every screen. |
| `Theme.kt` | Colours and typography for the whole app. |

---

## Part 4 - One-line summary

Tap -> controller reads Room and settings -> you pick mode and symptoms -> the phone
records 16 kHz mono WAV with a live meter -> the quality gate rejects bad audio -> one
ONNX file scores 18 heads -> Kotlin biomarkers and triage turn the numbers into plain
words -> the row is saved in Room -> the result and your 30-day trend are drawn.
All of it happens on the phone, with the airplane mode on.
