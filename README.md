# VoiceMed (`speech-disease`)

AI-powered voice & acoustic vital screening system built for **Unscripted 2026 (Track 01: Voice as a Vital Sign)**.

It uses a two-stage acoustic architecture over a frozen **WavLM Base+** encoder:
- **Stage 1 (Cluster screening):** Broad acoustic category scores (`neuro`, `respiratory`, `cardiac`).
- **Stage 2 (Condition heads):** 15 specialized attention heads — **10 Voice** conditions (`parkinsons`, `dysarthria`, `depression`, `stuttering`, `covid19`, `asthma`, `cld`, `pneumonia`, `chronic_bronchitis`, `emphysema`) and **5 Heart Sound** valve/murmur conditions (`aortic_stenosis`, `aortic_regurgitation`, `mitral_regurgitation`, `mitral_stenosis`, `multi_valvular`).
- **Vocal Biomarkers & Triage:** Extracts 12 acoustic biomarkers (pitch median/range, jitter, shimmer, HNR, speech rate, breath pauses, voiced ratio, spectral flatness), gates poor recordings, applies symptom red-flag escalation, and outputs plain-language screening guidance.

> **Research disclaimer:** VoiceMed is a research screening aid, not a medical diagnostic tool. Models currently report internal validation AUC (`external_auc` is `null`).

---

## Folder Structure

```text
speech-disease/
├── README.md
├── PANEL_DEMO_GUIDE.md         curated demo checklist for panel presentations
├── requirements.txt
├── app.py                      VoiceMed web server (UI + /api/health, /api/analyze, /api/explain, /api/speak)
├── ui/
│   └── index.html              Apple-style VoiceMed web interface
├── data/
│   ├── raw/<dataset>/          audio datasets (gitignored)
│   └── meta.csv                dataset manifest (path, patient_id, dataset, task_type, disease, category)
├── src/
│   ├── prepare_data.py         MDVR-KCL + TORGO -> data/raw/combined + meta.csv
│   ├── prepare_coswara.py      Coswara-Data -> data/raw/coswara + meta.csv
│   ├── extract.py              WavLM feature extraction (run once per dataset)
│   ├── train1.py               Stage 1 cluster training + shared model/loss code
│   ├── train2.py               Stage 2 per-disease head training
│   ├── infer.py                CLI inference helper
│   ├── biomarkers.py           12 clinical vocal biomarkers + triage builder
│   └── ai_voice.py             Optional Gemini plain-language explanation & TTS
├── checkpoints/                stage1.pt + stage2/<disease>.pt
├── results/                    <task>.json evaluation metrics
├── feats/                      cached WavLM frame tensors (gitignored)
├── panel_demo_samples/         6 verified sample WAVs for drag-and-drop demos (gitignored)
└── b2b/                        isolated B2B consented collection & custom training portal
    ├── app.py
    ├── README.md
    └── ui/
```

---

## Quick Start (Web Server & UI)

```powershell
cd "c:\Projects\unscripted hackathon\speech-disease"
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe app.py --host 0.0.0.0 --port 8000
```

Open **`http://localhost:8000`** in your browser.
*(Optional: add `GEMINI_API_KEY=...` in `.env` inside `speech-disease/` to enable the **Explain with AI** and **Listen** buttons.)*

---

## How the Website Works

The website ([ui/index.html](ui/index.html)) is an Apple Health / Voice Memos-inspired web interface backed by the Python HTTP server ([app.py](app.py)):

1. **Choose Screening Mode (`Voice Screening` vs `Heart Sound`):**
   - **Voice Screening** runs only the 10 neurological, speech, and respiratory models plus all 12 vocal biomarkers.
   - **Heart Sound** prompts to confirm stethoscope placement and isolates the 5 cardiac valve/murmur models while hiding speech biomarkers.
2. **Optional Symptoms & Red Flags:**
   - Users can toggle **Fever**, **Cough > 2 weeks**, **Shortness of breath**, **Chest pain**, and **Sudden slurred speech**.
   - Any red-flag symptom triggers an immediate urgent warning banner in the UI and forces final triage to **Urgent Care** (`urgent`).
3. **Capture or Upload Audio:**
   - **Live Record:** Uses Web Audio (`AudioContext`) to guide the user through either a **30s 3-prompt voice check** (`10s sustained "aaaa"`, `10s counting 1–20`, `10s deep breath + cough`) or a **20s heart-sound check**, with a 46-bar real-time waveform, live dB/clipping/noise meter, and browser-side 16 kHz mono WAV encoding.
   - **Upload Audio & Demo Samples:** Accepts dragged-and-dropped WAV/M4A/MP3/OGG/WebM files (decoded and converted to 16 kHz mono WAV in the browser when supported) or one-click **Demo Samples** (marked `Demo · Not your result` and excluded from saved history).
4. **Backend Quality Gate & Inference (`POST /api/analyze`):**
   - `check_audio_quality()` verifies duration (`>= 1s` hard floor, `5s+` recommended), loudness, noise floor, SNR, and clipping before touching the ML models. Failed clips stop early with a `retake` card and actionable advice.
   - Valid audio passes through WavLM (`extract.py`), Stage 1 cluster gating, mode-filtered Stage 2 heads (with optional SHA-256-verified Platt calibration from `../unscripted voice app/model/heads.json`), `extract_biomarkers()`, and `apply_symptoms()`.
5. **Summary, Details, History & 30-Day Baseline:**
   - **Result** displays the status pill (`Urgent Care`, `Elevated`, `Monitor`, `Low signal`, `Retake`), flagged scores (`>= 35/100`), expandable disease context (`When to see a doctor`), optional Gemini AI summary (`/api/explain` + `/api/speak`), **Audio quality** metrics, **Voice measurements**, **Model test results** (AUC table), and a rolling **30-Day Baseline** stored in browser `localStorage` (flags persistent shifts exceeding `max(1.5 × SD, 15%)` across two consecutive valid checks after >= 3 checks).
   - **History** renders searchable past checks and an interactive `<canvas>` score trend scrubber separately for Voice and Heart modes.

---

## How the Android App (`VoiceMed`) Works

The companion offline Android app (`../unscripted voice app/`) runs the exact same pipeline natively on-device using Jetpack Compose, Room, and ONNX Runtime (or optionally connects to a laptop server):

1. **On-Device Model Packaging (`model/voice_vital.onnx` + `heads.json`):**
   - A fused ~366.6 MB ONNX graph combines the WavLM encoder (layers 6, 9, 12), Stage 1 columns, and all 15 Stage 2 heads into a single `[1, samples]` tensor graph.
   - `heads.json` bundled in Android assets provides output index ordering, Platt calibration parameters, validation/external AUC evidence, and plain-language guidance.
2. **Guided Capture & Audio Import (`WavRecorder.kt` / `AudioImporter.kt`):**
   - Records 16 kHz mono 16-bit PCM WAV files directly on the phone with a 10 Hz `StateFlow` level meter (`CLIP`, `NOISY`, `TOO QUIET`, `GOOD`) across the 30s voice or 20s heart prompts, or imports `.wav`/`.m4a`/`.mp3` files via `MediaCodec`.
3. **Offline Inference Pipeline (`LocalEngine.kt`):**
   - Clips audio to 30s -> runs `QualityGate.kt` (matching server dB/SNR/clipping limits) -> runs `OnnxScorer.kt` (`onnxruntime-android`) -> filters Stage 2 heads by `VOICE_TASKS` or `CARDIAC_TASKS` -> computes 12 voice biomarkers via on-device radix-2 FFT & autocorrelation (`Biomarkers.kt`, `Fft.kt`) -> produces triage and red-flag escalation (`Triage.kt`).
   - Temporary WAV audio is deleted immediately after scoring; only numeric results and metadata are persisted.
4. **Local History & 30-Day Baseline (`voice_vital.db` & `Baseline.kt`):**
   - Room stores checks locally for the **History** trend canvas and computes rolling 30-day baselines per metric and cluster score.
   - **Settings** lets the user switch between offline **On-device** scoring and optional **Laptop server** mode (`POST /v1/screen`), warm up the ONNX model, or run the bundled `selftest.wav` check.

---

## Model Training & CLI Pipeline

### 1. Setup & Data Preparation
```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
`data/meta.csv` uses columns `path,patient_id,dataset,task_type,disease,category` (keeping `patient_id` grouped so speakers never leak between train and val splits):
```bash
python src/prepare_data.py                              # MDVR-KCL + TORGO -> data/raw/combined/
python src/prepare_coswara.py                           # Coswara-Data -> data/raw/coswara/
```

### 2. Feature Extraction & Training
```bash
python src/extract.py                                   # extract WavLM frames once (~7 MB per 30s clip)
python src/train1.py                                    # Stage 1: category gating
python src/train2.py parkinsons                         # Stage 2: one disease head per run
python src/train2.py dysarthria
python src/train2.py covid19
```
- Use `--holdout <dataset>` for external test evaluation and compare against the logistic-regression baseline.
- CLI inference:
```bash
python src/infer.py recording.wav                       # Stage 2 heads run for Stage 1 scores >= 0.2
python src/infer.py recording.wav --all                 # evaluate every disease head
```

---

## B2B Consented Data Collection & Custom Disease Training (`b2b/`)

The `b2b/` folder provides a **separate, local-first clinic/partner portal** for collecting consented recordings and training new disease heads **without modifying or overwriting `checkpoints/`**.

### Start the B2B Portal
```powershell
cd "c:\Projects\unscripted hackathon\speech-disease"
.\.venv\Scripts\python.exe b2b/app.py
```
Open **`http://127.0.0.1:8090`** (bound strictly to localhost).

### How B2B Collection & Training Works
1. **Strict Modality Separation & Metadata:**
   - Each upload captures a label group (or custom label / `healthy`), disease name, anonymous study participant code, age, gender, device type, language, diagnosis status, and explicit consent — **no PII** (names, phones, emails, MRNs).
   - Fixed recording tasks keep samples comparable and prevent mixing modalities:
     - `speech` (passage, sustained vowel, or counting)
     - `respiratory` (cough or breathing recording)
     - `heart_sound` (PCG stethoscope recording)
2. **Training Readiness Gates:**
   - Custom training is unlocked in the B2B UI only when a disease has:
     1. At least **3 distinct diseases** inside its label group, and
     2. At least **500 consented recordings** for that disease (alongside comparable controls/conditions in the same modality).
3. **Reuse of Core Pipeline in Isolation:**
   - Uploads append atomically to `b2b/data/metadata.json` with audio under `b2b/data/audio/<disease>/`.
   - Clicking **Train** generates a modality-compatible CSV slice and invokes the main `src/extract.py` and `src/train2.py` pipeline into isolated artifacts:
     - Cached features: `feats/b2b_<disease>_<dataset-version>/`
     - Trained weights: `b2b/checkpoints/stage2/<disease>.pt`
     - Metrics: `b2b/results/`
   - Production/demo weights under `checkpoints/` stay untouched until a B2B head is independently validated.
