> **Version 1.0.5** See [current provisioning and signing instructions](RUN_UPDATED.md). External storage is only a temporary import location on trusted devices. Keep the model off devices you do not control. The demo build uses local development signing and is unsuitable for public release.

# Voice as a Vital Sign - offline Android screening app

An Android app that scores voice and heart-sound recordings **on the phone**, with no
internet and no laptop. It uses the trained research models from `../speech-disease`
(WavLM encoder + stage 1 + 15 disease heads), exported to one ONNX file.

> **Research screening aid - not a medical diagnosis.**
> Every model has validation AUC only. `external_auc` is `null` for every head, so no
> head is proven on an outside clinic. Scores are early screening indicators. The app
> never says that you have a disease.

## What is in this folder

```
unscripted voice app/
├── model/
│   ├── voice_vital.onnx     encoder + all heads, 366.6 MB (built by tools/export_onnx.py)
│   └── heads.json           head order, validation numbers, plain-language text
├── tools/
│   ├── export_onnx.py       PyTorch checkpoints -> one ONNX graph (run once)
│   ├── make_reference.py    laptop scores for real clips (needs torch)
│   └── verify_onnx.py       ONNX vs laptop comparison (needs onnxruntime)
├── backend/                 optional laptop server (FastAPI) - same answers
└── android/                 Kotlin + Jetpack Compose app
    └── app/src/main/
        ├── assets/          heads.json + selftest.wav
        └── java/com/unscripted/voicevital/
            ├── audio/       WavRecorder, WavReader, WavUtils, AudioImporter
            ├── ml/          Fft, Biomarkers, QualityGate, Triage, ModelMeta, OnnxScorer, LocalEngine
            ├── data/        Room entity/DAO, 30-day baseline, Prefs
            ├── net/         Retrofit client (only for the optional server mode)
            └── ui/          Home, Record, Result, History, Settings
```

Nothing inside `../speech-disease` is changed. The tools only read from it.

## 1. Build the model (once)

```bash
cd "unscripted voice app/tools"
SP="C:/Projects/unscripted hackathon/speech-disease"
PYTHONPATH="$SP/src;C:/Projects/unscripted hackathon/unscripted voice app/backend/.deps" \
  "$SP/.venv/Scripts/python.exe" export_onnx.py
```

This writes `model/voice_vital.onnx` (366.6 MB) and `model/heads.json`.
Copy `heads.json` into `android/app/src/main/assets/` after a re-export.

## 2. Check the phone numbers against the laptop

```bash
cd "unscripted voice app/tools"
SP="C:/Projects/unscripted hackathon/speech-disease"
PYTHONPATH="$SP/src" "$SP/.venv/Scripts/python.exe" make_reference.py   # needs torch
/tmp/py312/python.exe verify_onnx.py                                    # needs onnxruntime
```

Last run: **6/6 clips keep the same top finding, worst score difference 0.0030** over
18 heads x 6 clips. Example (dysarthria clip): laptop `dysarthria=1.0000,
neuro=0.9999`; phone `dysarthria=1.0000, neuro=0.9999`.

## 3. Build and install the app

JDK 17 and the Android SDK are needed. On this machine JDK 17 is not on the PATH:

```bash
cd "unscripted voice app/android"
export JAVA_HOME="/tmp/jdk/jdk-17.0.21.1+2"
./gradlew.bat assembleDemo
adb install -r app/build/outputs/apk/demo/app-demo.apk
```

The APK is about 51 MB (onnxruntime for arm64 + x86_64; the model is not inside).

`local.properties` must point at your SDK:

```
sdk.dir=C:/Users/<you>/AppData/Local/Android/Sdk
```

## 4. Put the model on the phone (one time)

```bash
adb push model/voice_vital.onnx \
  /sdcard/Android/data/com.unscripted.voicevital/files/voice_vital.onnx
```

Start the app once before the push, so the folder exists. The app reads the file from
private no-backup storage after verifying and importing the provisioned file. The external copy is removed after verification.
Settings shows the exact path and a "Load model now" button.

## 5. Use it

1. Home: choose **Voice screening** or **Heart sound (stethoscope)**.
2. Tick any symptoms. Red-flag answers override every score.
3. Record the guided take (30 s voice / 20 s heart) or import a `.wav` / `.m4a`.
4. The result shows the triage card, the top patterns, biomarkers, your 30-day baseline
   deltas, and each head's val AUC, baseline AUC, external AUC and tier.
5. Every result is stored in Room on the phone. History shows the trend.

Offline check without a microphone:

```bash
adb shell am start -n com.unscripted.voicevital/.MainActivity --es action selftest
```

It scores the bundled `selftest.wav` and opens the normal result screen.

## 6. Optional: laptop server mode

Settings > Scoring mode > "Laptop server". Start the server:

```bash
cd "unscripted voice app/backend"
SPEECH_DISEASE_DIR="C:/Projects/unscripted hackathon/speech-disease" \
PYTHONPATH="C:/Projects/unscripted hackathon/unscripted voice app/backend/.deps" \
"C:/Projects/unscripted hackathon/speech-disease/.venv/Scripts/python.exe" \
  api_server.py --host 0.0.0.0 --port 8000
```

Then set the URL in Settings: `http://10.0.2.2:8000/` (emulator), or
`adb reverse tcp:8000 tcp:8000` + `http://127.0.0.1:8000/` (USB phone), or the laptop
LAN IP.

## 7. Safety rules the app enforces

1. **Modality separation.** Voice mode scores only the 10 speech/breathing/neuro heads.
   Heart mode scores only the 5 valve heads, which were trained on 4 kHz stethoscope PCG
   (BMD-HS). The on-device engine and the server both filter heads by mode.
2. **Quality gate** before any model: hard reject under 1 s and warn under 5 s, silent or
   too quiet, real clipping, high background noise and low SNR. Heart mode uses louder
   limits because PCG is louder than speech.
3. **Guided capture** that matches training: 10 s sustained "aaaa", 10 s counting 1-20,
   10 s deep breathing with one cough; heart mode 20 s steady stethoscope sound.
4. **Personal 30-day baseline** in Room: mean and sd for pitch range, jitter, shimmer,
   HNR, speech rate, pause count and the three cluster scores. A shift is flagged only
   when it is larger than 1.5 sd or 15 % and repeats on 2+ checks.
5. **Honest wording**: a banner on every screen, validation numbers per head, and urgent
   care advice for chest pain, shortness of breath or sudden slurred speech.

## 8. What was verified on the phone

The ONNX model was pushed to the phone and the app scored the bundled clip offline.
Scores read back from the app's Room database:

| | laptop (PyTorch) | phone (ONNX) |
|---|---|---|
| dysarthria | 1.0000 | 1.0 |
| neuro cluster | 0.9999 | 1.0 |
| cardiac cluster | 0.9893 | 0.989 |
| respiratory cluster | 0.5878 | 0.588 |
| pneumonia | - | 0.234 |
| cld | - | 0.118 |

Quality gate on the phone for the same clip: peak 0.5121, loudness -13.3 dB,
noise floor -47.2 dB, SNR 34.0 dB, passed (laptop: 0.5121 / -13.3 / -47.1 / 33.8).

Biomarkers, same clip:

| metric | laptop | phone |
|---|---|---|
| voiced ratio | 0.696 | 0.699 |
| pitch median | 238.3 Hz | 238.8 Hz |
| jitter | 0.94 % | 0.93 % |
| shimmer | 11.20 % | 11.19 % |
| HNR | 7.6 dB | 7.6 dB |
| spectral flatness | 0.0268 | 0.027 |
| pauses | 2 | 2 |
| pitch range | 202.3 Hz | 119.3 Hz |
| speech rate | 4.71 syl/s | 9.72 syl/s |

The last two differ. Pitch range spreads because the phone uses autocorrelation instead
of librosa's YIN, and speech rate uses a simpler onset detector. Both are consistent
with themselves on one phone, so the 30-day baseline still compares like with like. Do
not compare those two numbers with the laptop.

Also verified: `assembleDemo` builds a 50.7 MB APK; it installs on the phone, the
self-test writes a saved result, and the result screen shows the triage card. Server
mode was checked separately (voice and heart modes, quality rejection, red-flag triage,
HTTP 400 on bad input).

Not verified: a live microphone take in the app. Record one 30-second check on the
device before the demo. The app needs it anyway to start your baseline.

Note: the debug build shows once an "Android App Compatibility" dialog about 16 KB
library alignment (onnxruntime 1.20). Tap OK; it does not affect scoring.
