# VoiceMed Panel Demo Script & Verified Recordings

These 6 recordings are real clinical dataset samples from `data/raw/` that were verified against the live calibrated `VoiceMed` server (`calibrated=True`) to produce clean quality-gate checks and clear triage outcomes.

> **Important:** Open `http://localhost:8000`, switch to **Upload Audio**, and match **Recording type** (`Voice Screening` vs `Heart Sound`) before dropping each file. Uploaded files also save locally in **History** so you can demonstrate trends and your 30-day baseline!

## 1. Healthy Control (Baseline / Low Signal)
- **File:** `01_healthy_control_voice.wav`
- **Recording type:** `Voice Screening`
- **Expected Result:**
  - Status pill: **Low signal** (`low`)
  - Audio quality: **Quality OK**
  - Scores panel: *"All scores below 35 out of 100"* (top score ~19/100)

## 2. Dysarthria (Neurological / Motor Speech)
- **File:** `02_dysarthria_voice.wav`
- **Recording type:** `Voice Screening`
- **Expected Result:**
  - Status pill: **Elevated** (`elevated`)
  - Audio quality: **Quality OK**
  - Top condition: **Dysarthria** (~100/100)

## 3. Stuttering (Speech Motor Fluency)
- **File:** `03_stuttering_voice.wav`
- **Recording type:** `Voice Screening`
- **Expected Result:**
  - Status pill: **Elevated** (`elevated`)
  - Audio quality: **Quality OK**
  - Top condition: **Stuttering** (~100/100)

## 4. COVID-19 (Respiratory)
- **File:** `04_covid19_respiratory_voice.wav`
- **Recording type:** `Voice Screening`
- **Expected Result:**
  - Status pill: **Monitor** (`moderate`)
  - Audio quality: **Quality OK**
  - Top condition: **COVID-19** (~50/100)

## 5. Chronic Bronchitis (Respiratory)
- **File:** `05_chronic_bronchitis_voice.wav`
- **Recording type:** `Voice Screening`
- **Expected Result:**
  - Status pill: **Elevated** (`elevated`)
  - Top condition: **Chronic Bronchitis** (~100/100)

## 6. Mitral Regurgitation (Heart Sound Mode)
- **File:** `06_mitral_regurgitation_heart.wav`
- **Recording type:** `Heart Sound` (confirm `"Use Heart Mode"` in the Stethoscope prompt)
- **Expected Result:**
  - Status pill: **Monitor** (`moderate`)
  - Top condition: **Mitral Regurgitation** (~44/100)
  - Note for panel: Cardiac mode isolates the 5 heart valve/murmur models and hides voice biomarkers.

## Bonus Live Demo Step: Symptom Red-Flag Escalation
- Toggle on **Chest pain** (or **Shortness of breath** / **Sudden slurred speech**) under **Symptoms (Optional)** and re-run `01_healthy_control_voice.wav` or any recording.
- **Expected Result:** Immediate escalation to **Urgent Care** (`urgent`), demonstrating clinical safety rules overriding acoustic scores when red-flag symptoms are present.
