"""
biomarkers.py - Extract interpretable acoustic vocal biomarkers and plain-language
disease/triage context from a 16 kHz mono speech recording.
"""
import numpy as np
import librosa


DISEASE_INFO = {
    "parkinsons": {
        "name": "Parkinson's Disease",
        "cluster": "Neurological / Motor",
        "summary": (
            "Parkinson's often affects the basal ganglia and laryngeal motor control years before "
            "classic motor symptoms become obvious, leading to reduced loudness variation, "
            "monotone pitch, breathiness, and subtle vocal tremor."
        ),
        "vocal_cues": [
            "Narrow pitch range (monotone prosody)",
            "Elevated jitter or shimmer (micro-instability in vocal fold vibration)",
            "Reduced harmonics-to-noise ratio (breathier or softer voice)",
        ],
        "when_to_see_doctor": (
            "If elevated scores persist across multiple recordings alongside stiffness, tremor, "
            "softening voice, or smaller handwriting, schedule a routine neurological checkup."
        ),
    },
    "dysarthria": {
        "name": "Dysarthria / Motor Speech Impairment",
        "cluster": "Neurological / Motor",
        "summary": (
            "Dysarthria reflects weakness, slowness, or incoordination of the muscles used for "
            "speech (lips, tongue, vocal folds, diaphragm), linked to neuromuscular conditions "
            "such as ALS, stroke recovery, or cranial nerve dysfunction."
        ),
        "vocal_cues": [
            "Slower syllable/onset rate or uneven pacing",
            "More frequent pauses between short phrases",
            "Irregular pitch stability and slurred consonant transitions",
        ],
        "when_to_see_doctor": (
            "Seek prompt medical evaluation if slurring, effortful speech, or swallowing "
            "difficulty appeared suddenly or is steadily worsening."
        ),
    },
    "covid19": {
        "name": "COVID-19 / Acute Respiratory Infection",
        "cluster": "Respiratory / Airway",
        "summary": (
            "Acute viral upper and lower airway inflammation alters vocal-fold vibration, "
            "resonance, and breath support—often showing up in sustained vowels, counting, "
            "and breathing/cough acoustics."
        ),
        "vocal_cues": [
            "Increased vocal roughness or lower HNR from mucosal inflammation",
            "Shorter breath phrases or altered spectral flatness",
            "Audible airway turbulence during breathing or speech",
        ],
        "when_to_see_doctor": (
            "Consider a viral antigen/PCR test and monitor fever, cough, or oxygen levels. "
            "Seek urgent care for shortness of breath, chest pain, or confusion."
        ),
    },
    "asthma": {
        "name": "Asthma / Airway Constriction",
        "cluster": "Respiratory / Airway",
        "summary": (
            "Bronchial narrowing and airway hyper-responsiveness change airflow pressure "
            "below the vocal folds, causing subtle expiratory strain, wheeze-like harmonics, "
            "and shorter breath-to-speech endurance."
        ),
        "vocal_cues": [
            "Frequent breath pauses during continuous counting or reading",
            "Reduced steady phonation stability (shimmer shifts)",
            "Higher airflow noise relative to harmonic energy",
        ],
        "when_to_see_doctor": (
            "Discuss spirometry or inhaler review with a doctor if accompanied by wheezing, "
            "chest tightness, night coughing, or exercise breathlessness."
        ),
    },
    "cld": {
        "name": "Chronic Lung Disease (CLD / COPD)",
        "cluster": "Respiratory / Airway",
        "summary": (
            "Chronic obstructive or restrictive lung conditions reduce vital capacity and "
            "expiratory flow, requiring more frequent inhalations and altering laryngeal "
            "tension during sustained speech."
        ),
        "vocal_cues": [
            "Higher pause count and shorter uninterrupted speech segments",
            "Lower vocal energy consistency and reduced HNR",
            "Strained breathing patterns on deep-breath segments",
        ],
        "when_to_see_doctor": (
            "Consult a physician or pulmonologist for lung function testing if persistent "
            "cough, phlegm, or exertional breathlessness is present."
        ),
    },
    "pneumonia": {
        "name": "Pneumonia / Lower Respiratory Strain",
        "cluster": "Respiratory / Airway",
        "summary": (
            "Lower respiratory infection and alveolar fluid reduce lung compliance and "
            "breath support, creating measurable acoustic strain, breathiness, and broken "
            "speech phrasing."
        ),
        "vocal_cues": [
            "Shortened speech segments with frequent breath recovery pauses",
            "Increased breathy noise / lower harmonics-to-noise ratio",
            "Elevated amplitude instability (shimmer) under reduced airflow",
        ],
        "when_to_see_doctor": (
            "Seek prompt clinical evaluation—especially if accompanied by fever, chills, "
            "productive cough, rapid breathing, or chest discomfort."
        ),
    },
    "depression": {
        "name": "Depression / Affective Speech Shift",
        "cluster": "Neurological / Motor",
        "summary": (
            "Depressive episodes frequently alter psychomotor timing and autonomic control "
            "of the vocal tract, showing up as flatter intonation, longer speech pauses, and "
            "reduced articulatory energy."
        ),
        "vocal_cues": [
            "Narrower pitch range and reduced pitch variability",
            "Longer or more frequent silent pauses between phrases",
            "Slower speech onset cadence and softer vocal energy",
        ],
        "when_to_see_doctor": (
            "If persistent low mood, fatigue, sleep changes, or reduced interest last more "
            "than two weeks, talk with a primary care doctor or mental health professional."
        ),
    },
    "stuttering": {
        "name": "Stuttering / Speech Fluency Disruption",
        "cluster": "Neurological / Motor",
        "summary": (
            "Developmental or neurogenic stuttering disrupts speech-motor timing, producing "
            "sound/syllable repetitions, blocks, and prolongations during connected speech."
        ),
        "vocal_cues": [
            "Irregular syllable onset timing and abrupt silent blocks",
            "Prolonged voiced segments with fluctuating pitch or intensity",
            "Frequent restarts or pauses mid-phrase",
        ],
        "when_to_see_doctor": (
            "Consult a speech-language pathologist for fluency therapy, or seek prompt "
            "neurological review if stuttering began suddenly in adulthood."
        ),
    },
    "chronic_bronchitis": {
        "name": "Chronic Bronchitis",
        "cluster": "Respiratory / Airway",
        "summary": (
            "Persistent bronchial inflammation and mucus increase airway resistance and "
            "turbulence during breathing and phonation."
        ),
        "vocal_cues": [
            "Coarser airflow acoustics and lower harmonics-to-noise ratio",
            "Increased spectral flatness from airway turbulence",
            "Shortened expiratory support during continuous speech",
        ],
        "when_to_see_doctor": (
            "See a clinician for lung function testing if a productive cough lasts weeks "
            "or recurs across consecutive years."
        ),
    },
    "emphysema": {
        "name": "Emphysema",
        "cluster": "Respiratory / Airway",
        "summary": (
            "Loss of alveolar elasticity reduces expiratory driving pressure and airflow "
            "reserve, creating breathy phonation and altered respiratory acoustics."
        ),
        "vocal_cues": [
            "Higher breathy noise and lower HNR",
            "More frequent breath recovery pauses",
            "Reduced steady vocal amplitude across longer phrases",
        ],
        "when_to_see_doctor": (
            "Discuss spirometry and pulmonary care with a doctor if experiencing progressive "
            "shortness of breath on mild exertion."
        ),
    },
    "aortic_stenosis": {
        "name": "Aortic Stenosis (Heart Sound)",
        "cluster": "Cardiac / Heart Sound",
        "summary": (
            "Narrowing of the aortic valve creates a characteristic systolic ejection murmur "
            "in phonocardiogram (PCG) heart sound recordings."
        ),
        "vocal_cues": [
            "Crescendo-decrescendo systolic acoustic murmur energy",
            "Low-frequency valve turbulence in PCG heart cycles",
        ],
        "when_to_see_doctor": (
            "Note: Trained on stethoscope heart sounds (PCG). Seek cardiology evaluation "
            "and echocardiography for suspected valve murmurs, dizziness, or chest pain."
        ),
    },
    "aortic_regurgitation": {
        "name": "Aortic Regurgitation (Heart Sound)",
        "cluster": "Cardiac / Heart Sound",
        "summary": (
            "Incomplete aortic valve closure allows backward blood flow during diastole, "
            "producing an early high-pitched diastolic murmur in heart sound recordings."
        ),
        "vocal_cues": [
            "Diastolic acoustic turbulence following the second heart sound",
            "Altered S1/S2 energy ratio across cardiac cycles",
        ],
        "when_to_see_doctor": (
            "Note: Trained on stethoscope heart sounds (PCG). Consult a physician for "
            "auscultation and echocardiogram if shortness of breath or palpitations occur."
        ),
    },
    "mitral_regurgitation": {
        "name": "Mitral Regurgitation (Heart Sound)",
        "cluster": "Cardiac / Heart Sound",
        "summary": (
            "Leaky mitral valve closure causes blood to flow backward into the left atrium "
            "during systole, producing a holosystolic murmur in PCG recordings."
        ),
        "vocal_cues": [
            "Sustained holosystolic murmur energy between S1 and S2",
            "Softened S1 intensity relative to systolic turbulence",
        ],
        "when_to_see_doctor": (
            "Note: Trained on stethoscope heart sounds (PCG). Schedule a cardiology check "
            "if experiencing fatigue, ankle swelling, or exertional breathlessness."
        ),
    },
    "mitral_stenosis": {
        "name": "Mitral Stenosis (Heart Sound)",
        "cluster": "Cardiac / Heart Sound",
        "summary": (
            "Narrowing of the mitral valve restricts ventricular filling, producing a crisp "
            "opening snap and low-pitched diastolic rumble in heart sound recordings."
        ),
        "vocal_cues": [
            "Low-frequency mid-diastolic acoustic rumble",
            "Accentuated S1 closure transient in PCG frames",
        ],
        "when_to_see_doctor": (
            "Note: Trained on stethoscope heart sounds (PCG). Consult a cardiologist for "
            "echocardiography if noticing breathlessness when lying flat or exercising."
        ),
    },
    "multi_valvular": {
        "name": "Multi-Valvular Heart Disease (Heart Sound)",
        "cluster": "Cardiac / Heart Sound",
        "summary": (
            "Combined dysfunction across two or more heart valves creates overlapping "
            "systolic and diastolic murmur signatures in PCG heart sound recordings."
        ),
        "vocal_cues": [
            "Combined systolic and diastolic murmur turbulence",
            "Complex irregular energy envelopes across heart cycles",
        ],
        "when_to_see_doctor": (
            "Note: Trained on stethoscope heart sounds (PCG). Seek prompt cardiology "
            "assessment and echocardiogram for comprehensive valve evaluation."
        ),
    },
}


def _estimate_hnr_db(y: np.ndarray, sr: int, frame_len: int = 1024, hop: int = 256) -> float:
    """Estimate mean Harmonics-to-Noise Ratio (dB) via normalized autocorrelation on voiced frames."""
    if len(y) < frame_len:
        return 0.0
    min_lag = max(1, int(sr / 450))
    max_lag = min(frame_len // 2, int(sr / 60))
    if max_lag <= min_lag:
        return 0.0

    hnrs = []
    win = np.hanning(frame_len)
    for start in range(0, len(y) - frame_len + 1, hop):
        frame = y[start : start + frame_len] * win
        energy = float(np.dot(frame, frame))
        if energy < 1e-6:
            continue
        acf = np.correlate(frame, frame, mode="full")[frame_len - 1 :]
        if acf[0] <= 0:
            continue
        norm_acf = acf / acf[0]
        r_max = float(np.max(norm_acf[min_lag:max_lag]))
        if 0.15 < r_max < 0.999:
            hnrs.append(10.0 * np.log10(r_max / (1.0 - r_max)))
    return round(float(np.median(hnrs)), 2) if hnrs else 0.0


def extract_biomarkers(y: np.ndarray, sr: int = 16000) -> dict:
    """Extract interpretable vocal biomarkers from a 1-D float waveform."""
    duration = float(len(y) / sr) if sr > 0 else 0.0
    if duration < 0.2 or np.max(np.abs(y)) < 1e-6:
        return {
            "duration_sec": round(duration, 2),
            "voiced_ratio": 0.0,
            "pitch_median_hz": 0.0,
            "pitch_range_hz": 0.0,
            "pitch_std_hz": 0.0,
            "jitter_pct": 0.0,
            "shimmer_pct": 0.0,
            "hnr_db": 0.0,
            "speech_rate_sps": 0.0,
            "pause_count": 0,
            "avg_pause_sec": 0.0,
            "spectral_flatness": 0.0,
        }

    # Normalize peak slightly only for numerical stability in frame thresholds
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    f0 = librosa.yin(y, fmin=55, fmax=450, sr=sr, frame_length=1024, hop_length=256)
    n_frames = min(len(rms), len(f0))
    rms, f0 = rms[:n_frames], f0[:n_frames]

    amp_thresh = max(float(np.percentile(rms, 25)) * 1.2, float(np.max(rms)) * 0.06)
    voiced = (rms > amp_thresh) & (f0 > 60.0) & (f0 < 430.0)
    voiced_ratio = float(np.mean(voiced)) if len(voiced) else 0.0

    f0_v = f0[voiced]
    if len(f0_v) >= 4:
        pitch_med = float(np.median(f0_v))
        pitch_range = float(np.percentile(f0_v, 90) - np.percentile(f0_v, 10))
        pitch_std = float(np.std(f0_v))
    else:
        pitch_med = pitch_range = pitch_std = 0.0

    # Contiguous voiced pitch perturbation (jitter-like %)
    jitter_vals = []
    for i in range(len(voiced) - 1):
        if voiced[i] and voiced[i + 1] and f0[i] > 0:
            diff = abs(f0[i + 1] - f0[i]) / ((f0[i] + f0[i + 1]) * 0.5)
            if diff < 0.25:
                jitter_vals.append(diff * 100.0)
    jitter_pct = float(np.mean(jitter_vals)) if jitter_vals else 0.0

    # Contiguous voiced amplitude perturbation (shimmer-like %)
    shimmer_vals = []
    for i in range(len(voiced) - 1):
        if voiced[i] and voiced[i + 1] and rms[i] > 0:
            diff = abs(rms[i + 1] - rms[i]) / ((rms[i] + rms[i + 1]) * 0.5)
            if diff < 0.5:
                shimmer_vals.append(diff * 100.0)
    shimmer_pct = float(np.mean(shimmer_vals)) if shimmer_vals else 0.0

    # Speech segments & breath pauses
    intervals = librosa.effects.split(y, top_db=28, frame_length=1024, hop_length=256)
    active_sec = sum((end - start) / sr for start, end in intervals)
    pauses = []
    for (_, prev_end), (next_start, _) in zip(intervals, intervals[1:]):
        gap = (next_start - prev_end) / sr
        if gap >= 0.20:
            pauses.append(gap)

    onsets = librosa.onset.onset_detect(y=y, sr=sr, hop_length=256)
    speech_rate = float(len(onsets) / active_sec) if active_sec > 0.2 else 0.0
    flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)))
    hnr_db = _estimate_hnr_db(y, sr)

    return {
        "duration_sec": round(duration, 2),
        "voiced_ratio": round(voiced_ratio, 3),
        "pitch_median_hz": round(pitch_med, 1),
        "pitch_range_hz": round(pitch_range, 1),
        "pitch_std_hz": round(pitch_std, 1),
        "jitter_pct": round(jitter_pct, 2),
        "shimmer_pct": round(shimmer_pct, 2),
        "hnr_db": round(hnr_db, 2),
        "speech_rate_sps": round(speech_rate, 2),
        "pause_count": int(len(pauses)),
        "avg_pause_sec": round(float(np.mean(pauses)), 2) if pauses else 0.0,
        "spectral_flatness": round(flatness, 4),
    }


def build_triage_summary(stage1_scores: dict, stage2: dict, biomarkers: dict) -> dict:
    """Translate raw model probabilities and biomarkers into plain-language guidance."""
    ranked = sorted(stage2.items(), key=lambda kv: kv[1]["score"], reverse=True)
    top_key, top_item = ranked[0] if ranked else (None, {"score": 0.0})
    top_score = top_item["score"]

    neuro_score = stage1_scores.get("neuro", 0.0)
    resp_score = stage1_scores.get("respiratory", 0.0)
    cardiac_score = stage1_scores.get("cardiac", 0.0)
    max_cluster = max(neuro_score, resp_score, cardiac_score)
    signal_score = top_score if stage2 else max_cluster

    if signal_score >= 0.65:
        level = "elevated"
        headline = "Elevated acoustic screening signal detected"
        action = (
            "Repeat a 15–30 second recording in a quiet room to confirm consistency. "
            "If elevated scores persist or match physical symptoms, consult a doctor or clinic."
        )
    elif signal_score >= 0.35:
        level = "moderate"
        headline = "Mild to moderate vocal pattern shift observed"
        action = (
            "Save this result to your personal baseline and re-check over the next few days. "
            "Consider medical advice if you notice shortness of breath, cough, or speech fatigue."
        )
    else:
        level = "low"
        headline = "Low screening risk — vocal patterns look largely stable"
        action = (
            "No strong condition signature was flagged in this sample. "
            "Save it as a healthy reference point for future 30-day baseline comparisons."
        )

    observations = []
    if biomarkers["duration_sec"] < 3.0:
        observations.append(
            f"Clip is short ({biomarkers['duration_sec']}s); 10–30 second speech samples give steadier estimates."
        )
    if biomarkers["pitch_median_hz"] > 0 and biomarkers["pitch_range_hz"] < 25.0:
        observations.append(
            f"Narrow pitch range ({biomarkers['pitch_range_hz']} Hz) suggests relatively flat or monotone intonation."
        )
    if biomarkers["jitter_pct"] >= 2.0:
        observations.append(
            f"Elevated pitch perturbation ({biomarkers['jitter_pct']}%) points to mild vocal-fold instability."
        )
    if biomarkers["shimmer_pct"] >= 10.0:
        observations.append(
            f"Amplitude variation ({biomarkers['shimmer_pct']}%) suggests unsteady breath or loudness control."
        )
    if 0 < biomarkers["hnr_db"] < 8.0:
        observations.append(
            f"Lower harmonics-to-noise ratio ({biomarkers['hnr_db']} dB) indicates increased breathiness or vocal roughness."
        )
    if biomarkers["pause_count"] >= 4 and biomarkers["duration_sec"] > 0:
        observations.append(
            f"Detected {biomarkers['pause_count']} breath/silence pauses (avg {biomarkers['avg_pause_sec']}s)."
        )
    if not observations:
        observations.append("Pitch, voicing stability, and phrasing fell within typical steady ranges.")

    return {
        "level": level,
        "headline": headline,
        "action": action,
        "top_condition": top_key,
        "top_score": round(top_score, 3),
        "observations": observations,
        "disclaimer": (
            "Research screening prototype only — not a medical diagnosis. "
            "Model heads currently have validation AUC only (no external holdout evaluation yet)."
        ),
    }
