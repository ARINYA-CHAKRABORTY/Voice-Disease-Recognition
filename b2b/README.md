# B2B recording collection and training

This is a separate, local-first workspace for collecting consented recordings and training a **new** disease head. It does not use or overwrite the models in `../checkpoints/`.

## Start

From the project root:

```powershell
python b2b/app.py
```

Open `http://127.0.0.1:8090`. The server deliberately listens only on the local computer. This is not an authenticated production data-collection service.

## What is collected

Each upload requires a label group (choose an existing label or create a new custom label, or `healthy`), a disease name under that label, a study participant code, age, gender (`Male`, `Female`, or `Kinner`), recording modality/task, device type, language, diagnosis status, and explicit research consent. Recordings are stored under `b2b/data/audio/<disease>/` and sorted by label in the status dashboard. Do not enter names, phone numbers, e-mail addresses, dates of birth, or medical-record numbers.

The fixed recording tasks make samples comparable:

- `speech`: a standard spoken passage, sustained vowel, or counting
- `respiratory`: cough or breathing recording
- `heart_sound`: PCG/stethoscope recording

Never mix these modalities when training one classifier.

## Training threshold

For a disease, training is enabled only after:
1. At least **3 distinct diseases** exist under its label group, and
2. At least **500 consented recordings** exist for that disease.

A classifier also needs comparison examples: add healthy controls (`healthy`) or comparable conditions within the same label group using the same recording modality and task. Every subsequent upload is included when the disease is trained again; there is no upper limit.

The authoritative B2B metadata store is `b2b/data/metadata.json`. Each upload atomically appends a structured record to its `records` array. When you click Train, the UI creates a small, per-disease CSV view from this JSON data. It keeps only that disease’s modality and task-compatible comparison samples, then calls the existing `src/extract.py` and `src/train2.py` scripts with that generated CSV; no B2B training implementation exists.

The existing trainer writes checkpoints to `b2b/checkpoints/`, for example:

```text
b2b/checkpoints/stage2/asthma.pt
```

The frozen WavLM encoder and attention head therefore remain the project’s existing implementation. Features are cached under `feats/b2b_<disease>_<dataset-version>/` and B2B training metrics are written to `b2b/results/`.

## Important study-design notes

500 recordings are not automatically 500 independent people. Collect a stable anonymous participant code and aim for many participants, devices, and sites in both the condition and healthy-control groups. A model trained here is a research model, not a medical diagnostic device. Validate it on a fully independent collection before relying on it.
