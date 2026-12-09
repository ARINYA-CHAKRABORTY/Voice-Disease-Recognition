# speech-disease

Stage 1 = category (neuro / psychiatric / respiratory ...). Stage 2 = actual disease inside the category.
Frozen WavLM encoder -> saved frames -> small attention head per task.

## Folder structure
```
speech-disease/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/<dataset>/        your audio, one folder per dataset (you create)
│   └── meta.csv              you create (columns below)
├── src/
│   ├── prepare_data.py       MDVR-KCL + TORGO -> data/raw/combined + meta.csv
│   ├── prepare_coswara.py    Coswara-Data -> data/raw/coswara + meta.csv
│   ├── extract.py            audio -> frames, run once
│   ├── train1.py             stage 1 (category); also shared model/loss code
│   ├── train2.py             stage 2 (one disease per run)
│   └── infer.py              audio -> stage 1 -> stage 2 -> JSON
├── feats/wavlm_base_plus/    auto-created by extract.py
├── checkpoints/              auto-created: stage1.pt, stage2/<disease>.pt
└── results/                  auto-created: <task>.json metrics
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 1. data/meta.csv
Columns: `path,patient_id,dataset,task_type,disease,category`
- one row per recording; `path` relative to project root
- healthy controls: `disease=healthy`, `category=healthy`
- `patient_id` = the person (so one person never sits in both train and val)
- do not reorder rows after extracting (row number = feature file name); append new rows at the bottom

Convert MDVR-KCL and TORGO into ONE unified folder (`data/raw/combined/<disease>/<patient_id>/`) and `data/meta.csv`:
```bash
python src/prepare_data.py                              # MDVR-KCL + TORGO -> data/raw/combined/
python src/prepare_data.py --torgo-max-per-patient 60   # optional cap per TORGO speaker
```

Convert Coswara-Data into `data/raw/coswara/` and append to the same `data/meta.csv`:
```bash
python src/prepare_coswara.py --max-dates 3             # quick subset test
python src/prepare_coswara.py                           # full dataset (resumable)
```

## 2. Extract (once)
```bash
python src/extract.py              # ~7 MB per 30 s clip
python src/extract.py --pool 5     # 5x smaller on disk
```

## 3. Train
```bash
python src/train1.py                              # stage 1: category
python src/train2.py parkinsons                   # stage 2: one disease per run
python src/train2.py dysarthria
python src/train2.py covid19
```
- Difference: stage 1 has one output per category and ignores unknown labels (a Parkinson's row says nothing about depression). Stage 2 has one output per disease, trained on its category + healthy, so negatives include the other diseases of that category.
- `--holdout <dataset>` keeps a whole dataset out as the external test. That AUC is the honest number; val AUC is optimistic.
- Keep the head only if it beats the printed logistic-regression baseline.
- Options: `--epochs 20 --bs 16 --lr 1e-3 --feats wavlm_base_plus --no-baseline`

## 4. Infer
```bash
python src/infer.py recording.wav            # stage 2 runs only for categories scoring >= 0.2
python src/infer.py recording.wav --all      # run every disease head
python src/infer.py recording.wav --threshold 0.1
```
Output lists each score with its val / baseline / external AUC. No external AUC = unproven. Research output, not a diagnosis.
