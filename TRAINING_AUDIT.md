# Training audit, 15 December 2026

The new algorithm adds attentive standard deviation pooling, focal loss, domain sampling, patient-disjoint train/validation/test splits, and joint cardiac training. These changes require new checkpoints and independent evaluation.

The workspace contains 37,467 metadata rows and original feature tensors, but only 16 raw audio files and 16 fine-tuned feature tensors. All 16 deployed heads still use the original WavLM encoder and v1 architecture. The fine-tuned encoder is an experimental artifact and has no complete matching head set. Its existing metrics cannot establish app accuracy.

Fixed checkpoint architecture compatibility, missing feature rejection, safe candidate output directories, B2B output arguments, encoder selection, extraction configuration reuse, silent layer clamping, and silent substitution of failed audio with zeros. Existing checkpoints and datasets are preserved.

Full fine-tuned retraining requires restoring the raw audio dataset, extracting all features with the same encoder, and using a shared patient split throughout encoder and head training. Candidate models need fresh calibration and PyTorch/ONNX/app parity checks before promotion. No accuracy improvement or medical reliability is claimed by this audit.

The Android project is a separate folder without a Git repository. This repository contains the training/reference application. No Android weights or metadata have been promoted during this audit.
