# Android app and optional backend

The Android app, backend, metadata, and model tooling are in voice-app/. The training reference code and checkpoints are in the repository root.

Build with JDK 17 and Android SDK 35. Set the SDK path in voice-app/android/local.properties locally, then run gradlew.bat testDebugUnitTest assembleDemo lintDebug from voice-app/android.

The demo variant uses the local Android development signing key. Use a dedicated release signing configuration before distributing a production build.

Model weights, extracted features, raw datasets, API credentials, local SDK paths, reports and build outputs are excluded from the app source directory in Git. The small selftest.wav file is the bundled demo fixture.

Place your verified voice_vital.onnx in voice-app/model for export and desktop parity tooling. The model checksum must match model/heads.json and model/verified.json. Follow voice-app/RUN_UPDATED.md for private device provisioning. Keep GEMINI_API_KEY in the local environment. Setup help has a saved-text fallback.

The backend and export tools detect this repository layout and the original sibling-folder layout. SPEECH_DISEASE_DIR can override the training reference path.

Version 1.0.5 includes the supplied blue microphone/cross launcher icon, private-model integrity verification and a model warm-up concurrency guard. Android unit tests and lint passed. The current research models have known sample misclassifications, as documented in TRAINING_AUDIT.md. No models were retrained for this update.
