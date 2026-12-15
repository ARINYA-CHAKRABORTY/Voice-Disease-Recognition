# Running version 1.0.3

The Android app is the nested android project. The sibling app in the workspace root is a separate Android sample. No trained files were changed. For this development phone, build with gradlew.bat testDebugUnitTest assembleDemo and install app/build/outputs/apk/demo/app-demo.apk over the installed app. This non-debuggable demo retains the development signing identity for updates. Keep that key private. Use separate release signing for public distribution. Installing a debuggable update on a provisioned phone weakens model protection.

## Offline weights

The APK alone cannot score offline on a fresh installation. Keep model/voice_vital.onnx on your own computer. Only provision devices you control. On first launch the app imports the exact approved ONNX file from the old Android/data or internal files location, verifies the staged copy by SHA-256, moves it into private no-backup storage and removes matching duplicates. The verified model is loaded only from private storage. The legacy paths are temporary import paths, never inference paths. Allow at least 400 MiB free during migration. App data reset or uninstall removes the private model. If model confidentiality is essential, keep inference on a protected backend and never provision client devices with weights.

## Gemini setup help

In Settings tap Gemini setup guide. Offline mode displays a saved Gemini response. In server mode the laptop calls Gemini 3.1 Flash Lite once per server process on demand, then caches the guide in memory. Only a fixed technical setup question goes to Google. No personal input is included. There is no AI diagnosis or score adjustment. The laptop must be connected to the internet for fresh help. The app uses the saved guide on failure.

This PC stores the supplied key in a user-encrypted Windows DPAPI file under %LOCALAPPDATA%/VoiceVital/gemini.dpapi. Rotate the shared key in Google AI Studio. Set GEMINI_API_KEY in your Windows account and restart the backend. That variable takes precedence over the encrypted fallback. Never put the key into the Android app.

## Optional laptop scoring

With the phone connected via ADB, run .\Start-Local.ps1 -Phone from PowerShell in this directory. In Settings disable On-Device Inference, accept laptop transfer, enter http://127.0.0.1:18769/ and tap Save & Test Connection. Turn On-Device Inference back on for private local processing. Close the server with Ctrl+C. Do not expose this unauthenticated development server publicly. The original 1.0 backend lacks model identity verification and is incompatible.

## Verification

See audit/AUDIT_REPORT.md and audit/ACCURACY_REPORT.md before relying on any scores. A new model must pass independent evaluation before changing model/verified.json. Never refresh that manifest merely to bypass a failed check.
