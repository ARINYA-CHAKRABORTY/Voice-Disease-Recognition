# Start a local backend. Optional ADB tunnel avoids exposing it to the LAN.
param([switch]$Phone)
$ErrorActionPreference = "Stop"
$env:PYTHONDONTWRITEBYTECODE = "1"
$speechRoot = Split-Path $PSScriptRoot -Parent
if (-not (Test-Path (Join-Path $speechRoot "src/infer.py"))) { $speechRoot = Join-Path $speechRoot "speech-disease" }
$python = Join-Path $speechRoot ".venv/Scripts/python.exe"
if ($Phone) {
    $adb = Join-Path $env:LOCALAPPDATA "Android/Sdk/platform-tools/adb.exe"
    & $adb reverse tcp:18769 tcp:18769
    if ($LASTEXITCODE) { throw "Connect a single authorized phone first." }
    Write-Host "In Settings turn off On-Device Inference and save http://127.0.0.1:18769/"
}
try {
    & $python (Join-Path $PSScriptRoot "backend/api_server.py") --host 127.0.0.1 --port 18769
} finally {
    if ($Phone) { & $adb reverse --remove tcp:18769 }
}
