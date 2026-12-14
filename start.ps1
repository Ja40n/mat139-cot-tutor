# One-click Windows launcher for UTM MAT139H5 Proof Distillation Pilot
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating Python virtual environment (.venv)..." -ForegroundColor Cyan
    python -m venv .venv
    .\.venv\Scripts\pip.exe install -e ".[dev]"
}

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example (currently Offline Mock Mode; edit .env to add your Gemini/OpenAI API key)." -ForegroundColor Yellow
}

Write-Host "Starting UTM MAT139H5 Proof Distillation Studio at http://127.0.0.1:8000 ..." -ForegroundColor Green
Start-Process "http://127.0.0.1:8000"
.\.venv\Scripts\python.exe -m mat139_tutor.app
