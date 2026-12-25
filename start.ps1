# One-click Windows launcher for UTM MAT137 / MAT139 Proof Studio (EN / 中文)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$Port = if ($env:PORT) { $env:PORT } else { "8000" }
$Url = "http://127.0.0.1:$Port"

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating Python virtual environment (.venv)..." -ForegroundColor Cyan
    python -m venv .venv
    .\.venv\Scripts\pip.exe install -e ".[dev]"
}

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example (Offline Mock Mode; edit .env to add your Gemini/OpenAI API key)." -ForegroundColor Yellow
}

$DefaultLang = "en"
if (Test-Path ".env") {
    $langLine = Get-Content ".env" | Where-Object { $_ -match "^\s*DEFAULT_LANG\s*=" } | Select-Object -First 1
    if ($langLine -and $langLine -match "zh") {
        $DefaultLang = "zh"
    }
}

if ($DefaultLang -eq "zh") {
    Write-Host "正在启动 UTM MAT137 / MAT139 · Proof Studio ($Url · 默认中文，可在顶栏切换 EN / 中文)..." -ForegroundColor Green
} else {
    Write-Host "Starting UTM MAT137 / MAT139 · Proof Studio at $Url (default EN; live EN / 中文 switcher in top bar)..." -ForegroundColor Green
}

# Wait for /api/status readiness in background before opening browser (avoids connection refused flash)
Start-Job -ScriptBlock {
    param($TargetUrl)
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Milliseconds 400
        try {
            $resp = Invoke-WebRequest -Uri "$TargetUrl/api/status" -UseBasicParsing -TimeoutSec 2
            if ($resp.StatusCode -eq 200) {
                Start-Process $TargetUrl
                break
            }
        } catch {}
    }
} -ArgumentList $Url | Out-Null

$env:PORT = $Port
.\.venv\Scripts\python.exe -m mat139_tutor.app
