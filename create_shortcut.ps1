param(
    [switch]$ProjectOnly,
    [switch]$DesktopOnly
)

$ErrorActionPreference = "Stop"
$ProjectDir = $PSScriptRoot
$StartScript = Join-Path $ProjectDir "start.ps1"
$IconPath = Join-Path $ProjectDir "assets\nailong-study.ico"

if (-not (Test-Path $StartScript)) {
    throw "start.ps1 not found at $StartScript"
}
if (-not (Test-Path $IconPath)) {
    throw "Icon file not found at $IconPath"
}

$PsExe = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"
$ShortcutName = "MAT139 思维蒸馏实验台.lnk"
$WshShell = New-Object -ComObject WScript.Shell

function New-AppShortcut {
    param([string]$ShortcutPath)
    $sc = $WshShell.CreateShortcut($ShortcutPath)
    $sc.TargetPath = $PsExe
    $sc.Arguments = "-NoProfile -ExecutionPolicy Bypass -File `"$StartScript`""
    $sc.WorkingDirectory = $ProjectDir
    $sc.IconLocation = "$IconPath,0"
    $sc.WindowStyle = 1
    $sc.Description = "UTM MAT139H5 思维蒸馏实验平台（努力学习的奶龙一键启动器）"
    $sc.Save()
    Write-Output "CREATED: $ShortcutPath"
}

if (-not $DesktopOnly) {
    New-AppShortcut -ShortcutPath (Join-Path $ProjectDir $ShortcutName)
}
if (-not $ProjectOnly) {
    $DesktopDir = [Environment]::GetFolderPath("Desktop")
    if (-not $DesktopDir) {
        $DesktopDir = Join-Path $env:USERPROFILE "Desktop"
    }
    New-AppShortcut -ShortcutPath (Join-Path $DesktopDir $ShortcutName)
}
