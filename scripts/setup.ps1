$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$env:UV_CACHE_DIR = "C:\tmp\vision-studio-uv-cache"
$env:UV_PYTHON_INSTALL_DIR = "C:\tmp\vision-studio-uv-python"
New-Item -ItemType Directory -Force -Path $env:UV_CACHE_DIR, $env:UV_PYTHON_INSTALL_DIR | Out-Null

$Uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "uv is not installed or not on PATH. Installing uv with winget..."
    winget install --id astral-sh.uv -e --accept-package-agreements --accept-source-agreements
}

if (-not $Uv) {
    $Uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
}

if (-not $Uv) {
    $UvCandidate = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Recurse -Filter uv.exe -ErrorAction SilentlyContinue |
        Select-Object -First 1 -ExpandProperty FullName
    if ($UvCandidate) {
        $Uv = $UvCandidate
    }
}

if (-not $Uv) {
    throw "uv was installed, but uv.exe could not be found. Open a new terminal and run .\setup.cmd again."
}

& $Uv sync --locked
if ($LASTEXITCODE -ne 0) {
    throw "uv sync failed with exit code $LASTEXITCODE"
}

Write-Host ""
Write-Host "Setup complete."
Write-Host "Run hand tracking:"
Write-Host "  .\run-hands.cmd"
Write-Host ""
Write-Host "For object detection, place the reviewed files at:"
Write-Host "  models\yolo11n.pt"
Write-Host "  models\yolo11n.pt.sha256"
Write-Host "Then run:"
Write-Host "  .\run-fusion.cmd"
