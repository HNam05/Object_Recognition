$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$env:UV_CACHE_DIR = "C:\tmp\vision-studio-uv-cache"
$env:UV_PYTHON_INSTALL_DIR = "C:\tmp\vision-studio-uv-python"
New-Item -ItemType Directory -Force -Path $env:UV_CACHE_DIR, $env:UV_PYTHON_INSTALL_DIR | Out-Null

$Uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
if (-not $Uv) {
    $Uv = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Recurse -Filter uv.exe -ErrorAction SilentlyContinue |
        Select-Object -First 1 -ExpandProperty FullName
}
if (-not $Uv) {
    throw "uv is not installed. Run .\setup.cmd first."
}

& $Uv run --locked --offline --no-sync vision-studio --camera 0 --width 640 --height 480 --mode hands --mirror @args
if ($LASTEXITCODE -ne 0) {
    throw "vision-studio exited with code $LASTEXITCODE"
}
