$ErrorActionPreference = "Stop"

$repositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..\..")).Path
$runtimeRoot = Join-Path $repositoryRoot "var\runtime"
$venvRoot = Join-Path $repositoryRoot ".venv"

New-Item -ItemType Directory -Force -Path $runtimeRoot | Out-Null
foreach ($name in @("tmp", "pip-cache", "pycache", "mplconfig")) {
    New-Item -ItemType Directory -Force -Path (Join-Path $runtimeRoot $name) | Out-Null
}

$env:TEMP = Join-Path $runtimeRoot "tmp"
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = Join-Path $runtimeRoot "pip-cache"
$env:PYTHONPYCACHEPREFIX = Join-Path $runtimeRoot "pycache"
$env:MPLCONFIGDIR = Join-Path $runtimeRoot "mplconfig"
$env:PYTHONPATH = $repositoryRoot

if (-not (Test-Path (Join-Path $venvRoot "Scripts\python.exe"))) {
    throw "Missing .venv. Create it with: python -m venv .venv"
}

& (Join-Path $venvRoot "Scripts\Activate.ps1")
