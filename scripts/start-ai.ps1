param(
    [string]$Manifest,
    [string]$Registry,
    [switch]$Experimental,
    [switch]$TestArtifacts,
    [ValidateRange(1, 65535)][int]$Port = 8000
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
if ($Manifest -and $Registry) { throw 'Choose either -Manifest or -Registry.' }
if ($TestArtifacts -and -not $Experimental) { throw '-TestArtifacts requires -Experimental.' }
if (-not $Manifest -and -not $Registry -and -not $env:AI_MODEL_MANIFEST -and -not $env:AI_MODEL_REGISTRY) {
    $defaultManifest = Join-Path $projectRoot '.runtime/ai-research/game-artifact/manifest.json'
    if ($Experimental -and (Test-Path -LiteralPath $defaultManifest -PathType Leaf)) {
        $Manifest = $defaultManifest
    }
}

$manifestPath = if ($Manifest) { (Resolve-Path -LiteralPath $Manifest).Path }
$registryPath = if ($Registry) { (Resolve-Path -LiteralPath $Registry).Path }
$python = Join-Path $projectRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'Create .venv and install requirements.lock.txt in AlgoVenture_AI first.' }

$oldManifest = $env:AI_MODEL_MANIFEST
$oldRegistry = $env:AI_MODEL_REGISTRY
$oldExperimental = $env:AI_ALLOW_EXPERIMENTAL
$oldTestArtifacts = $env:AI_ALLOW_TEST_ARTIFACTS
try {
    if ($Manifest -or $Registry) {
        $env:AI_MODEL_MANIFEST = $manifestPath
        $env:AI_MODEL_REGISTRY = $registryPath
    }
    $env:AI_ALLOW_EXPERIMENTAL = if ($Experimental) { 'true' } else { 'false' }
    $env:AI_ALLOW_TEST_ARTIFACTS = if ($TestArtifacts) { 'true' } else { 'false' }
    Push-Location $projectRoot
    try {
        & $python -m uvicorn app:app --host 127.0.0.1 --port $Port
        if ($LASTEXITCODE -ne 0) { throw 'AI service stopped with an error.' }
    } finally { Pop-Location }
} finally {
    $env:AI_MODEL_MANIFEST = $oldManifest
    $env:AI_MODEL_REGISTRY = $oldRegistry
    $env:AI_ALLOW_EXPERIMENTAL = $oldExperimental
    $env:AI_ALLOW_TEST_ARTIFACTS = $oldTestArtifacts
}
