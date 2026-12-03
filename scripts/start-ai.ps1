param(
    [string]$Manifest,
    [string]$Registry,
    [switch]$Experimental,
    [switch]$TestArtifacts,
    [switch]$Background,
    [ValidateRange(1, 65535)][int]$Port = 8000,
    [string]$CompletionModel
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
if ($Manifest -and $Registry) { throw 'Choose either -Manifest or -Registry.' }
if ($TestArtifacts -and -not $Experimental) { throw '-TestArtifacts requires -Experimental.' }
if ($CompletionModel -and -not $Experimental) { throw '-CompletionModel requires -Experimental.' }
$completionPath = $null
$completionHash = $null
if ($Experimental) {
    $requestedCompletion = if ($CompletionModel) { $CompletionModel } else { $env:AI_GAME_COMPLETION_MODEL }
    $knownModel = Join-Path $projectRoot '.runtime/game-completion-20261130-214532/action-history/model.json'
    if (-not $requestedCompletion -and -not $TestArtifacts -and (Test-Path -LiteralPath $knownModel -PathType Leaf)) {
        $requestedCompletion = $knownModel
    }
    if ($requestedCompletion) {
        $completionPath = (Resolve-Path -LiteralPath $requestedCompletion -ErrorAction Stop).Path
        $completionHash = (Get-FileHash -LiteralPath $completionPath -Algorithm SHA256).Hash.ToLowerInvariant()
    }
}
if (-not $Manifest -and -not $Registry -and -not $env:AI_MODEL_MANIFEST -and -not $env:AI_MODEL_REGISTRY) {
    $defaultManifest = Join-Path $projectRoot '.runtime/ai-research/game-simplekt-v2-serving/manifest.json'
    if ($Experimental) {
        $queueManifest = Join-Path $projectRoot '.runtime/stack-queue-smoke/onnx/manifest.json'
        $dequeueManifest = Join-Path $projectRoot '.runtime/queue-dequeue-v3/onnx/manifest.json'
        if ((Test-Path -LiteralPath $dequeueManifest -PathType Leaf) -and (Test-Path -LiteralPath $defaultManifest -PathType Leaf) -and
            (Test-Path -LiteralPath $queueManifest -PathType Leaf)) {
            $Registry = Join-Path $projectRoot 'registry.queue-local.json'
        } elseif ((Test-Path -LiteralPath $defaultManifest -PathType Leaf) -and (Test-Path -LiteralPath $queueManifest -PathType Leaf)) {
            $Registry = Join-Path $projectRoot 'registry.local.json'
        } elseif (Test-Path -LiteralPath $defaultManifest -PathType Leaf) {
            $Manifest = $defaultManifest
        } elseif (Test-Path -LiteralPath $dequeueManifest -PathType Leaf) {
            $Manifest = $dequeueManifest
        } elseif (Test-Path -LiteralPath $queueManifest -PathType Leaf) {
            $Manifest = $queueManifest
        } elseif (-not $completionPath) {
            throw 'Export the simpleKT game artifact to .runtime/ai-research/game-simplekt-v2-serving first, or pass -Manifest. See research/GAME_SIMPLEKT_V2.md.'
        }
    }
}

$manifestPath = if ($Manifest) { (Resolve-Path -LiteralPath $Manifest).Path }
$registryPath = if ($Registry) { (Resolve-Path -LiteralPath $Registry).Path }
$python = Join-Path $projectRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'Create .venv and install requirements.lock.txt in AlgoVenture_AI first.' }
$healthUrl = "http://127.0.0.1:$Port/health"

function Get-AiHealth {
    try { Invoke-RestMethod $healthUrl -TimeoutSec 2 }
    catch { $null }
}

function Get-AiListener {
    Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue |
        Where-Object { $_.LocalAddress -eq '127.0.0.1' } | Select-Object -First 1
}

function Test-AiReady($health) {
    if ($health.status -ne 'ok') { return $false }
    if ($completionPath -and ($health.completionModelStatus -ne 'experimental_ready' -or
        $health.completionModelSha256 -ne $completionHash)) { return $false }
    if (-not ($env:AI_MODEL_MANIFEST -or $env:AI_MODEL_REGISTRY)) { return $true }
    return @($health.models | Where-Object { $_.inferenceReady }).Count -gt 0
}

$oldManifest = $env:AI_MODEL_MANIFEST
$oldRegistry = $env:AI_MODEL_REGISTRY
$oldExperimental = $env:AI_ALLOW_EXPERIMENTAL
$oldTestArtifacts = $env:AI_ALLOW_TEST_ARTIFACTS
$oldCompletionModel = $env:AI_GAME_COMPLETION_MODEL
try {
    if ($Manifest -or $Registry) {
        $env:AI_MODEL_MANIFEST = $manifestPath
        $env:AI_MODEL_REGISTRY = $registryPath
    }
    $env:AI_ALLOW_EXPERIMENTAL = if ($Experimental) { 'true' } else { 'false' }
    $env:AI_ALLOW_TEST_ARTIFACTS = if ($TestArtifacts) { 'true' } else { 'false' }
    $env:AI_GAME_COMPLETION_MODEL = $completionPath
    Push-Location $projectRoot
    try {
        if ($Background) {
            $runtime = Join-Path $projectRoot '.runtime'
            New-Item -ItemType Directory -Path $runtime -Force | Out-Null
            $metadataName = if ($Port -eq 8000) { 'active-ai-service.json' } else { "active-ai-service-$Port.json" }
            $metadataFile = Join-Path $runtime $metadataName
            if (Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue) {
                $listener = Get-AiListener
                $existing = if (Test-Path -LiteralPath $metadataFile) {
                    try { Get-Content -LiteralPath $metadataFile -Raw | ConvertFrom-Json } catch { $null }
                }
                if ($listener -and $existing -and $listener.OwningProcess -eq $existing.servicePid -and
                    [string]$existing.manifest -eq [string]$env:AI_MODEL_MANIFEST -and
                    [string]$existing.registry -eq [string]$env:AI_MODEL_REGISTRY -and
                    [string]$existing.completionModel -eq [string]$completionPath -and
                    $existing.experimental -eq [bool]$Experimental -and $existing.testArtifacts -eq [bool]$TestArtifacts -and
                    (Test-AiReady (Get-AiHealth))) {
                    Write-Host "AI already healthy at $healthUrl (PID $($existing.servicePid)). The existing process was kept."
                    return
                }
                throw "Port $Port is already in use by a service that does not match this launch. Check the listener and $metadataFile."
            }
            $stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
            $stdout = Join-Path $runtime "ai-$stamp.stdout.log"
            $stderr = Join-Path $runtime "ai-$stamp.stderr.log"
            $process = Start-Process -FilePath $python -ArgumentList "-m uvicorn app:app --host 127.0.0.1 --port $Port" `
                -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput $stdout `
                -RedirectStandardError $stderr -PassThru
            $metadata = [ordered]@{
                port = $Port; launcherPid = $process.Id
                manifest = $env:AI_MODEL_MANIFEST; registry = $env:AI_MODEL_REGISTRY
                completionModel = $completionPath; completionModelSha256 = $completionHash
                experimental = [bool]$Experimental; testArtifacts = [bool]$TestArtifacts
                stdout = $stdout; stderr = $stderr
                healthUrl = $healthUrl; startedAt = (Get-Date).ToString('o')
            }
            $metadata | ConvertTo-Json | Set-Content -LiteralPath $metadataFile -Encoding UTF8
            $deadline = (Get-Date).AddSeconds(30)
            while ((Get-Date) -lt $deadline) {
                if ($process.HasExited) { throw "AI exited with code $($process.ExitCode). See $stdout and $stderr." }
                $health = Get-AiHealth
                if ($health.status -eq 'ok' -and ($listener = Get-AiListener)) {
                    # Windows Python venv launchers can delegate to a child interpreter.
                    $owner = Get-CimInstance Win32_Process -Filter "ProcessId = $($listener.OwningProcess)"
                    if ($owner -and ($owner.ProcessId -eq $process.Id -or $owner.ParentProcessId -eq $process.Id)) {
                        $metadata.servicePid = $owner.ProcessId
                        $metadata.modelStatus = $health.modelStatus
                        $metadata | ConvertTo-Json | Set-Content -LiteralPath $metadataFile -Encoding UTF8
                        if (-not (Test-AiReady $health)) {
                            throw "AI responded at $healthUrl but cannot serve the configured model ($($health.modelStatus)). See $stderr."
                        }
                        Write-Host "AI ready at $healthUrl (PID $($owner.ProcessId)). Logs: $stdout and $stderr."
                        return
                    }
                }
                Start-Sleep -Milliseconds 500
            }
            throw "AI PID $($process.Id) did not become ready at $healthUrl within 30 seconds. See $stdout and $stderr."
        } else {
            & $python -m uvicorn app:app --host 127.0.0.1 --port $Port
            if ($LASTEXITCODE -ne 0) { throw 'AI service stopped with an error.' }
        }
    } finally { Pop-Location }
} finally {
    $env:AI_MODEL_MANIFEST = $oldManifest
    $env:AI_MODEL_REGISTRY = $oldRegistry
    $env:AI_ALLOW_EXPERIMENTAL = $oldExperimental
    $env:AI_ALLOW_TEST_ARTIFACTS = $oldTestArtifacts
    $env:AI_GAME_COMPLETION_MODEL = $oldCompletionModel
}
