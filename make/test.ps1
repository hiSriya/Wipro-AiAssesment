<#
.SYNOPSIS
    Run one Phase 1 test folder or one test file.

.EXAMPLE
    .\make\test.ps1 phase1
    .\make\test.ps1 test_vad_noise.py
    .\make\test.ps1 tests\unit\phase1\test_vad_noise.py
#>

param(
    [Parameter(Position = 0)]
    [string]$Target = "phase1",
    [switch]$ListOnly
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$ProjectPython = Join-Path $Root ".venv\Scripts\python.exe"
$Python = if ($env:PYTHON_EXECUTABLE) { $env:PYTHON_EXECUTABLE } elseif (Test-Path $ProjectPython) { $ProjectPython } else { "python" }

if ($Target -eq "phase1") {
    $Paths = @("tests/unit/phase1", "tests/integration/test_phase1_session_lifecycle.py")
} elseif ($Target -eq "ava") {
    $Paths = @("tests/unit/phase1/test_ava_speech_annotations.py")
} elseif (Test-Path (Join-Path $Root $Target) -PathType Container) {
    $Paths = @($Target)
} elseif (Test-Path (Join-Path $Root $Target) -PathType Leaf) {
    $Paths = @($Target)
} else {
    $Matches = Get-ChildItem -Path (Join-Path $Root "tests") -Recurse -File -Filter $Target
    if ($Matches.Count -eq 0) {
        throw "No test folder or file found for target '$Target'."
    }
    $Paths = @($Matches.FullName | ForEach-Object { $_.Substring($Root.Length + 1) })
}

if ($ListOnly) {
    $Paths | ForEach-Object { Write-Output $_ }
    exit 0
}

Push-Location $Root
try {
    if ($Target -eq "phase1") {
        & $Python -m scripts.generate_phase1_fixtures
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    & $Python -m pytest -q @Paths
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    if ($Target -eq "phase1") {
        & $Python -m scripts.evaluate_phase1 --output reports/metrics/phase1_evaluation.json *> $null
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        if (Test-Path "data/input/phase1/real_capture/microphone.wav") {
            & $Python -m scripts.evaluate_phase1 --root data/input/phase1/real_capture --output reports/metrics/phase1_real_device_evaluation.json *> $null
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
            & $Python -m scripts.webrtc_loopback_phase1 *> $null
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        }
        & $Python -m scripts.summarize_phase1
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    } elseif ($Target -eq "ava") {
        & $Python -m scripts.import_ava_speech
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & $Python -m scripts.evaluate_ava_speech
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    exit 0
} finally {
    Pop-Location
}
