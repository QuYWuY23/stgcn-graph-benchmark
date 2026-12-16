param([ValidatePattern('^[A-Za-z0-9_-]+$')][string]$RunName = 'smoke')
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $projectRoot
# The live check must identify step1. Pending gates are expected before review.
powershell -NoProfile -ExecutionPolicy Bypass -File workflow/check-progress.ps1
if ($LASTEXITCODE -eq 2) { throw 'Workflow check failed' }
$resultPath = Join-Path $PSScriptRoot "$RunName/result.json"
if (Test-Path -LiteralPath $resultPath) { throw 'This run exists. Choose a new -RunName to preserve the evidence.' }
$stdoutPath = Join-Path $PSScriptRoot "$RunName.log"
$stderrPath = Join-Path $PSScriptRoot "$RunName.stderr.log"
$previousErrorAction = $ErrorActionPreference
try {
    # Windows PowerShell treats native stderr as an ErrorRecord even for warnings.
    $ErrorActionPreference = 'Continue'
    & './runtime/python37/python.exe' -X utf8 -u step1/agent2/run_smoke.py --run-name $RunName 1> $stdoutPath 2> $stderrPath
    $smokeExit = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $previousErrorAction
}
Get-Content -LiteralPath $stdoutPath -Tail 50
if ($smokeExit -ne 0) { throw "Smoke failed with exit code $smokeExit; see $stdoutPath and $stderrPath" }
