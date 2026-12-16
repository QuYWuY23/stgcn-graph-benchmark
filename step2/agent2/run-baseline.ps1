param([ValidatePattern('^[A-Za-z0-9_-]+$')][string]$RunName = 'baseline-seed2026')
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $projectRoot
$runPath = Join-Path $PSScriptRoot $RunName
if (Test-Path -LiteralPath $runPath) { throw 'Preserve existing evidence; choose another RunName.' }
$stdoutPath = Join-Path $PSScriptRoot "$RunName.log"
$stderrPath = Join-Path $PSScriptRoot "$RunName.stderr.log"
if ((Test-Path -LiteralPath $stdoutPath) -or (Test-Path -LiteralPath $stderrPath)) { throw 'Preserve existing logs.' }
$previousErrorAction = $ErrorActionPreference
try {
    $ErrorActionPreference = 'Continue'
    & './runtime/python37/python.exe' -X utf8 -u step2/agent2/run_baseline.py --run-name $RunName 1> $stdoutPath 2> $stderrPath
    $baselineExit = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $previousErrorAction
}
Get-Content -LiteralPath $stdoutPath -Tail 30
if ($baselineExit -ne 0) { throw "Baseline failed with exit code $baselineExit; see $stdoutPath and $stderrPath" }
