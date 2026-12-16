param(
    [ValidateRange(0, 3)][int]$Step = 0,
    [switch]$UpdateState
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent

function Get-TextHash([string]$Value) {
    $sha = [Security.Cryptography.SHA256]::Create()
    try {
        return ([BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($Value)))).Replace('-', '').ToLowerInvariant()
    } finally { $sha.Dispose() }
}

function Test-Gate([int]$Number, [string]$PreviousFingerprint, [bool]$PreviousPassed) {
    $issues = New-Object 'System.Collections.Generic.List[string]'
    $gatePath = Join-Path $root "step$Number/gate.json"
    $raw = Get-Content -LiteralPath $gatePath -Raw -Encoding UTF8
    $gate = $raw | ConvertFrom-Json
    if ($gate.step -ne $Number) { $issues.Add('Wrong step in gate.json.') }
    if ($Number -gt 1) {
        if (-not $PreviousPassed) { $issues.Add('Previous step has not passed.') }
        if (-not $PreviousFingerprint -or $gate.upstream_fingerprint -cne $PreviousFingerprint) {
            $issues.Add('upstream_fingerprint must match the current passed previous gate.')
        }
    }
    $expectedIds = switch ($Number) {
        1 { @('source_protocol', 'environment', 'data_audit', 'smoke_run') }
        2 { @('baseline_complete', 'baseline_metrics', 'baseline_review', 'baseline_cost') }
        3 { @('external_graph', 'equivalence', 'training_path', 'three_graphs', 'comparison_ready') }
    }
    $actualIds = @($gate.checks | ForEach-Object { [string]$_.id })
    if (@($gate.checks).Count -ne $expectedIds.Count) { $issues.Add('Unexpected number of gate criteria.') }
    foreach ($expectedId in $expectedIds) {
        if ($actualIds -cnotcontains $expectedId) { $issues.Add("Missing criterion: $expectedId") }
    }
    $ids = @{}
    foreach ($check in $gate.checks) {
        $id = [string]$check.id
        if (-not $id -or $ids.ContainsKey($id)) { $issues.Add('Missing or duplicate criterion id.') }
        $ids[$id] = $true
        if ($check.status -cne 'passed') { $issues.Add("${id}: pending review."); continue }
        if ($check.reviewed_by -cne 'coordinator') { $issues.Add("${id}: coordinator review is required.") }
        $stamp = [DateTimeOffset]::MinValue
        if (-not [DateTimeOffset]::TryParse([string]$check.reviewed_at, [ref]$stamp)) {
            $issues.Add("${id}: invalid reviewed_at timestamp.")
        }
        if ([string]::IsNullOrWhiteSpace([string]$check.review_note)) { $issues.Add("${id}: missing substantive review note.") }
        if (@($check.evidence).Count -eq 0) { $issues.Add("${id}: no evidence files.") }
        foreach ($item in $check.evidence) {
            try {
                $relative = [string]$item.path
                if ([string]::IsNullOrWhiteSpace($relative) -or [IO.Path]::IsPathRooted($relative)) { throw 'Use a path relative to the project root.' }
                $full = [IO.Path]::GetFullPath((Join-Path $root $relative))
                $prefix = $root.TrimEnd([IO.Path]::DirectorySeparatorChar) + [IO.Path]::DirectorySeparatorChar
                if (-not $full.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) { throw 'Evidence is outside the project.' }
                if (-not (Test-Path -LiteralPath $full -PathType Leaf)) { throw 'Evidence file is missing.' }
                if ((Get-Item -LiteralPath $full).Length -eq 0) { throw 'Evidence file is empty.' }
                if ([string]$item.sha256 -notmatch '^[a-fA-F0-9]{64}$') { throw 'Missing or invalid SHA256.' }
                $actual = (Get-FileHash -LiteralPath $full -Algorithm SHA256).Hash
                if ($actual -ine [string]$item.sha256) { throw 'Evidence changed after review; SHA256 mismatch.' }
            } catch { $issues.Add("${id}: $($_.Exception.Message) [$($item.path)]") }
        }
    }
    $passed = $issues.Count -eq 0
    $fingerprint = $null
    if ($passed) { $fingerprint = Get-TextHash $raw }
    return [pscustomobject]@{ step = $Number; passed = $passed; fingerprint = $fingerprint; issues = @($issues.ToArray()) }
}

try {
    $results = @()
    $previousPassed = $true
    $previousFingerprint = $null
    $limit = 3
    if ($Step -gt 0) { $limit = $Step }
    for ($i = 1; $i -le $limit; $i++) {
        $result = Test-Gate $i $previousFingerprint $previousPassed
        $results += $result
        $previousPassed = $result.passed
        $previousFingerprint = $result.fingerprint
    }
    foreach ($result in $results) {
        $label = 'PENDING'
        if ($result.passed) { $label = 'PASSED' }
        Write-Output "step$($result.step): $label"
        foreach ($issue in $result.issues) { Write-Output "  - $issue" }
        if ($result.passed) { Write-Output "  fingerprint: $($result.fingerprint)" }
    }
    if ($Step -eq 0) {
        $firstPending = $results | Where-Object { -not $_.passed } | Select-Object -First 1
        $phase = 'comparison'
        if ($null -ne $firstPending) { $phase = "step$($firstPending.step)" }
        Write-Output "Current phase: $phase"
        if ($UpdateState) {
            $state = [ordered]@{
                schema_version = 1
                updated_at = [DateTimeOffset]::UtcNow.ToString('o')
                current_phase = $phase
                scope = 'Readiness of steps 1-3 only; comparison, analysis and final report are not checked here.'
                gates = $results
            }
            $state | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath (Join-Path $PSScriptRoot 'state.json') -Encoding UTF8
        }
    } elseif ($UpdateState) { throw '-UpdateState requires a full check without -Step.' }
    if (@($results | Where-Object { -not $_.passed }).Count -gt 0) { exit 1 }
    exit 0
} catch {
    [Console]::Error.WriteLine("Gate check failed: $($_.Exception.Message)")
    exit 2
}
