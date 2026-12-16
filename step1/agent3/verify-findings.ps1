param([string]$OutputDirectory = $PSScriptRoot)

$ErrorActionPreference = 'Stop'
$manifest = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'source-manifest.json') -Raw | ConvertFrom-Json
$sourceResults = foreach ($entry in $manifest.files) {
    $path = Join-Path $PSScriptRoot $entry.path
    $bytes = [IO.File]::ReadAllBytes($path)
    $prefix = [Text.Encoding]::UTF8.GetBytes("blob $($bytes.Length)`0")
    $sha1 = [Security.Cryptography.SHA1]::Create()
    try {
        $digest = $sha1.ComputeHash([byte[]]($prefix + $bytes))
        $gitHash = ([BitConverter]::ToString($digest)).Replace('-', '').ToLowerInvariant()
    } finally { $sha1.Dispose() }
    if ($gitHash -ne $entry.git_blob_sha1) { throw "Source blob mismatch: $($entry.path)" }
    [ordered]@{
        path = $entry.path
        bytes = $bytes.Length
        git_blob_sha1 = $gitHash
        sha256 = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
        matches_upstream_blob = $true
    }
}

# Algebraic probes of the published expressions, not execution of Python/TensorFlow.
function Convert-AuthorWeightExpression([double[]]$Values, [int]$N) {
    $unique = @($Values | Sort-Object -Unique)
    $scaling = -not ($unique.Count -eq 2 -and $unique -contains 0 -and $unique -contains 1)
    $weights = for ($i = 0; $i -lt $N; $i++) {
        for ($j = 0; $j -lt $N; $j++) {
            $v = $Values[$i * $N + $j]
            if (-not $scaling) { $v; continue }
            $q = [Math]::Exp(-[Math]::Pow($v / 10000.0, 2) / 0.1)
            if ($i -ne $j -and $q -ge 0.5) { $q } else { 0.0 }
        }
    }
    [pscustomobject]@{ scaling = $scaling; weights_row_major = @($weights) }
}

function Get-AuthorLayerNormExpression([double[]]$Values) {
    $mean = ($Values | Measure-Object -Average).Average
    $variance = (($Values | ForEach-Object { ($_ - $mean) * ($_ - $mean) }) | Measure-Object -Average).Average
    @($Values | ForEach-Object { ($_ - $mean) / [Math]::Sqrt($variance + 1e-6) })
}

$zero = Convert-AuthorWeightExpression -Values @(0,0,0,0,0,0,0,0,0) -N 3
if (-not $zero.scaling -or $zero.weights_row_major[1] -ne 1 -or $zero.weights_row_major[0] -ne 0) {
    throw 'Zero input probe failed.'
}
$weighted = Convert-AuthorWeightExpression -Values @(0,0.5,0,0.5,0,0.7,0,0.7,0) -N 3
if (-not $weighted.scaling -or $weighted.weights_row_major[2] -ne 1 -or $weighted.weights_row_major[1] -lt 0.999) {
    throw 'Weighted adjacency probe failed.'
}
$identity = Convert-AuthorWeightExpression -Values @(1,0,0,0,1,0,0,0,1) -N 3
if ($identity.scaling -or $identity.weights_row_major[0] -ne 1 -or $identity.weights_row_major[1] -ne 0) {
    throw 'Binary identity probe failed.'
}
$ones = Convert-AuthorWeightExpression -Values @(1,1,1,1,1,1,1,1,1) -N 3
if (-not $ones.scaling -or $ones.weights_row_major[0] -ne 0) { throw 'All-one input probe failed.' }
$before = @(Get-AuthorLayerNormExpression -Values @(1,2,3))
$after = @(Get-AuthorLayerNormExpression -Values @(1,2,30))
$delta = [Math]::Abs($after[0] - $before[0])
if ($delta -le 0.1) { throw 'Cross-node normalization probe failed.' }

$metadata = [ordered]@{
    examined_commit = $manifest.examined_commit
    verified_at = [DateTimeOffset]::Now.ToString('o')
    powershell = $PSVersionTable.PSVersion.ToString()
    source_integrity = @($sourceResults)
    diagnostic_method = 'PowerShell/.NET double arithmetic applied to source expressions. No Python, NumPy, SciPy or TensorFlow model was executed.'
    source_expressions = @('utils/math_graph.py:71-97', 'models/layers.py:35-49')
    probes = [ordered]@{
        zero_matrix = $zero
        weighted_adjacency = $weighted
        binary_identity = $identity
        all_one_matrix = $ones
        layer_norm = [ordered]@{
            original_nodes = @(1,2,3)
            perturbed_nodes = @(1,2,30)
            normalized_before = $before
            normalized_after = $after
            unchanged_node_0_delta = $delta
            gamma = 1
            beta = 0
            channel_count = 1
        }
    }
    assertions_passed = 5
    not_verified = @('Full upstream runtime', 'Actual PeMSD7 W/V contents and order', 'Refactored model equivalence', 'Training and checkpoint restore')
}
$outPath = Join-Path $OutputDirectory 'findings-verification.json'
$metadata | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $outPath -Encoding UTF8
Write-Output "Verified $(@($sourceResults).Count) upstream blobs; 5 algebraic assertions passed."
Write-Output "Results: $outPath"
