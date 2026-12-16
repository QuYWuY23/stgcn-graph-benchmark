$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $projectRoot
$runtimeDir = Join-Path $projectRoot 'runtime/python37'
$downloadsDir = Join-Path $projectRoot 'runtime/downloads'
New-Item -ItemType Directory -Force -Path $runtimeDir,$downloadsDir | Out-Null
$archivePath = Join-Path $downloadsDir 'python-3.7.9-embed-amd64.zip'
$bootstrapPath = Join-Path $downloadsDir 'get-pip.py'
if (-not (Test-Path -LiteralPath $archivePath)) {
    Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/3.7.9/python-3.7.9-embed-amd64.zip' -OutFile $archivePath
}
if (-not (Test-Path -LiteralPath $bootstrapPath)) {
    Invoke-WebRequest -Uri 'https://bootstrap.pypa.io/pip/3.7/get-pip.py' -OutFile $bootstrapPath
}
$pythonExe = Join-Path $runtimeDir 'python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) {
    Expand-Archive -LiteralPath $archivePath -DestinationPath $runtimeDir
}
Set-Content -LiteralPath (Join-Path $runtimeDir 'python37._pth') -Value "python37.zip`n.`nLib/site-packages`nimport site`n" -Encoding ascii
$previousNoProxy = $env:NO_PROXY
try {
    # Applies only to this process and children, never Windows proxy settings.
    $env:NO_PROXY = '*'
    if (-not (Test-Path -LiteralPath (Join-Path $runtimeDir 'Lib/site-packages/pip'))) {
        & $pythonExe -X utf8 $bootstrapPath --isolated --index-url https://pypi.org/simple --no-warn-script-location --cache-dir runtime/pip-cache
        if ($LASTEXITCODE -ne 0) { throw 'pip bootstrap failed' }
    }
    $lockPath = Join-Path $PSScriptRoot 'requirements-lock.txt'
    if (-not (Test-Path -LiteralPath $lockPath)) { $lockPath = Join-Path $PSScriptRoot 'requirements.txt' }
    & $pythonExe -X utf8 -m pip install --isolated --index-url https://pypi.org/simple --no-warn-script-location --cache-dir runtime/pip-cache -r $lockPath
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
} finally {
    $env:NO_PROXY = $previousNoProxy
}
