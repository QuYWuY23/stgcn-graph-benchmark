# Includes validation of all previous steps.
& (Join-Path $PSScriptRoot '../workflow/check-progress.ps1') -Step 3
exit $LASTEXITCODE
