# Run from any directory. Exit 0 = passed, 1 = pending, 2 = checker error.
& (Join-Path $PSScriptRoot '../workflow/check-progress.ps1') -Step 1
exit $LASTEXITCODE
