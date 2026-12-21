$Root = Split-Path -Parent $PSScriptRoot
$TestFile = Join-Path $Root "tests\test_nine_core.py"
Write-Host "[NINE-Core] Running automated verification test suite..."
python -m unittest -v $TestFile
exit $LASTEXITCODE