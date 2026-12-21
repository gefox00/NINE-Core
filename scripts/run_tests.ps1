$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$TestsDir = Join-Path $Root "tests"
Write-Host "[NINE-Core] Running full automated verification test suite ($TestsDir)..."
python -m unittest discover -s $TestsDir -p "test_*.py" -v
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

$KernelBench = Join-Path $Root "build\bin\nine-kernel-bench.exe"
if (Test-Path $KernelBench) {
    Write-Host "`n[NINE-Core] Running SM89/SM86 Q4_G256 numerical parity verification..."
    & $KernelBench --verify-only
    if ($LASTEXITCODE -ne 0) {
        Write-Error "nine-kernel-bench.exe --verify-only failed with code $LASTEXITCODE"
        exit $LASTEXITCODE
    }
    Write-Host "`n[NINE-Core] Running NaN/Inf injection negative test (expected exit code 2)..."
    & $KernelBench --test-nan-injection
    if ($LASTEXITCODE -ne 2) {
        Write-Error "Expected exit code 2 from --test-nan-injection, got $LASTEXITCODE"
        exit 1
    }
    Write-Host "[NINE-Core] Negative test confirmed failure on NaN/Inf (exit code 2)."
}

exit 0
