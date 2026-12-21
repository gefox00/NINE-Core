$Root = Split-Path -Parent $PSScriptRoot
$PidFile = Join-Path $Root "logs\nine_server.pid"

if (-not (Test-Path $PidFile)) {
    Write-Host "[NINE-Core] No PID file found ($PidFile)."
    exit 0
}

$pidVal = (Get-Content $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1).Trim()
if ($pidVal) {
    $p = Get-Process -Id $pidVal -ErrorAction SilentlyContinue
    if ($p) {
        Write-Host "[NINE-Core] Stopping server process tree (PID $pidVal)..."
        # Cleanly terminate child engine processes spawned by NINE-Core server
        Get-CimInstance Win32_Process | Where-Object { $_.ParentProcessId -eq [int]$pidVal } | ForEach-Object {
            Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
        }
        Stop-Process -Id $pidVal -Force -ErrorAction SilentlyContinue
        Write-Host "[NINE-Core] Stopped."
    } else {
        Write-Host "[NINE-Core] Process $pidVal is no longer running."
    }
}
Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
