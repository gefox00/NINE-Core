$Root = Split-Path -Parent $PSScriptRoot
$PidFile = Join-Path $Root "logs\nine_server.pid"

function Stop-ProcessTree([int]$TargetPid) {
    $children = Get-CimInstance Win32_Process -Filter "ParentProcessId = $TargetPid" -ErrorAction SilentlyContinue
    foreach ($c in $children) {
        Stop-ProcessTree -TargetPid ([int]$c.ProcessId)
    }
    Stop-Process -Id $TargetPid -Force -ErrorAction SilentlyContinue
}

$targets = New-Object System.Collections.Generic.HashSet[int]

if (Test-Path $PidFile) {
    $pidVal = (Get-Content $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    if ($pidVal) {
        $parsed = 0
        if ([int]::TryParse($pidVal.Trim(), [ref]$parsed) -and (Get-Process -Id $parsed -ErrorAction SilentlyContinue)) {
            [void]$targets.Add($parsed)
        }
    }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
}

# Fallback: locate NINE-Core server started manually without a PID file (strictly scoped to nine_server.py)
Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -match "^python" -and $_.CommandLine -match "nine_server\.py" -and $_.CommandLine -match [regex]::Escape($Root) } |
    ForEach-Object { [void]$targets.Add([int]$_.ProcessId) }

if ($targets.Count -eq 0) {
    Write-Host "[NINE-Core] No running NINE-Core server found."
    exit 0
}

foreach ($t in $targets) {
    if (Get-Process -Id $t -ErrorAction SilentlyContinue) {
        Write-Host "[NINE-Core] Stopping server process tree (PID $t)..."
        Stop-ProcessTree -TargetPid $t
    }
}
Start-Sleep -Milliseconds 400
Write-Host "[NINE-Core] Stopped."
