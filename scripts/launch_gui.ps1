param(
    [string]$Profile = "BALANCED",
    [int]$Port = 9191,
    [switch]$NoAutoload,
    [switch]$BrowserTab
)

$Root = Split-Path -Parent $PSScriptRoot
$Url = "http://127.0.0.1:$Port/ui"
$HealthUrl = "http://127.0.0.1:$Port/health"

# 1. Check if server is already listening; if not, start it (HTTP binds immediately while model autoloads in background)
$up = $false
try {
    $null = Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 2 -ErrorAction Stop
    $up = $true
} catch {}

if (-not $up) {
    Write-Host "[NINE-Core GUI] Starting NINE-Core server on 127.0.0.1:$Port (Profile=$Profile)..."
    $startScript = Join-Path $PSScriptRoot "start_server.ps1"
    $sArgs = @("-ExecutionPolicy", "Bypass", "-File", $startScript, "-Profile", $Profile, "-Port", "$Port")
    if ($NoAutoload) {
        # Directly launch with --no-autoload
        $PidFile = Join-Path $Root "logs\nine_server.pid"
        New-Item -ItemType Directory -Force -Path (Join-Path $Root "logs") | Out-Null
        $proc = Start-Process -FilePath "python" `
            -ArgumentList @((Join-Path $Root "src\server\nine_server.py"), "--host", "127.0.0.1", "--port", "$Port", "--profile", $Profile, "--no-autoload") `
            -WorkingDirectory $Root -PassThru -WindowStyle Hidden `
            -RedirectStandardOutput (Join-Path $Root "logs\nine_server_stdout.log") `
            -RedirectStandardError (Join-Path $Root "logs\nine_server_stderr.log")
        Set-Content -Path $PidFile -Value $proc.Id
    } else {
        & powershell @sArgs
    }

    # Wait briefly for HTTP server socket (usually < 1s since autoload is async)
    for ($i = 0; $i -lt 25; $i++) {
        Start-Sleep -Milliseconds 300
        try {
            $null = Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 1 -ErrorAction Stop
            $up = $true
            break
        } catch {}
    }
}

if (-not $up) {
    Write-Warning "[NINE-Core GUI] Server did not respond at $HealthUrl yet. Opening UI anyway..."
}

# 2. Launch standalone desktop app window (Edge or Chrome --app mode) or fallback browser tab
$edge = "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
$chrome = "C:\Program Files\Google\Chrome\Application\chrome.exe"

if (-not $BrowserTab -and (Test-Path $edge)) {
    Write-Host "[NINE-Core GUI] Launching standalone app window (Microsoft Edge): $Url"
    Start-Process -FilePath $edge -ArgumentList @("--app=$Url", "--window-size=1480,960")
} elseif (-not $BrowserTab -and (Test-Path $chrome)) {
    Write-Host "[NINE-Core GUI] Launching standalone app window (Google Chrome): $Url"
    Start-Process -FilePath $chrome -ArgumentList @("--app=$Url", "--window-size=1480,960")
} else {
    Write-Host "[NINE-Core GUI] Opening in default browser: $Url"
    Start-Process $Url
}
