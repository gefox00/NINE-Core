param(
    [string]$Profile = "BALANCED",
    [string]$Model = "D:\AI\LLM\lmstudio-community\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
    [int]$Port = 9191,
    [int]$Ctx = 0,
    [switch]$NoAutoload,
    [switch]$NoDFlash,
    [switch]$UpstreamOnly
)

$Root = Split-Path -Parent $PSScriptRoot
$PidFile = Join-Path $Root "logs\nine_server.pid"
$HealthUrl = "http://127.0.0.1:$Port/health"
New-Item -ItemType Directory -Force -Path (Join-Path $Root "logs") | Out-Null

# Avoid spawning a duplicate server even when started manually without a PID file
try {
    $null = Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 2 -ErrorAction Stop
    Write-Host "[NINE-Core] Server already responding on $HealthUrl. Run scripts\stop_server.ps1 first to restart."
    exit 0
} catch {}

if (Test-Path $PidFile) {
    $oldPid = (Get-Content $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    if ($oldPid -and (Get-Process -Id $oldPid -ErrorAction SilentlyContinue)) {
        Write-Host "[NINE-Core] Server process already running (PID $oldPid). Run scripts\stop_server.ps1 first."
        exit 0
    }
}

$argsList = @(
    (Join-Path $Root "src\server\nine_server.py"),
    "--host", "127.0.0.1",
    "--port", "$Port",
    "--model", "$Model",
    "--profile", "$Profile"
)
if ($Ctx -gt 0) { $argsList += @("--ctx", "$Ctx") }
if ($NoAutoload) { $argsList += "--no-autoload" }
if ($NoDFlash) { $argsList += "--no-dflash" }
if ($UpstreamOnly) { $argsList += "--upstream-only" }

$proc = Start-Process -FilePath "python" -ArgumentList $argsList -WorkingDirectory $Root -PassThru -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $Root "logs\nine_server_stdout.log") `
    -RedirectStandardError (Join-Path $Root "logs\nine_server_stderr.log")

Set-Content -Path $PidFile -Value $proc.Id
Write-Host "[NINE-Core] Started server PID $($proc.Id) on http://127.0.0.1:$Port (profile=$Profile, autoload=$(-not $NoAutoload))"
Write-Host "[NINE-Core] Health check: $HealthUrl  |  Web UI: http://127.0.0.1:$Port/ui"
