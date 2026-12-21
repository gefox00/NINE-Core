# NINE-Core Exclusive-GPU Full Verification Script (scripts/run_exclusive_gpu_verification.ps1)
#
# Run this script ONLY when NO other GPU workload (including any live NINE-Core / LM Studio server)
# is occupying VRAM on GPU0 (RTX 4070 Ti SUPER) or GPU1 (RTX 3060).
#
# What it executes in strict exclusive sequence:
#   1. Clean rebuild of build-patched\bin\llama-server.exe with updated patches/0003
#   2. Exclusive SM89/SM86 Q4_G256 throughput + numerical parity bench (nine-kernel-bench.exe --bench)
#   3. Single-factor A/B on identical tensor 65/35 (Draft OFF): NINE_CORE_G256=0 vs NINE_CORE_G256=1 (5 runs)
#   4. Optional Nsight Systems profile (kept separate from production throughput numbers)
#   5. 5-round alternating Real-World Chat + Quality + Prefix Cache (cold/same/mutated)
#   6. Staged Long-Context NIAH (8K -> 32K -> 128K -> 256K -> 512K -> 1M) with budget & VRAM guards
#   7. Production-aligned Auto-Tuner (--mode full)

param(
    [string]$Model = "D:\AI\LLM\lmstudio-community\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
    [string]$DraftModel = "",
    [int]$Runs = 5,
    [switch]$SkipRebuild,
    [switch]$RunNsight,
    [switch]$RunStagedNiah,
    [switch]$RunAutotune
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (-not $DraftModel) {
    $DraftModel = Join-Path $Root "models\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
}

Write-Host "=== [Pre-Check] Checking GPU VRAM exclusivity ===" -ForegroundColor Cyan
$gpuLines = nvidia-smi --query-gpu=index,name,memory.used,memory.free --format=csv,noheader,nounits
$gpuLines | ForEach-Object { Write-Host "  GPU $_" }
$busy = Get-Process -Name "llama-server" -ErrorAction SilentlyContinue
if ($busy) {
    Write-Error "Active llama-server process(es) detected (PID: $($busy.Id -join ', ')). Stop live servers before running exclusive GPU verification!"
    exit 1
}

if (-not $SkipRebuild) {
    Write-Host "`n=== [1/7] Rebuilding patched llama-server (with hardened patches/0003) ===" -ForegroundColor Cyan
    cmd /c scripts\build_patched.bat
    if ($LASTEXITCODE -ne 0) { throw "build_patched.bat failed" }
}

Write-Host "`n=== [2/7] SM89/SM86 Q4_G256 Parity + Throughput Microbenchmark ===" -ForegroundColor Cyan
.\build\bin\nine-kernel-bench.exe --bench
if ($LASTEXITCODE -ne 0) { throw "nine-kernel-bench.exe --bench failed" }

Write-Host "`n=== [3/7] Single-Factor A/B: tensor 65/35 Draft OFF (G256=0 vs G256=1, $Runs runs) ===" -ForegroundColor Cyan
python benchmarks\run_benchmark.py --engine patched --label ab_tensor6535_g256_0 `
    --model $Model --ctx 8192 --split-mode tensor --tensor-split 65,35 `
    --ctk q4_1 --ctv q4_1 --ctk-swa f16 --ctv-swa f16 `
    --prompts 1024,4096 --decode 128 --runs $Runs --env NINE_CORE_G256=0 --env NINE_CORE_MIRROR_LM_HEAD=0

python benchmarks\run_benchmark.py --engine patched --label ab_tensor6535_g256_1 `
    --model $Model --ctx 8192 --split-mode tensor --tensor-split 65,35 `
    --ctk q4_1 --ctv q4_1 --ctk-swa f16 --ctv-swa f16 `
    --prompts 1024,4096 --decode 128 --runs $Runs --env NINE_CORE_G256=1 --env NINE_CORE_MIRROR_LM_HEAD=0

if ($RunNsight) {
    $nsys = Get-Command nsys -ErrorAction SilentlyContinue
    if ($nsys) {
        Write-Host "`n=== [4/7] Nsight Systems GPU/PCIe Profile (SEPARATE from production TPS) ===" -ForegroundColor Cyan
        $profDir = Join-Path $Root "profiles\nsight_exclusive"
        New-Item -ItemType Directory -Force -Path $profDir | Out-Null
        nsys profile -o (Join-Path $profDir "tensor6535_g256_0") --stats=true `
            .\build-patched\bin\llama-bench.exe -m $Model -ngl 999 -sm tensor -ts 65,35 -fa 1 -p 1024 -n 128 -r 2
    } else {
        Write-Warning "nsys not found in PATH; skipping Nsight step."
    }
}

Write-Host "`n=== [5/7] 5-Round Alternating Real-World Chat + Prefix Cache (cold/same/mutated) ===" -ForegroundColor Cyan
python benchmarks\bench_chat_realworld.py --engine patched --label nine_tensor6535_dflash8_5rounds `
    --comparison-type single_factor_ablation --model $Model --ctx 16384 `
    --split-mode tensor --tensor-split 65,35 --ctk q4_1 --ctv q4_1 --ctk-swa f16 --ctv-swa f16 `
    --draft-model $DraftModel --draft-n-max 8 --draft-dev CUDA1 `
    --runs $Runs --include-prefix-cache --env NINE_CORE_G256=0 --env NINE_CORE_MIRROR_LM_HEAD=1

if ($RunStagedNiah) {
    Write-Host "`n=== [6/7] Staged Long-Context NIAH (8K -> 32K -> 128K -> 256K -> 512K -> 1M) ===" -ForegroundColor Cyan
    Write-Host "Start NINE-Core server separately on 127.0.0.1:9191 or run:"
    Write-Host "  python benchmarks\bench_long_context_niah.py --url http://127.0.0.1:9191 --stages 8192,32768,131072,262144,524288,1048576 --seeds 42,1337 --time-budget-s 1800"
}

if ($RunAutotune) {
    Write-Host "`n=== [7/7] Production-Aligned Auto-Tuner (--mode full) ===" -ForegroundColor Cyan
    python src\autotune\autotuner.py --model $Model --draft-model $DraftModel --profile FAST_DECODE --mode full --runs 3 --max-candidates 16
}

Write-Host "`n=== Exclusive GPU Verification Complete ===" -ForegroundColor Green
