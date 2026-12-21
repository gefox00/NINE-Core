# AGENTS.md — Project NINE-Core

Guidelines and continuity state for autonomous coding agents (Antigravity, Codex, Hermes Coder) working on **Project NINE-Core**.

## 1. Project Purpose & Target Hardware

**NINE-Core** is a standalone, hardware-specific heterogeneous local LLM inference engine tailored to this Windows workstation:
- **CPU**: Intel Core Ultra 9 285K (24C/24T: 8 **non-contiguous** P-Cores `[0,1,10,11,12,13,22,23]` mask `0xc03c03`, 16 E-Cores `[2..9,14..21]`, AVX2/FMA/F16C/AVX-VNNI, 64 GiB DDR5-4800 / measured 63.3 GB/s, NUMA 0)
- **GPU 0 (Primary)**: NVIDIA GeForce RTX 4070 Ti SUPER — 16,375 MiB (~15.1 GiB free idle), Ada Lovelace (`sm_89`), PCIe Gen4 x16, measured Stream BW **587.1 GB/s**, FP16 93.2 TFLOPS, INT8 331.3 TOPS, CUDA Graph 5.21×, Display Active, Power Limit 228W (DO NOT MODIFY)
- **GPU 1 (Helper)**: NVIDIA GeForce RTX 3060 — 12,287 MiB (~11.3 GiB free idle), Ampere (`sm_86`), PCIe Gen4 x4 under load, measured Stream BW **362.6 GB/s**, FP16 28.3 TFLOPS, INT8 99.1 TOPS, CUDA Graph 6.60×, Display Disabled, Power Limit 127.5W (DO NOT MODIFY)
- **Interconnect (WDDM)**: P2P = NO. 32 KB transfer: `cudaMemcpyPeerAsync` 73.8/130.6 µs vs Pinned Host Staged 55.5/103.1 µs; Bulk 5.9 GB/s (Gen4 x4).
- **NPU**: Intel AI Boost NPU via `py -3.11` OpenVINO `2024.0.0` (`['CPU', 'GPU.0', 'GPU.1', 'NPU']`; no Intel iGPU present).
- **Toolchain**: Windows 11 Pro (Build 26300), Driver 621.47, CUDA 13.5 (`V13.5.37`), VS2022 Community (MSVC `14.44.35207` + Ninja), CMake 4.4.4, Nsight Systems `2026.5.2`, Nsight Compute `2026.4.1`.

### Hard Constraints (NEVER VIOLATE)
1. NEVER modify, delete, or overwrite LM Studio (`%USERPROFILE%\.lmstudio\...`) or any model in `D:\AI\LLM\...` (strictly read-only reuse).
2. NEVER touch GPU drivers, BIOS, overclock, power limits, unrelated processes, security settings, or unrelated sibling directories (`gemma4_npu/`, `fox_paw_fidget/`).
3. NEVER push to external repositories without explicit user approval.
4. NEVER shrink models or degrade quantization without explicit user consent to chase TPS numbers.
5. ALWAYS run GPU benchmarks exclusively (no concurrent GPU jobs or heavy CPU builds during measurement).

## 2. Pinned Upstream & Managed Patches

- **Upstream Engine**: `third_party/llama.cpp` pinned at `6a72ead8115d17ffe8d37bd32d49cd1135548f96` (2026-12-20, MIT), branch `nine-core`.
  - Already merged upstream: PR #26841 (Muse Glimmer), PR #27342 (DFlash-2), PR #35153 (`b4db4eb`, Glimmer 1.5 Vision), PR #35195 (BF16 mtmd).
- **Patches (`patches/`)**:
  1. `patches/pr35154-hybrid-swa-kv.patch` — Independent `--cache-type-k-swa` / `--cache-type-v-swa` (Global `Q4_1` / Local SWA `F16`, enables 1M context in VRAM with ΔPPL `+0.0158`).
  2. `patches/0002-nine-core-mirror-lm-head-dflash-tensor.patch` — `NINE_CORE_MIRROR_LM_HEAD=1` fixes Issue #27833 so `-sm tensor 65,35` works seamlessly with DFlash-2 on `CUDA1`.
  3. `patches/0003-nine-core-q4g256-cuda-hooks.patch` + `kernels/quantization/nine_q4g256.{cuh,cu}` — Lossless in-place SoA `Q4_G256` repacking & custom SM86/SM89 MMVQ / Fused SwiGLU CUDA kernels (`NINE_CORE_G256=1`).
- **Official DFlash-2 Drafter** (untracked local binary, Apache-2.0): `models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (1.755 GiB).

## 3. Build, Test, Run & Benchmark Commands

```powershell
# 1. Build native C++20/CUDA tools -> build/bin/{nine-probe,nine-analyze,nine-plan,nine-kernel-bench}.exe
.\scripts\build_native.bat

# 2. Build unmodified upstream reference -> build-upstream/bin/
.\scripts\build_upstream.bat

# 3. Build NINE-Core patched engine -> build-patched/bin/ (MUST keep explicit /O2 /Ob2 /DNDEBUG and -j 8!)
.\scripts\build_patched.bat

# 4. Run automated verification suite (40/40 Python tests)
.\scripts\run_tests.ps1

# 5. Start / stop local OpenAI + /nine/* + Web UI server (127.0.0.1:9191)
.\scripts\start_server.ps1 -Profile BALANCED
.\scripts\stop_server.ps1

# 6. Benchmarks, Quality verification & Exclusive GPU suite (stop live server first)
python benchmarks\bench_chat_realworld.py --help
python benchmarks\bench_long_context_niah.py --help
python benchmarks\run_benchmark.py --help
python benchmarks\verify_quality.py --url http://127.0.0.1:9191
python src\autotune\autotuner.py --profile FAST_DECODE
.\scripts\run_exclusive_gpu_verification.ps1 -RunNsight -RunStagedNiah -RunAutotune
```

Key v1.1 control-plane modules:
- `src/core/engine_config.py`: Shared config resolution, strict validation (4xx with zero active-engine stop), effective-config fingerprinting, and model-preserving profile switches.
- `src/server/sse_proxy.py`: Unbuffered raw-byte SSE relay with bounded byte-incremental parser and monotonic per-milestone latency metrics.

## 4. Adopted vs. Rejected Optimizations (DO NOT REPEAT FAILED EXPERIMENTS!)

### Adopted Optimizations (Proven End-to-End Wins)
1. **Explicit `/O2 /Ob2 /DNDEBUG` + Native `sm_86;sm_89` Build**: CMake 4.4.4 + Ninja + MSVC left Release flags empty by default (`/Od` + asserts!); fixing it + compiling native `sm_86` (LM Studio omitted `sm_86`) improved stability and throughput.
2. **Asymmetric Parallel Tensor Split `-sm tensor 65,35` for Dense Models**: Matches measured bandwidth ratio (`587:363 = 61.8:38.2`), lifting Draft-OFF decode by **+27.3%** on Muse Glimmer 30B (`28.54 -> 36.34`), **+24.1%** on Qwen3.8-27B (`26.27 -> 32.59`), and **+21.5%** on Gemma-4-31B (`23.73 -> 28.83`). Confirmed exact local optimum by Auto-Tuner (`63/37` and `67/33` both slower).
3. **`NINE_CORE_MIRROR_LM_HEAD=1` + DFlash-2 on Helper `CUDA1` (`n=8` general, `n=15` coding)**: Multiplies Tensor Split speed with DFlash-2 speculation -> **68.55 tok/s avg / 62.71 tok/s median / 110.76 tok/s Python peak** (**2.62×** LM Studio baseline, **2.29×** lower J/tok, **104.64 tok/s** live API average).
4. **Hybrid SWA KV Cache (`-ctk q4_1 -ctv q4_1 --cache-type-k-swa f16 --cache-type-v-swa f16`)**: Fits up to **1M (1,048,576) tokens 100% in dedicated VRAM** (`GPU0 13.1 GiB, GPU1 10.6 GiB`) with only `+0.0158` PPL vs F16 (6.1× better than All-Q4_1's `+0.0964`).
5. **Prefix Caching (`--cache-prompt`)**: Cuts 6.8K-token TTFT from `8,303 ms` to **`205.5 ms` (40.4×)**.
6. **Non-Contiguous P-Core Affinity (`0xc03c03`)**: Pins native server to Core Ultra 9 285K P-Cores.
7. **Custom SoA `Q4_G256` Kernel (`NINE_CORE_G256=1`) — CONDITIONAL (Draft-OFF / `M=1` ONLY)**: Beats upstream MMVQ by **+3.1% to +3.8%** (`36.34 -> 37.47 tok/s` Tensor 65/35; `28.54 -> 29.61 tok/s` Layer 75/25) with lossless parity (`ΔPPL = +0.0040`).
8. **Intel AI Boost NPU OpenVINO Offload — CONDITIONAL (`S>=512` or `B>=8`)**: Beats 285K CPU by **+31–33%** (`3.29 ms` vs `4.38 ms`) with 0% GPU/CPU contention.

### Rejected Optimizations (Measured Regressions — Do NOT Re-Enable!)
1. **GPU0-Heavy Layer Split (`85/15`, `90/10`, `92/8`)**: Degrades from `28.5` down to `24.3–25.7 tok/s` due to Display-Active WDDM VRAM paging (>13.0 GiB) and 228W GPU0 power ceiling.
2. **`NINE_CORE_G256=1` with DFlash-2 (`M=9..16`) or Prefill (`M>=32`)**: Scalar `__dp4a` kernel loses ~3× to upstream INT8 Tensor Core `mmq-few`/`MMQ` (`68.5 -> 18.8 tok/s`). Keep `NINE_CORE_G256=0` whenever DFlash-2 is ON!
3. **DFlash-2 on CPU (`-devd none -ngld 0`)**: Drops decode to `16.02 tok/s` (-40% vs Draft OFF) due to DDR5-4800 63 GB/s bottleneck. Always place DFlash-2 on `CUDA1`!
4. **DFlash-2 on GPU0 (`-devd CUDA0`)**: Slower than `CUDA1` (`50.5` vs `55.3 tok/s`) due to GPU0 WDDM VRAM pressure.
5. **`-sm tensor` on MoE Models (`qwen35moe`, `gemma4` MoE)**: Stalls under WDDM; MoE models already run `95–136 tok/s` on `-sm layer 60,40`. Guarded automatically in `nine_server.py`.
6. **Manual `GGML_CUDA_AR_BF16_THRESHOLD=8192`**: Zero gain — Nsight confirmed upstream `ggml_cuda_ar_kernel<float, __nv_bfloat16>` already compresses 6656-dim activations to BF16 by default.
7. **`-j 20` parallel CUDA builds on CUDA 13.5**: Triggers transient `cicc` `0xC0000374` crash on heavy `fattn-mma` templates; use `-j 8`.

## 5. Known Gotchas & Future Work
- `llama-server` ignores all but the last `-ot` flag -> always comma-join overrides into one `-ot`.
- `llama-bench` uses `/` for per-GPU splits (`-ts "65/35"`) while `llama-server` uses `,` (`-ts 65,35`).
- Potential Phase 10 future research: Custom WMMA/Tensor-Core `Q4_G256` `mmq-few` kernel for `M=8..16` (would combine `Q4_G256`'s -8.3% weight bandwidth with INT8 Tensor Core throughput during DFlash-2 verification!), and direct native Meta Packed INT4 safetensors loader (`packed_quant_config.json`, group-256 + fractional zero-point).

See [STATUS.md](STATUS.md), [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md), and [docs/PROFILING_ANALYSIS.md](docs/PROFILING_ANALYSIS.md) for complete empirical records.
