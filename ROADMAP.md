# Project NINE-Core Roadmap

## Phase 0 — Environment, Hardware & OSS Research (Done)
- Verified real hardware (Core Ultra 9 285K P/E core mask, 64GB DDR5-4800, RTX 4070 Ti SUPER sm_89 Gen4x16, RTX 3060 sm_86 Gen4x4, Intel AI Boost NPU via OpenVINO).
- Surveyed Strata, llama.cpp (PR #26841/#27342/#35153/#35154, Issues #29982/#27833), Meta muse-inference, SGLang #59492, vLLM #75696.
- Verified Muse Glimmer 1.5 GGUF structure and uniform-subblock Q4_K packing.

## Phase 1 — Standalone CUDA Build & Baseline Benchmark (Done)
- Build standalone `llama.cpp` (`6a72ead8`) natively for `sm_86;sm_89` + `q4_1-q4_1` Flash Attention.
- Verify read-only inference on `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`.
- Build reproducible benchmark suite & measure LM Studio 2.89.0 vs `build-upstream` (75:25 baseline + Prefill 128..8192 / Decode 128..512).

## Phase 2 — Hardware Profiler, Model Analyzer, Asymmetric Scheduler & Auto-Tuner (Done)
- `nine-probe`: Native CUDA/C++20 empirical hardware profiler (HBM/GDDR BW, H2D/D2H, P2P vs Pinned Host Staging, PCIe latency, kernel launch latency, FP16/BF16/INT8 GEMM, Q4_K GEMV, CUDA Graph delta, CPU BW & P/E core topology) -> `profiles/hardware_profile.json`.
- `nine-analyze`: Native C++20 GGUF analyzer (layer/tensor breakdown, uniform-subblock Q4_K verification, Hybrid SWA vs Global KV budget calculator) -> `profiles/*.model.json`.
- Asymmetric Multi-GPU Planner: Physics-grounded cost model over `(BW_i, PCIe_ij, VRAM_budget_i, WDDM_headroom)` supporting Layer Split, Tensor-level placement (`-ot` overrides for `token_embd`, `output`, per-layer FFN/Attn), and Row Split.
- `nine-server`: Native OpenAI-compatible + `/nine/*` management API server on `127.0.0.1:9191`.
- Auto-Tuner: Coarse-to-fine search over split ratios, tensor placement, batch/ubatch, KV types, CUDA Graph, P-Core thread affinity, profiles (`FAST_DECODE`, `FAST_PREFILL`, `BALANCED`, `LONG_CONTEXT`, `LOW_POWER`, `LOW_VRAM`, `AGENTIC`, `CODING`, `VISION`).

## Phase 3 — DFlash-2 Speculative Decoding Integration (Done)
- Fetch official `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (1.75 GiB, Apache-2.0) into `NINE-Core/models/`.
- Verify Issue #29982 (prefill slowdown) and Issue #27833 (tensor split incompatibility); patch backend as needed.
- Benchmark Draft OFF / GPU0 / GPU1 / CPU across Draft Lengths 2, 4, 8, 15.
- Implement moving-average acceptance-rate monitor & dynamic draft length controller with auto-disable fallback.

## Phase 4 — Hybrid KV Cache & Long-Context Scaling (Done — Full-Length Staged NIAH Pending Exclusive Run)
- Rebase and integrate PR #35154 (`--cache-type-k-swa` / `--cache-type-v-swa`) into NINE-Core patched backend.
- Verify Global `Q4_1` / `Q8_0` / `F16` + Local SWA `F16` across 8K–512K+ within strict VRAM budgets.
- Measure long-context retrieval, code reference, and perplexity/logit parity.

## Phase 5 — Nsight Profiling, Multi-GPU Transfer & CUDA Graph Optimization (Done — Post-Patch0003 Re-Profile Pending)
- Profile decode, prefill, and DFlash-2 verify phases using Nsight Systems / CUDA event instrumentation.
- Optimize WDDM non-P2P cross-GPU transfer (pinned staging, stream/event overlap, minimizing graph splits).

## Phase 6 — Custom SM86/SM89 CUDA Kernels (Done — `Q4_G256` Draft-OFF Verified)
- Exploit verified uniform-subblock Q4_K (exact group-256) in custom CUDA kernels:
  - Lossless `Q4_G256` repacking (-8.33% weight bytes, zero re-quantization loss).
  - Fused Gate+Up SwiGLU FFN GEMV/small-batch GEMM (`M = 1, 2, 4, 8, 16, 32`).
  - SM86 vs SM89 specialized tiling / `dp4a` / `W4A8` dynamic per-token INT8 activation kernels.
- Integrate verified faster kernels directly into `ggml-cuda` (with parity tests and microbenchmarks).

## Phase 7 — Intel CPU / NPU (OpenVINO) Heterogeneous Auxiliary Offload (Evaluated — Synthetic IR Candidate)
- Benchmark OpenVINO on Intel AI Boost NPU & Core Ultra 9 285K P/E cores for auxiliary workloads (embeddings, reranking, lightweight classification) — adopt only when end-to-end latency/efficiency improves.

## Phase 8 — Multi-Model Generalization (Done)
- Validate auto-analyzer, planner, and benchmarks across local GGUFs in `D:\AI\LLM` (Qwen3.5-35B-A3B MoE, Qwen3.8-27B, Gemma-4-31B/26B-A4B, gpt-oss-20b).

## Phase 9 — Local Japanese Web Management UI & Operations Packaging (Done)
- Local Japanese web dashboard served from `127.0.0.1:9191/ui` displaying live GPU/CPU/PCIe telemetry, layer placement, TPS/TTFT/DFlash metrics, auto-tune history, and benchmark comparisons.
- Start/stop scripts, upstream sync guide, full Japanese README and developer documentation.

## Phase 10 — Reliability Hardening v1.1 (Done — Exclusive GPU Re-Verification Scripted)
- Shared `src/core/engine_config.py`, live-engine lifecycle protection, unbuffered byte-incremental `src/server/sse_proxy.py`, 3-stage production-aligned Auto-Tuner with SQLite v1→v2 migration, `Q4_G256` misread-path closure + NaN-injection negative test, and separated smoke/functional quality checks (`33/33` pytest passing).
- Pending exclusive-GPU runs (requires stopping active `llama-server.exe`): `scripts/run_exclusive_gpu_verification.ps1 -RunNsight -RunStagedNiah -RunAutotune`.
