# Changelog — Project NINE-Core

## [1.2.0-rc.1] - 2026-12-27
### Fixed / Hardened (STABILIZATION-01 — Lifecycle, Reasoning Controls & Worker Isolation)
- **Embedding Worker Pipe Saturation, Direct Python 3.11 Resolution & Orphan Elimination (`src/backends/openvino/embed_service.py`)** (`FIX-01`, `FIX-01B`, `FIX-01C`):
  - Resolved the direct Python 3.11 `python.exe` interpreter path (`resolve_py311_executable()` / `discover_py311_command()`) instead of invoking `py.exe` (`py -3.11`), ensuring `popen_pid == worker_pid` with zero intermediate launcher processes.
  - Bound worker processes to a per-handle Windows Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) and added kernel-level real `worker_pid` termination verification (`_win32_ensure_pid_terminated`), preventing orphan worker PIDs across RPC timeouts, pipe jams, wrapper launchers, and abnormal host crashes (`TerminateProcess`).
  - Replaced line-buffered text stdio with unbuffered binary pipes (`text=False, bufsize=0`) and dedicated background `stdin` writer, `stdout` reader, and chunked `stderr` drainer threads under a shared wall-clock RPC deadline; ordered process/job termination strictly before pipe `close()` so 1 MiB unread-`stdin` pipe saturation never deadlocks RPC or `shutdown()`.
- **Muse-Glimmer Reasoning Strength vs Token Budget Separation & Proxy Canonicalization (`src/core/engine_config.py`, `src/server/nine_server.py`, `benchmarks/`)** (`FIX-02`, `FIX-02B`):
  - Separated Muse-Glimmer template reasoning strength (`chat_template_kwargs.reasoning_effort` → `8/32/256/512`) from engine token budget (`--reasoning-budget` / `reasoning_budget_tokens`).
  - Normalized `reasoning_effort=none|off`, `enable_thinking`, and budget alias fields (`reasoning_budget`, `reasoning_budget_tokens`, `thinking_budget_tokens`) cleanly at the `/v1/chat/completions` proxy boundary (`chat_template_kwargs.reasoning_effort="low"` + `reasoning_budget_tokens=0` for `none`/`off` on Muse; HTTP 400 on contradictory combinations; stripped non-canonical aliases before upstream forwarding) and removed conflicting pre-rewrites from `verify_quality.py`, `bench_chat_realworld.py`, and `bench_long_context_niah.py`.
  - Enforced deterministic failure on thought-only responses (`content=""` with non-empty `reasoning_content`) across quality validators, real-world chat benchmarks, and staged NIAH.
- **Shutdown Race Fencing & Respawn Prevention (`src/server/nine_server.py`)** (`FIX-03`):
  - Fenced `shutdown()` / `POST /nine/shutdown` against concurrent `load`, `load_async`, `unload`, `autotune` (`finally:` state restoration), failed-load rollback, `/nine/quality`, `/nine/embeddings`, and in-flight inference so no engine or auxiliary worker can respawn after shutdown begins.
- **Regression Test Suite (`tests/test_stabilization_01.py`)**:
  - Expanded automated test suite from 46 to **67/67** passing unit, proxy-boundary, and real Windows hardware PID tests (`21` new stabilization regression tests).

## [1.1.0] - 2026-12-21
### Added / Hardened (v1.1 Reliability & Measurement Integrity)
- **Live Engine Lifecycle Protection (`src/core/engine_config.py`, `src/server/nine_server.py`)** (`153ffed`):
  - Pure config resolution + strict pre-validation returning HTTP 4xx with zero active-engine stops (`stop_count=0`).
  - Profile-only `POST /nine/load` preserves the currently loaded model; identical effective configs return `restarted: false, kv_cache_invalidated: false`.
  - Unified exclusive management-job reservation + generation counter across `load`, `load_async`, `unload`, and `autotune`, in-flight drain or HTTP 409, automatic rollback on load failure, and state restoration after `autotune` (`apply_winner` defaults OFF).
- **Unbuffered SSE Proxy & Separated Metrics (`src/server/sse_proxy.py`)** (`153ffed`):
  - Eliminated `HTTPResponse.read(4096)` buffering lag; raw bytes stream immediately with a bounded byte-incremental parser resilient to arbitrary UTF-8/CRLF/LF chunk splits.
  - Monotonic timestamps separated for `first_byte`, `first_sse_event`, `first_reasoning`, `first_content` (excluding `role`-only delta), `first_tool_delta`, `first_visible`, and `completed`; missing `timings` preserved as `null`.
- **Production-Aligned 3-Stage Auto-Tuner (`src/autotune/autotuner.py`)** (`3c06de0`):
  - Shares `engine_config.py` with `nine_server.py`, supports `--mode full` and `--mode legacy-split`, resumable 3-stage search, and non-destructive SQLite v1→v2 migration.
- **CUDA `Q4_G256` Safety & Verification (`patches/0003`, `kernels/quantization/`)** (`868b56e`):
  - Closed 6 potential `Q4_K` misread paths after in-place SoA repacking, verified clean patch application on `6a72ead`, `nvcc -c` compilation of 5 translation units, SM89/SM86 numerical parity (`26/26` PASS), and NaN/Inf negative detection (`--test-nan-injection` exit code `2`).
- **Benchmark & Quality Separation (`benchmarks/`, `docs/`)** (`7df99bf`, `608c22c`):
  - Split `verify_quality.py` into `smoke` vs `functional` tiers and removed host `exec()`; added staged 8K→1M `bench_long_context_niah.py`, 5× interleaved `bench_chat_realworld.py`, and exclusive-GPU runner `scripts/run_exclusive_gpu_verification.ps1`.
  - Marked `tests/fixtures/*.bin` as binary in `.gitattributes`.
- **Cleanup** (`c4c5f94`, 2026-12-22): Removed unused Python imports (`engine_config.py`, tests, benchmarks) and unused `.grid-3` CSS rule in `src/server/ui/styles.css`.
- **File Attachment, Analysis & Hybrid Knowledge Learning (`src/core/file_intel.py`, `src/server/nine_server.py`, `src/server/ui/`)**:
  - Pure-Python + optional Pillow file analyzer supporting code/text/cp932/Markdown/CSV/JSON/HTML, Office OOXML (`.docx`/`.xlsx`/`.pptx`), PDF (`FlateDecode` + scanned detection), images (Vision `image_url` data URL), and 3D/GGUF headers.
  - Persistent SQLite WAL `KnowledgeStore` (`profiles/knowledge.db`) with FTS5 + 256-dim Japanese/English hybrid retrieval, content-hash dedup, and SFT JSONL export (`/nine/knowledge/export`).
  - Added `/nine/files` (`GET`/`DELETE`), `/nine/files/analyze` (`POST`), `/nine/knowledge` (`GET`/`DELETE`), `/nine/knowledge/learn` (`POST`), bounded 36 MiB JSON body validation (HTTP 413), chat `📎`/D&D/`Ctrl+V` attachment chips, RAG toggle, and `📚 ファイル解析・知識学習` tab (40/40 Python tests passing).
- **Kill Switch, Fluid Stretch UI & Launcher Hardening (2026-12-22)**:
  - Added `POST /nine/shutdown` (clean `mgr.shutdown()` + HTTP shutdown) with topbar `⏻ 停止` confirmation modal and stopped overlay in `/ui`.
  - Converted `/ui` layout (`styles.css`, `app.js`) to fluid `clamp(...)` / `100dvh` stretch design (viewport-height chat panel, `ResizeObserver` canvas redraw, responsive 960px horizontal sidebar).
  - Rebuilt `build-patched/bin/ggml-cuda.dll` with latest `patches/0003` (`Q4_G256` misread-path closure + SM86/SM89 kernels).
  - Hardened `scripts/start_server.ps1` (`-NoAutoload` + `/health` duplicate guard), `scripts/stop_server.ps1` (recursive process-tree termination + `nine_server.py` fallback), and removed duplication in `scripts/launch_gui.ps1`.
- **Test Suite**: **40/40** Python unit & integration tests passing (`test_nine_core.py` 9, `test_lifecycle_and_sse.py` 11, `test_autotuner.py` 6, `test_quality_and_benchmarks.py` 7, `test_file_intel_and_knowledge.py` 7).

### Added (Operational GUI)
- **Full Japanese Operational GUI (`src/server/ui/{index.html,styles.css,app.js}`)**:
  - 6-tab zero-dependency offline operations console at `http://127.0.0.1:9191/ui`:
    1. Live Monitoring Dashboard (GPU0/GPU1 VRAM with WDDM safe tick, Util, Temp, Power, Clocks, live PCIe RX/TX MB/s, CPU %, RAM, 4 real-time HTML5 `<canvas>` charts, and Model/Layer/Tensor/KV/DFlash topology diagram).
    2. Model & Profile Operations (`D:\AI\LLM` read-only GGUF scanner discovering 43 local models, 9 one-click profile cards, granular Split/Context/Hybrid KV/DFlash/`Q4_G256`/Vision controls, non-blocking async loading).
    3. Multi-Turn SSE Streaming Chat Console (with Abort/Stop, collapsible `reasoning_content`, live TPS/TTFT/DFlash acceptance readout, and quick verification presets).
    4. Benchmark Comparison View (LM Studio 2.89.0 vs NINE-Core canvas bar chart + full server/chat benchmark tables).
    5. Auto-Tuning & Quality Diagnostics (SQLite `autotune_history.db` browser, live Auto-Tune trigger, one-click `verify_quality.py` self-check).
    6. Live Engine/Server Log Viewer & OpenAI API connection snippets.
- **Server Control Plane Upgrades (`src/server/nine_server.py`)**:
  - Background 2s `SystemTelemetryMonitor` with 90-sample ring buffer (`nvidia-smi dmon` PCIe RX/TX + Win32 `GetSystemTimes` CPU % + RAM), non-blocking HTTP startup (responds in `0.65s` while model autoloads asynchronously), plus `/nine/telemetry`, `/nine/models/local`, `/nine/autotune/history`, `/nine/logs`, `/nine/quality`, and enriched `/nine/benchmarks`.
- **One-Click Windows Standalone Desktop App Launcher**:
  - `NINE-Core-GUI.bat` and `scripts/launch_gui.ps1` (auto-starts server if needed and opens standalone `--app=` window).
- Added unit test `test_operations_gui_assets_and_backend_helpers` (9/9 tests passing).

## [1.0.0] - 2026-12-21
### Added
- **Native C++20/CUDA Toolchain (`build/bin/`)**:
  - `nine-probe.exe` (`src/hardware/hw_profiler.cu`): Empirical device BW, FP16/INT8 GEMM, Q4_K GEMV, WDDM non-P2P vs pinned-host transfer, CUDA Graph multiplier, and Core Ultra 9 285K P-Core affinity discovery.
  - `nine-analyze.exe` (`src/model/model_analyzer.cpp`): Full GGUF structural analysis, Hybrid KV sizing, and 100% uniform-subblock Q4_K audit (`108,802,304/108,802,304` blocks on Muse Glimmer 1.5 30B; `9,984,000/9,984,000` on DFlash-2).
  - `nine-plan.exe` (`src/planner/asymmetric_planner.cpp`): Nsight-calibrated asymmetric multi-GPU execution planner supporting Parallel Tensor Split, Layer Split, Hybrid KV, and WDDM VRAM safety budgets.
  - `nine-kernel-bench.exe` (`kernels/quantization/q4_g256_bench.cu`): FP32 parity (`max_rel = 2.97e-05`) and SM86/SM89 microbenchmark suite.
- **Patched Heterogeneous CUDA Engine (`build-patched/bin/`, upstream `llama.cpp@6a72ead8`)**:
  - `patches/pr35154-hybrid-swa-kv.patch`: Independent `--cache-type-k-swa` / `--cache-type-v-swa` enabling up to **1M (1,048,576) tokens** in dedicated VRAM (`ΔPPL = +0.0158` vs F16, 6.1× better than All-Q4_1).
  - `patches/0002-nine-core-mirror-lm-head-dflash-tensor.patch`: `NINE_CORE_MIRROR_LM_HEAD=1` resolving Issue #27833 to unlock **Tensor Split 65:35 + DFlash-2 on CUDA1** (**68.55 tok/s avg / 62.71 tok/s median / 110.76 tok/s Python peak** — **2.62×** LM Studio 2.89.0, **2.29×** better J/tok).
  - `patches/0003-nine-core-q4g256-cuda-hooks.patch` + `kernels/quantization/nine_q4g256.{cuh,cu}`: Lossless SoA `Q4_G256` repacking and custom SM86/SM89 MMVQ + Fused SwiGLU CUDA kernels (**+3.1–3.8%** Draft-OFF M=1 decode, `37.47 tok/s`, `ΔPPL = +0.0040`).
- **Control Plane, Auto-Tuner & Japanese Web UI**:
  - `src/server/nine_server.py` (`127.0.0.1:9191`): OpenAI-compatible API, `/nine/*` management endpoints, 9 operating profiles, automatic Dense/MoE/Long-Context guards, P-Core pinning (`0xc03c03`), DFlash watchdog, and local Japanese dashboard (`src/server/ui/index.html`).
  - `src/autotune/autotuner.py`: Coarse-to-fine empirical optimizer with SQLite history (`profiles/autotune_history.db`).
  - `src/backends/openvino/npu_aux_bench.py`: Intel AI Boost NPU vs 285K CPU OpenVINO evaluation (+31–33% win on `S=512` / `B=8`).
- **Verification & Documentation**:
  - `benchmarks/run_benchmark.py`, `benchmarks/bench_chat_realworld.py`, `benchmarks/verify_quality.py`, `tests/test_nine_core.py`, `scripts/run_tests.ps1`.
  - `README.md`, `docs/BENCHMARK_REPORT.md`, `docs/PROFILING_ANALYSIS.md`, `docs/ARCHITECTURE.md`, `docs/UPSTREAM_SYNC.md`.

### Rejected / Guarded (Empirically Verified)
- GPU0 >80% Layer Split (`85/15`..`90/10`): WDDM VRAM spill & 228W throttling (-10–15%).
- `NINE_CORE_G256=1` during DFlash-2 (`M=9..16`): bypassed INT8 Tensor Core `mmq-few` (~3× slower); restricted strictly to Draft-OFF M=1 profiles.
- DFlash-2 on CPU (`-devd none`): -40% slower than Draft OFF due to DDR5-4800 63 GB/s limit.
- `-sm tensor` on MoE models (`qwen35moe`): WDDM stall; MoE auto-routed to `-sm layer 60,40` (95–136 tok/s).

## [0.1.0] - 2026-12-21
### Added
- Initialized standalone `NINE-Core` repository, upstream `llama.cpp@6a72ead8` build scripts, and hardware/GGUF discovery.
