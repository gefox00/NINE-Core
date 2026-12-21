# Third-Party Notices & License Compatibility

Project NINE-Core integrates or references the following open-source projects and model artifacts.
All licenses have been verified for compatibility with local non-commercial/commercial R&D and derivative builds.

## Integrated / Vendored Dependencies

| Component | Repository | License | Pinned Commit / Version | Usage in NINE-Core |
|---|---|---|---|---|
| **llama.cpp / ggml** | https://github.com/ggml-org/llama.cpp | MIT | `6a72ead8115d17ffe8d37bd32d49cd1135548f96` (2026-12-20) | Core C++/CUDA inference library (`third_party/llama.cpp`) + NINE-Core patches in `patches/` |
| **llama.cpp PR #35154** | https://github.com/ggml-org/llama.cpp/pull/35154 | MIT (contribution to llama.cpp) | Open PR patch (`patches/pr35154-hybrid-swa-kv.patch`) | Independent SWA KV cache quantization (`--cache-type-k-swa` / `--cache-type-v-swa`) |

## Referenced OSS Architectures & Research Sources (Design Reference Only — Not Directly Vendored)

| Project | Repository | License | Inspected Artifacts & Takeaways |
|---|---|---|---|
| **Strata** | https://github.com/Niko1221/Strata | MIT | `docs/MULTI_GPU.md`, `docs/SECOND_GPU.md`, `docs/HOW_IT_WORKS.md`, `docs/MMVQ_IL_TABLE.md`, `engine/src/mgpu/*`, `engine/src/comm/split_dflash2.hpp`. Adopted concepts: Main/Helper heterogeneous GPU roles, empirical hardware probing for non-P2P WDDM pinned staging transport, small-batch (M=2..8) SM-specific MMVQ tuning concepts. |
| **Meta muse-inference** | https://github.com/meta-models/muse-inference | Apache-2.0 | `README.md`, `python/src/muse_inference/*`. Linux/macOS only (ExecuTorch + Helion); extracted INT4 group-256 W4A8 + Hybrid KV + DFlash-2 design principles. |
| **SGLang** | https://github.com/sgl-project/sglang | Apache-2.0 | PR #59492 (merged `fe4a794aaf`): Muse Glimmer 1.5 hybrid SWA KV + DFlash-2 integration reference. |
| **vLLM** | https://github.com/vllm-project/vllm | Apache-2.0 | PR #75696 (open): Muse Glimmer 1.5 hybrid KV cache and model config reference. |
| **NVIDIA CUTLASS** | https://github.com/NVIDIA/cutlass | BSD-3-Clause | Reference patterns for SM86/SM89 Tensor Core INT8/FP16 GEMM tiling and `cp.async` pipelining. |
| **OpenVINO** | https://github.com/openvinotoolkit/openvino | Apache-2.0 | Local Python 3.11 runtime (`2024.0.0`) for Intel Core Ultra 9 285K CPU and Intel AI Boost NPU auxiliary inference evaluation. |

## Model Artifacts (Read-Only Reuse / Official Apache-2.0)

| Artifact | Source | License | Local Path |
|---|---|---|---|
| **Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf** | `meta-models/Muse-Glimmer-1.5-30B-GGUF` (via `lmstudio-community`) | Apache-2.0 (+ Meta Usage Policy) | `D:\AI\LLM\lmstudio-community\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (READ-ONLY) |
| **mmproj-Muse-Glimmer-1.5-30B-INT4.gguf** | `meta-models/Muse-Glimmer-1.5-30B-GGUF` (via `lmstudio-community`) | Apache-2.0 (+ Meta Usage Policy) | `D:\AI\LLM\lmstudio-community\Muse-Glimmer-1.5-30B-GGUF\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (READ-ONLY) |
| **dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf** | `meta-models/Muse-Glimmer-1.5-30B-GGUF` (1.75 GiB, official ungated) | Apache-2.0 (+ Meta Usage Policy) | `NINE-Core/models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (when fetched for Phase 3) |
