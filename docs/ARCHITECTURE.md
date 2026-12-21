# NINE-Core アーキテクチャ設計書 (`docs/ARCHITECTURE.md`)

## 1. 全体アーキテクチャ

NINE-Core は「**ホットパスは 100% ネイティブ C++20/CUDA（Python 非介在）、制御・観測・自動最適化を疎結合なローカルオーケストレータで担う**」2 層設計を採用しています。

```
[Client / Web UI (127.0.0.1:9191)]
        │  OpenAI API (/v1/*) + Management API (/nine/*) + /ui
        ▼
[NINE-Core Control Plane: src/server/nine_server.py]
  ├─ P-Core Affinity Enforcer (Core Ultra 9 285K mask 0xc03c03)
  ├─ Architecture & Context Guard (Dense->Tensor 65:35 / MoE->Layer 60:40 / >=256K->Layer)
  ├─ Rolling DFlash-2 Acceptance Watchdog
  └─ Auto-Tuner & Telemetry Collector (nvidia-smi + SQLite)
        │  Loopback IPC (127.0.0.1:9192)
        ▼
[NINE-Core Native C++20/CUDA Inference Engine: build-patched/bin/llama-server.exe]
  ├─ Patch 1 (PR #35154): Hybrid SWA KV Cache (--cache-type-k-swa / -v-swa)
  ├─ Patch 2 (NINE_CORE_MIRROR_LM_HEAD=1): Tensor Split + DFlash-2 統合 (Issue #27833 解消)
  ├─ Patch 3 (NINE_CORE_G256=1): SM86/SM89 独自 SoA Q4_G256 & Fused SwiGLU CUDA カーネル
  ├─ Upstream BF16 Pinned-Host AllReduce (ggml_cuda_ar_kernel<float, __nv_bfloat16>)
  └─ CUDA Graph Capture + Flash Attention (f16/bf16/q4_0/q4_1/q8_0)
        │
        ├─ GPU 0: RTX 4070 Ti SUPER (16GB, sm_89, 587 GB/s, 65% Tensor Shard)
        ├─ GPU 1: RTX 3060 (12GB, sm_86, 363 GB/s, 35% Tensor Shard + DFlash-2 + Mirrored LM Head)
        └─ Aux:   Intel AI Boost NPU (OpenVINO, S>=512 / B>=8 Embedding・Reranker オフロード)
```

---

## 2. ハードウェア特化設計の根拠

1. **非対称 VRAM 帯域の同時稼働 (`-sm tensor 65,35`)**:
   - RTX 4070 Ti SUPER (`587.1 GB/s`) と RTX 3060 (`362.6 GB/s`) の帯域比は **61.8 : 38.2**。
   - 従来の Layer Split (`75:25`) は単一リクエストで直列稼働するため片側 GPU が常に待機していたが、非対称 Tensor Split (`65:35`) は両 GPU の帯域を同時稼働させ、Dense モデル全般（Muse Glimmer 30B / Qwen3.8 27B / Gemma-4 31B）で **+21.5%〜+31.3%** の高速化を達成する。
   - 一方、MoE モデル（Qwen3.5-35B-A3B / Gemma-4-26B-A4B）は活性パラメータが小さく WDDM 上で Tensor Split が逆効果/ストールするため、自動的に `-sm layer 60,40` へ切り替える保護機構を組み込んだ。
2. **Issue #27833 解消による Tensor Split × DFlash-2 融合 (`NINE_CORE_MIRROR_LM_HEAD=1`)**:
   - `-sm tensor` では `output.weight` がメタバックエンドに分割されるため、DFlash-2 ドラフタが単一デバイス上の `output.weight` を共有できず失敗していた。
   - `src/llama-model.cpp` に `NINE_CORE_MIRROR_LM_HEAD=1` パッチを導入し、ヘルパー GPU1 上に `output.weight` をミラー保持することで、`Tensor 65/35` の並列速度と `DFlash-2` の投機倍率を乗算統合（実運用平均 **68.55 tok/s**・最大 **110.76 tok/s**）。
3. **Hybrid SWA KV Cache (`Q4_1` Global / `F16` SWA)**:
   - Muse Glimmer 1.5 は 52 層中 39 層が SWA-2048、13 層のみ Global Attention。
   - PR #35154 を取り込み、Global 13 層のみ `Q4_1`（FA `q4_1-q4_1` カーネル有効）、Local 39 層は固定長 `F16` を維持することで、**Perplexity 劣化わずか +0.0158**（All-Q4_1 比 6.1× 高品質）のまま **1M (1,048,576) トークンを専用 VRAM 100% 内に収容**した。
4. **独自 SoA `Q4_G256` CUDA カーネル (`nine_q4g256.cu`)**:
   - `nine-analyze --full-q4k-audit` により、Muse Glimmer 1.5 30B（全 108,802,304 ブロック）および DFlash-2（全 9,984,000 ブロック）が **100.000% 均一サブブロック Q4_K** であることを発見。
   - ロード時に 144B AoS ブロックを 128B 整列 `qs` + 8B 厳密 FP32 `float2{d_eff, m_eff}` の SoA 配置へ可逆変換し、M=1 Decode で **+3.1〜+3.8% 高速化**（`ΔPPL = +0.0040`）。
   - M≥4（DFlash-2 検証・Prefill）では上流 INT8 Tensor Core `mmq-few` が約 3× 速いため、`NINE_CORE_G256=1` は Draft OFF 専用プロファイル (`LOW_VRAM` 等) に限定して適用する合理的設計とした。
5. **非連続 P-Core アフィニティ固定 (`0xc03c03`)**:
   - Core Ultra 9 285K の P-Core は `[0, 1, 10, 11, 12, 13, 22, 23]` と非連続配置であることを `GetLogicalProcessorInformationEx` で検出。ネイティブ推論プロセスへ自動固定し、E-Core へのスレッド流出によるホスト同期ジッタを排除。
6. **Intel AI Boost NPU 補助オフロード条件**:
   - OpenVINO 実測により、`S≥512` または `B≥8` の Embedding / Reranker で NPU が 285K CPU を **+31〜+33%** 上回る一方、極小単発 (`B=1, S=128`) では CPU が有利であることを確認。ワークロード粒度に応じた使い分けを規定。
