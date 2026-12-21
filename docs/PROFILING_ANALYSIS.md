# Phase 5 実機ボトルネック解析レポート (`docs/PROFILING_ANALYSIS.md`)

**対象ハードウェア**:
- CPU: Intel Core Ultra 9 285K (8 P-Core `[0,1,10,11,12,13,22,23]`, 16 E-Core, 64 GiB DDR5-4800 / 63.3 GB/s)
- GPU 0: NVIDIA GeForce RTX 4070 Ti SUPER (16 GB, `sm_89`, 実測 Stream BW **587.1 GB/s**, FP16 93.2 TFLOPS, INT8 331.3 TOPS, Display Active / 電力上限 228W)
- GPU 1: NVIDIA GeForce RTX 3060 (12 GB, `sm_86`, 実測 Stream BW **362.6 GB/s**, FP16 28.3 TFLOPS, INT8 99.1 TOPS, PCIe Gen4 x4 / 電力上限 127.5W)
- インターコネクト: Windows WDDM（P2P 不可、Pinned Host 経由 32 KB 転送 55.5 µs / 103.1 µs、Bulk 5.9 GB/s）

**測定ツール**: NVIDIA Nsight Systems 2026.5.2 (`nsys profile --trace=cuda,nvtx --cuda-graph-trace=node`)
**対象モデル**: `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`（14.60 GiB, 52層, 6656 hidden, 19968 FFN）

---

## 1. Nsight Systems カーネル時間内訳（Decode `tg64`, CUDA Graph 有効）

### A. 従来基準: Layer Split 75/25（直列実行・Draft OFF, 28.54 tok/s）

| カーネル分類 | GPU 占有率 | 呼出回数 | 中央値 / 呼出 | 物理的意味 |
|---|---:|---:|---:|---|
| `mul_mat_vec_q`（Fused Gate+Up+SwiGLU） | **48.7%** | 3,380 | 236.7 µs | FFN Gate+Up 読み出し（全体の約半分） |
| `mul_mat_vec_q`（Unfused: Q/K/V/O/Down/LM） | **46.3%** | 20,345 | 24.9 µs | 残り全線形射影（Down + Attn + LM Head） |
| **計: Q4_K 線形射影 (`mul_mat_vec_q`)** | **95.0%** | **23,725** | — | **純粋な VRAM メモリ帯域律速** |
| `rms_norm_f32` / `rms_norm_mul_rope` | 2.9% | 20,280 | 1.7–3.3 µs | 正規化・RoPE 融合済み |
| `flash_attn_ext_*` / `combine` | 0.9% | 6,760 | 3.6–8.3 µs | GQA 16:1 + SWA 2048 のため極めて軽量 |
| `quantize_q8_1` / `k_set_rows` / その他 | 1.2% | 17,000+ | 1.0–1.2 µs | 活性化量子化・KV 書込 |

**ボトルネック結論 (Layer Split)**:
- GPU 実行時間の **95.0%** が Q4_K 重み読み出し (`mul_mat_vec_q`) に費やされており、単一リクエストでは GPU0 と GPU1 が**直列稼働**するため、片側 GPU が常に遊休する。
- さらに GPU0 比率を 80% 超（85/15〜90/10）へ増やすと、Display Active な WDDM 制約と 228W 電力上限により逆に `24.3〜25.7 tok/s` へ低下する（実測確認済み）。

---

### B. NINE-Core 最適化: Asymmetric Tensor Split 65/35（2-GPU 並列実行・Draft OFF, 36.34〜37.47 tok/s）

| カーネル分類 | 合算 GPU 時間比 | 呼出回数 (2 GPU 計) | 中央値 / 平均 | 変化・ボトルネック分析 |
|---|---:|---:|---:|---|
| `mul_mat_vec_q`（Fused Gate+Up+SwiGLU） | **37.4%** | 6,760 | **154.3 µs** | 2 GPU 並列分割により層あたり **-34.8% 短縮** |
| `mul_mat_vec_q`（Unfused 射影群） | **33.4%** | 32,565 | 22.4 µs | 65/35 帯域比で GPU0/GPU1 の所要時間を均衡化 |
| **`ggml_cuda_ar_kernel<float, __nv_bfloat16>`** | **23.1%** | 13,520 | **22.4 µs (平均 51.2 µs)** | 104回/tok の Pinned-Host 経由 BF16 AllReduce（うち約 29 µs は GPU0/GPU1 間の負荷スキュー待機） |
| `quantize_q8_1` / `rms_norm` / `flash_attn` / その他 | **6.1%** | — | 1.0–8.2 µs | 微小 |

**Nsight で判明した重要な事実**:
1. 上流 `allreduce.cu` は 6656 次元（26.6 KB）の AllReduce に対して既に **`__nv_bfloat16` ワイヤ圧縮（13.3 KB）**＋Pinned Host Memory チャンクスピン方式を自動適用していた（これが `GGML_CUDA_AR_BF16_THRESHOLD=8192` の追加効果が 0% だった理由）。
2. GPU0（587.1 GB/s）と GPU1（362.6 GB/s）の実効帯域比は **61.8 : 38.2** であり、`65:35` 分割（GPU0 ~9.5 GiB / GPU1 ~5.1 GiB）が WDDM 余裕（GPU0 空き 4.3 GiB）と両 GPU 同期スキューの最小点となる。

---

## 2. 物理上限（Roofline）推定と到達率

`Muse-Glimmer-1.5-30B-INT4-Q4_K`（実効読み込み重み約 14.6 GiB / step）の物理限界:

1. **理想ゼロ通信・合算帯域上限（Draft OFF, M=1）**:
   - 合計実測 VRAM 帯域 = `587.1 + 362.6 = 949.7 GB/s`
   - 理論下限時間 = `14.6 GiB / 949.7 GB/s = 15.37 ms/tok`（**65.1 tok/s**）
2. **実機 WDDM 非P2P PCIe Gen4 x4 通信込み物理上限（Draft OFF, M=1）**:
   - 並列重み読出（実効効率 88%）: `~16.4 ms`
   - 104 回 AllReduce（実測下限 ~40–51 µs/回）: `~4.2–5.3 ms`
   - Norm / Attention / Graph オーバーヘッド: `~1.3 ms`
   - 合計下限: **`21.9–23.0 ms/tok`（上限 43.5–45.7 tok/s）**
   - **NINE-Core 実測到達値**: **37.47 tok/s**（`Q4_G256` ON、実測物理上限の **~82% 到達**）
3. **投機デコード（DFlash-2）統合時の突破**:
   - 単一ステップ帯域壁を超えるため、Patch 2 (`NINE_CORE_MIRROR_LM_HEAD=1`) で **Tensor Split 65/35 + DFlash-2 (CUDA1)** を統合。
   - 1 回の検証バッチ（`M=9` または `M=16`）を Tensor Core `mmq-few` で処理し、2.5〜6.1 トークンを一括確定させることで、**実運用平均 68.55 tok/s（中央値 62.71 tok/s・Python 最大 110.76 tok/s）** を達成（挑戦目標 60 tok/s 突破）。

---

## 3. カスタムカーネル（Phase 6）のクロスオーバー解析

独自 SM86/SM89 SoA `Q4_G256` カーネル (`nine_q4g256.cu`) の実機 A/B 結果:

- **M = 1（通常 Decode / Draft OFF）**:
  - Layer 75/25: `28.54 → 29.61 tok/s`（**+3.75%**）
  - Tensor 65/35: `36.34 → 37.47 tok/s`（**+3.11%**）
  - Perplexity 差分: `5.2727 → 5.2767`（`+0.0040`, 可逆精度確認）
- **M = 9〜16（DFlash-2 検証）および Prefill（M ≥ 32）**:
  - 上流 `mmq-few` / `mmq` は **INT8 Tensor Core (`mma.sync`, 331 TOPS / 99 TOPS)** を使用するのに対し、`__dp4a` ベースのスカラーワープ実装である `k_nine_fused_swiglu_q4g256_soa<16>` はレジスタ圧迫により約 3× 低速（`68.5 → 18.8 tok/s`）。
  - したがって NINE-Core では **DFlash-2 有効時・通常プロファイルでは `NINE_CORE_G256=0`（上流 Tensor Core 優先）を既定とし、Draft OFF かつ M=1 特化時のみ `NINE_CORE_G256=1` を有効化する** 合理的ポリシーを採用した。
