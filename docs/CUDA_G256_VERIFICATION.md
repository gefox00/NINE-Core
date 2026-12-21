# NINE-Core CUDA `Q4_G256` & 非対称 Multi-GPU 検証レポート (`docs/CUDA_G256_VERIFICATION.md`)

> 本書は §4「CUDA と非対称 GPU の検証」に基づき、マイクロベンチと本番 `ggml-cuda` 経路の差分、`Q4_G256` 再配置後の全読み出し経路の追跡・修正、SM89/SM86 数値検証結果、および入出力比率別の総時間損益分岐（切替・再パック・KV 再構築コスト込み）を整理した根拠資料です。

---

## 1. マイクロベンチ (`q4_g256_bench.cu`) と本番カーネル (`nine_q4g256.cu` + `ggml-cuda`) の差分一覧

| 項目 | マイクロベンチ (`kernels/quantization/q4_g256_bench.cu`) | 本番経路 (`kernels/quantization/nine_q4g256.cu` + `patches/0003`) |
|---|---|---|
| 比較ベースライン (`Q4_K`) | 独自スカラー dp4a カーネル (`k_mmvq_q4k_baseline`) のみ | llama.cpp 上流 `mmvq.cu`（`M=1..3`）および Tensor Core `mmq-few.cuh` / `mmq.cu`（`M>=4`）。**重要**: DFlash-2 検証 (`M=9..16`) では上流 Tensor Core `mmq-few` がスカラー `Q4_G256` より約 3 倍高速なため、`dflash_g256_conflict_guard` により同時使用を抑止している |
| 出力データ型 | `FP32` のみ | `FP32` および `BF16` (`DST_BF16` テンプレート分岐) |
| ストライド対応 | 密接連続 (`stride_col_y = K/32`, `stride_col_dst = N`) | 任意 `stride_col_y`, `stride_col_dst` 対応 |
| バッチサイズ `M` | `M = 1, 2, 4, 8, 16` | `M = 1..16` を `nine_g256_launch_mmvq` / `nine_g256_launch_fused_swiglu` でディスパッチ、`M > 16`（Prefill 等）は `mm.cu` から `nine_g256_dequant_{f32,f16,bf16}` → `cuBLAS` GEMM へ安全にフォールバック |
| `SwiGLU` 活性化 | `g / (1.0f + expf(-g))`（今回 `__expf` → `expf` へ統一） | 同左 (`g / (1.0f + expf(-g))`) |
| メモリ配置 | `W_qs` と `W_dm` を別 `cudaMalloc` バッファに配置 | 既存 `Q4_K` 確保領域内へインプレース SoA 配置（`[0..n_blocks*128)` に `qs`、`[n_blocks*128..+n_blocks*8)` に `float2 dm`、`136 B / 256 weights`, `-5.56%` 有効帯域削減） |
| 実行時フラグ切替 | 対象外 | **`nine_g256_enabled()` はプロセス起動時に一度だけ固定**。再配置済みテンソルのメモリレイアウトが変わるため、モデル再ロードを伴わない実行時フラグ切替は禁止（`engine_config.py` の `effective_config_fingerprint` に `use_g256` を含め、変更時は必ずクリーン再ロードを実施） |

---

## 2. `Q4_G256` 再配置後の通常 `Q4_K` 読み出し経路の追跡と修正 (`patches/0003`)

再配置済みデバイスアドレスを通常の 144B `block_q4_K` として誤読する潜在経路を `ggml-cuda` 全体で追跡し、以下の 6 経路を閉鎖しました：

1. **`fusion.cu` — `ggml_cuda_should_fuse_mul_mat_vec_q`（バイアス/残差/共有エキスパート融合）**:
   - **修正前**: `mul_mat + add` (`fusion.cu:2513`), `gate+bias+up+bias+glu` (`fusion.cu:2359`), `shared_expert` (`fusion.cu:2046`) で `nine_g256` チェックがなく、`x_bias != nullptr` 等により `mmvq.cu` 内で `nine_g256` 分岐をスキップして通常 `Q4_K` MMVQ にフォールスルーする危険があった。
   - **修正後**: `ggml_cuda_should_fuse_mul_mat_vec_q` 先頭で `nine_g256_contains_ptr(src0->data)` なら `false` を返却し、shared-expert 融合でも `shared_up`/`shared_gate` を確認。
2. **`fusion.cu` — `gate + up + GLU` 融合 (`fusion.cu:2415`)**:
   - **修正前**: `if (nine_g256_swiglu_ok || ggml_cuda_should_fuse_mul_mat_vec_q(up))` のため、`glu_op != SWIGLU` や片側のみ再配置済みの場合に通常 `Q4_K` 融合へ落ちる危険があった。
   - **修正後**: `any_g256 = nine_g256_contains_ptr(src0->data) || nine_g256_contains_ptr(gate->src[0]->data)` を導入し、`nine_g256_swiglu_ok || (!any_g256 && ggml_cuda_should_fuse_mul_mat_vec_q(up))` に限定、さらに `ggml_is_contiguous` を必須化。
3. **`mmvq.cu` — `mul_mat_vec_q_switch_type` 直前の実行時不変条件**:
   - `ggml_cuda_mul_mat_vec_q` および分割バッファ経路 `ggml_cuda_op_mul_mat_vec_q` で `GGML_ASSERT(!nine_g256_contains_ptr(...))` を追加し、万一のフォールスルーをサイレント破損ではなく即時検出。
4. **`mm.cu` — 非連続 `cublas` / `src1` / `mul_mat_id`**:
   - `ggml_cuda_mul_mat` で `nine_g256_contains_ptr(src0->data)` かつ `nine_g256_has(src0->data) && ggml_is_contiguous(src0)` を検証。
   - 非連続 `convert_nc(src0)`・`src1` 変換・`ggml_cuda_mul_mat_id` に `GGML_ASSERT(!nine_g256_contains_ptr(...))` を追加。
5. **`ggml-cuda.cu` — `get_tensor*` / `cpy_tensor*` / `memset_tensor` / `clear`**:
   - D2H 読み戻し (`get_tensor`, `get_tensor_2d`, `get_tensor_n`) および D2D コピー元 (`cpy_tensor`, `cpy_tensor_n`) に対し `GGML_ASSERT(!nine_g256_contains_ptr(...))` を追加。
   - 上書き系 (`memset_tensor`, `clear`, `cpy_tensor` 先, `try_upload_q4k*` 失敗時) で `nine_g256_unregister_range` を呼び、再利用アドレスの古い登録残存を防止。
6. **アドレス範囲照合 (`nine_g256_contains_ptr`)**:
   - ベースポインタ完全一致 (`nine_g256_has`) に加え、View テンソルによる中間オフセット参照 (`[base, base + total_bytes)`) も検出可能に拡張。

---

## 3. SM89 / SM86 数値検証・NaN 注入負例・非一様ブロック拒否の結果

検証コマンド（稼働中サーバーと共存可能な小 VRAM 検証）:
```powershell
.\build\bin\nine-kernel-bench.exe --verify-only
.\build\bin\nine-kernel-bench.exe --test-nan-injection
```

- **対象 GPU**: GPU0 `NVIDIA GeForce RTX 4070 Ti SUPER (sm_89)` および GPU1 `NVIDIA GeForce RTX 3060 (sm_86)` の両方で実行。
- **検証項目**:
  - `M = 1, 2, 4, 8, 16`、端数/奇数 `N` (`1, 3, 13, 255, 257`)、ゼロ入力、極値スケール、実 Glimmer 1.5 FFN 全形 (`19968x6656`, `6656x19968`)、65/35 シャード形（奇数 `N=12979`, `N=6989`, `K=12800`, `K=7168`）、複数 seed (`42, 1337, 99991, 101..106`)。
  - 独立 FP64 CPU 参照に対する `Q4_K` MMVQ / `SoA Q4_G256` MMVQ / `Fused Gate+Up+SwiGLU` / `Q4_G256 Dequant` の全要素 `std::isfinite` 確認と厳格閾値 `max_abs < 1e-3`（標準スケール; 閾値緩和なし）。
  - **非一様 `Q4_K` 拒否**: 先頭 (`0`)・中央 (`64`)・末尾 (`127`) ブロックに非一様サブブロックスケールを配置した 3 ケース全てで変換拒否＋元 `Q4_K` バイト列のビット完全保持を確認。
  - **未対応形状フォールバックガード**: `M=0, 17, 32`, `N=0`, `Kb=0` で拒否確認。
  - **NaN / Inf 注入負例テスト**: 修正前の `std::max(max_err_g, eg)` は `NaN` 入力で `0.0` を返し誤 PASS するバグがあった。`std::isfinite` 明示チェック導入後、`--test-nan-injection` が NaN (`@(0,1)`) と Inf (`@(1,0)`) の両方を検出し終了コード `2` で確実に失敗することを確認。

---

## 4. 入力・出力比率別の総時間比較と切替損益分岐モデル

`Q4_G256` やプロファイル切替（例: `Layer 75:25` 対 `Tensor 65:35 + DFlash-2`）は **単一ターンのトークン速度だけでなく、切替時間・重み再ロード/再パック時間・KV キャッシュ再構築時間まで含めた総時間** で損益分岐を判断する必要があります。

- **既知実測速度（同一 Muse-Glimmer-1.5-30B-INT4-Q4_K での参考値、詳細は `docs/BENCHMARK_REPORT.md` 参照）**:
  - `Layer 75:25 + DFlash OFF` (`PP ≈ 1,767 tok/s`, `TG ≈ 27.7 tok/s`)
  - `Tensor 65:35 + DFlash OFF` (`PP ≈ 980 tok/s`, `TG ≈ 36.3 tok/s`)
  - `Tensor 65:35 + DFlash-2 n=8 + MIRROR_LM_HEAD=1` (`PP ≈ 980 tok/s`, `TG ≈ 62.7 median tok/s`, コード系はさらに高採用率)
  - 切替コスト（エンジン再起動 + GGUF 再ロード + 必要時 G256 再パック + 既存コンテキストの KV 再構築）:
    $$T_{\text{switch}} \approx T_{\text{restart+load}}\ (\sim 8\text{–}18\text{ s}) + \frac{N_{\text{kv\_rebuild}}}{PP_{\text{new}}}$$
- **1 ターン当たりの計算時間（切替なし定常状態）**:
  - 長入力・短出力（例: `In = 16,384 tok, Out = 64 tok`）:
    - `Layer 75:25 (DFlash OFF)`: `16384/1767 + 64/27.7 = 9.27s + 2.31s = 11.58s`
    - `Tensor 65:35 (DFlash n=8)`: `16384/980 + 64/62.7 = 16.72s + 1.02s = 17.74s` -> **Layer 75:25 が 1.53x 高速**（入力支配）。
  - 均衡点（`Layer 75:25 DFlash OFF` vs `Tensor 65:35 DFlash n=8`、`Out / In` 比）:
    - `In/1767 + Out/27.7 = In/980 + Out/62.7` => `Out / In ≈ 0.0226`（入力 4,096 tok なら出力 **~93 tok 以上** で Tensor+DFlash が逆転; 入力 16,384 tok なら出力 **~370 tok 以上** で逆転）。
  - **動的切替を挟む場合の損益分岐**:
    - 切替コスト `T_switch = 12s` + KV 再構築 `4096/980 = 4.2s` = 計 `16.2s` を回収するには、出力だけで `16.2 / (1/27.7 - 1/62.7) ≈ 804 tok` 以上の追加生成（複数ターン継続）が必要。
    - したがって **単発リクエストごとの自動プロファイル切替は原則赤字** であり、`nine_server.py` の `auto_switch_enabled = False`（既定無効）は物理的にも妥当。効果が小さい場合は現状維持を選択する設計を維持する。

---

## 5. 実機排他 GPU 計測が必要な未実施項目（Nsight & 同一 `tensor 65/35` G256 一因子比較）

現在、`127.0.0.1:9191` の稼働中サーバー（`llama-server.exe` PID `33036`）が GPU0 `13,072 MiB`・GPU1 `9,441 MiB` を専有しているため、以下のフルモデル排他 GPU 測定は **未実施** とし、`scripts/run_exclusive_gpu_verification.ps1` に一括実行手順として切り出しています：

1. 同一 `tensor 65/35`（Draft OFF, 同一 GGUF・同一 Hybrid KV）で `NINE_CORE_G256=0` 対 `NINE_CORE_G256=1` だけを一因子変更した Prefill / Decode 分離ベンチ（5 回交互試行）。
2. `nsys profile` による GPU0 (SM89) / GPU1 (SM86) 別の演算・待機・PCIe 転送方向・実転送量・同期時間の取得（プロファイラ有効時速度は本番速度と分離記録）。
3. `patches/0003` 更新後の `build-patched\bin\llama-server.exe` 再ビルド（稼働中 PID `33036` のファイルロック解除後に実施）。
