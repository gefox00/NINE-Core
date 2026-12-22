# NINE-Core 上流同期・パッチ管理手順書 (`docs/UPSTREAM_SYNC.md`)

NINE-Core は上流 `ggml-org/llama.cpp` の独立クローン (`third_party/llama.cpp`) を土台とし、独自改造はすべて **独立したパッチ群 (`patches/`)** と **ランタイム環境変数トグル** で分離管理しています。これにより、上流の最新最適化を取り込みつつ NINE-Core 固有の非対称マルチGPU・CUDA最適化を安全に追従できます。

---

## 1. 現在の固定ベースラインとパッチ一覧

- **上流リポジトリ**: `https://github.com/ggml-org/llama.cpp`
- **固定ベースコミット**: `6a72ead8115d17ffe8d37bd32d49cd1135548f96` (2026-12-20, MIT License)
- **作業ブランチ**: `third_party/llama.cpp` 内ブランチ `nine-core`
- **既マージ確認済み関連 PR**（重複適用しないこと）:
  - PR #26841: Meta Muse Glimmer アーキテクチャ対応
  - PR #27342: DFlash-2 投機デコード (`--spec-type draft-dflash`)
  - PR #35153 (`b4db4eb`): Muse Glimmer 1.5 マルチモーダル / Vision 対応
  - PR #35195: BF16 mtmd 修正

### NINE-Core 独自パッチ (`patches/`)

| パッチファイル | 役割 | ランタイム制御 | 上流統合時の対応 |
|---|---|---|---|
| `patches/pr35154-hybrid-swa-kv.patch` | `--cache-type-k-swa` / `--cache-type-v-swa`（Global層とLocal SWA層の独立KV量子化） | CLI 引数指定時のみ有効 | 上流 PR #35154 マージ後は適用不要（ドロップ） |
| `patches/0002-nine-core-mirror-lm-head-dflash-tensor.patch` | `-sm tensor` 並列実行時の `output.weight` ミラーリングによる DFlash-2 互換性解消（Issue #27833 対策） | `NINE_CORE_MIRROR_LM_HEAD=1` | 上流がメタバックエンド経由のLM Head共有に対応した時点でドロップ |
| `patches/0003-nine-core-q4g256-cuda-hooks.patch` + `kernels/quantization/nine_q4g256.{cuh,cu}` | 均一サブブロック Q4_K モデルの可逆 SoA `Q4_G256` 再配置と SM86/SM89 専用 MMVQ / Fused Gate+Up+SwiGLU カーネル（`M=1..16`） | `NINE_CORE_G256=1`（既定 OFF、A/B 比較可能） | 独自拡張のため維持・差分リベース |
| `patches/0005-pr35283-muse-token-parser.patch` | 上流 `5e6424e` (PR #35283, `common/chat.cpp` + `common/parsers/`): Muse Glimmer/Spark 統合トークン認識パーサ（`to=commentary`, `thinking_start_tag`/`thinking_end_tags`, `tool_choice=required` 時の単一 analysis 制限） | 常時有効 | 上流 `5e6424e` 以降にベース更新時はドロップ |

### 検証済み不採用パッチ
- **上流 `58b4833` (PR #35371: `src/models/dflash2.cpp` の冗長 `ggml_cont` / `ggml_repeat` 削減)**: デュアルGPU（SM89 RTX 4070 Ti SUPER + SM86 RTX 3060, `tensor 65:35`, `ctx=32768`, 受理率完全一致）で A/B 実測した結果、全 6 条件で速度退行を確認（`n=8`: code `-0.62%`, ja_prose `-0.10%`, json `-1.39%` / `n=15`: code `-1.68%`, ja_prose `-1.40%`, json `-3.11%`）したため **切り戻し済み（不採用）**。
- **上流 `2cd6e67` (PR #35431: dp4a MMQ mma data layout)**: 差分確認で `Q4_K` 非対象のため見送り。
- **上流 `223a76a` (PR #35314: small-K `mul_mat`)**: `K <= 8` の NemoChonk 向けのため見送り。

---

## 2. 上流更新手順

1. **最新上流の取得（クリーン検証用）**:
   ```powershell
   cd NINE-Core\third_party\llama.cpp
   git fetch origin master
   git checkout -b nine-core-next origin/master
   ```

2. **既マージ PR の確認**:
   ```powershell
   git log --grep="cache-type-k-swa" -n 5
   ```
   PR #35154 が上流に取り込まれていれば `pr35154-hybrid-swa-kv.patch` をスキップする。

3. **NINE-Core パッチの順次適用**:
   ```powershell
   git apply --check ..\..\patches\pr35154-hybrid-swa-kv.patch
   git apply ..\..\patches\pr35154-hybrid-swa-kv.patch

   git apply --check ..\..\patches\0002-nine-core-mirror-lm-head-dflash-tensor.patch
   git apply ..\..\patches\0002-nine-core-mirror-lm-head-dflash-tensor.patch

   Copy-Item ..\..\kernels\quantization\nine_q4g256.* ggml\src\ggml-cuda\ -Force
   git apply --check ..\..\patches\0003-nine-core-q4g256-cuda-hooks.patch
   git apply ..\..\patches\0003-nine-core-q4g256-cuda-hooks.patch
   ```

4. **ビルド・回帰検証（必須）**:
   - `scripts\build_patched.bat` で `sm_86;sm_89` 向け `/O2 /Ob2 /DNDEBUG` ビルドを実行する。
   - **重要**: Windows + CMake 4.x + Ninja + MSVC では `CMAKE_C_FLAGS_RELEASE` / `CMAKE_CXX_FLAGS_RELEASE` を明示しないと `/Od` + assert 有効ビルドになるため、必ず `scripts\build_patched.bat` を使うこと。
   - CUDA 13.5 の `cicc` は並列度が高すぎると `0xC0000374` で稀に異常終了するため、`-j 8` を維持すること。
   - ビルド後、必ず `benchmarks\run_benchmark.py`（回帰比較）および `benchmarks\verify_quality.py`（品質一致検証）を実行する。

5. **パッチの再エクスポート**:
   競合を手動解消した場合は、以下でパッチを更新する。
   ```powershell
   git diff -- src/llama-model.cpp > ..\..\patches\0002-nine-core-mirror-lm-head-dflash-tensor.patch
   git diff -- ggml/src/ggml-cuda/ > ..\..\patches\0003-nine-core-q4g256-cuda-hooks.patch
   ```
