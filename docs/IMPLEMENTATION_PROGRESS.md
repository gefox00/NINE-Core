# Implementation Progress — Project NINE-Core Hardening & Reliability Upgrade

This log records reproduction conditions, verified hypotheses, rejected hypotheses, changes, verification commands, exact results, and remaining items sequentially.

---

## Phase 0 — Repository Audit & Baseline [DONE]

- **Date**: 2026-12-21
- **NINE-Core HEAD**: `35c88adcbb18358bf3a00ef0372a856b3d904f7c` (`main...origin/main`, clean working tree)
- **Upstream `third_party/llama.cpp` SHA**: `6a72ead8115d17ffe8d37bd32d49cd1135548f96` (branch `nine-core`, 3 managed patches applied cleanly)
- **Managed Patches (`patches/`)**:
  1. `patches/pr35154-hybrid-swa-kv.patch` (63,692 bytes)
  2. `patches/0002-nine-core-mirror-lm-head-dflash-tensor.patch` (1,727 bytes)
  3. `patches/0003-nine-core-q4g256-cuda-hooks.patch` (10,536 bytes)
- **Existing Hardware & Live Server State (Protected — NOT stopped)**:
  - GPU 0: `NVIDIA GeForce RTX 4070 Ti SUPER` (`00000000:02:00.0`, `16,376 MiB` total, `13,072 MiB` used, PCIe Gen4 x16)
  - GPU 1: `NVIDIA GeForce RTX 3060` (`00000000:84:00.0`, `12,288 MiB` total, `9,441 MiB` used, PCIe Gen1 x4 idle / Gen4 x4 load)
  - Live `NINE-Core` server (`127.0.0.1:9191`, child `llama-server.exe` PID `33036`, `LONG_CONTEXT`, `ctx=131072`) is actively running -> strictly protected per Section 0 rules (never killed or disturbed).
- **Baseline Test Result** (`.\scripts\run_tests.ps1`): **9 / 9 PASS** (`0.297s`).

### Audit Hypotheses Verified Against HEAD `35c88adc`

1. **Section 1 (Engine Lifecycle & State Protection — CONFIRMED)**:
   - `NineCoreEngineManager.load()` calls `self.unload()` BEFORE validating `req`, resolving `profile_name`, checking file existence, or type-checking arguments.
   - `model_path = str(req.get("model", DEFAULT_MODEL))` silently clobbers an active custom model back to `DEFAULT_MODEL` on profile-only `POST /nine/load`.
   - Unknown `profile` silently falls back to `BALANCED` instead of returning 4xx.
   - `load()` holds `self._lock` (`RLock`) across the entire 240s startup wait, blocking `get_status()` / `get_metrics()`.
   - No in-flight inference counter/drain or 409 conflict guard; no unified management-job lock or generation counter across `load` / `load_async` / `unload` / `autotune`; no rollback on load failure.
   - `/nine/autotune` sets `autotune_running = True` inside the spawned thread (TOCTOU race) and calls `mgr.unload()` without restoring the previous engine state on completion/error/timeout.
2. **Section 2 (SSE Proxy & Metrics Separation — CONFIRMED)**:
   - `_proxy_to_engine` uses `resp.read(4096)` (blocks buffering up to 4096 bytes on chunked/short SSE streams instead of forwarding the first event immediately).
   - `chunk.decode("utf-8", errors="ignore").splitlines()` corrupts split multi-byte UTF-8 and loses `timings` JSON split across TCP/chunk boundaries.
   - `t_first` records first raw byte (including `role`-only chunks or SSE comments) rather than separating first-byte / first-SSE / first-reasoning / first-non-empty-content / first-tool-delta / completion; missing `timings` fields become `0.0`.
   - `NINE-Agent/crates/nine-core-client/src/lib.rs:320` confirmed to call `String::from_utf8_lossy(&bytes)` per chunk before line assembly (to be reported in separate `NINE-Agent` instruction block; `NINE-Agent` left untouched).
3. **Section 3 (AutoTuner Production Parity — CONFIRMED)**:
   - `src/autotune/autotuner.py` duplicates launch-arg construction instead of sharing configuration resolution with `nine_server.py`; `coarse_candidates` never sets `draft_n_max` (defaults 0), hardcodes `NINE_CORE_G256=0`, evaluates only `prompt_lengths=[1024], decode_tokens=128`, drops parent fields in `local_cands`, and scores only single-metric synthetic latency without checking task validity/failures/GPU1 headroom.
4. **Section 4 (CUDA Q4_G256 & Patch Verification — CONFIRMED + NEW BUGS FOUND)**:
   - `kernels/quantization/q4_g256_bench.cu` verifies ONLY `M=4, N=256, K=6656` on GPU0, never verifies `k_fused_swiglu_q4g256_soa`, and uses `std::max(max_err_g, eg)` WITHOUT `std::isfinite` (silently passing `NaN` because `std::max(0.0, NaN) == 0.0`!).
   - `patches/0003-nine-core-q4g256-cuda-hooks.patch` has silent fall-through bugs where repacked `Q4_G256` buffers can be read as standard `Q4_K` if `mmvq.cu` or `fusion.cu` hits an unsupported fusion/batch/stride/bias condition or if `ggml_backend_cuda_buffer_get_tensor` / non-contiguous `cublas` runs on a repacked tensor!
5. **Section 5 (Quality & Benchmark Evidence — CONFIRMED)**:
   - `docs/BENCHMARK_REPORT.md` & `README.md` present the `1M (1,048,576)` context row (which only fed `6,966` tokens!) alongside `8,192`-token `c=512` PPL as evidence of 1M operation.
   - `benchmarks/verify_quality.py` checks C++/OpenSCAD/PowerShell via trivial keyword matching (passes invalid code containing keywords), runs `exec()` directly on host for Python, and only checks JSON array shape for Agentic.
   - `benchmarks/bench_chat_realworld.py` aggregates 5 heterogeneous prompts into a single median/avg with 1 run each, labels GPU-only power without clarifying scope, and omits total generated tokens / total time.
   - `src/backends/openvino/npu_aux_bench.py` benchmarks a synthetic 4-layer random-weight IR, not a trained embedding/reranker model connected to live serving.

---

## Phase 1 & 2 — §1 推論中のモデルと状態保護 & §2 非バッファSSE転送と計測分離 (完了)

### 変更ファイル
- `src/core/__init__.py` (新規)
- `src/core/engine_config.py` (新規): `nine_server.py` と `autotuner.py` が共有する純粋な設定解決 (`resolve_engine_config`)、事前検証 (`ConfigValidationError`)、ガード調整の明示 (`adjustments`)、起動コマンド/環境変数生成 (`build_engine_launch_spec`)、実効フィンガープリント (`effective_config_fingerprint`) を実装。
- `src/server/sse_proxy.py` (新規): `iter_unbuffered_http_chunks`（チャンク単位 `fp.read1` / `resp.read1` による非バッファ転送）と `IncrementalSSEMetricsParser`（上限付きバイトバッファ・行完成後UTF-8復号・複数`data:`行・CRLF/LF・コメント・`[DONE]`・欠損`timings`の`None`保持・単調時計マイルストーン分離）を実装。
- `src/server/nine_server.py` (改修):
  - `load` / `load_async` / `unload` / `start_autotune` を単一の `_reserve_mgmt_job` + `_job_gen` 世代管理と `_inflight_cv` ドレインバリアで統合。
  - `_state_lock` を起動待機・ドレイン待機・ネットワーク I/O で保持しない設計へ刷新。
  - 異常要求（未知プロファイル、型不正、明示存在しない model/draft_model/mmproj、`ubatch > batch` 等）を現行エンジン停止ゼロ（`stop_count == 0`）で HTTP 4xx 拒否。
  - モデル稼働中の profile のみ POST で現在モデルを維持（`model_source == "preserved_active"`）。同一実効設定は再起動なし（`restarted == False`, `kv_cache_invalidated == False`）。
  - ロード失敗時の旧設定自動ロールバック（VRAM二重ロードなし、`rollback` 結果と復旧手順を返却）。
  - `/nine/autotune` 終了・失敗・タイムアウト時に開始前の稼働/停止状態を復元、Windows プロセスツリー終了 (`taskkill /F /T`) で子プロセス残留を防止、`apply_winner` は既定 OFF。
- `tests/test_lifecycle_and_sse.py` (新規)
- `tests/fixtures/sse_interop_stream.bin` & `tests/fixtures/sse_interop_stream.expected.json` (新規: NINE-Agent 相互運用テスト共有 fixture)

### 検証コマンドと結果
- `python tests/test_nine_core.py` -> **9/9 PASS (0.310s)**
- `python tests/test_lifecycle_and_sse.py` -> **11/11 PASS (11.294s)**
  - `http.client.HTTPResponse.read(4096)` が短いチャンク SSE で `>= 0.75s` ブロックする事象を再現確認した上で、NINE-Core 非バッファプロキシがチャンク/非チャンク両方で 1 件目のイベントを `< 0.45s`（上流の 2 件目送信前）にクライアントへ即時転送することを検証。
  - `sse_interop_stream.bin`（日本語・4バイト絵文字・`role`のみdelta・reasoning・複数行`data:`・分割`tool_calls`・壊れたJSON・`timings`・`[DONE]`）を全バイト境界（1バイト刻み・3バイト刻み・全2分割点）で検証し、本文ビット完全一致・メトリクス1回計上・`role`のみdeltaの可視TTFT除外・欠測`timings`の`None`保持・クライアント途中切断後の上流クローズと `_inflight_requests == 0` 解放を確認。

### 残件
- 実機稼働中サーバー（PID `33036`）への無停止影響回避のため、本番ポート `9191` の実機切り替え試験は本作業後にユーザーが再起動して確認。

---

## Phase 3 — §3 本番設定一致 Auto-Tuner 刷新 & SQLite 移行 (完了)

### 変更ファイル
- `src/autotune/autotuner.py` (全面改修):
  - `src/core/engine_config.py` を共有し、`nine_server.py` と 100% 同一の起動引数・環境変数（`NINE_CORE_G256`, `NINE_CORE_MIRROR_LM_HEAD` を明示設定して親環境継承漏れを遮断）・フィンガープリントを生成。
  - `--mode full`（`layer 75,25`・`tensor 65,35` 基準の Draft OFF + `G256` ON/OFF、DFlash `n=8/15`・`CUDA1`・`MIRROR_LM_HEAD` ON/OFF、`dflash_g256_conflict_guard`・`moe_wddm_guard`・`unpatched_engine`・`vram_budget_exceeded` を明示記録）と `--mode legacy-split`（従来の軽量分割比探索）を分離。
  - `generate_local_refinements` で親候補の全設定（`draft_n_max`, `draft_dev`, `use_g256`, `mirror_lm_head`, KV精度等）を保持。
  - 3段階探索（`coarse` → Top-K再測定＋局所探索 `refine` → 未使用課題 `heldout`）＋ `--max-candidates`, `--time-budget-s`, `--cancel-file`, `--resume` を実装。
  - プロファイル別目的関数を実負荷整合化（失敗/欠測/DFlash実効不一致は `-inf` 除外、`LOW_VRAM` は GPU0/GPU1 両方の空き余裕を評価、実負荷未測定時は `workload_coverage_sufficient=False` / `claim_optimal=False` を明示、既定プロファイルは未変更）。
  - SQLite v1→v2 非破壊マイグレーション（`.bak-v1` バックアップ＋`ALTER TABLE ADD COLUMN`＋`schema_meta`）を実装。
- `tests/test_autotuner.py` (新規)

### 検証コマンドと結果
- `python tests/test_autotuner.py` -> **6/6 PASS (0.220s)**
  - `nine_server.py` と `autotuner.py` の起動引数・環境変数・フィンガープリント完全一致を確認。
  - 候補網羅性・ガード除外理由・局所探索の親設定保持・失敗/不一致/GPU1圧迫候補の `-inf` 除外・中断→再開で重複評価なし・v1→v2 SQLite 非破壊移行と `NineCoreEngineManager.get_autotune_history()` 後方互換を確認。

### 残件
- 実機排他 GPU 上でのフル Auto-Tune 再測定は稼働中サーバー（PID `33036`）保護のため未実施（一括検証用 PowerShell スクリプトへ組込）。

---

## Phase 4 — §4 CUDA `Q4_G256` 経路監査・数値検証拡張・パッチ再適用検証 (完了)

### 変更ファイル
- `kernels/quantization/nine_q4g256.{cuh,cu}` & `third_party/llama.cpp/ggml/src/ggml-cuda/nine_q4g256.{cuh,cu}`:
  - `nine_g256_contains_ptr`（範囲アドレス照合で View 中間オフセットも検出）および `nine_g256_unregister_ptr` 追加。
  - 再アップロード失敗時の古い登録解除、`M` / `nrows` / `k_blocks` 境界検証、`k_elems % 256 == 0` アサート、`SwiGLU` の `__expf` → `expf` 精度統一。
- `third_party/llama.cpp/ggml/src/ggml-cuda/{fusion.cu,mm.cu,mmvq.cu,ggml-cuda.cu}` & `patches/0003-nine-core-q4g256-cuda-hooks.patch`:
  - `ggml_cuda_should_fuse_mul_mat_vec_q`（バイアス/残差/共有エキスパート融合）、`fusion.cu` の `gate+up+GLU` 融合、`mmvq.cu` (`ggml_cuda_mul_mat_vec_q` / `ggml_cuda_op_mul_mat_vec_q`)、`mm.cu`（非連続 cuBLAS / `src1` / `mul_mat_id`）、`ggml-cuda.cu`（`get_tensor*`, `cpy_tensor*`, `memset_tensor`, `clear`）の 6 経路を閉鎖・実行時 `GGML_ASSERT` 化。
- `patches/{pr35154-hybrid-swa-kv,0002-nine-core-mirror-lm-head-dflash-tensor,0003-nine-core-q4g256-cuda-hooks}.patch`:
  - 旧 `pr35154` パッチが複数コミット連結のため `git apply` で `src/llama-context.cpp` に競合していた問題を発見・解消し、3 本全てのパッチを上流 `6a72ead` に対するクリーン単一差分として再エクスポート。
- `kernels/quantization/q4_g256_bench.cu`:
  - 修正前 `std::max(max_err_g, eg)` が NaN を見逃し誤 PASS するバグを修正（全要素 `std::isfinite` 明示検査＋`--test-nan-injection` 負例モード追加）。
  - GPU0 (SM89) / GPU1 (SM86) 両方で `M=1,2,4,8,16`・端数/奇数 `N`・ゼロ・極値・実 Glimmer FFN (`19968x6656`, `6656x19968`)・65/35 シャード形（奇数 `12979`, `6989`）・複数 seed に対し、`Q4_K` / `SoA Q4_G256` / `Fused SwiGLU`（独立 FP64 参照＆非融合比較）/ `Dequant` を検証（標準閾値 `1e-3` 厳守）。
  - 非一様 `Q4_K` ブロックの先頭 (`0`)・中央 (`64`)・末尾 (`127`) 変換拒否と元バイト完全保持、未対応形状フォールバックガード検証を追加。
- `src/planner/asymmetric_planner.cpp`: JSON 出力に `model_status: "physics_estimate_verify_empirically"` を明示。
- `docs/CUDA_G256_VERIFICATION.md` (新規): マイクロベンチ対本番差分・閉鎖経路一覧・入出力比率別の切替損益分岐モデルを文書化。

### 検証コマンドと結果
- `.\scripts\build_native.bat` -> `nine-kernel-bench.exe`, `nine-plan.exe` ビルド成功（0 errors）。
- `.\build\bin\nine-kernel-bench.exe --verify-only` -> **GPU0 (SM89) 13/13 + GPU1 (SM86) 13/13 + 非一様拒否 3/3 + 形状ガード PASS (`VERIFY_EXIT=0`)**。
  - `Deq abs = 0.00e+00`, `G256 max_abs <= 2.74e-05` (標準スケール), `SwiGLU max_abs <= 5.72e-04` (`< 1e-3`)。
- `.\build\bin\nine-kernel-bench.exe --test-nan-injection` -> **NaN / Inf の両方を検出し終了コード `2` で正常に FAIL (`NAN_TEST_EXIT=2`)**。
- 隔離 worktree (`6a72ead`) での `git apply --check && git apply` -> **3 本全パッチクリーン適用 (`ALL_3_PATCHES_STRICT_OK=1`)**。
- 隔離一時ディレクトリでの `nvcc -c`（`sm_86;sm_89`, CUDA 13.5, `build-patched` 同一フラグ） -> **`nine_q4g256.cu`, `fusion.cu`, `mm.cu`, `mmvq.cu`, `ggml-cuda.cu` 全 5 翻訳単位コンパイル成功 (`ALL_5_GGML_CUDA_UNITS_COMPILED_OK=1`)**。

### 残件
- 稼働中 `build-patched\bin\llama-server.exe` (PID `33036`) のロック保護のため、`build-patched` 本体のリンク再ビルドと排他 GPU での同一 `tensor 65/35` G256 一因子 A/B・Nsight 再計測は `scripts/run_exclusive_gpu_verification.ps1` に同梱し「未実施」と明記。

---

## Phase 5 — §5 品質・ベンチ証拠再構築 & 文書・UI 同期 (完了)

### 変更ファイル
- `benchmarks/verify_quality.py`: `tier: "smoke"` 対 `tier: "functional"` を厳密分離。ホスト `exec()` を完全廃止（未隔離実行は明示的 `skipped`）。Python AST 構造検査・C++20 構文/コンパイルのみ検査・OpenSCAD 構造＋STL 貫通穴/寸法検査・PowerShell 非実行 AST パース・Agentic 形式対モックツール状態変更の分離採点を実装。
- `benchmarks/bench_long_context_niah.py` (新規): 8K→32K→128K→256K→512K→1M の段階的 NIAH 検証。設定長・VRAM 確保・専用/共有メモリ・実投入非キャッシュトークン数・処理トークン数・切り捨て有無・序盤/中盤/終盤＋更新前後識別・複数 seed・時間/VRAM 安全停止（残段階 `not_run` 明記）を実装。
- `benchmarks/bench_chat_realworld.py` & `benchmarks/run_benchmark.py`: 5 回交互試行、生データ JSONL、日本語/Python/C++20/OpenSCAD 修正/複数ターン Tool Calling、正答率・失敗率・有効成果到達時間、課題別反復分布と課題横断集計の分離、単純平均と重み付き平均 (`total_tok / total_s`) の併記、少数試行 p95 不安定フラグ、GPU のみ電力スコープ明記、Prefix Cache 3 段階（`cold` / `same_prefix` / `mutated_prefix`）分離を実装。
- `src/backends/openvino/npu_aux_bench.py`: 合成ランダム重み 4 層 IR・未接続・`adoption_status: candidate_only_not_integrated` を明記。
- `docs/BENCHMARK_REPORT.md`, `README.md`, `STATUS.md`, `src/server/ui/{index.html,app.js}`: 1M 行の実投入 `6,966 tok` 明記、8K `c=512` PPL の適用範囲明記、GPU のみ電力スコープ、E2E 対一因子比較の分離、NPU 合成 IR 採用候補表記を全画面・全文書で同期。
- `scripts/run_exclusive_gpu_verification.ps1` (新規): 稼働中サーバー停止後に一括実行可能な排他 GPU 実機検証スクリプト。
- `scripts/run_tests.ps1`: 全 `tests/test_*.py`＋`nine-kernel-bench.exe --verify-only`＋`--test-nan-injection`（終了コード `2` 検証）を統合実行。
- `tests/test_quality_and_benchmarks.py` (新規): 正常例およびキーワード詰め込み無効コードの負例失敗検証・STL 貫通穴あり/なし検証・NIAH 更新前後識別/安全停止・集計統計検証。

---

## Phase 6 — 最終回帰検証・差分レビュー (完了)

### 最終検証結果
- `.\scripts\run_tests.ps1`:
  - Python ユニット＆統合テスト: **33/33 PASS** (`test_nine_core.py` 9 + `test_lifecycle_and_sse.py` 11 + `test_autotuner.py` 6 + `test_quality_and_benchmarks.py` 7)
  - CUDA 数値検証 (`nine-kernel-bench.exe --verify-only`): **GPU0 (SM89) 13/13 + GPU1 (SM86) 13/13 + 非一様拒否 3/3 + 未対応形状ガード PASS (`exit 0`)**
  - NaN/Inf 注入負例検証 (`nine-kernel-bench.exe --test-nan-injection`): **NaN/Inf 検出し期待通り失敗 (`exit 2`)**
- 管理パッチ 3 本のクリーン適用検証 (`git apply --check && git apply` on `6a72ead`): **3/3 PASS (`ALL_3_PATCHES_STRICT_OK=1`)**
- パッチ済み `ggml-cuda` 5 翻訳単位の隔離コンパイル検証 (`nvcc -c`, `sm_86;sm_89`): **5/5 PASS (`ALL_5_GGML_CUDA_UNITS_COMPILED_OK=1`)**
- `git diff --check`: **0 errors**（`.gitattributes` へ `*.patch -whitespace` 設定済み）
- 保護確認: 稼働中 `llama-server.exe` (PID `33036`, `127.0.0.1:9191/health == ok`) 無停止維持、`NINE-Agent` 作業ツリー無変更、push/公開なし。
