# STATUS.md — Project NINE-Core

**最終更新**: 2026-12-22（Hard Roast 監査・圧縮 `.blend` / `KnowledgeArtifact` / 実機 K22・Vision 検証反映）
**全体ステータス**: **v1.1 信頼性・計測整合＋Sept v1.0 補助推論＋Hard Roast 修正完了（Python 45/45 PASS、SM89/SM86 CUDA `Q4_G256` 26/26 PASS、NaN/Inf negative exit `2`。実機隔離 `:9193` K22 干渉・Vision プローブ実測済み。`git push` 未実施）**

---

## 機能・検証ステータス一覧

| 領域 | 状態 | 主な成果物・検証結果 | 未実施・制約 |
|---|---|---|---|
| **§1 エンジン保護・状態管理** | **実装・検証済み** | `src/core/engine_config.py`, `src/server/nine_server.py`, `tests/test_lifecycle_and_sse.py` (11/11 内保護検証 PASS): 事前検証4xx停止ゼロ、profileのみPOSTで現在モデル維持、同一設定ノーオペ、単一排他ジョブ予約＋世代管理、インフライトドレイン、失敗時ロールバック、`autotune` 状態復元 | 本番ポート `9191` の実機切替確認は稼働中サーバー再起動後 |
| **§2 非バッファ SSE・計測分離** | **実装・検証済み** | `src/server/sse_proxy.py`, `tests/fixtures/sse_interop_stream.{bin,expected.json}` (`test_lifecycle_and_sse.py` 11/11 内 SSE 検証 PASS): `read(4096)` 滞留解消、全バイト境界一致、`role`のみdelta除外、欠測`None`保持、切断後カウンタ解放 | `NINE-Agent` 側 UTF-8 境界修正は別リポジトリ管理（Core 外） |
| **§3 本番一致 Auto-Tuner** | **実装・検証済み** | `src/autotune/autotuner.py`, `tests/test_autotuner.py` (6/6 PASS): `engine_config.py` 共有、`--mode full`/`legacy-split`、3段階探索＋中断再開、実負荷整合スコア、SQLite v1→v2 非破壊移行 | 実機排他 GPU でのフル探索実行（排他スクリプト収録） |
| **§4 CUDA `Q4_G256` & パッチ** | **実装・再ビルド済み** | `patches/0003` で通常 `Q4_K` 誤読 6 経路を閉鎖＋全 3 パッチの `6a72ead` クリーン適用確認、`build-patched/bin/ggml-cuda.dll` 再ビルド済み (2026-12-22)、`nine-kernel-bench.exe --verify-only` SM89/SM86 26/26 PASS、`--test-nan-injection` 終了コード `2` 確認、`docs/CUDA_G256_VERIFICATION.md` | 排他 GPU での同一 `tensor 65/35` G256 一因子 A/B・Nsight 再測 |
| **§6 ファイル添付・解析・知識登録・UI改修 (HR-01/03/04/06)** | **実装・検証済み** | `src/core/file_intel.py`（`gzip` + Python 3.14 `compression.zstd` 256 KiB 上限ヘッダ判定、`BLENDER-v402` 正規表現修正、GLB 構造テキスト抽出、`authority: "standalone_core"`、`model_weights_modified: false`）, `tests/test_file_intel_and_knowledge.py`（全体 45/45 PASS に統合） | 本番ポート `9191` は接続中クライアント保護のため未再起動（隔離 `:9193` で検証） |
| **§7 OpenVINO NPU 補助推論・K22・Vision 実機評価** | **実装・検証済み** | `src/backends/openvino/embed_service.py`, `scripts/eval_k22_and_vision.py`: K22 同時負荷で NPU `-1.46%` (`282.2 t/s`, CPU `18.4%`, CUDA VRAM `0 MiB`) vs CPU `-3.15%` (`263.8 t/s`, CPU `36.0%`)。Vision (`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`, `max_tokens=1536`) はランダム図形プローブ `3/3` 完全一致（`max_tokens=256` は reasoning 消費で途中切断）。Intel iGPU は本機デスクトップ SKU で OpenVINO 非公開（`unsupported`） | 下記 §8 で `VISION` を `layer 65:35` へ調整し 16K 時の GPU0 空きを `536 → 1,786 MiB` へ改善 |
| **§8 Muse Glimmer 1.5 芋づる調査・実機 A/B 最適化** | **実装・再ビルド・検証済み** | 一次資料 14 本 + `generation_config.json` + GGUF テンプレート（17,034 B 完全一致）検証。採用: `patches/0005-pr35283-muse-token-parser.patch`（`to=commentary` / 単一 analysis 制限）、`CODING` `draft_n_max: 15 → 8`（Python 生成 `51.30 → 57.64 tok/s`, `+12.4%`）、`LOW_VRAM` `kv_swa: q4_1 → f16`（`+51 MiB` 合計、`36.33 → 36.94 tok/s`）、`VISION` `tensor_split: 75,25 → 65,35`（16K GPU0 空き `536 → 1,786 MiB`）。不採用: PR #35371（全 6 条件で `-0.1% 〜 -3.1%` 退行のため切り戻し）、`-ctkd q8_0`（64K で `-22 MiB` のみ）。SSE プロキシに `sse_error` / `finish_reason` / `incomplete_stream` 検知と警告ログを追加。再検証: Python（`test_lifecycle_and_sse.py` 12/12 含む）、SM89/SM86 Q4_G256 26/26、NaN/Inf exit `2`、実機 `DFlash ON/OFF` 比較 PASS | `DFlash` 非依存の `tools: []` 時 `peg-native` 不整合は Agent 側でカテゴリ復元＋再試行昇格で解消済み |
| **§5 品質・ベンチ・文書/UI同期** | **実装・検証済み** | `benchmarks/verify_quality.py` (smoke/functional分離・ホスト`exec`廃止)、`bench_long_context_niah.py` (8K→1M段階)、`bench_chat_realworld.py` (5回交互・正答率・重み付き平均・GPUのみ電力明記)、`npu_aux_bench.py` (合成IR採用候補明記)、`BENCHMARK_REPORT.md`/`README.md`/`ui/` 同期、`tests/test_quality_and_benchmarks.py` (7/7 PASS) | 排他 GPU 上での 5 回交互ベンチ・段階 8K→1M NIAH・変更 prefix 分離ベンチ（`scripts/run_exclusive_gpu_verification.ps1` 収録） |

---

## 過去の初期 Phase 0 〜 9 基盤成果（参考・詳細は `docs/BENCHMARK_REPORT.md`）

- 初期実装済みの `nine-probe.exe` / `nine-analyze.exe` / `nine-plan.exe` / `build-upstream` / `build-patched` / 日本語 6 タブ運用 GUI (`/ui`) はすべて維持しつつ、上記 §1〜§5 の計測厳密化・安全性改修を統合済み。
- 詳細な変更履歴・再現コマンド・検証ログは [docs/IMPLEMENTATION_PROGRESS.md](docs/IMPLEMENTATION_PROGRESS.md) を参照。
