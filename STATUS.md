# STATUS.md — Project NINE-Core

**最終更新**: 2026-12-22（ファイル添付・解析・ハイブリッド知識学習 追加反映）
**全体ステータス**: **v1.1 信頼性・計測整合＋ファイル添付/解析/知識学習 完了（Python 回帰テスト 40/40 PASS、SM89/SM86 CUDA 数値検証・パッチ適用検証・5 CUDA ユニット単独コンパイル検証 PASS。排他 GPU 再計測は稼働中 `llama-server.exe` 保護のため `scripts/run_exclusive_gpu_verification.ps1` に切出し済み）**

---

## 機能・検証ステータス一覧

| 領域 | 状態 | 主な成果物・検証結果 | 未実施・制約 |
|---|---|---|---|
| **§1 エンジン保護・状態管理** | **実装・検証済み** | `src/core/engine_config.py`, `src/server/nine_server.py`, `tests/test_lifecycle_and_sse.py` (11/11 内保護検証 PASS): 事前検証4xx停止ゼロ、profileのみPOSTで現在モデル維持、同一設定ノーオペ、単一排他ジョブ予約＋世代管理、インフライトドレイン、失敗時ロールバック、`autotune` 状態復元 | 本番ポート `9191` の実機切替確認は稼働中サーバー再起動後 |
| **§2 非バッファ SSE・計測分離** | **実装・検証済み** | `src/server/sse_proxy.py`, `tests/fixtures/sse_interop_stream.{bin,expected.json}` (`test_lifecycle_and_sse.py` 11/11 内 SSE 検証 PASS): `read(4096)` 滞留解消、全バイト境界一致、`role`のみdelta除外、欠測`None`保持、切断後カウンタ解放 | `NINE-Agent` 側 UTF-8 境界修正は別リポジトリ管理（Core 外） |
| **§3 本番一致 Auto-Tuner** | **実装・検証済み** | `src/autotune/autotuner.py`, `tests/test_autotuner.py` (6/6 PASS): `engine_config.py` 共有、`--mode full`/`legacy-split`、3段階探索＋中断再開、実負荷整合スコア、SQLite v1→v2 非破壊移行 | 実機排他 GPU でのフル探索実行（排他スクリプト収録） |
| **§4 CUDA `Q4_G256` & パッチ** | **実装・再ビルド済み** | `patches/0003` で通常 `Q4_K` 誤読 6 経路を閉鎖＋全 3 パッチの `6a72ead` クリーン適用確認、`build-patched/bin/ggml-cuda.dll` 再ビルド済み (2026-12-22)、`nine-kernel-bench.exe --verify-only` SM89/SM86 26/26 PASS、`--test-nan-injection` 終了コード `2` 確認、`docs/CUDA_G256_VERIFICATION.md` | 排他 GPU での同一 `tensor 65/35` G256 一因子 A/B・Nsight 再測 |
| **§6 ファイル添付・解析・知識学習・UI改修** | **実装・検証済み** | `src/core/file_intel.py`, `/nine/files/*`, `/nine/knowledge/*`, `/nine/shutdown` キルスイッチ, 流体ストレッチ `/ui` (`ResizeObserver`), `scripts/{start,stop}_server.ps1` 強化、`tests/test_file_intel_and_knowledge.py` (7/7 PASS) | `nine_server.py` 再起動後に新 UI/API 反映 |
| **§5 品質・ベンチ・文書/UI同期** | **実装・検証済み** | `benchmarks/verify_quality.py` (smoke/functional分離・ホスト`exec`廃止)、`bench_long_context_niah.py` (8K→1M段階)、`bench_chat_realworld.py` (5回交互・正答率・重み付き平均・GPUのみ電力明記)、`npu_aux_bench.py` (合成IR採用候補明記)、`BENCHMARK_REPORT.md`/`README.md`/`ui/` 同期、`tests/test_quality_and_benchmarks.py` (7/7 PASS) | 排他 GPU 上での 5 回交互ベンチ・段階 8K→1M NIAH・変更 prefix 分離ベンチ（`scripts/run_exclusive_gpu_verification.ps1` 収録） |

---

## 過去の初期 Phase 0 〜 9 基盤成果（参考・詳細は `docs/BENCHMARK_REPORT.md`）

- 初期実装済みの `nine-probe.exe` / `nine-analyze.exe` / `nine-plan.exe` / `build-upstream` / `build-patched` / 日本語 6 タブ運用 GUI (`/ui`) はすべて維持しつつ、上記 §1〜§5 の計測厳密化・安全性改修を統合済み。
- 詳細な変更履歴・再現コマンド・検証ログは [docs/IMPLEMENTATION_PROGRESS.md](docs/IMPLEMENTATION_PROGRESS.md) を参照。
