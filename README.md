# Project NINE-Core

**実機ハードウェア特化型・非対称マルチGPU ローカル LLM 推論エンジン**

NINE-Core は、演算性能・VRAM 容量・PCIe 帯域が異なる異種マルチGPU構成（RTX 4070 Ti SUPER 16GB `sm_89` + RTX 3060 12GB `sm_86` PCIe Gen4 x4 + Intel Core Ultra 9 285K）向けに構築された、独立したローカル LLM 推論エンジンです。

既存 LM Studio 環境および `D:\AI\LLM` 内の既存 GGUF モデルは**一切改造・上書きせず読み取り専用で再利用**します。

---

## 実測成果と検証条件（Meta Muse Glimmer 1.5 30B INT4 Q4_K）

> 各数値の詳細条件・一因子比較と E2E 比較の分離・未実施項目は **[docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md)** および **[docs/CUDA_G256_VERIFICATION.md](docs/CUDA_G256_VERIFICATION.md)** を参照してください。

| 項目 | 比較基準 | **NINE-Core 実測値** | 測定条件・適用範囲の明記 |
|---|---|---|---|
| **Draft OFF Decode (`llama-bench tg128`)** | `layer 75/25` `G256=0`: `28.54 ± 0.68 tok/s` | **37.47 ± 0.24 tok/s** (`tensor 65/35 + G256=1`) | 同一バックエンド 5 回平均 (`pp1024/tg128`)。長入力 Prefill は `layer 75/25` が優位 (`1,767` vs `870 tok/s`) |
| **実運用チャット 5 異種課題横断（単回 `n=1`/課題）** | LM Studio 2.89.0 (`75:25`, Draft OFF): `26.15 avg / 26.82 med` | **68.55 avg / 62.71 med tok/s** (`Tensor 65/35 + DFlash n=8 + MIRROR=1`) | E2E 比較・単回横断集計。5 回交互試行＋正答率付き再測は排他検証スクリプトで実施要（未実施） |
| **GPU のみエネルギー効率 (J/tok)** | LM Studio 2.89.0: `8.74 J/tok` (GPU のみ) | **3.47〜3.81 J/tok** (`nvidia-smi` GPU 2 枚ボード電力のみ) | **PC 全体電力ではない** |
| **Hybrid SWA KV (`-c 1048576` 1M 設定)** | F16 KV 上限目安 ~64K | **1M (`1,048,576`) 専用 VRAM 確保＋6,966 tok 入力で 25.63 tok/s** | 1M フル入力長の実トークン投入・段階 NIAH 検索は **未実施** (`bench_long_context_niah.py` 収録)。ΔPPL `+0.0158` は 8,192 tok (`c=512`) 短窓評価 |
| **Prefix Cache TTFT（6.8K プロンプト）** | 初回 cold: `8,302.7 ms` | **205.5 ms**（同一 prefix ヒット） | 変更 prefix (`mutated_prefix`) 分離測定は `--prefix-cache-bench` で実行可能（未実施） |
| **Intel AI Boost NPU (OpenVINO)** | 285K CPU（合成 4 層 384d IR） | `S=512` / `B=8` で `1.31〜1.33×`（**合成ランダム重み IR・採用候補**） | **実推論経路未接続**（実学習済みモデル・前後処理・GPU 同時競合は未検証） |

---

## 信頼性・保護設計（v1.1 改修反映）

- **推論中のモデル・状態保護 (`src/core/engine_config.py`, `src/server/nine_server.py`)**:
  - `POST /nine/load` は純粋設定解決 → 厳格事前検証 → 排他ジョブ予約 → 処理中リクエストのドレイン待ちまたは HTTP 409 → 切替 → `/health` 確認 → 確定の順で動作。
  - 未知プロファイル・型不正・存在しない明示指定パスは **稼働中エンジン停止ゼロ (`stop_count=0`)** で HTTP 4xx を返却。
  - 稼働中の profile のみ POST では現在モデルを維持（初回未ロード時のみ既定モデルを使用）。同一実効設定は再起動なし（`restarted: false`, `kv_cache_invalidated: false`）。
  - `load` / `load_async` / `unload` / `autotune` を単一の排他予約・世代カウンタで保護し、長い I/O 中に `/nine/status` をブロックしない。
  - ロード失敗時は旧設定へ自動ロールバック（VRAM 二重ロードなし）、`/nine/autotune` は終了・失敗・タイムアウト時に開始前の稼働/停止状態を復元し `apply_winner` は既定 OFF。
- **非バッファ SSE 転送と計測分離 (`src/server/sse_proxy.py`)**:
  - `HTTPResponse.read(4096)` のバッファ滞留を廃し、上流から届いたチャンクを即座に生バイト無改変転送。
  - 独立した上限付きバイト増分パーサにより、任意バイト境界分割（日本語・4 バイト絵文字・複数行 `data:`・CRLF/LF・`tool_calls`・`timings`・`[DONE]`）でも破損せず、`server_first_byte_ms` / `server_first_sse_event_ms` / `server_first_reasoning_ms` / `server_first_content_ms`（`role` のみ delta 除外）/ `server_first_tool_delta_ms` / `server_first_visible_ms` / `server_completed_ms` を単調時計で別記録し、欠測 `timings` を `0` ではなく `null` で保持。
- **本番一致 Auto-Tuner (`src/autotune/autotuner.py`)**:
  - `nine_server.py` と同一の `engine_config.py` を共有（親環境変数の継承漏れを遮断）。`--mode full`（`layer 75/25`, `tensor 65/35`, `G256` ON/OFF, DFlash `n=8/15`, `MIRROR_LM_HEAD` ON/OFF, 3 段階探索＋中断再開＋SQLite v1→v2 非破壊移行）と `--mode legacy-split` を提供。

---

## クイックスタート

### 1. 運用 GUI・サーバー起動・停止（ローカル専用 `127.0.0.1:9191`）

```powershell
# ワンクリック運用 GUI 起動（サーバー自動起動＋日本語管理コンソール）
.\NINE-Core-GUI.bat
# CLI サーバー起動
.\scripts\start_server.ps1 -Profile BALANCED
# 停止
.\scripts\stop_server.ps1
```

- **日本語運用コンソール**: `http://127.0.0.1:9191/ui`（6 タブ・オフライン動作）
- **OpenAI 互換 API**: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`
- **NINE-Core 管理 API**: `GET /nine/{hardware,telemetry,status,metrics,profiles,memory,models/local,benchmarks,autotune/history,logs,quality,files,knowledge,knowledge/export}`, `POST /nine/{load,unload,autotune,quality,files/analyze,knowledge/learn,shutdown}`, `DELETE /nine/{files,knowledge}/{id}`
- **ファイル添付・解析・知識学習・キルスイッチ (`/ui`)**: チャットタブの `📎 添付` / D&D / `Ctrl+V` 画像貼付と `📚 ファイル解析・知識学習` タブで、コード・文書・CSV/JSON/HTML・Office (`.docx`/`.xlsx`/`.pptx`)・PDF・画像 (Vision `image_url`)・3D/GGUF ヘッダの解析および SQLite ハイブリッド RAG 蓄積・SFT JSONL 出力に対応（読み取り専用 GGUF 重み自体の勾配更新は行いません）。トップバーに `⏻ 停止` キルスイッチ確認モーダルとウィンドウ追従型レスポンシブレイアウトを実装。

### 2. ビルド・テスト・検証コマンド

```powershell
# ネイティブツールビルド (nine-probe / nine-analyze / nine-plan / nine-kernel-bench)
.\scripts\build_native.bat

# パッチ適用済み推論エンジンビルド (sm_86;sm_89, Hybrid SWA KV, MIRROR_LM_HEAD, Q4_G256)
.\scripts\build_patched.bat

# 全自動回帰テスト (既存 + §1/§2 + §3 + §5 負例検証)
.\scripts\run_tests.ps1

# SM89/SM86 CUDA Q4_G256 数値検証 + NaN注入負例確認
.\build\bin\nine-kernel-bench.exe --verify-only
.\build\bin\nine-kernel-bench.exe --test-nan-injection

# 排他 GPU 実機一括検証（稼働中サーバー停止後に実行）
.\scripts\run_exclusive_gpu_verification.ps1 -RunNsight -RunStagedNiah -RunAutotune
```

---

## 詳細ドキュメント

- [実機ベンチマーク・品質比較レポート](docs/BENCHMARK_REPORT.md)
- [CUDA `Q4_G256` 検証・切替損益分岐レポート](docs/CUDA_G256_VERIFICATION.md)
- [Nsight Systems ボトルネック解析・Roofline レポート](docs/PROFILING_ANALYSIS.md)
- [実装進捗・監査ログ](docs/IMPLEMENTATION_PROGRESS.md)
- [アーキテクチャ設計書](docs/ARCHITECTURE.md) / [上流同期・パッチ管理手順](docs/UPSTREAM_SYNC.md)
- [開発継続ガイド (AGENTS.md)](AGENTS.md) / [進捗ステータス (STATUS.md)](STATUS.md) / [サードパーティライセンス (THIRD_PARTY_NOTICES.md)](THIRD_PARTY_NOTICES.md)
