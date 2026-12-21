# Project NINE-Core

**実機ハードウェア特化型・非対称マルチGPU ローカル LLM 推論エンジン**

NINE-Core は、演算性能・VRAM 容量・PCIe 帯域が異なる異種マルチGPU構成（RTX 4070 Ti SUPER 16GB + RTX 3060 12GB + Intel Core Ultra 9 285K + Intel AI Boost NPU）のポテンシャルを極限まで引き出すために構築された、独立したローカル LLM 推論エンジンです。

既存 LM Studio 環境および `D:\AI\LLM` 内の既存 GGUF モデルは**一切改造・上書きせず読み取り専用で再利用**します。

---

## 主な実測成果（Meta Muse Glimmer 1.5 30B INT4 Q4_K）

| 項目 | 既存 LM Studio 2.89.0 (`75:25`) | **NINE-Core (最適化構成)** | 改善倍率 |
|---|---:|---:|---:|
| **Draft OFF Decode (`llama-bench tg128`)** | ~28.5 tok/s | **37.47 tok/s** (`Tensor 65/35 + Q4_G256`) | **+31.3%**（物理上限の約 82%） |
| **実運用チャット 5 タスク平均 / 中央値** | 26.15 / 26.82 tok/s | **68.55 / 62.71 tok/s** (`Tensor 65/35 + DFlash-2 n=8`) | **2.62×（挑戦目標 60 tok/s 突破）** |
| **Python コード生成 (Decode)** | 26.28 tok/s | **110.76 tok/s** (`n=15`) / **105.56 tok/s** (`n=8`) | **4.21×** |
| **ライブ API 11 リクエスト実測平均 (`127.0.0.1:9191`)** | — | **104.64 tok/s**（採用率 61.8%） | **4.0× 相当** |
| **消費エネルギー効率 (J/tok)** | 8.74 J/tok | **3.47〜3.81 J/tok** | **2.29〜2.52× 省電力** |
| **専用 VRAM 内最大 Context 長** | ~64K (F16 KV) | **1,048,576 (1M) トークン実動作** (`Hybrid Q4_1/F16`) | **16× 拡張**（ΔPPL わずか +0.0158） |
| **Prefix Cache TTFT (6.8K プロンプト)** | 8,302.7 ms | **205.5 ms** | **40.4× 短縮** |

---

## クイックスタート

### 1. 運用 GUI・サーバー起動・停止（ローカル専用 `127.0.0.1:9191`）

```powershell
# ワンクリック運用 GUI 起動（サーバー自動起動＋専用アプリウィンドウで日本語管理コンソールを開く）
.\NINE-Core-GUI.bat
# または PowerShell から:
.\scripts\launch_gui.ps1 -Profile BALANCED

# CLI のみでサーバーを起動する場合:
.\scripts\start_server.ps1 -Profile BALANCED   # 標準（Tensor 65:35 + DFlash-2 n=8 + Hybrid KV）
.\scripts\start_server.ps1 -Profile CODING     # コード特化（DFlash-2 n=15、Python 最大 110.8 tok/s）
.\scripts\start_server.ps1 -Profile LONG_CONTEXT # 128K 長文コンテキスト

# 停止
.\scripts\stop_server.ps1
```

- **日本語運用コンソール**: `http://127.0.0.1:9191/ui`（6 タブ構成・完全オフライン動作）
  - **監視ダッシュボード**: GPU0/GPU1 の VRAM（WDDM 安全上限ライン付き）・使用率・温度・消費電力・クロック・**リアルタイム PCIe RX/TX (MB/s)**・CPU 使用率・RAM・リアルタイム時系列グラフ 4 種・モデル/レイヤー/KV 配置トポロジー図
  - **モデル・プロファイル運用**: `D:\AI\LLM` 内ローカル GGUF（読み取り専用自動検出）＋9 運用プロファイル切替＋Split Mode / Context (8K〜1M) / Hybrid KV / DFlash-2 ドラフト長 / `Q4_G256` 個別設定・非同期ロード
  - **ストリーミング推論テスト**: SSE ストリーミングチャット（中断ボタン・思考プロセス折りたたみ・ライブ TPS / TTFT / DFlash 採用率計測・ワンクリック確認プリセット）
  - **ベンチマーク比較**: LM Studio 2.89.0 vs NINE-Core 比較バーグラフ＋全履歴テーブル
  - **Auto-Tuning・品質診断**: SQLite 探索履歴表示・Auto-Tuning 実行・ワンクリック品質セルフチェック
  - **エンジンログ・API 連携**: リアルタイムログビューア＋OpenAI Python SDK 接続スニペット
- **OpenAI 互換 API**:
  - `GET /health` / `GET /v1/models`
  - `POST /v1/chat/completions`（SSE ストリーミング・Tool Calling・JSON Schema・Reasoning・Vision 対応）
  - `POST /v1/completions` / `POST /v1/embeddings` / `POST /v1/responses`
- **NINE-Core 運用・管理 API**:
  - `GET /nine/hardware`, `/nine/telemetry`, `/nine/status`, `/nine/metrics`, `/nine/profiles`, `/nine/memory`, `/nine/models/local`, `/nine/benchmarks`, `/nine/autotune/history`, `/nine/logs`, `/nine/quality`
  - `POST /nine/load`（同期 / `async: true` 非同期）, `/nine/unload`, `/nine/autotune`, `/nine/quality`

### 2. ビルド・検証・プロファイリング

```powershell
# ネイティブ C++20/CUDA ツール群のビルド（nine-probe / nine-analyze / nine-plan / nine-kernel-bench）
.\scripts\build_native.bat

# パッチ適用済み NINE-Core 推論エンジンのビルド（sm_86;sm_89, FA Q4_1, CUDA Graph, Hybrid SWA KV, Q4_G256）
.\scripts\build_patched.bat

# 自動検証テスト実行（pytest）
.\scripts\run_tests.ps1

# ハードウェア実測プロファイラ（profiles/hardware_profile.json 更新）
.\build\bin\nine-probe.exe --output profiles\hardware_profile.json

# GGUF モデル構造解析（均一サブブロック Q4_K 監査付き）
.\build\bin\nine-analyze.exe --model "D:\AI\LLM\lmstudio-community\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" --full-q4k-audit

# 自動チューナー（粗探索 → 局所探索 → SQLite 履歴保存）
python src\autotune\autotuner.py --profile FAST_DECODE

# 包括品質検証（10 項目: 決定性・日本語・JSON・Python実行・C++20・OpenSCAD・PowerShell・Tool Calling・Agentic・複数針検索）
python benchmarks\verify_quality.py --url http://127.0.0.1:9191
```

---

## 主要モジュール構成

- `src/hardware/hw_profiler.cu` (`nine-probe.exe`): GPU 帯域・GEMM/GEMV・非P2P/Pinned Host 転送・CUDA Graph 倍率・285K P-Core マスク実測
- `src/model/model_analyzer.cpp` (`nine-analyze.exe`): GGUF 構造解析・Hybrid KV 見積り・均一サブブロック `Q4_K` 全数監査
- `src/planner/asymmetric_planner.cpp` (`nine-plan.exe`): Nsight 実測キャリブレーション済み非対称マルチ GPU コストモデル
- `src/autotune/autotuner.py`: 粗→局所探索オートチューナー＋SQLite 履歴 (`profiles/autotune_history.db`)
- `src/server/nine_server.py` + `src/server/ui/index.html`: OpenAI 互換＋`/nine/*` API サーバー、P-Core アフィニティ固定、動的 DFlash 監視、日本語管理 Web UI
- `src/backends/openvino/npu_aux_bench.py`: Intel AI Boost NPU（OpenVINO）補助推論オフロード検証
- `kernels/quantization/nine_q4g256.{cuh,cu}` & `q4_g256_bench.cu`: SM86/SM89 独自 SoA `Q4_G256` & Fused Gate+Up+SwiGLU CUDA カーネル
- `patches/`: 上流 `llama.cpp` (`6a72ead8`) に対する独立パッチ 3 本（Hybrid SWA KV / `NINE_CORE_MIRROR_LM_HEAD=1` / `Q4_G256` フック）

---

## 詳細ドキュメント

- [実機ベンチマーク・品質比較レポート](docs/BENCHMARK_REPORT.md)
- [Nsight Systems ボトルネック解析・Roofline レポート](docs/PROFILING_ANALYSIS.md)
- [アーキテクチャ設計書](docs/ARCHITECTURE.md)
- [上流同期・パッチ管理手順](docs/UPSTREAM_SYNC.md)
- [開発継続ガイド (AGENTS.md)](AGENTS.md) / [進捗ステータス (STATUS.md)](STATUS.md) / [サードパーティライセンス (THIRD_PARTY_NOTICES.md)](THIRD_PARTY_NOTICES.md)
