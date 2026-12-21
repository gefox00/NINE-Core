"""Unit & HTTP integration tests for NINE-Core auxiliary inference endpoints."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "server"))

from nine_server import NineCoreEngineManager, make_handler  # noqa: E402


class TestAuxInferenceEndpoints(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        tmp = Path(self._tmp.name)
        self.mgr = NineCoreEngineManager(
            backend_port=19991,
            api_port=0,
            logs_dir=tmp / "logs",
            autotune_db_path=tmp / "autotune.db",
            knowledge_db_path=tmp / "knowledge.db",
            uploads_dir=tmp / "uploads",
            enable_gpu_poll=False,
        )
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.mgr))
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.mgr.shutdown()
        self._tmp.cleanup()

    def _get_json(self, path: str) -> tuple[int, dict]:
        url = f"http://127.0.0.1:{self.port}{path}"
        with urllib.request.urlopen(url, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def _post_json(self, path: str, body: dict) -> tuple[int, dict]:
        url = f"http://127.0.0.1:{self.port}{path}"
        raw = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=raw,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_capabilities_endpoint(self) -> None:
        code, data = self._get_json("/nine/capabilities")
        self.assertEqual(code, 200)
        self.assertEqual(data["auxiliary_priority_policy"], "llm_first")
        self.assertIn("vision", data)
        self.assertIn("embeddings", data)
        self.assertIn("rerank", data)
        self.assertIn("tokenize", data)
        self.assertFalse(data["rerank"]["cross_encoder_loaded"])
        self.assertEqual(data["embeddings"]["gpu_vram_used_mib"], 0)

    def test_tokenize_fallback_reports_estimated(self) -> None:
        code, data = self._post_json("/nine/tokenize", {"text": "コハクの尻尾構造を解析する"})
        self.assertEqual(code, 200)
        self.assertTrue(data["is_estimated"])
        self.assertGreater(data["count"], 5)
        self.assertEqual(data["source"], "conservative_cjk_estimate")

    def test_rerank_lexical_and_hybrid_order(self) -> None:
        docs = [
            "Weather forecast in Tokyo tomorrow is sunny.",
            "Kohaku red fox tail armature bones and fluffy volume topology.",
            "Rust workspace cargo clippy strict warning check.",
        ]
        code, lex_res = self._post_json(
            "/nine/rerank",
            {"query": "fox tail armature", "documents": docs, "use_dense": False},
        )
        self.assertEqual(code, 200)
        self.assertEqual(lex_res["method"], "lexical_only")
        self.assertEqual(lex_res["results"][0]["index"], 1)

        code_ja, ja_res = self._post_json(
            "/nine/rerank",
            {"query": "コハクの尻尾", "documents": ["天気予報は晴れ", "コハクの尻尾は太い房状の構造"], "use_dense": False},
        )
        self.assertEqual(code_ja, 200)
        self.assertEqual(ja_res["results"][0]["index"], 1)

    def test_embeddings_batch_validation(self) -> None:
        code, err = self._post_json("/nine/embeddings", {"input": ["x"] * 65})
        self.assertEqual(code, 413)
        self.assertIn("error", err)

        code_bad, err_bad = self._post_json("/nine/embeddings", {"input": 123})
        self.assertEqual(code_bad, 400)
        self.assertIn("error", err_bad)

    def test_live_openvino_embeddings_and_hybrid_rerank_when_available(self) -> None:
        _, caps = self._get_json("/nine/capabilities")
        if not caps["embeddings"]["available"]:
            self.skipTest("OpenVINO Python 3.11 or cached all-MiniLM-L6-v2 unavailable")

        code, emb = self._post_json(
            "/nine/embeddings",
            {
                "input": [
                    "GPU layer split optimization on RTX 4070 Ti SUPER",
                    "Fox tail bone rig in Blender",
                ]
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(emb["dim"], 384)
        self.assertEqual(len(emb["data"]), 2)
        self.assertEqual(emb["computed_count"], 2)
        # Repeat hits LRU cache
        code2, emb2 = self._post_json(
            "/nine/embeddings",
            {"input": ["Fox tail bone rig in Blender"]},
        )
        self.assertEqual(code2, 200)
        self.assertEqual(emb2["cached_count"], 1)
        self.assertEqual(emb2["computed_count"], 0)

        # /v1/embeddings fallback routes to local OpenVINO worker when LLM is unloaded
        code3, v1_emb = self._post_json("/v1/embeddings", {"input": "Hybrid RAG vector search"})
        self.assertEqual(code3, 200)
        self.assertEqual(v1_emb["dim"], 384)

        # Hybrid rerank uses dense + lexical
        code4, rer = self._post_json(
            "/nine/rerank",
            {
                "query": "multi-GPU inference speedup",
                "documents": [
                    "Cooking ramen with pork broth",
                    "Asymmetric RTX 4070 and 3060 tensor split layer scheduling",
                ],
                "use_dense": True,
            },
        )
        self.assertEqual(code4, 200)
        self.assertEqual(rer["method"], "dense+lexical_hybrid")
        self.assertEqual(rer["results"][0]["index"], 1)


if __name__ == "__main__":
    unittest.main()
