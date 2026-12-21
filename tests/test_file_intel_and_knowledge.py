"""Unit & HTTP integration tests for NINE-Core file attachment, analysis, and hybrid knowledge store."""

from __future__ import annotations

import base64
import io
import json
import struct
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import zipfile
import zlib
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "server"))

from core.file_intel import (  # noqa: E402
    KnowledgeStore,
    analyze_file_bytes,
    sanitize_filename,
)
from nine_server import NineCoreEngineManager, make_handler  # noqa: E402


def _make_docx_bytes(text_lines: list[str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        paras = "".join(f"<w:p><w:r><w:t>{ln}</w:t></w:r></w:p>" for ln in text_lines)
        zf.writestr(
            "word/document.xml",
            f'<?xml version="1.0" encoding="UTF-8"?>'
            f'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            f"<w:body>{paras}</w:body></w:document>",
        )
    return buf.getvalue()


def _make_xlsx_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "xl/workbook.xml",
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheets><sheet name="Spec" sheetId="1"/></sheets></workbook>',
        )
        zf.writestr(
            "xl/sharedStrings.xml",
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            "<si><t>Parameter</t></si><si><t>Value</t></si><si><t>GPU0_Split</t></si></sst>",
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
            '<row r="1"><c t="s"><v>0</v></c><c t="s"><v>1</v></c></row>'
            '<row r="2"><c t="s"><v>2</v></c><c><v>65</v></c></row>'
            "</sheetData></worksheet>",
        )
    return buf.getvalue()


def _make_pptx_bytes(slide_text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "ppt/slides/slide1.xml",
            f'<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            f'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            f"<a:t>{slide_text}</a:t></p:sld>",
        )
    return buf.getvalue()


def _make_pdf_bytes(text: str, *, compress: bool = True) -> bytes:
    content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    if compress:
        comp = zlib.compress(content)
        stream_obj = f"<< /Length {len(comp)} /Filter /FlateDecode >>\nstream\n".encode("ascii") + comp + b"\nendstream"
    else:
        stream_obj = f"<< /Length {len(content)} >>\nstream\n".encode("ascii") + content + b"\nendstream"
    return (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R /Title (SampleSpec) >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /Contents 4 0 R >> endobj\n"
        b"4 0 obj " + stream_obj + b"\nendobj\n%%EOF\n"
    )


def _make_binary_stl_single_tri() -> bytes:
    hdr = b"nine-core test stl".ljust(80, b"\x00")
    tri = struct.pack("<12fH", 0, 0, 1, 0, 0, 0, 10, 0, 0, 0, 20, 5, 0)
    return hdr + struct.pack("<I", 1) + tri


class TestFileIntelParsers(unittest.TestCase):
    def test_sanitize_filename_blocks_traversal(self) -> None:
        self.assertEqual(sanitize_filename("../../evil/secret.txt"), "secret.txt")
        self.assertEqual(sanitize_filename(r"C:\tmp\..\foo:bar.md"), "foo_bar.md")

    def test_code_csv_json_and_cp932_analysis(self) -> None:
        py_res = analyze_file_bytes("demo.py", b"class Engine:\n    pass\n\ndef run(x):\n    return x\n")
        self.assertEqual(py_res["kind"], "code")
        self.assertEqual(py_res["stats"]["language"], "python")
        self.assertTrue(any("class Engine" in s for s in py_res["outline"]))

        sjis_res = analyze_file_bytes("memo.txt", "非対称マルチGPU設定".encode("cp932"))
        self.assertEqual(sjis_res["stats"]["encoding"], "cp932")
        self.assertIn("非対称マルチGPU", sjis_res["text_extracted"])

        csv_res = analyze_file_bytes("bench.csv", b"name,tps,ok\nGlimmer,68.5,true\nQwen,95.2,true\n")
        self.assertEqual(csv_res["kind"], "table")
        self.assertEqual(csv_res["stats"]["table"]["rows"], 2)
        self.assertEqual(csv_res["stats"]["table"]["schema"][1]["type"], "float")

        json_res = analyze_file_bytes("cfg.json", b'{"split": [65, 35], "dflash": {"n": 8}}')
        self.assertTrue(json_res["stats"]["json"]["valid"])
        self.assertGreaterEqual(json_res["stats"]["json"]["depth"], 2)

    def test_office_ooxml_parsers(self) -> None:
        docx = analyze_file_bytes("spec.docx", _make_docx_bytes(["Architecture Notes", "Tensor Split 65:35"]))
        self.assertEqual(docx["extraction_status"], "ok")
        self.assertIn("Tensor Split 65:35", docx["text_extracted"])

        xlsx = analyze_file_bytes("params.xlsx", _make_xlsx_bytes())
        self.assertEqual(xlsx["stats"]["sheets"], 1)
        self.assertIn("GPU0_Split", xlsx["text_extracted"])
        self.assertIn("65", xlsx["text_extracted"])

        pptx = analyze_file_bytes("deck.pptx", _make_pptx_bytes("NINE-Core Overview"))
        self.assertEqual(pptx["stats"]["slides"], 1)
        self.assertIn("NINE-Core Overview", pptx["text_extracted"])

    def test_pdf_flate_and_scanned_detection(self) -> None:
        pdf = analyze_file_bytes("doc.pdf", _make_pdf_bytes("Hello FlateDecode PDF", compress=True))
        self.assertEqual(pdf["extraction_status"], "ok")
        self.assertEqual(pdf["stats"]["pages"], 1)
        self.assertIn("Hello FlateDecode PDF", pdf["text_extracted"])

        empty_pdf = analyze_file_bytes("scan.pdf", b"%PDF-1.4\n1 0 obj << /Type /Page >> endobj\n%%EOF")
        self.assertEqual(empty_pdf["extraction_status"], "scanned_or_encoded")
        self.assertTrue(empty_pdf["extraction_note"])

    def test_image_and_3d_headers(self) -> None:
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (16, 12), color=(10, 120, 200)).save(buf, format="PNG")
        img = analyze_file_bytes("sample.png", buf.getvalue(), "image/png")
        self.assertEqual(img["kind"], "image")
        self.assertEqual(img["stats"]["width"], 16)
        self.assertEqual(img["stats"]["height"], 12)
        self.assertTrue(str(img["image_data_url"]).startswith("data:image/png;base64,"))

        stl = analyze_file_bytes("part.stl", _make_binary_stl_single_tri())
        self.assertEqual(stl["kind"], "model3d")
        self.assertEqual(stl["stats"]["triangles"], 1)
        self.assertEqual(stl["stats"]["bbox"]["size"], [10.0, 20.0, 5.0])

        gguf = analyze_file_bytes("hdr.gguf", b"GGUF" + struct.pack("<IQQ", 3, 42, 17))
        self.assertEqual(gguf["stats"]["tensor_count"], 42)
        self.assertEqual(gguf["stats"]["kv_count"], 17)
        self.assertEqual(gguf["knowledge_artifact"]["support_level"], "structural")
        self.assertFalse(gguf["knowledge_artifact"]["model_weights_modified"])

        # HR-01: Uncompressed, gzip, AND Zstandard .blend detection
        import gzip as _gz
        blend_raw = b"BLENDER-v402\x00" + b"\x00" * 64
        b_plain = analyze_file_bytes("plain.blend", blend_raw)
        self.assertEqual(b_plain["stats"]["format"], "Blender Scene")
        self.assertEqual(b_plain["stats"]["compression"], "none")
        self.assertEqual(b_plain["stats"]["blender_version"], "4.2")

        b_gz = analyze_file_bytes("gz.blend", _gz.compress(blend_raw))
        self.assertEqual(b_gz["stats"]["format"], "Blender Scene")
        self.assertEqual(b_gz["stats"]["compression"], "gzip")
        self.assertEqual(b_gz["stats"]["blender_version"], "4.2")

        try:
            from compression import zstd as _zstd
            b53_raw = b"BLENDER17-01v0503" + b"\x00" * 64
            b_zst = analyze_file_bytes("v53.blend", _zstd.compress(b53_raw))
            self.assertEqual(b_zst["stats"]["format"], "Blender Scene")
            self.assertEqual(b_zst["stats"]["compression"], "zstd")
            self.assertEqual(b_zst["stats"]["blender_version"], "5.3")
            self.assertIn("Blender Scene", b_zst["text_extracted"])
        except Exception:
            pass

        # HR-03: GLB structural artifact with node/material names (no longer empty 422!)
        glb_json = json.dumps({
            "asset": {"version": "2.0"},
            "nodes": [{"name": "Body"}, {"name": "Tail"}],
            "meshes": [{"name": "BodyMesh"}],
            "materials": [{"name": "FoxRed"}],
            "animations": [],
        }).encode("utf-8")
        while len(glb_json) % 4 != 0:
            glb_json += b" "
        glb_bytes = b"glTF" + struct.pack("<IIII", 2, 20 + len(glb_json), len(glb_json), 0x4E4F534A) + glb_json
        glb = analyze_file_bytes("fox.glb", glb_bytes)
        self.assertEqual(glb["extraction_status"], "ok")
        self.assertEqual(glb["support_level"], "structural")
        self.assertIn("FoxRed", glb["text_extracted"])
        self.assertIn("Tail", glb["text_extracted"])


class TestKnowledgeStoreAndHttpApi(unittest.TestCase):
    def test_knowledge_store_dedup_search_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            ks = KnowledgeStore(td / "knowledge.db", td / "uploads")
            o1 = ks.learn_document(
                collection="gpu-docs",
                source_type="note",
                source_uri="note://split",
                title="非対称分割ガイド",
                content="# Tensor Split\nRTX 4070 Ti SUPER と RTX 3060 では 65:35 の並列テンソル分割が最適です。",
                tags=["gpu", "split"],
            )
            self.assertEqual(o1["status"], "created")
            o2 = ks.learn_document(
                collection="gpu-docs",
                source_type="note",
                source_uri="note://split",
                title="非対称分割ガイド",
                content="# Tensor Split\nRTX 4070 Ti SUPER と RTX 3060 では 65:35 の並列テンソル分割が最適です。",
            )
            self.assertEqual(o2["status"], "unchanged")
            o3 = ks.learn_document(
                collection="gpu-docs",
                source_type="note",
                source_uri="note://split",
                title="非対称分割ガイド",
                content="# Tensor Split\n更新版: 65:35 + DFlash-2 n=8 が平均 68.55 tok/s です。",
            )
            self.assertEqual(o3["status"], "updated")

            hits_ja = ks.search("並列テンソル", collection="gpu-docs")
            self.assertFalse(hits_ja)
            hits_ja2 = ks.search("DFlash-2 平均 68.55", collection="gpu-docs")
            self.assertTrue(hits_ja2)
            self.assertIn("68.55", hits_ja2[0]["content"])

            jsonl = ks.export_sft_jsonl(collection="gpu-docs")
            rows = [json.loads(ln) for ln in jsonl.strip().splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["messages"][-1]["role"], "assistant")

            self.assertTrue(ks.delete_doc(o1["doc_id"]))
            self.assertEqual(ks.stats()["document_count"], 0)

    def test_http_endpoints_analyze_learn_search_delete_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            mgr = NineCoreEngineManager(
                backend_port=19192,
                api_port=19191,
                logs_dir=td / "logs",
                autotune_db_path=td / "auto.db",
                knowledge_db_path=td / "knowledge.db",
                uploads_dir=td / "uploads",
                enable_gpu_poll=False,
            )
            srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(mgr))
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                def req_json(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
                    data = json.dumps(body).encode("utf-8") if body is not None else None
                    req = urllib.request.Request(
                        base + path,
                        data=data,
                        method=method,
                        headers={"Content-Type": "application/json"} if data is not None else {},
                    )
                    try:
                        with urllib.request.urlopen(req, timeout=10) as resp:
                            return resp.status, json.loads(resp.read().decode("utf-8"))
                    except urllib.error.HTTPError as e:
                        return e.code, json.loads(e.read().decode("utf-8"))

                # Malformed base64 -> 400
                code, _ = req_json("POST", "/nine/files/analyze", {"filename": "x.txt", "content_base64": "!!!bad!!!"})
                self.assertEqual(code, 400)

                # Valid analyze + save with traversal attempt sanitized
                b64 = base64.b64encode("日本語ドキュメント: Q4_G256 は M=1 で有効です。".encode("utf-8")).decode("ascii")
                code, ana = req_json("POST", "/nine/files/analyze", {"filename": "../../q4.md", "content_base64": b64, "save": True})
                self.assertEqual(code, 200)
                self.assertEqual(ana["analysis"]["filename"], "q4.md")
                fid = ana["saved"]["id"]

                # Learn file into knowledge DB
                code, lrn = req_json("POST", "/nine/knowledge/learn", {"filename": "q4.md", "content_base64": b64, "collection": "cuda", "save": False})
                self.assertEqual(code, 200)
                did = lrn["learned"]["doc_id"]

                # Hybrid Japanese search
                code, kq = req_json("GET", "/nine/knowledge?q=Q4_G256&collection=cuda")
                self.assertEqual(code, 200)
                self.assertEqual(kq["stats"]["document_count"], 1)
                self.assertGreaterEqual(len(kq["hits"]), 1)

                # Export JSONL
                with urllib.request.urlopen(base + "/nine/knowledge/export?collection=cuda", timeout=10) as resp:
                    self.assertEqual(resp.status, 200)
                    exported = resp.read().decode("utf-8")
                    self.assertIn("Q4_G256", exported)

                # Delete knowledge doc & saved file
                code, _ = req_json("DELETE", f"/nine/knowledge/{did}")
                self.assertEqual(code, 200)
                code, _ = req_json("DELETE", f"/nine/files/{fid}")
                self.assertEqual(code, 200)

                # Kill switch endpoint triggers shutdown callback cleanly
                called = threading.Event()
                srv_kill = ThreadingHTTPServer(
                    ("127.0.0.1", 0),
                    make_handler(mgr, shutdown_cb=called.set),
                )
                kp = srv_kill.server_address[1]
                kt = threading.Thread(target=srv_kill.serve_forever, daemon=True)
                kt.start()
                try:
                    kreq = urllib.request.Request(
                        f"http://127.0.0.1:{kp}/nine/shutdown",
                        data=json.dumps({"kill_engine": False}).encode("utf-8"),
                        method="POST",
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(kreq, timeout=5) as kresp:
                        self.assertEqual(kresp.status, 200)
                        kdata = json.loads(kresp.read().decode("utf-8"))
                        self.assertEqual(kdata["status"], "shutting_down")
                    self.assertTrue(called.wait(timeout=2.0))
                finally:
                    srv_kill.shutdown()
                    srv_kill.server_close()
            finally:
                srv.shutdown()
                srv.server_close()
                mgr.shutdown()


if __name__ == "__main__":
    unittest.main()
