"""File attachment parsing, structural analysis, and local-first hybrid knowledge store for NINE-Core.

Scope & Honesty:
- Supports text/code/config/Markdown/CSV/TSV/JSON/HTML, Office OOXML (.docx/.xlsx/.pptx),
  PDF (.pdf, pure-Python stream extraction with explicit quality status), images
  (.png/.jpg/.jpeg/.webp/.gif/.bmp via Pillow when available), and 3D/model headers
  (.stl/.glb/.obj/.ply/.gguf/.blend).
- "Learning" (知識学習) stores chunked text into a local SQLite WAL knowledge base
  (`profiles/knowledge.db`) indexed by both FTS5 BM25 and 256-dim L2-normalized
  Japanese/English hybrid vectors, enabling immediate RAG retrieval without altering
  read-only GGUF model weights. Also exports chat-SFT JSONL for optional external LoRA training.
"""

from __future__ import annotations

import base64
import csv
import gzip
import hashlib
import html.parser
import io
import json
import math
import mimetypes
import re
import sqlite3
import struct
import threading
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from PIL import Image, ImageOps
except Exception:  # pragma: no cover
    Image = None  # type: ignore[assignment]
    ImageOps = None  # type: ignore[assignment]

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MiB decoded
MAX_INLINE_IMAGE_BYTES = 4 * 1024 * 1024  # 4 MiB for base64 Vision chat messages
MAX_EXTRACT_CHARS = 250_000
MAX_ZIP_ENTRIES = 200
MAX_ZIP_EXTRACTED_BYTES = 16 * 1024 * 1024
HYBRID_DIM = 256
HYBRID_MODEL_NAME = "local-hybrid-cjk-v1"
DEFAULT_CHUNK_CHARS = 900
DEFAULT_CHUNK_OVERLAP = 160

TEXT_EXTS = {
    ".txt", ".md", ".markdown", ".rst", ".log", ".csv", ".tsv", ".json", ".jsonl",
    ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".env", ".xml", ".svg",
    ".html", ".htm", ".css", ".scss", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx",
    ".py", ".pyw", ".rs", ".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".cu", ".cuh",
    ".cs", ".java", ".kt", ".go", ".rb", ".php", ".swift", ".sql", ".sh", ".bash",
    ".ps1", ".psm1", ".bat", ".cmd", ".scad", ".cmake", ".gradle", ".proto", ".graphql",
    ".tex", ".bib", ".diff", ".patch",
}

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
OFFICE_EXTS = {".docx", ".xlsx", ".pptx"}
MODEL3D_EXTS = {".stl", ".glb", ".obj", ".ply", ".gguf", ".blend"}

LANG_BY_EXT = {
    ".py": "python", ".pyw": "python", ".rs": "rust", ".js": "javascript", ".mjs": "javascript",
    ".ts": "typescript", ".tsx": "tsx", ".jsx": "jsx", ".c": "c", ".h": "c",
    ".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".cu": "cuda", ".cuh": "cuda",
    ".cs": "csharp", ".java": "java", ".go": "go", ".ps1": "powershell", ".psm1": "powershell",
    ".sh": "bash", ".bash": "bash", ".bat": "batch", ".cmd": "batch", ".sql": "sql",
    ".scad": "openscad", ".md": "markdown", ".markdown": "markdown", ".json": "json",
    ".jsonl": "jsonl", ".yaml": "yaml", ".yml": "yaml", ".toml": "toml",
    ".csv": "csv", ".tsv": "tsv", ".html": "html", ".htm": "html", ".xml": "xml",
    ".css": "css", ".diff": "diff", ".patch": "diff",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def sanitize_filename(name: str) -> str:
    base = Path(str(name or "attachment.bin").replace("\\", "/")).name
    base = re.sub(r'[\x00-\x1f\x7f<>:"/\\|?*]+', "_", base).strip().strip(".")
    if not base or base in (".", ".."):
        base = "attachment.bin"
    if len(base) > 120:
        stem = Path(base).stem[:80]
        ext = Path(base).suffix[:16]
        base = f"{stem}{ext}"
    return base


def normalize_collection(raw: str | None) -> str:
    cleaned = re.sub(r"[\s/\\]+", "-", (raw or "default").strip().lower())
    cleaned = re.sub(r"[^a-z0-9_-]", "_", cleaned)[:48].strip("-_")
    return cleaned or "default"


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u3000" <= ch <= "\u9fff" or "\uf900" <= ch <= "\ufaff" or "\uff00" <= ch <= "\uffef")
    ascii_other = len(text) - cjk
    return max(1, int(math.ceil(cjk * 1.05 + ascii_other * 0.28)))


def _decode_text_bytes(data: bytes) -> tuple[str, str]:
    if data.startswith(b"\xef\xbb\xbf"):
        return data[3:].decode("utf-8", errors="replace"), "utf-8-bom"
    try:
        return data.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        pass
    for enc in ("cp932", "shift_jis", "latin-1"):
        try:
            return data.decode(enc), enc
        except Exception:
            continue
    return data.decode("utf-8", errors="replace"), "utf-8-lossy"


class _HtmlTextExtractor(html.parser.HTMLParser):
    _SKIP_TAGS = {"script", "style", "noscript", "svg"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.headings: list[str] = []
        self._in_heading = False
        self._heading_buf: list[str] = []
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        low = tag.lower()
        if low in self._SKIP_TAGS:
            self._skip += 1
        elif low == "title":
            self._in_title = True
        elif low in ("h1", "h2", "h3", "h4"):
            self._in_heading = True
            self._heading_buf = []
            self.parts.append("\n" + ("#" * int(low[1])) + " ")
        elif low in ("p", "div", "br", "li", "tr", "section", "article"):
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low in self._SKIP_TAGS and self._skip > 0:
            self._skip -= 1
        elif low == "title":
            self._in_title = False
        elif low in ("h1", "h2", "h3", "h4") and self._in_heading:
            self._in_heading = False
            h = "".join(self._heading_buf).strip()
            if h:
                self.headings.append(h[:100])
            self.parts.append("\n")
        elif low in ("td", "th"):
            self.parts.append(" | ")

    def handle_data(self, data: str) -> None:
        if self._skip > 0:
            return
        if self._in_title:
            self.title_parts.append(data)
        if self._in_heading:
            self._heading_buf.append(data)
        self.parts.append(data)


def _extract_outline(text: str, lang: str) -> list[str]:
    out: list[str] = []
    patterns: list[re.Pattern[str]] = []
    if lang == "markdown":
        patterns = [re.compile(r"^(#{1,4}\s+.+)$")]
    elif lang == "python":
        patterns = [re.compile(r"^\s*((?:async\s+)?def\s+\w+\s*\(|class\s+\w+)")]
    elif lang == "rust":
        patterns = [re.compile(r"^\s*((?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:fn|struct|enum|trait|impl)\s+[A-Za-z0-9_<>:]+)")]
    elif lang in ("javascript", "typescript", "jsx", "tsx"):
        patterns = [re.compile(r"^\s*((?:export\s+)?(?:async\s+)?(?:function|class|interface|type)\s+[A-Za-z0-9_]+)")]
    elif lang in ("c", "cpp", "cuda", "csharp", "java", "go"):
        patterns = [re.compile(r"^\s*((?:__global__|__device__|struct|class|enum|func|type|namespace)\s+[A-Za-z0-9_]+)")]
    elif lang == "powershell":
        patterns = [re.compile(r"^\s*(function\s+[A-Za-z0-9_-]+)", re.IGNORECASE)]
    elif lang == "openscad":
        patterns = [re.compile(r"^\s*((?:module|function)\s+[A-Za-z0-9_]+)")]
    if not patterns:
        return out
    for idx, line in enumerate(text.splitlines(), 1):
        for pat in patterns:
            m = pat.match(line)
            if m:
                out.append(f"L{idx}: {m.group(1).strip()[:96]}")
                break
        if len(out) >= 40:
            break
    return out


def _analyze_csv(text: str, delimiter: str) -> dict[str, Any]:
    rows: list[list[str]] = []
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    for row in reader:
        if any(cell.strip() for cell in row):
            rows.append(row)
        if len(rows) >= 5001:
            break
    if not rows:
        return {"rows": 0, "columns": 0, "schema": []}
    header = rows[0]
    data_rows = rows[1:]
    col_count = max(len(r) for r in rows[:20])
    schema: list[dict[str, Any]] = []
    for ci in range(min(col_count, 32)):
        cname = header[ci].strip() if ci < len(header) else f"col_{ci + 1}"
        samples = [r[ci].strip() for r in data_rows[:200] if ci < len(r) and r[ci].strip() != ""]
        col_type = "empty"
        if samples:
            if all(re.fullmatch(r"[-+]?\d+", s) for s in samples):
                col_type = "int"
            elif all(re.fullmatch(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", s) for s in samples):
                col_type = "float"
            elif all(s.lower() in ("true", "false", "0", "1", "yes", "no") for s in samples):
                col_type = "bool"
            else:
                col_type = "text"
        schema.append({"name": cname[:64], "type": col_type, "sample": samples[0][:48] if samples else ""})
    return {
        "rows": len(data_rows),
        "rows_capped": len(rows) >= 5001,
        "columns": col_count,
        "schema": schema,
        "preview_rows": data_rows[:5],
    }


def _json_depth(val: Any, cur: int = 1) -> int:
    if isinstance(val, dict):
        return max((_json_depth(v, cur + 1) for v in val.values()), default=cur)
    if isinstance(val, list):
        return max((_json_depth(v, cur + 1) for v in val[:50]), default=cur)
    return cur


def _safe_zip_read(zf: zipfile.ZipFile, name: str, budget: list[int]) -> bytes:
    info = zf.getinfo(name)
    if info.file_size > MAX_ZIP_EXTRACTED_BYTES or budget[0] + info.file_size > MAX_ZIP_EXTRACTED_BYTES:
        raise ValueError("ZIP expanded size limit exceeded")
    raw = zf.read(info)
    budget[0] += len(raw)
    if budget[0] > MAX_ZIP_EXTRACTED_BYTES:
        raise ValueError("ZIP expanded size limit exceeded")
    return raw


def _xml_local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _parse_ooxml(data: bytes, ext: str) -> tuple[str, dict[str, Any], str]:
    with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
        names = zf.namelist()
        if len(names) > MAX_ZIP_ENTRIES:
            raise ValueError(f"ZIP entry limit exceeded ({len(names)} > {MAX_ZIP_ENTRIES})")
        budget = [0]
        if ext == ".docx":
            if "word/document.xml" not in names:
                raise ValueError("Missing word/document.xml")
            root = ET.fromstring(_safe_zip_read(zf, "word/document.xml", budget))
            paras: list[str] = []
            tables = 0
            for el in root.iter():
                lt = _xml_local_tag(el.tag)
                if lt == "tbl":
                    tables += 1
                elif lt == "p":
                    t_parts = [sub.text for sub in el.iter() if _xml_local_tag(sub.tag) == "t" and sub.text]
                    line = "".join(t_parts).strip()
                    if line:
                        paras.append(line)
            text = "\n".join(paras)
            return text, {"paragraphs": len(paras), "tables": tables}, "ok" if text else "empty"

        if ext == ".xlsx":
            shared: list[str] = []
            if "xl/sharedStrings.xml" in names:
                sroot = ET.fromstring(_safe_zip_read(zf, "xl/sharedStrings.xml", budget))
                for si in sroot.iter():
                    if _xml_local_tag(si.tag) == "si":
                        shared.append("".join(t.text or "" for t in si.iter() if _xml_local_tag(t.tag) == "t"))
            sheet_names: list[str] = []
            if "xl/workbook.xml" in names:
                wroot = ET.fromstring(_safe_zip_read(zf, "xl/workbook.xml", budget))
                for el in wroot.iter():
                    if _xml_local_tag(el.tag) == "sheet" and el.attrib.get("name"):
                        sheet_names.append(el.attrib["name"])
            sheet_files = sorted(n for n in names if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n))
            blocks: list[str] = []
            total_rows = 0
            for s_idx, sf in enumerate(sheet_files[:20]):
                title = sheet_names[s_idx] if s_idx < len(sheet_names) else Path(sf).stem
                sroot = ET.fromstring(_safe_zip_read(zf, sf, budget))
                s_lines = [f"## Sheet: {title}"]
                r_count = 0
                for row in sroot.iter():
                    if _xml_local_tag(row.tag) != "row":
                        continue
                    vals: list[str] = []
                    for c in row:
                        if _xml_local_tag(c.tag) != "c":
                            continue
                        ctype = c.attrib.get("t", "")
                        if ctype == "inlineStr":
                            vals.append("".join(t.text or "" for t in c.iter() if _xml_local_tag(t.tag) == "t"))
                        else:
                            v_el = next((ch for ch in c if _xml_local_tag(ch.tag) == "v"), None)
                            if v_el is None or v_el.text is None:
                                vals.append("")
                            elif ctype == "s":
                                try:
                                    vals.append(shared[int(v_el.text)])
                                except Exception:
                                    vals.append(v_el.text)
                            else:
                                vals.append(v_el.text)
                    if any(v.strip() for v in vals):
                        s_lines.append(" | ".join(v.replace("\n", " ") for v in vals))
                        r_count += 1
                    if r_count >= 500:
                        s_lines.append("... (rows capped at 500 per sheet)")
                        break
                total_rows += r_count
                blocks.append("\n".join(s_lines))
            text = "\n\n".join(blocks)
            return text, {"sheets": len(sheet_files), "sheet_names": sheet_names[:20], "rows": total_rows}, "ok" if text else "empty"

        if ext == ".pptx":
            slides = sorted(
                (n for n in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
                key=lambda s: int(re.findall(r"\d+", s)[-1]),
            )
            blocks = []
            for idx, sf in enumerate(slides[:100], 1):
                sroot = ET.fromstring(_safe_zip_read(zf, sf, budget))
                texts = [t.text.strip() for t in sroot.iter() if _xml_local_tag(t.tag) == "t" and t.text and t.text.strip()]
                if texts:
                    blocks.append(f"## Slide {idx}\n" + "\n".join(texts))
            text = "\n\n".join(blocks)
            return text, {"slides": len(slides)}, "ok" if text else "empty"

    return "", {}, "unsupported"


def _unescape_pdf_literal(raw: bytes) -> str:
    out = bytearray()
    i = 0
    n = len(raw)
    while i < n:
        b = raw[i]
        if b == 0x5C and i + 1 < n:  # backslash
            nxt = raw[i + 1]
            if nxt in b"()\\":
                out.append(nxt)
                i += 2
            elif nxt == ord("n"):
                out.append(0x0A)
                i += 2
            elif nxt == ord("r"):
                out.append(0x0D)
                i += 2
            elif nxt == ord("t"):
                out.append(0x09)
                i += 2
            elif nxt in b"01234567":
                oct_digits = bytes([nxt])
                j = i + 2
                while j < n and len(oct_digits) < 3 and raw[j] in b"01234567":
                    oct_digits += bytes([raw[j]])
                    j += 1
                out.append(int(oct_digits, 8) & 0xFF)
                i = j
            elif nxt in (0x0A, 0x0D):
                i += 2
                if nxt == 0x0D and i < n and raw[i] == 0x0A:
                    i += 1
            else:
                out.append(nxt)
                i += 2
        else:
            out.append(b)
            i += 1
    if out.startswith(b"\xfe\xff"):
        return out[2:].decode("utf-16-be", errors="replace")
    try:
        return out.decode("utf-8")
    except UnicodeDecodeError:
        return out.decode("latin-1", errors="replace")


def _decode_pdf_hex(hex_bytes: bytes) -> str:
    cleaned = re.sub(rb"\s+", b"", hex_bytes)
    if len(cleaned) % 2 == 1:
        cleaned += b"0"
    try:
        raw = bytes.fromhex(cleaned.decode("ascii"))
    except Exception:
        return ""
    if raw.startswith(b"\xfe\xff"):
        return raw[2:].decode("utf-16-be", errors="replace")
    return raw.decode("latin-1", errors="replace")


def _extract_pdf_text_from_content(content: bytes) -> list[str]:
    pieces: list[str] = []
    for bt in re.finditer(rb"BT\b(.*?)\bET\b", content, re.DOTALL):
        block = bt.group(1)
        # Extract literal strings followed by Tj / ' / "
        for m in re.finditer(rb"\((?:\\.|[^\\()])*\)\s*(?:Tj|'|\")", block):
            lit = m.group(0).rsplit(b")", 1)[0][1:]
            s = _unescape_pdf_literal(lit)
            if s.strip():
                pieces.append(s)
        # Extract hex strings followed by Tj
        for m in re.finditer(rb"<([0-9A-Fa-f\s]+)>\s*Tj", block):
            s = _decode_pdf_hex(m.group(1))
            if s.strip():
                pieces.append(s)
        # Extract TJ arrays
        for m in re.finditer(rb"\[(.*?)\]\s*TJ", block, re.DOTALL):
            arr = m.group(1)
            buf: list[str] = []
            for tok in re.finditer(rb"\((?:\\.|[^\\()])*\)|<([0-9A-Fa-f\s]+)>|(-?\d+(?:\.\d+)?)", arr):
                t = tok.group(0)
                if t.startswith(b"("):
                    buf.append(_unescape_pdf_literal(t[1:-1]))
                elif tok.group(1) is not None:
                    buf.append(_decode_pdf_hex(tok.group(1)))
                elif tok.group(2) is not None:
                    try:
                        if float(tok.group(2)) < -180:
                            buf.append(" ")
                    except Exception:
                        pass
            joined = "".join(buf).strip()
            if joined:
                pieces.append(joined)
        pieces.append("\n")
    return pieces


def _parse_pdf(data: bytes) -> tuple[str, dict[str, Any], str, str]:
    pages = len(re.findall(rb"/Type\s*/Page\b(?!s)", data))
    title = ""
    author = ""
    tm = re.search(rb"/Title\s*\((?:\\.|[^\\()])*\)", data)
    if tm:
        title = _unescape_pdf_literal(tm.group(0).split(b"(", 1)[1][:-1]).strip()[:160]
    am = re.search(rb"/Author\s*\((?:\\.|[^\\()])*\)", data)
    if am:
        author = _unescape_pdf_literal(am.group(0).split(b"(", 1)[1][:-1]).strip()[:120]

    chunks: list[str] = []
    stream_count = 0
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, re.DOTALL):
        stream_count += 1
        if stream_count > 300:
            break
        raw = m.group(1)
        hdr = data[max(0, m.start() - 256):m.start()]
        if b"/Image" in hdr and b"/Subtype" in hdr:
            continue
        decoded = raw
        if b"/FlateDecode" in hdr:
            try:
                decoded = zlib.decompress(raw, 15, MAX_ZIP_EXTRACTED_BYTES)
                if len(decoded) > 2 * 1024 * 1024:
                    continue
            except Exception:
                continue
        if b"BT" in decoded and b"ET" in decoded:
            chunks.extend(_extract_pdf_text_from_content(decoded))
        if sum(len(c) for c in chunks) > MAX_EXTRACT_CHARS:
            break

    text = re.sub(r"[ \t]{2,}", " ", "".join(chunks))
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    stats = {"pages": pages, "streams": stream_count, "title": title, "author": author}
    printable = sum(1 for c in text if c.isprintable() or c in "\n\t")
    ratio = (printable / len(text)) if text else 0.0
    if not text:
        return (
            "",
            stats,
            "scanned_or_encoded",
            "PDF からテキストを直接抽出できませんでした（スキャン画像 PDF または独自フォントエンコーディングの可能性があります）。",
        )
    if ratio < 0.75:
        return (
            text[:MAX_EXTRACT_CHARS],
            stats,
            "partial",
            "PDF の一部がカスタムフォント符号化のため文字化けしている可能性があります。",
        )
    return text[:MAX_EXTRACT_CHARS], stats, "ok", ""


def _parse_image(data: bytes, mime_type: str) -> tuple[dict[str, Any], str | None, str]:
    stats: dict[str, Any] = {"mime_type": mime_type}
    data_url: str | None = None
    note = ""
    if Image is not None:
        try:
            with Image.open(io.BytesIO(data)) as im:
                stats["format"] = im.format or ""
                stats["width"] = im.width
                stats["height"] = im.height
                stats["mode"] = im.mode
                stats["aspect_ratio"] = round(im.width / max(1, im.height), 3)
                try:
                    exif = im.getexif()
                    stats["has_exif"] = bool(exif and len(exif) > 0)
                except Exception:
                    stats["has_exif"] = False
                if len(data) <= MAX_INLINE_IMAGE_BYTES:
                    b64 = base64.b64encode(data).decode("ascii")
                    data_url = f"data:{mime_type};base64,{b64}"
                else:
                    # Downscale safely for Vision inline chat preview
                    work = ImageOps.exif_transpose(im).convert("RGB")
                    work.thumbnail((1536, 1536))
                    buf = io.BytesIO()
                    work.save(buf, format="JPEG", quality=85)
                    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                    data_url = f"data:image/jpeg;base64,{b64}"
                    note = "元画像が 4 MiB を超えるため Vision 送信プレビュー用に 1536px JPEG へ自動縮小しました（保存元ファイルは原本）。"
        except Exception as exc:
            note = f"画像メタデータ解析に失敗しました: {exc}"
    else:
        if len(data) <= MAX_INLINE_IMAGE_BYTES:
            data_url = f"data:{mime_type};base64,{base64.b64encode(data).decode('ascii')}"
        note = "Pillow が利用不可のため簡易解析のみ実施しました。"
    return stats, data_url, note


try:
    from compression import zstd as _stdlib_zstd  # Python 3.14+
except Exception:  # pragma: no cover
    _stdlib_zstd = None  # type: ignore[assignment]

MAX_BLEND_PEEK_BYTES = 256 * 1024  # Bounded header decompression against zstd/gzip bombs


def inspect_blend_header(data: bytes) -> dict[str, Any]:
    """Detects uncompressed, gzip, and Zstandard-compressed .blend headers safely with bounded peek."""
    if not data:
        return {"is_blend": False, "compression": "none", "error": "empty_file"}

    raw_head = b""
    compression = "none"
    if data[:7] == b"BLENDER":
        raw_head = data[:64]
        compression = "none"
    elif data[:2] == b"\x1f\x8b":
        compression = "gzip"
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(data), mode="rb") as gf:
                raw_head = gf.read(64)
        except Exception as exc:
            return {"is_blend": False, "compression": "gzip", "error": f"gzip_decode_failed: {exc}"}
    elif data[:4] == b"\x28\xb5\x2f\xfd":
        compression = "zstd"
        if _stdlib_zstd is not None:
            try:
                dec = _stdlib_zstd.ZstdDecompressor()
                raw_head = dec.decompress(data[: min(len(data), MAX_BLEND_PEEK_BYTES)], max_length=64)
            except Exception as exc:
                return {"is_blend": False, "compression": "zstd", "error": f"zstd_decode_failed: {exc}"}
        else:
            return {
                "is_blend": True,
                "compression": "zstd",
                "blender_version": "unknown",
                "header": "",
                "support_level": "header_only",
                "note": "Python compression.zstd unavailable; Zstandard magic detected (requires Blender CLI or Python 3.14).",
            }
    else:
        return {"is_blend": False, "compression": "unknown", "magic_hex": data[:16].hex(" ")}

    if raw_head[:7] != b"BLENDER":
        return {"is_blend": False, "compression": compression, "error": "not_blender_magic_after_decompress"}

    hdr_str = raw_head[:24].decode("ascii", errors="replace")
    vm = re.search(r"v(\d{2})(\d{2})", hdr_str)
    if vm:
        bver = f"{int(vm.group(1))}.{int(vm.group(2))}"
    else:
        vm2 = re.search(r"v(\d)(\d{2})", hdr_str)
        bver = f"{int(vm2.group(1))}.{int(vm2.group(2))}" if vm2 else "unknown"
    return {
        "is_blend": True,
        "compression": compression,
        "blender_version": bver,
        "header": hdr_str[:17],
        "support_level": "header_only",
        "note": "Header decoded in NINE-Core; full bpy scene/rig/animation structural extraction runs in NINE-Agent.",
    }


def _parse_3d_or_binary(data: bytes, ext: str) -> tuple[dict[str, Any], str]:
    if ext == ".stl":
        if data[:5].lower() == b"solid" and b"facet normal" in data[:1024].lower():
            txt = data.decode("utf-8", errors="ignore")
            tris = len(re.findall(r"\bfacet\s+normal\b", txt, re.IGNORECASE))
            verts = [tuple(map(float, m.groups())) for m in re.finditer(r"vertex\s+([-+eE0-9.]+)\s+([-+eE0-9.]+)\s+([-+eE0-9.]+)", txt)]
            stats: dict[str, Any] = {"format": "STL (ASCII)", "triangles": tris}
            if verts:
                xs, ys, zs = zip(*verts)
                stats["bbox_mm"] = {
                    "min": [round(min(xs), 3), round(min(ys), 3), round(min(zs), 3)],
                    "max": [round(max(xs), 3), round(max(ys), 3), round(max(zs), 3)],
                    "size": [round(max(xs) - min(xs), 3), round(max(ys) - min(ys), 3), round(max(zs) - min(zs), 3)],
                }
            return stats, f"STL ASCII: triangles={tris}"
        if len(data) >= 84:
            tris = struct.unpack_from("<I", data, 80)[0]
            if 84 + tris * 50 <= len(data):
                mn = [float("inf")] * 3
                mx = [float("-inf")] * 3
                off = 84
                sample_step = max(1, tris // 10_000)
                for i in range(0, tris, sample_step):
                    base = off + i * 50 + 12
                    for v in range(3):
                        x, y, z = struct.unpack_from("<fff", data, base + v * 12)
                        mn[0], mn[1], mn[2] = min(mn[0], x), min(mn[1], y), min(mn[2], z)
                        mx[0], mx[1], mx[2] = max(mx[0], x), max(mx[1], y), max(mx[2], z)
                return {
                    "format": "STL (Binary)",
                    "triangles": tris,
                    "bbox": {
                        "min": [round(v, 3) for v in mn],
                        "max": [round(v, 3) for v in mx],
                        "size": [round(mx[i] - mn[i], 3) for i in range(3)],
                    },
                }, f"STL Binary: triangles={tris}"

    if ext == ".glb" and len(data) >= 20 and data[:4] == b"glTF":
        ver, total_len, chunk_len, chunk_type = struct.unpack_from("<IIII", data, 4)
        stats: dict[str, Any] = {"format": "GLB (glTF Binary)", "version": ver, "total_length": total_len}
        if chunk_type == 0x4E4F534A and 20 + chunk_len <= len(data):
            try:
                j = json.loads(data[20:20 + chunk_len].decode("utf-8", errors="ignore"))
                stats["nodes"] = len(j.get("nodes", []))
                stats["meshes"] = len(j.get("meshes", []))
                stats["materials"] = len(j.get("materials", []))
                stats["animations"] = len(j.get("animations", []))
                stats["skins"] = len(j.get("skins", []))
                stats["textures"] = len(j.get("textures", []))
                stats["node_names"] = [str(n.get("name", "")) for n in j.get("nodes", []) if n.get("name")][:60]
                stats["material_names"] = [str(m.get("name", "")) for m in j.get("materials", []) if m.get("name")][:60]
                stats["animation_names"] = [str(a.get("name", "")) for a in j.get("animations", []) if a.get("name")][:60]
            except Exception:
                pass
        return stats, f"GLB v{ver}: meshes={stats.get('meshes', '?')}, nodes={stats.get('nodes', '?')}, materials={stats.get('materials', '?')}, animations={stats.get('animations', '?')}"

    if ext == ".obj":
        txt, _ = _decode_text_bytes(data)
        vs = sum(1 for ln in txt.splitlines() if ln.startswith("v "))
        fs = sum(1 for ln in txt.splitlines() if ln.startswith("f "))
        return {"format": "OBJ", "vertices": vs, "faces": fs}, f"OBJ: vertices={vs}, faces={fs}"

    if ext == ".ply":
        hdr = data[:4096].decode("ascii", errors="ignore")
        vm = re.search(r"element\s+vertex\s+(\d+)", hdr)
        fm = re.search(r"element\s+face\s+(\d+)", hdr)
        v = int(vm.group(1)) if vm else 0
        f = int(fm.group(1)) if fm else 0
        return {"format": "PLY", "vertices": v, "faces": f}, f"PLY: vertices={v}, faces={f}"

    if ext == ".gguf" and len(data) >= 24 and data[:4] == b"GGUF":
        ver, n_tensors, n_kv = struct.unpack_from("<IQQ", data, 4)
        return {
            "format": "GGUF",
            "version": ver,
            "tensor_count": n_tensors,
            "kv_count": n_kv,
        }, f"GGUF v{ver}: tensors={n_tensors}, kv={n_kv}"

    if ext == ".blend" or data[:7] == b"BLENDER" or data[:4] == b"\x28\xb5\x2f\xfd":
        binfo = inspect_blend_header(data)
        if binfo.get("is_blend"):
            return (
                {
                    "format": "Blender Scene",
                    "compression": binfo.get("compression", "none"),
                    "blender_version": binfo.get("blender_version", "unknown"),
                    "header": binfo.get("header", ""),
                    "support_level": binfo.get("support_level", "header_only"),
                    "note": binfo.get("note", ""),
                },
                f"Blender .blend ファイル (ver={binfo.get('blender_version', 'unknown')}, compression={binfo.get('compression', 'none')})",
            )

    return {
        "format": "binary",
        "magic_hex": data[:16].hex(" "),
    }, f"バイナリファイル ({len(data)} bytes)"


def analyze_file_bytes(filename: str, data: bytes, mime_type: str | None = None) -> dict[str, Any]:
    """Parses and analyzes any supported attachment into a structured JSON report."""
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    guessed_mime = mime_type or mimetypes.guess_type(safe_name)[0] or "application/octet-stream"
    sha256 = hashlib.sha256(data).hexdigest()

    result: dict[str, Any] = {
        "filename": safe_name,
        "ext": ext,
        "mime_type": guessed_mime,
        "size_bytes": len(data),
        "sha256": sha256,
        "kind": "binary",
        "extraction_status": "none",
        "extraction_note": "",
        "truncated": False,
        "stats": {},
        "outline": [],
        "summary": "",
        "text_extracted": "",
        "preview": "",
        "image_data_url": None,
    }

    if ext in IMAGE_EXTS or guessed_mime.startswith("image/"):
        result["kind"] = "image"
        img_stats, data_url, note = _parse_image(data, guessed_mime if guessed_mime.startswith("image/") else f"image/{ext.lstrip('.') or 'png'}")
        result["stats"] = img_stats
        result["image_data_url"] = data_url
        result["extraction_status"] = "vision_ready" if data_url else "metadata_only"
        result["extraction_note"] = note
        w = img_stats.get("width", "?")
        h = img_stats.get("height", "?")
        result["summary"] = f"画像 {safe_name} ({img_stats.get('format', ext)}, {w}x{h}, {len(data):,} B)"
        return result

    if ext in OFFICE_EXTS:
        result["kind"] = "document"
        try:
            text, o_stats, status = _parse_ooxml(data, ext)
            if len(text) > MAX_EXTRACT_CHARS:
                text = text[:MAX_EXTRACT_CHARS]
                result["truncated"] = True
            result["text_extracted"] = text
            result["preview"] = text[:1200]
            result["stats"] = {**o_stats, "chars": len(text), "est_tokens": estimate_tokens(text)}
            result["extraction_status"] = status
            result["summary"] = f"Office 文書 {safe_name} ({ext}, {len(text):,} 文字, 約 {estimate_tokens(text):,} tok)"
        except Exception as exc:
            result["extraction_status"] = "error"
            result["extraction_note"] = f"Office 解析エラー: {exc}"
            result["summary"] = f"Office 文書 {safe_name} (解析エラー)"
        return result

    if ext == ".pdf":
        result["kind"] = "pdf"
        text, p_stats, status, note = _parse_pdf(data)
        result["text_extracted"] = text
        result["preview"] = text[:1200]
        result["stats"] = {**p_stats, "chars": len(text), "est_tokens": estimate_tokens(text)}
        result["extraction_status"] = status
        result["extraction_note"] = note
        result["summary"] = f"PDF {safe_name} ({p_stats.get('pages', '?')} ページ, 抽出 {len(text):,} 文字 / 約 {estimate_tokens(text):,} tok)"
        return result

    if ext in MODEL3D_EXTS:
        result["kind"] = "model3d"
        m_stats, desc = _parse_3d_or_binary(data, ext)
        result["stats"] = m_stats
        fmt = str(m_stats.get("format", ""))
        if fmt == "binary":
            result["extraction_status"] = "unsupported"
            result["support_level"] = "unsupported"
            result["summary"] = f"{safe_name} — {desc}"
            return result
        is_struct = fmt in ("GLB (glTF Binary)", "STL (Binary)", "OBJ", "PLY", "GGUF")
        sup_lvl = "structural" if is_struct else str(m_stats.get("support_level", "header_only"))
        result["support_level"] = sup_lvl
        result["extraction_status"] = "ok" if is_struct else "header_only"
        desc_lines = [f"# 3D/Model Artifact: {safe_name}", f"Format: {fmt}", f"Summary: {desc}"]
        for key in ("blender_version", "compression", "meshes", "nodes", "materials", "animations", "skins", "triangles", "vertices", "faces", "bbox", "node_names", "material_names", "animation_names", "tensor_count", "kv_count"):
            if key in m_stats and m_stats[key] not in (None, [], ""):
                desc_lines.append(f"{key}: {m_stats[key]}")
        if m_stats.get("note"):
            desc_lines.append(f"Note: {m_stats['note']}")
        sem_text = "\n".join(desc_lines)
        result["text_extracted"] = sem_text
        result["preview"] = sem_text[:1200]
        result["knowledge_artifact"] = {
            "source": safe_name,
            "source_hash": sha256,
            "analyzer": "nine_core_file_intel",
            "support_level": sup_lvl,
            "extraction_status": result["extraction_status"],
            "structured_data": m_stats,
            "semantic_description": sem_text,
            "operation_kind": "analysis_artifact",
            "model_weights_modified": False,
        }
        result["summary"] = f"{safe_name} — {desc}"
        return result

    is_text = ext in TEXT_EXTS or guessed_mime.startswith("text/") or (b"\x00" not in data[:4096])
    if is_text:
        text, enc = _decode_text_bytes(data)
        lang = LANG_BY_EXT.get(ext, "text")
        lines = text.splitlines()
        stats: dict[str, Any] = {
            "encoding": enc,
            "language": lang,
            "lines": len(lines),
            "chars": len(text),
            "words": len(re.findall(r"\S+", text)),
            "est_tokens": estimate_tokens(text),
        }
        outline: list[str] = _extract_outline(text, lang)
        extracted = text
        if ext in (".csv", ".tsv"):
            result["kind"] = "table"
            delim = "\t" if ext == ".tsv" else ","
            stats["table"] = _analyze_csv(text, delim)
            result["summary"] = f"表データ {safe_name} ({stats['table']['rows']} 行 × {stats['table']['columns']} 列, 約 {stats['est_tokens']:,} tok)"
        elif ext == ".json":
            result["kind"] = "structured"
            try:
                parsed = json.loads(text)
                jinfo: dict[str, Any] = {"valid": True, "root_type": type(parsed).__name__, "depth": _json_depth(parsed)}
                if isinstance(parsed, dict):
                    jinfo["keys"] = list(parsed.keys())[:30]
                    jinfo["key_count"] = len(parsed)
                elif isinstance(parsed, list):
                    jinfo["item_count"] = len(parsed)
                stats["json"] = jinfo
                result["summary"] = f"JSON {safe_name} ({jinfo['root_type']}, depth={jinfo['depth']}, {len(lines)} 行)"
            except Exception as exc:
                stats["json"] = {"valid": False, "error": str(exc)}
                result["summary"] = f"JSON {safe_name} (構文エラー: {exc})"
        elif ext in (".html", ".htm"):
            result["kind"] = "document"
            p = _HtmlTextExtractor()
            try:
                p.feed(text)
                extracted = re.sub(r"\n{3,}", "\n\n", "".join(p.parts)).strip()
                stats["html_title"] = "".join(p.title_parts).strip()[:120]
                outline = p.headings[:30]
            except Exception:
                pass
            result["summary"] = f"HTML {safe_name} ({stats.get('html_title') or '無題'}, {len(extracted):,} 文字)"
        else:
            result["kind"] = "code" if lang not in ("text", "markdown") else "document"
            result["summary"] = f"{lang.upper()} {safe_name} ({len(lines)} 行, {len(text):,} 文字, 約 {stats['est_tokens']:,} tok)"

        if len(extracted) > MAX_EXTRACT_CHARS:
            extracted = extracted[:MAX_EXTRACT_CHARS]
            result["truncated"] = True
        result["text_extracted"] = extracted
        result["preview"] = extracted[:1200]
        result["stats"] = stats
        result["outline"] = outline
        result["extraction_status"] = "ok"
        return result

    b_stats, desc = _parse_3d_or_binary(data, ext)
    result["stats"] = b_stats
    result["extraction_status"] = "metadata_only"
    result["summary"] = f"{safe_name} — {desc}"
    return result


# ---------- Hybrid Japanese + English Chunking & Embedding ----------

def chunk_text_smart(text: str, max_chars: int = DEFAULT_CHUNK_CHARS, overlap: int = DEFAULT_CHUNK_OVERLAP) -> list[tuple[str, str]]:
    norm = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not norm:
        return []
    target = max(200, min(4000, int(max_chars)))
    ov = max(0, min(target // 2, int(overlap)))

    chunks: list[tuple[str, str]] = []
    cur_section = ""
    cur_buf: list[str] = []
    cur_len = 0
    start_line = 1
    in_fence = False

    def flush(end_line: int, keep_ov: bool) -> None:
        nonlocal cur_buf, cur_len, start_line
        body = "\n".join(cur_buf).strip()
        if not body:
            cur_buf = []
            cur_len = 0
            return
        sec = f"{cur_section} (L{start_line}-L{end_line})" if cur_section else f"L{start_line}-L{end_line}"
        chunks.append((sec, body))
        if keep_ov and ov > 0 and len(body) > ov:
            tail = body[-ov:].lstrip()
            cur_buf = [tail] if tail else []
            cur_len = len(tail)
        else:
            cur_buf = []
            cur_len = 0

    for idx, line in enumerate(norm.splitlines(), 1):
        t = line.lstrip()
        if t.startswith(("```", "~~~")):
            in_fence = not in_fence
        if not in_fence and re.match(r"^#{1,3}\s+", t):
            if cur_len >= target // 4:
                flush(max(start_line, idx - 1), False)
                start_line = idx
            cur_section = t.lstrip("#").strip()[:80]
        if len(line) > target:
            if cur_buf:
                flush(max(start_line, idx - 1), False)
                start_line = idx
            for pos in range(0, len(line), max(1, target - ov)):
                seg = line[pos:pos + target]
                chunks.append((f"{cur_section or 'chunk'} (L{idx})", seg))
                if pos + target >= len(line):
                    break
            start_line = idx + 1
            continue
        if cur_len + len(line) + 1 > target and cur_buf:
            flush(max(start_line, idx - 1), True)
            start_line = max(1, idx - 2)
        cur_buf.append(line)
        cur_len += len(line) + 1

    flush(len(norm.splitlines()), False)
    return chunks


def _extract_features(text: str) -> list[str]:
    low = text.lower()
    feats: list[str] = []
    # ASCII identifiers / words / numbers
    for tok in re.findall(r"[a-z0-9_./-]{2,}", low):
        feats.append(f"w:{tok}")
    # CJK / Hiragana / Katakana bigrams & trigrams
    for run in re.findall(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]+", low):
        if len(run) == 1:
            feats.append(f"c:{run}")
        else:
            for i in range(len(run) - 1):
                feats.append(f"b:{run[i:i + 2]}")
            for i in range(len(run) - 2):
                feats.append(f"t:{run[i:i + 3]}")
    return feats


def embed_hybrid_local(text: str) -> bytes:
    vec = [0.0] * HYBRID_DIM
    feats = _extract_features(text)
    if not feats:
        return struct.pack(f"<{HYBRID_DIM}f", *vec)
    counts = Counter(feats)
    for feat, cnt in counts.items():
        h = int.from_bytes(hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest(), "little")
        idx = h % HYBRID_DIM
        sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
        vec[idx] += sign * (1.0 + math.log(cnt))
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0.0:
        vec = [v / norm for v in vec]
    return struct.pack(f"<{HYBRID_DIM}f", *vec)


def _cosine_blob(a: list[float], blob: bytes) -> float:
    if len(blob) != HYBRID_DIM * 4:
        return 0.0
    b = struct.unpack(f"<{HYBRID_DIM}f", blob)
    return sum(x * y for x, y in zip(a, b))


# ---------- Persistent SQLite Knowledge Store ----------

class KnowledgeStore:
    """Thread-safe SQLite WAL store for uploaded files, analyses, and hybrid RAG knowledge."""

    def __init__(self, db_path: Path, upload_dir: Path) -> None:
        self.db_path = Path(db_path)
        self.upload_dir = Path(upload_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS uploaded_files (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        filename TEXT NOT NULL,
                        stored_name TEXT NOT NULL,
                        mime_type TEXT NOT NULL,
                        kind TEXT NOT NULL,
                        size_bytes INTEGER NOT NULL,
                        sha256 TEXT NOT NULL,
                        analysis_json TEXT NOT NULL,
                        extracted_chars INTEGER NOT NULL DEFAULT 0,
                        created_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS knowledge_docs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        collection TEXT NOT NULL,
                        source_type TEXT NOT NULL,
                        source_uri TEXT NOT NULL,
                        title TEXT NOT NULL,
                        tags_json TEXT NOT NULL DEFAULT '[]',
                        content_hash TEXT NOT NULL,
                        char_count INTEGER NOT NULL,
                        chunk_count INTEGER NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        UNIQUE(collection, source_uri)
                    );
                    CREATE TABLE IF NOT EXISTS knowledge_chunks (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        doc_id INTEGER NOT NULL,
                        chunk_index INTEGER NOT NULL,
                        section TEXT NOT NULL,
                        content TEXT NOT NULL,
                        token_estimate INTEGER NOT NULL,
                        embedding_blob BLOB NOT NULL,
                        FOREIGN KEY(doc_id) REFERENCES knowledge_docs(id) ON DELETE CASCADE
                    );
                    CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_chunks_fts USING fts5(
                        title, section, content,
                        tokenize='unicode61'
                    );
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def save_uploaded_file(self, filename: str, data: bytes, analysis: dict[str, Any]) -> dict[str, Any]:
        safe_name = sanitize_filename(filename)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        stored_name = f"{stamp}_{safe_name}"
        dest = (self.upload_dir / stored_name).resolve()
        if not str(dest).startswith(str(self.upload_dir.resolve())):
            raise ValueError("Invalid upload path")
        dest.write_bytes(data)

        # Strip huge inline data URL and full text before storing analysis JSON
        meta_copy = {k: v for k, v in analysis.items() if k not in ("text_extracted", "image_data_url")}
        now = utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    """
                    INSERT INTO uploaded_files
                        (filename, stored_name, mime_type, kind, size_bytes, sha256, analysis_json, extracted_chars, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        safe_name,
                        stored_name,
                        str(analysis.get("mime_type", "application/octet-stream")),
                        str(analysis.get("kind", "binary")),
                        len(data),
                        str(analysis.get("sha256", "")),
                        json.dumps(meta_copy, ensure_ascii=False),
                        len(str(analysis.get("text_extracted", ""))),
                        now,
                    ),
                )
                conn.commit()
                fid = int(cur.lastrowid or 0)
            finally:
                conn.close()
        return {"id": fid, "stored_name": stored_name, "created_at": now}

    def list_files(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT * FROM uploaded_files ORDER BY id DESC LIMIT ?",
                    (max(1, min(500, limit)),),
                ).fetchall()
                out = []
                for r in rows:
                    try:
                        aj = json.loads(r["analysis_json"])
                    except Exception:
                        aj = {}
                    out.append({
                        "id": r["id"],
                        "filename": r["filename"],
                        "stored_name": r["stored_name"],
                        "mime_type": r["mime_type"],
                        "kind": r["kind"],
                        "size_bytes": r["size_bytes"],
                        "sha256": r["sha256"],
                        "extracted_chars": r["extracted_chars"],
                        "summary": aj.get("summary", ""),
                        "extraction_status": aj.get("extraction_status", ""),
                        "created_at": r["created_at"],
                    })
                return out
            finally:
                conn.close()

    def delete_file(self, file_id: int) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT stored_name FROM uploaded_files WHERE id = ?", (file_id,)).fetchone()
                if not row:
                    return False
                conn.execute("DELETE FROM uploaded_files WHERE id = ?", (file_id,))
                conn.commit()
            finally:
                conn.close()
        target = (self.upload_dir / str(row["stored_name"])).resolve()
        if str(target).startswith(str(self.upload_dir.resolve())) and target.exists():
            try:
                target.unlink()
            except Exception:
                pass
        return True

    def learn_document(
        self,
        *,
        collection: str,
        source_type: str,
        source_uri: str,
        title: str,
        content: str,
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        col = normalize_collection(collection)
        body = content.strip()
        if not body:
            raise ValueError("学習対象のテキストが空です。")
        c_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]
        now = utc_now_iso()
        tags_json = json.dumps([t.strip() for t in (tags or []) if t.strip()][:20], ensure_ascii=False)
        chunks = chunk_text_smart(body)
        if not chunks:
            raise ValueError("チャンク分割結果が空です。")

        with self._lock:
            conn = self._connect()
            try:
                existing = conn.execute(
                    "SELECT id, content_hash, chunk_count FROM knowledge_docs WHERE collection = ? AND source_uri = ?",
                    (col, source_uri),
                ).fetchone()
                if existing and existing["content_hash"] == c_hash:
                    return {
                        "doc_id": int(existing["id"]),
                        "collection": col,
                        "source_uri": source_uri,
                        "title": title,
                        "status": "unchanged",
                        "chunk_count": int(existing["chunk_count"]),
                        "char_count": len(body),
                    }
                if existing:
                    doc_id = int(existing["id"])
                    old_ids = [int(r[0]) for r in conn.execute("SELECT id FROM knowledge_chunks WHERE doc_id = ?", (doc_id,)).fetchall()]
                    for cid in old_ids:
                        conn.execute("DELETE FROM knowledge_chunks_fts WHERE rowid = ?", (cid,))
                    conn.execute("DELETE FROM knowledge_chunks WHERE doc_id = ?", (doc_id,))
                    conn.execute(
                        """
                        UPDATE knowledge_docs
                        SET title = ?, tags_json = ?, content_hash = ?, char_count = ?, chunk_count = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (title, tags_json, c_hash, len(body), len(chunks), now, doc_id),
                    )
                    status = "updated"
                else:
                    cur = conn.execute(
                        """
                        INSERT INTO knowledge_docs
                            (collection, source_type, source_uri, title, tags_json, content_hash, char_count, chunk_count, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (col, source_type, source_uri, title, tags_json, c_hash, len(body), len(chunks), now, now),
                    )
                    doc_id = int(cur.lastrowid or 0)
                    status = "created"

                for idx, (sec, c_text) in enumerate(chunks):
                    tok_est = estimate_tokens(c_text)
                    emb = embed_hybrid_local(f"{title}\n{sec}\n{c_text}")
                    cur = conn.execute(
                        """
                        INSERT INTO knowledge_chunks (doc_id, chunk_index, section, content, token_estimate, embedding_blob)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (doc_id, idx, sec, c_text, tok_est, emb),
                    )
                    cid = int(cur.lastrowid or 0)
                    conn.execute(
                        "INSERT INTO knowledge_chunks_fts (rowid, title, section, content) VALUES (?, ?, ?, ?)",
                        (cid, title, sec, c_text),
                    )
                conn.commit()
            finally:
                conn.close()

        return {
            "doc_id": doc_id,
            "collection": col,
            "source_uri": source_uri,
            "title": title,
            "status": status,
            "chunk_count": len(chunks),
            "char_count": len(body),
            "embedding_model": HYBRID_MODEL_NAME,
            "operation_kind": "knowledge_registration",
            "authority": "standalone_core",
            "model_weights_modified": False,
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT collection, COUNT(*) AS doc_count, COALESCE(SUM(chunk_count), 0) AS chunks, COALESCE(SUM(char_count), 0) AS chars
                    FROM knowledge_docs
                    GROUP BY collection
                    ORDER BY collection
                    """
                ).fetchall()
                cols = [
                    {
                        "collection": r["collection"],
                        "document_count": int(r["doc_count"]),
                        "chunk_count": int(r["chunks"]),
                        "char_count": int(r["chars"]),
                    }
                    for r in rows
                ]
                return {
                    "document_count": sum(c["document_count"] for c in cols),
                    "chunk_count": sum(c["chunk_count"] for c in cols),
                    "total_chars": sum(c["char_count"] for c in cols),
                    "collections": cols,
                    "embedding_model": HYBRID_MODEL_NAME,
                    "learning_mode": "hybrid_rag_plus_sft_jsonl_export",
                }
            finally:
                conn.close()

    def list_docs(self, collection: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                if collection:
                    col = normalize_collection(collection)
                    rows = conn.execute(
                        "SELECT * FROM knowledge_docs WHERE collection = ? ORDER BY updated_at DESC, id DESC LIMIT ?",
                        (col, max(1, min(500, limit))),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM knowledge_docs ORDER BY updated_at DESC, id DESC LIMIT ?",
                        (max(1, min(500, limit)),),
                    ).fetchall()
                return [
                    {
                        "id": int(r["id"]),
                        "collection": r["collection"],
                        "source_type": r["source_type"],
                        "source_uri": r["source_uri"],
                        "title": r["title"],
                        "tags": json.loads(r["tags_json"] or "[]"),
                        "char_count": int(r["char_count"]),
                        "chunk_count": int(r["chunk_count"]),
                        "created_at": r["created_at"],
                        "updated_at": r["updated_at"],
                    }
                    for r in rows
                ]
            finally:
                conn.close()

    def search(self, query: str, collection: str | None = None, top_k: int = 6) -> list[dict[str, Any]]:
        q = query.strip()
        if not q:
            return []
        q_low = q.lower()
        q_blob = embed_hybrid_local(q)
        q_vec = list(struct.unpack(f"<{HYBRID_DIM}f", q_blob))
        q_feats = set(_extract_features(q))
        terms = [re.sub(r"[^a-zA-Z0-9_\u3040-\u9fff]", "", t) for t in re.split(r"\s+", q)]
        terms = [t for t in terms if len(t) >= 2]

        with self._lock:
            conn = self._connect()
            try:
                fts_scores: dict[int, float] = {}
                if terms:
                    fts_q = " OR ".join(f'"{t}"' for t in terms[:12])
                    try:
                        for row in conn.execute(
                            "SELECT rowid, bm25(knowledge_chunks_fts) AS s FROM knowledge_chunks_fts WHERE knowledge_chunks_fts MATCH ? LIMIT 80",
                            (fts_q,),
                        ).fetchall():
                            fts_scores[int(row["rowid"])] = max(0.0, 1.0 / (1.0 + max(0.0, float(row["s"]))))
                    except Exception:
                        pass

                if collection:
                    col = normalize_collection(collection)
                    rows = conn.execute(
                        """
                        SELECT c.id, c.doc_id, c.chunk_index, c.section, c.content, c.token_estimate, c.embedding_blob,
                               d.collection, d.source_type, d.source_uri, d.title
                        FROM knowledge_chunks c
                        JOIN knowledge_docs d ON d.id = c.doc_id
                        WHERE d.collection = ?
                        """,
                        (col,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT c.id, c.doc_id, c.chunk_index, c.section, c.content, c.token_estimate, c.embedding_blob,
                               d.collection, d.source_type, d.source_uri, d.title
                        FROM knowledge_chunks c
                        JOIN knowledge_docs d ON d.id = c.doc_id
                        """
                    ).fetchall()
            finally:
                conn.close()

        hits: list[dict[str, Any]] = []
        for r in rows:
            cid = int(r["id"])
            title = str(r["title"])
            section = str(r["section"])
            body = str(r["content"])
            cos = max(0.0, _cosine_blob(q_vec, r["embedding_blob"]))
            fts = fts_scores.get(cid, 0.0)
            hay = f"{title}\n{section}\n{body}".lower()
            exact_boost = 0.35 if q_low in hay else 0.0
            overlap_boost = 0.0
            if q_feats:
                c_feats = set(_extract_features(hay[:2000]))
                overlap_boost = (len(q_feats & c_feats) / len(q_feats)) * 0.35
            score = min(1.0, cos * 0.45 + fts * 0.35 + exact_boost + overlap_boost)
            if score >= 0.14 or exact_boost > 0.0:
                hits.append({
                    "chunk_id": cid,
                    "doc_id": int(r["doc_id"]),
                    "collection": r["collection"],
                    "source_type": r["source_type"],
                    "source_uri": r["source_uri"],
                    "title": title,
                    "section": section,
                    "chunk_index": int(r["chunk_index"]),
                    "content": body,
                    "token_estimate": int(r["token_estimate"]),
                    "score": round(score, 4),
                })
        hits.sort(key=lambda h: (-h["score"], h["doc_id"], h["chunk_index"]))
        return hits[:max(1, min(30, top_k))]

    def delete_doc(self, doc_id: int) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                exists = conn.execute("SELECT id FROM knowledge_docs WHERE id = ?", (doc_id,)).fetchone()
                if not exists:
                    return False
                cids = [int(r[0]) for r in conn.execute("SELECT id FROM knowledge_chunks WHERE doc_id = ?", (doc_id,)).fetchall()]
                for cid in cids:
                    conn.execute("DELETE FROM knowledge_chunks_fts WHERE rowid = ?", (cid,))
                conn.execute("DELETE FROM knowledge_docs WHERE id = ?", (doc_id,))
                conn.commit()
                return True
            finally:
                conn.close()

    def export_sft_jsonl(self, collection: str | None = None) -> str:
        """Exports learned chunks as chat-SFT JSONL compatible with external LoRA/QLoRA trainers."""
        with self._lock:
            conn = self._connect()
            try:
                if collection:
                    col = normalize_collection(collection)
                    rows = conn.execute(
                        """
                        SELECT d.collection, d.title, d.source_uri, c.section, c.content
                        FROM knowledge_chunks c
                        JOIN knowledge_docs d ON d.id = c.doc_id
                        WHERE d.collection = ?
                        ORDER BY d.id, c.chunk_index
                        """,
                        (col,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT d.collection, d.title, d.source_uri, c.section, c.content
                        FROM knowledge_chunks c
                        JOIN knowledge_docs d ON d.id = c.doc_id
                        ORDER BY d.id, c.chunk_index
                        """
                    ).fetchall()
            finally:
                conn.close()

        lines: list[str] = []
        for r in rows:
            rec = {
                "messages": [
                    {"role": "system", "content": "あなたは提供されたローカル知識ベースの内容に基づいて正確に回答するアシスタントです。"},
                    {"role": "user", "content": f"「{r['title']}」（{r['section']}）の内容を説明してください。"},
                    {"role": "assistant", "content": str(r["content"])},
                ],
                "meta": {
                    "collection": r["collection"],
                    "source_uri": r["source_uri"],
                    "title": r["title"],
                    "section": r["section"],
                },
            }
            lines.append(json.dumps(rec, ensure_ascii=False))
        return "\n".join(lines) + ("\n" if lines else "")
