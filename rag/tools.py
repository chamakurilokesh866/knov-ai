"""WiseNtry Tools: 100+ real backend tools behind one registry.

The chat/RAG core remains standard-library only.  Most tools here are
also standard library.  Robust PDF page surgery and raster-image
editing use the documented optional-but-deployed dependencies
``pypdf`` and ``Pillow`` (see requirements.txt / docs/TOOLS.md); they
are imported lazily, catalog entries report availability honestly,
and a missing dependency produces a clear error rather than a fake
result.

Every catalog entry has a real handler.  Handlers receive validated,
size-capped in-memory inputs and return text, structured data and/or
one downloadable file (base64 in the JSON transport).  Nothing is
written to disk and user filenames are never used as paths.
"""
from __future__ import annotations

import ast
import base64
import binascii
import calendar
import colorsys
import csv
import datetime as _dt
import difflib
import hashlib
import html
import io
import ipaddress
import json
import math
import operator
import os
import re
import secrets
import socket
import statistics
import string
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import uuid
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .doc_tools import analyze_table, compare_documents, extract_fields
from .features import cv_job_match, document_xray, exam_cards, export_pdf
from .languages import detect_language
from .uploads import extract_docx_text, extract_pdf_text, safe_filename
from .webresearch import search_sources
from .research_relevance import filter_sources, understand_query
from .specialist_tools import (document_qa_extractive,
                               invoice_arithmetic,
                               spam_phishing_check, table_stats)

MAX_TOOL_FILES = 10
MAX_TOOL_FILE_BYTES = 10 * 1024 * 1024
MAX_TOOL_TOTAL_BYTES = 20 * 1024 * 1024
MAX_TOOL_TEXT_CHARS = 500_000
MAX_TOOL_PROMPT_CHARS = 8_000
MAX_TOOL_OUTPUT_BYTES = 25 * 1024 * 1024
MAX_PDF_PAGES = 500
MAX_IMAGE_PIXELS = 40_000_000
MAX_CSV_ROWS = 100_000
MAX_ZIP_ENTRIES = 1_000
MAX_ZIP_UNCOMPRESSED = 50 * 1024 * 1024

TOOL_LIMITS = {
    "max_files": MAX_TOOL_FILES,
    "max_file_bytes": MAX_TOOL_FILE_BYTES,
    "max_total_file_bytes": MAX_TOOL_TOTAL_BYTES,
    "max_text_chars": MAX_TOOL_TEXT_CHARS,
    "max_output_bytes": MAX_TOOL_OUTPUT_BYTES,
    "max_pdf_pages": MAX_PDF_PAGES,
    "max_image_pixels": MAX_IMAGE_PIXELS,
    "max_csv_rows": MAX_CSV_ROWS,
}


class ToolError(ValueError):
    """User-facing tool failure; message is safe to display."""

    def __init__(self, message: str, *, code: str = "tool_error",
                 status: int = 400):
        super().__init__(message)
        self.code = code
        self.status = status


@dataclass
class ToolFile:
    name: str
    data: bytes
    mime: str = "application/octet-stream"

    @property
    def suffix(self) -> str:
        return Path(self.name).suffix.lower()


@dataclass
class ToolContext:
    text: str = ""
    secondary_text: str = ""
    prompt: str = ""
    params: dict = field(default_factory=dict)
    files: list[ToolFile] = field(default_factory=list)

    def p(self, name, default=None):
        value = self.params.get(name, default)
        return default if value is None else value

    def require_text(self, label: str = "text") -> str:
        text = (self.text or "").strip()
        if not text and self.files:
            text = file_text(self.files[0]).strip()
        if not text:
            raise ToolError(f"Provide {label} or upload a readable file.")
        return text

    def require_file(self, suffixes: tuple[str, ...] | None = None,
                     label: str = "file") -> ToolFile:
        for item in self.files:
            if suffixes is None or item.suffix in suffixes:
                return item
        wanted = "/".join(suffixes) if suffixes else label
        raise ToolError(f"Upload a {wanted} file for this tool.")

    def require_files(self, minimum: int = 2) -> list[ToolFile]:
        if len(self.files) < minimum:
            raise ToolError(f"Upload at least {minimum} files for this tool.")
        return self.files


@dataclass(frozen=True)
class Tool:
    id: str
    name: str
    category: str
    description: str
    handler: object
    keywords: tuple[str, ...] = ()
    accepts: tuple[str, ...] = ("text",)
    requires: tuple[str, ...] = ()
    params_hint: str = ""
    icon: str = "tool"
    dependency: str | None = None


def _result(text: str = "", *, data=None, file: ToolFile | None = None,
            method: str = "deterministic backend handler",
            warnings: list[str] | None = None) -> dict:
    if file is not None and len(file.data) > MAX_TOOL_OUTPUT_BYTES:
        raise ToolError("The generated file is too large to return.",
                        code="output_too_large", status=413)
    out = {
        "ok": True,
        "text": text or "",
        "data": data,
        "method": method,
        "warnings": warnings or [],
        "file": None,
    }
    if file is not None:
        out["file"] = {
            "filename": safe_filename(file.name),
            "mime": file.mime,
            "size": len(file.data),
            "content_base64": base64.b64encode(file.data).decode("ascii"),
        }
    return out


def _text_file(name: str, text: str, mime: str = "text/plain") -> ToolFile:
    return ToolFile(name, text.encode("utf-8"), mime)


def _stem(name: str, fallback: str = "wisentry") -> str:
    stem = Path(safe_filename(name)).stem.strip(" .") or fallback
    return stem[:80]


def _num(ctx: ToolContext, name: str, default: float,
         *, minimum: float | None = None,
         maximum: float | None = None) -> float:
    raw = ctx.p(name, default)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ToolError(f"Parameter '{name}' must be a number.")
    if not math.isfinite(value):
        raise ToolError(f"Parameter '{name}' must be finite.")
    if minimum is not None and value < minimum:
        raise ToolError(f"Parameter '{name}' must be at least {minimum}.")
    if maximum is not None and value > maximum:
        raise ToolError(f"Parameter '{name}' must be at most {maximum}.")
    return value


def _int(ctx: ToolContext, name: str, default: int, **kw) -> int:
    return int(round(_num(ctx, name, default, **kw)))


def _numbers_from_text(text: str) -> list[float]:
    values = []
    for token in re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?",
                             text or ""):
        try:
            values.append(float(token.replace(",", "")))
        except ValueError:
            pass
    return values


def _param_numbers(ctx: ToolContext, *names: str) -> list[float]:
    values: list[float] = []
    for name in names:
        raw = ctx.params.get(name)
        if isinstance(raw, (int, float)):
            values.append(float(raw))
        elif isinstance(raw, (list, tuple)):
            values.extend(float(x) for x in raw
                          if isinstance(x, (int, float, str)))
        elif isinstance(raw, str):
            values.extend(_numbers_from_text(raw))
    if not values:
        values = _numbers_from_text(ctx.text or ctx.prompt)
    return values


def file_text(item: ToolFile) -> str:
    """Extract text from a supported uploaded file, with zip guards."""
    suffix = item.suffix
    try:
        if suffix == ".pdf":
            text = extract_pdf_text(item.data)
            if not text.strip():
                reader = _pdf_reader(item)
                text = "\n\n".join((page.extract_text() or "")
                                    for page in reader.pages)
            return text
        if suffix == ".docx":
            return extract_docx_text(item.data)
        if suffix == ".xlsx":
            rows = _xlsx_rows(item.data)
            return "\n".join(",".join(row) for row in rows)
        if suffix in {".txt", ".md", ".csv", ".json", ".jsonl",
                      ".xml", ".html", ".htm", ".py", ".js", ".ts",
                      ".css", ".sql", ".log", ".yaml", ".yml"}:
            return item.data.decode("utf-8-sig")
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(f"Could not read {item.name}: {exc}") from exc
    raise ToolError(f"Text extraction is not supported for {suffix or item.name}.")


def _zip_bytes(entries: list[tuple[str, bytes]]) -> bytes:
    if len(entries) > MAX_ZIP_ENTRIES:
        raise ToolError("Too many files would be generated.")
    buf = io.BytesIO()
    used: Counter = Counter()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries:
            safe = safe_filename(name)
            used[safe] += 1
            if used[safe] > 1:
                path = Path(safe)
                safe = f"{path.stem}-{used[safe]}{path.suffix}"
            archive.writestr(safe, data)
    return buf.getvalue()


def _safe_zip_entries(item: ToolFile) -> list[tuple[str, bytes]]:
    try:
        archive = zipfile.ZipFile(io.BytesIO(item.data))
    except zipfile.BadZipFile as exc:
        raise ToolError("That file is not a valid ZIP archive.") from exc
    infos = archive.infolist()
    if len(infos) > MAX_ZIP_ENTRIES:
        raise ToolError("ZIP has too many entries.")
    if sum(i.file_size for i in infos) > MAX_ZIP_UNCOMPRESSED:
        raise ToolError("ZIP expands beyond the safety limit.")
    entries = []
    for info in infos:
        name = info.filename.replace("\\", "/")
        if info.is_dir():
            continue
        if name.startswith("/") or ".." in Path(name).parts:
            raise ToolError("ZIP contains an unsafe path and was rejected.")
        entries.append((safe_filename(Path(name).name),
                        archive.read(info)))
    return entries


# ------------------------------------------------------------------
# PDF / document handlers (pypdf)
# ------------------------------------------------------------------

def _pypdf():
    try:
        import pypdf
    except ImportError as exc:
        raise ToolError(
            "PDF tools need the pypdf package on the server. "
            "Install requirements.txt and retry.",
            code="dependency_missing", status=503) from exc
    return pypdf


def _pillow():
    try:
        from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
    except ImportError as exc:
        raise ToolError(
            "Image tools need the Pillow package on the server. "
            "Install requirements.txt and retry.",
            code="dependency_missing", status=503) from exc
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    return Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps


def dependency_available(name: str | None) -> bool:
    if name is None:
        return True
    try:
        if name == "pypdf":
            _pypdf()
        elif name == "Pillow":
            _pillow()
        else:
            return False
    except ToolError:
        return False
    return True


def _pdf_reader(item: ToolFile, password: str | None = None):
    pypdf = _pypdf()
    if not item.data.startswith(b"%PDF-"):
        raise ToolError(f"{item.name} does not look like a PDF.")
    try:
        reader = pypdf.PdfReader(io.BytesIO(item.data), strict=False)
        if reader.is_encrypted:
            if not password:
                raise ToolError(
                    "This PDF is password-protected. Provide params.password.",
                    code="password_required")
            if reader.decrypt(password) == 0:
                raise ToolError("The PDF password is incorrect.",
                                code="wrong_password")
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(f"Could not parse PDF {item.name}: {exc}") from exc
    if len(reader.pages) > MAX_PDF_PAGES:
        raise ToolError(f"PDF has more than {MAX_PDF_PAGES} pages.")
    if not reader.pages:
        raise ToolError("PDF has no pages.")
    return reader


def _pdf_writer_bytes(writer) -> bytes:
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _pdf_result(ctx: ToolContext, writer, suffix: str, text: str,
                data=None, warnings=None) -> dict:
    source = ctx.files[0].name if ctx.files else "document.pdf"
    return _result(
        text, data=data, warnings=warnings,
        file=ToolFile(f"{_stem(source)}-{suffix}.pdf",
                      _pdf_writer_bytes(writer), "application/pdf"),
        method="pypdf page/document processing on the server")


def _page_selection(spec, total: int) -> list[int]:
    """1-based page spec -> 0-based indexes. Supports all/even/odd/ranges."""
    if spec is None or str(spec).strip().lower() in {"", "all", "*"}:
        return list(range(total))
    if isinstance(spec, (list, tuple)):
        pages = [int(x) - 1 for x in spec]
    else:
        text = str(spec).strip().lower()
        if text == "even":
            return list(range(1, total, 2))
        if text == "odd":
            return list(range(0, total, 2))
        pages = []
        for part in re.split(r"[,; ]+", text):
            if not part:
                continue
            match = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
            if not match:
                raise ToolError(f"Invalid page selection '{spec}'. Use e.g. 1,3-5.")
            start = int(match.group(1))
            end = int(match.group(2) or start)
            step = 1 if end >= start else -1
            pages.extend(range(start - 1, end - 1 + step, step))
    if not pages or any(p < 0 or p >= total for p in pages):
        raise ToolError(f"Pages must be between 1 and {total}.")
    return pages


def _writer_with_pages(ctx, pages, reader=None):
    pypdf = _pypdf()
    reader = reader or _pdf_reader(
        ctx.require_file((".pdf",)), str(ctx.p("password", "") or "") or None)
    writer = pypdf.PdfWriter()
    for index in pages:
        writer.add_page(reader.pages[index])
    return writer, reader


def pdf_merge(ctx):
    pypdf = _pypdf()
    writer = pypdf.PdfWriter()
    total = 0
    for item in ctx.require_files(2):
        reader = _pdf_reader(item, str(ctx.p("password", "") or "") or None)
        for page in reader.pages:
            writer.add_page(page)
            total += 1
            if total > MAX_PDF_PAGES:
                raise ToolError(f"Merged PDF would exceed {MAX_PDF_PAGES} pages.")
    return _pdf_result(ctx, writer, "merged",
                       f"Merged {len(ctx.files)} PDFs into {total} pages.",
                       {"pages": total, "files": len(ctx.files)})


def pdf_split(ctx):
    item = ctx.require_file((".pdf",))
    reader = _pdf_reader(item, str(ctx.p("password", "") or "") or None)
    ranges = ctx.p("ranges")
    groups: list[list[int]] = []
    if ranges:
        specs = ranges if isinstance(ranges, list) else str(ranges).split(";")
        groups = [_page_selection(spec, len(reader.pages)) for spec in specs]
    else:
        every = _int(ctx, "every", 1, minimum=1, maximum=MAX_PDF_PAGES)
        groups = [list(range(i, min(i + every, len(reader.pages))))
                  for i in range(0, len(reader.pages), every)]
    entries = []
    for number, pages in enumerate(groups, 1):
        writer, _ = _writer_with_pages(ctx, pages, reader)
        entries.append((f"{_stem(item.name)}-part-{number}.pdf",
                        _pdf_writer_bytes(writer)))
    return _result(f"Split into {len(entries)} PDF file(s).",
                   data={"parts": len(entries),
                         "pages": len(reader.pages)},
                   file=ToolFile(f"{_stem(item.name)}-split.zip",
                                 _zip_bytes(entries), "application/zip"),
                   method="pypdf split; output ZIP")


def _pdf_pages_tool(suffix, verb):
    def handler(ctx):
        item = ctx.require_file((".pdf",))
        reader = _pdf_reader(item, str(ctx.p("password", "") or "") or None)
        selected = _page_selection(ctx.p("pages"), len(reader.pages))
        if suffix == "without-pages":
            keep = [i for i in range(len(reader.pages)) if i not in set(selected)]
            if not keep:
                raise ToolError("Deleting those pages would leave an empty PDF.")
        elif suffix == "reordered":
            keep = selected
        elif suffix == "reversed":
            keep = list(reversed(range(len(reader.pages))))
        else:
            keep = selected
        writer, _ = _writer_with_pages(ctx, keep, reader)
        return _pdf_result(ctx, writer, suffix,
                           f"{verb} {len(keep)} page(s).",
                           {"pages": len(keep),
                            "selected_pages": [p + 1 for p in keep]})
    return handler


def pdf_rotate(ctx):
    item = ctx.require_file((".pdf",))
    reader = _pdf_reader(item, str(ctx.p("password", "") or "") or None)
    angle = _int(ctx, "angle", 90)
    if angle % 90:
        raise ToolError("PDF rotation angle must be a multiple of 90.")
    selected = set(_page_selection(ctx.p("pages"), len(reader.pages)))
    writer = _pypdf().PdfWriter()
    for index, page in enumerate(reader.pages):
        if index in selected:
            page.rotate(angle % 360)
        writer.add_page(page)
    return _pdf_result(ctx, writer, "rotated",
                       f"Rotated {len(selected)} page(s) by {angle % 360} degrees.",
                       {"pages": len(reader.pages), "angle": angle % 360})


def pdf_insert_blank(ctx):
    item = ctx.require_file((".pdf",))
    reader = _pdf_reader(item, str(ctx.p("password", "") or "") or None)
    position = _int(ctx, "position", len(reader.pages) + 1,
                    minimum=1, maximum=len(reader.pages) + 1)
    count = _int(ctx, "count", 1, minimum=1, maximum=50)
    first = reader.pages[0]
    width, height = float(first.mediabox.width), float(first.mediabox.height)
    writer = _pypdf().PdfWriter()
    for index, page in enumerate(reader.pages):
        if index == position - 1:
            for _ in range(count):
                writer.add_blank_page(width=width, height=height)
        writer.add_page(page)
    if position == len(reader.pages) + 1:
        for _ in range(count):
            writer.add_blank_page(width=width, height=height)
    return _pdf_result(ctx, writer, "blank-pages",
                       f"Inserted {count} blank page(s) at position {position}.",
                       {"pages": len(reader.pages) + count})


def _overlay_pdf(width_pt: float, height_pt: float, draw) -> bytes:
    """Transparent PNG overlay -> one-page PDF, for text stamps."""
    Image, ImageDraw, *_ = _pillow()
    scale = 2
    image = Image.new("RGBA", (max(1, int(width_pt * scale)),
                               max(1, int(height_pt * scale))),
                      (0, 0, 0, 0))
    draw(ImageDraw.Draw(image), image.width, image.height, scale)
    buf = io.BytesIO()
    image.save(buf, "PDF", resolution=72 * scale)
    return buf.getvalue()


def _font(size: int):
    Image, *_ = _pillow()
    from PIL import ImageFont
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"):
        if os.path.exists(path):
            return ImageFont.truetype(path, size=max(8, size))
    return ImageFont.load_default()


def _stamp_pdf(ctx, make_text, suffix, *, position="bottom",
               opacity=180, size=12, angle=0):
    item = ctx.require_file((".pdf",))
    reader = _pdf_reader(item, str(ctx.p("password", "") or "") or None)
    writer = _pypdf().PdfWriter()
    for index, page in enumerate(reader.pages):
        width, height = float(page.mediabox.width), float(page.mediabox.height)
        label = make_text(index, len(reader.pages))
        if label:
            def draw(d, w, h, scale, label=label):
                font = _font(int(size * scale))
                bbox = d.textbbox((0, 0), label, font=font)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                if position == "center":
                    x, y = (w - tw) / 2, (h - th) / 2
                elif position == "top":
                    x, y = (w - tw) / 2, 24 * scale
                elif position == "bottom-right":
                    x, y = w - tw - 36 * scale, h - th - 28 * scale
                else:
                    x, y = (w - tw) / 2, h - th - 28 * scale
                if angle:
                    Image, *_ = _pillow()
                    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
                    ld = ImageDraw.Draw(layer)
                    ld.text((x, y), label, font=font,
                            fill=(90, 90, 90, opacity))
                    layer = layer.rotate(angle, resample=Image.BICUBIC,
                                         center=(w / 2, h / 2))
                    d._image.alpha_composite(layer)
                else:
                    d.text((x, y), label, font=font,
                           fill=(60, 60, 60, opacity))
            overlay = _pypdf().PdfReader(io.BytesIO(
                _overlay_pdf(width, height, draw))).pages[0]
            page.merge_page(overlay)
        writer.add_page(page)
    return writer, reader


def pdf_page_numbers(ctx):
    fmt = str(ctx.p("format", "Page {page} of {total}"))
    writer, reader = _stamp_pdf(
        ctx, lambda i, total: fmt.format(page=i + 1, total=total),
        "numbered", position=str(ctx.p("position", "bottom")),
        size=_int(ctx, "font_size", 11, minimum=6, maximum=48))
    return _pdf_result(ctx, writer, "numbered",
                       f"Added page numbers to {len(reader.pages)} pages.")


def pdf_watermark(ctx):
    text = str(ctx.p("watermark") or ctx.text or "CONFIDENTIAL").strip()
    writer, reader = _stamp_pdf(
        ctx, lambda i, total: text, "watermarked", position="center",
        opacity=_int(ctx, "opacity", 70, minimum=10, maximum=255),
        size=_int(ctx, "font_size", 42, minimum=10, maximum=120),
        angle=_int(ctx, "angle", 35, minimum=-90, maximum=90))
    return _pdf_result(ctx, writer, "watermarked",
                       f"Watermarked {len(reader.pages)} pages with '{text}'.")


def pdf_header_footer(ctx):
    header = str(ctx.p("header", "") or "")
    footer = str(ctx.p("footer", "") or ctx.text or "")
    if not header and not footer:
        raise ToolError("Provide params.header and/or params.footer.")
    # Two passes: header, then footer on the resulting writer pages.
    writer, reader = _stamp_pdf(
        ctx, lambda i, total: header.format(page=i + 1, total=total)
        if header else "", "header", position="top",
        size=_int(ctx, "font_size", 11, minimum=6, maximum=48))
    if footer:
        intermediate = ToolFile("intermediate.pdf",
                                _pdf_writer_bytes(writer), "application/pdf")
        ctx2 = ToolContext(text=ctx.text, prompt=ctx.prompt,
                           params=ctx.params, files=[intermediate])
        writer, reader = _stamp_pdf(
            ctx2, lambda i, total: footer.format(page=i + 1, total=total),
            "footer", position="bottom",
            size=_int(ctx, "font_size", 11, minimum=6, maximum=48))
    return _pdf_result(ctx, writer, "header-footer",
                       f"Added header/footer to {len(reader.pages)} pages.")


def pdf_metadata_view(ctx):
    item = ctx.require_file((".pdf",))
    reader = _pdf_reader(item, str(ctx.p("password", "") or "") or None)
    meta = {str(k).lstrip("/"): str(v) for k, v in
            (reader.metadata or {}).items() if v is not None}
    sizes = [{"page": i + 1,
              "width_pt": round(float(p.mediabox.width), 2),
              "height_pt": round(float(p.mediabox.height), 2),
              "rotation": int(p.rotation or 0)}
             for i, p in enumerate(reader.pages)]
    data = {"filename": item.name, "pages": len(reader.pages),
            "encrypted": bool(reader.is_encrypted), "metadata": meta,
            "page_sizes": sizes,
            "form_fields": list((reader.get_fields() or {}).keys())}
    return _result(json.dumps(data, indent=2, ensure_ascii=False), data=data,
                   method="pypdf metadata/page inspection")


def pdf_metadata_set(ctx):
    item = ctx.require_file((".pdf",))
    reader = _pdf_reader(item, str(ctx.p("password", "") or "") or None)
    writer = _pypdf().PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    allowed = {"title": "/Title", "author": "/Author",
               "subject": "/Subject", "keywords": "/Keywords",
               "creator": "/Creator", "producer": "/Producer"}
    updates = {allowed[k]: str(v)[:500] for k, v in ctx.params.items()
               if k in allowed and str(v).strip()}
    if not updates:
        raise ToolError("Provide title/author/subject/keywords in params.")
    writer.add_metadata(updates)
    return _pdf_result(ctx, writer, "metadata",
                       f"Updated PDF metadata: {', '.join(updates)}.",
                       {"metadata": updates})


def pdf_compress(ctx):
    item = ctx.require_file((".pdf",))
    reader = _pdf_reader(item, str(ctx.p("password", "") or "") or None)
    writer = _pypdf().PdfWriter()
    for page in reader.pages:
        page.compress_content_streams()
        writer.add_page(page)
    writer.compress_identical_objects(remove_identicals=True,
                                      remove_orphans=True)
    data = _pdf_writer_bytes(writer)
    saved = len(item.data) - len(data)
    return _result(
        f"Recompressed PDF streams. {len(item.data)} -> {len(data)} bytes "
        f"({saved:+d} bytes; image-heavy PDFs may not shrink).",
        data={"before_bytes": len(item.data), "after_bytes": len(data),
              "saved_bytes": saved},
        file=ToolFile(f"{_stem(item.name)}-compressed.pdf", data,
                      "application/pdf"),
        method="pypdf content-stream compression + identical-object removal")


def pdf_extract_text(ctx):
    item = ctx.require_file((".pdf",))
    reader = _pdf_reader(item, str(ctx.p("password", "") or "") or None)
    selected = _page_selection(ctx.p("pages"), len(reader.pages))
    parts = []
    for index in selected:
        parts.append(f"--- Page {index + 1} ---\n"
                     + (reader.pages[index].extract_text() or ""))
    text = "\n\n".join(parts).strip()
    warnings = [] if text else [
        "No embedded text found; this is likely a scanned PDF. "
        "Use browser OCR in WiseNtry chat for scanned pages."]
    return _result(text or "No embedded text found.",
                   data={"pages": len(selected), "characters": len(text)},
                   file=_text_file(f"{_stem(item.name)}-text.txt", text),
                   method="pypdf embedded-text extraction", warnings=warnings)


def pdf_extract_images(ctx):
    item = ctx.require_file((".pdf",))
    reader = _pdf_reader(item, str(ctx.p("password", "") or "") or None)
    entries = []
    for page_no, page in enumerate(reader.pages, 1):
        for image_no, image in enumerate(page.images, 1):
            suffix = Path(image.name).suffix or ".bin"
            entries.append((f"page-{page_no}-image-{image_no}{suffix}",
                            image.data))
            if len(entries) > 200:
                raise ToolError("PDF contains too many embedded images.")
    if not entries:
        raise ToolError("No embedded images found in this PDF.")
    return _result(f"Extracted {len(entries)} embedded image(s).",
                   data={"images": len(entries)},
                   file=ToolFile(f"{_stem(item.name)}-images.zip",
                                 _zip_bytes(entries), "application/zip"),
                   method="pypdf embedded-image extraction (not page rendering)")


def images_to_pdf(ctx):
    Image, *_ = _pillow()
    writer = _pypdf().PdfWriter()
    for item in ctx.require_files(1):
        image = _open_image(item)
        if image.mode in {"RGBA", "LA", "P"}:
            background = Image.new("RGB", image.size, "white")
            rgba = image.convert("RGBA")
            background.paste(rgba, mask=rgba.split()[-1])
            image = background
        else:
            image = image.convert("RGB")
        buf = io.BytesIO()
        image.save(buf, "PDF", resolution=72)
        page = _pypdf().PdfReader(io.BytesIO(buf.getvalue())).pages[0]
        writer.add_page(page)
    return _pdf_result(ctx, writer, "images",
                       f"Converted {len(ctx.files)} image(s) to PDF.",
                       {"pages": len(ctx.files)})


def text_to_pdf(ctx):
    title = str(ctx.p("title", "WiseNtry document"))[:200]
    text = ctx.require_text("document text")
    data = export_pdf(title, text)
    return _result(f"Created a PDF from {len(text)} characters.",
                   file=ToolFile(f"{_stem(title)}.pdf", data,
                                 "application/pdf"),
                   method="WiseNtry stdlib PDF writer (Latin script; "
                          "use Markdown export for full Unicode)")


def markdown_to_pdf(ctx):
    text = ctx.require_text("Markdown text")
    plain = _markdown_to_text(text)
    title = str(ctx.p("title", "WiseNtry document"))[:200]
    return _result("Converted Markdown to a text-layout PDF.",
                   file=ToolFile(f"{_stem(title)}.pdf",
                                 export_pdf(title, plain),
                                 "application/pdf"),
                   method="Markdown stripped to structured text + WiseNtry PDF writer")


def _markdown_to_text(text: str) -> str:
    text = re.sub(r"```[^\n]*\n(.*?)```", r"\1", text, flags=re.S)
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"[Image: \1]", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", text)
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.M)
    text = re.sub(r"(\*\*|__|\*|_|`)", "", text)
    return text


def _docx_bytes(text: str, title: str = "WiseNtry document") -> bytes:
    paragraphs = []
    for line in [title, ""] + text.splitlines():
        escaped = html.escape(line)
        style = '<w:pStyle w:val="Title"/>' if line == title and title else ""
        paragraphs.append(
            f"<w:p><w:pPr>{style}</w:pPr><w:r><w:t xml:space=\"preserve\">"
            f"{escaped}</w:t></w:r></w:p>")
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/'
        'wordprocessingml/2006/main"><w:body>' + "".join(paragraphs) +
        "</w:body></w:document>")
    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/'
        'content-types"><Default Extension="rels" ContentType="application/'
        'vnd.openxmlformats-package.relationships+xml"/><Default '
        'Extension="xml" ContentType="application/xml"/><Override '
        'PartName="/word/document.xml" ContentType="application/vnd.'
        'openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>")
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/'
        '2006/relationships"><Relationship Id="rId1" Type="http://schemas.'
        'openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/></Relationships>')
    return _zip_bytes([("[Content_Types].xml", content_types.encode()),
                       ("_rels/.rels", rels.encode()),
                       ("word/document.xml", document.encode())])


def docx_to_text(ctx):
    item = ctx.require_file((".docx",))
    text = extract_docx_text(item.data)
    return _result(text, data={"characters": len(text)},
                   file=_text_file(f"{_stem(item.name)}.txt", text),
                   method="DOCX zip/XML paragraph extraction")


def docx_to_pdf(ctx):
    item = ctx.require_file((".docx",))
    text = extract_docx_text(item.data)
    return _result("Converted DOCX text layout to PDF. Complex Word "
                   "formatting/images are not preserved.",
                   file=ToolFile(f"{_stem(item.name)}.pdf",
                                 export_pdf(_stem(item.name), text),
                                 "application/pdf"),
                   method="DOCX text extraction + WiseNtry PDF writer")


def pdf_to_docx(ctx):
    item = ctx.require_file((".pdf",))
    text = file_text(item)
    if not text.strip():
        raise ToolError("No embedded PDF text to convert; OCR scanned PDFs first.")
    return _result("Converted embedded PDF text to DOCX paragraphs. "
                   "Original layout/images are not preserved.",
                   file=ToolFile(
                       f"{_stem(item.name)}.docx",
                       _docx_bytes(text, _stem(item.name)),
                       "application/vnd.openxmlformats-officedocument."
                       "wordprocessingml.document"),
                   method="pypdf text extraction + stdlib DOCX writer")


def text_to_docx(ctx):
    title = str(ctx.p("title", "WiseNtry document"))[:200]
    return _result("Created a DOCX document.",
                   file=ToolFile(f"{_stem(title)}.docx",
                                 _docx_bytes(ctx.require_text(), title),
                                 "application/vnd.openxmlformats-officedocument."
                                 "wordprocessingml.document"),
                   method="stdlib DOCX writer")


def pdf_encrypt(ctx):
    password = str(ctx.p("password") or "")
    if len(password) < 4:
        raise ToolError("Provide params.password (at least 4 characters).")
    item = ctx.require_file((".pdf",))
    reader = _pdf_reader(item)
    writer = _pypdf().PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    writer.encrypt(password, algorithm="AES-256")
    return _pdf_result(ctx, writer, "protected",
                       "Encrypted PDF with AES-256. Keep the password safe; "
                       "WiseNtry does not store it.")


def pdf_decrypt(ctx):
    password = str(ctx.p("password") or "")
    if not password:
        raise ToolError("Provide params.password for this PDF.")
    item = ctx.require_file((".pdf",))
    reader = _pdf_reader(item, password)
    writer = _pypdf().PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    return _pdf_result(ctx, writer, "unlocked",
                       "Removed PDF password protection using the supplied password.")


def pdf_crop(ctx):
    item = ctx.require_file((".pdf",))
    reader = _pdf_reader(item, str(ctx.p("password", "") or "") or None)
    left = _num(ctx, "left", 36, minimum=0, maximum=1000)
    bottom = _num(ctx, "bottom", 36, minimum=0, maximum=1000)
    right = _num(ctx, "right", 36, minimum=0, maximum=1000)
    top = _num(ctx, "top", 36, minimum=0, maximum=1000)
    writer = _pypdf().PdfWriter()
    for page in reader.pages:
        box = page.mediabox
        page.mediabox.lower_left = (float(box.left) + left,
                                    float(box.bottom) + bottom)
        page.mediabox.upper_right = (float(box.right) - right,
                                     float(box.top) - top)
        if float(page.mediabox.width) <= 0 or float(page.mediabox.height) <= 0:
            raise ToolError("Crop margins are larger than the page.")
        writer.add_page(page)
    return _pdf_result(ctx, writer, "cropped",
                       "Cropped PDF page boxes by the requested margins (points).")


def pdf_resize_pages(ctx):
    item = ctx.require_file((".pdf",))
    reader = _pdf_reader(item, str(ctx.p("password", "") or "") or None)
    width = _num(ctx, "width", 595, minimum=72, maximum=2000)
    height = _num(ctx, "height", 842, minimum=72, maximum=2000)
    writer = _pypdf().PdfWriter()
    for page in reader.pages:
        page.scale_to(width, height)
        writer.add_page(page)
    return _pdf_result(ctx, writer, "resized",
                       f"Resized pages to {width:g} x {height:g} points.")


def pdf_redact_area(ctx):
    item = ctx.require_file((".pdf",))
    reader = _pdf_reader(item, str(ctx.p("password", "") or "") or None)
    x = _num(ctx, "x", 72, minimum=0)
    y = _num(ctx, "y", 72, minimum=0)
    width = _num(ctx, "width", 200, minimum=1)
    height = _num(ctx, "height", 24, minimum=1)
    selected = set(_page_selection(ctx.p("pages", "1"), len(reader.pages)))
    writer = _pypdf().PdfWriter()
    for index, page in enumerate(reader.pages):
        if index in selected:
            pw, ph = float(page.mediabox.width), float(page.mediabox.height)
            def draw(d, w, h, scale):
                # PDF y is bottom-up; image y is top-down.
                top = h - (y + height) * scale
                d.rectangle([x * scale, top, (x + width) * scale,
                             top + height * scale], fill=(0, 0, 0, 255))
            overlay = _pypdf().PdfReader(io.BytesIO(
                _overlay_pdf(pw, ph, draw))).pages[0]
            page.merge_page(overlay)
        writer.add_page(page)
    return _result(
        "Added opaque redaction rectangles. Warning: underlying PDF text "
        "may still be extractable; flatten/print-to-PDF before sharing "
        "sensitive redactions.",
        file=ToolFile(f"{_stem(item.name)}-redacted.pdf",
                      _pdf_writer_bytes(writer), "application/pdf"),
        method="coordinate overlay redaction",
        warnings=["Overlay only; underlying text may remain extractable."])


def pdf_sign_text(ctx):
    name = str(ctx.p("name") or ctx.text or "").strip()
    if not name:
        raise ToolError("Provide signer name in text or params.name.")
    date = str(ctx.p("date") or _dt.date.today().isoformat())
    label = f"Signed by {name} · {date}"
    writer, reader = _stamp_pdf(
        ctx, lambda i, total: label if i == total - 1 else "",
        "signed", position="bottom-right", size=12)
    return _result(
        f"Added a visible signature stamp to the last page: {label}. "
        "This is not a cryptographic digital signature.",
        file=ToolFile(f"{_stem(ctx.files[0].name)}-signed.pdf",
                      _pdf_writer_bytes(writer), "application/pdf"),
        method="visible text signature stamp")


def pdf_form_info(ctx):
    item = ctx.require_file((".pdf",))
    reader = _pdf_reader(item, str(ctx.p("password", "") or "") or None)
    fields = reader.get_fields() or {}
    data = {name: {"type": str(field.get("/FT") or ""),
                   "value": str(field.get("/V") or "")}
            for name, field in fields.items()}
    return _result(json.dumps(data, indent=2) if data else "No form fields found.",
                   data={"fields": data}, method="pypdf AcroForm inspection")


def pdf_form_fill(ctx):
    values = ctx.p("fields")
    if not isinstance(values, dict) or not values:
        raise ToolError("Provide params.fields as an object of field values.")
    item = ctx.require_file((".pdf",))
    reader = _pdf_reader(item, str(ctx.p("password", "") or "") or None)
    writer = _pypdf().PdfWriter()
    writer.append(reader)
    writer.update_page_form_field_values(
        None, {str(k): str(v) for k, v in values.items()},
        auto_regenerate=False)
    return _pdf_result(ctx, writer, "filled",
                       f"Filled {len(values)} PDF form field(s).",
                       {"fields": list(values)})


def pdf_outline(ctx):
    item = ctx.require_file((".pdf",))
    reader = _pdf_reader(item, str(ctx.p("password", "") or "") or None)
    def walk(items, depth=0):
        rows = []
        for entry in items or []:
            if isinstance(entry, list):
                rows.extend(walk(entry, depth + 1))
            else:
                try:
                    page = reader.get_destination_page_number(entry) + 1
                except Exception:
                    page = None
                rows.append({"title": str(getattr(entry, "title", entry)),
                             "page": page, "depth": depth})
        return rows
    rows = walk(reader.outline)
    return _result(json.dumps(rows, indent=2) if rows else "No bookmarks found.",
                   data={"bookmarks": rows}, method="pypdf outline inspection")


def pdf_add_bookmark(ctx):
    title = str(ctx.p("title") or ctx.text or "Bookmark").strip()[:200]
    item = ctx.require_file((".pdf",))
    reader = _pdf_reader(item, str(ctx.p("password", "") or "") or None)
    page = _int(ctx, "page", 1, minimum=1, maximum=len(reader.pages))
    writer = _pypdf().PdfWriter()
    writer.append(reader)
    writer.add_outline_item(title, page - 1)
    return _pdf_result(ctx, writer, "bookmarked",
                       f"Added bookmark '{title}' at page {page}.")


def pdf_repair(ctx):
    item = ctx.require_file((".pdf",))
    reader = _pdf_reader(item, str(ctx.p("password", "") or "") or None)
    writer = _pypdf().PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    writer.compress_identical_objects(remove_identicals=True,
                                      remove_orphans=True)
    return _pdf_result(ctx, writer, "rewritten",
                       "Rewrote the PDF structure. This can repair minor "
                       "xref/object issues but cannot recover missing content.")


def document_compare_tool(ctx):
    a = ctx.text
    b = ctx.secondary_text
    if len(ctx.files) >= 2:
        a, b = file_text(ctx.files[0]), file_text(ctx.files[1])
    if not a.strip() or not b.strip():
        raise ToolError("Provide two texts or two readable files to compare.")
    result = compare_documents(a, b)
    return _result(json.dumps(result, indent=2, ensure_ascii=False),
                   data=result, method=result.get("method", "deterministic diff"))


def extract_fields_tool(ctx):
    result = extract_fields(ctx.require_text("invoice/receipt text"))
    return _result(json.dumps(result, indent=2, ensure_ascii=False),
                   data=result, method=result.get("method", "regex extraction"))


def invoice_validate_tool(ctx):
    result = invoice_arithmetic(ctx.require_text("invoice text"))
    return _result(json.dumps(result, indent=2, ensure_ascii=False),
                   data=result,
                   method="deterministic invoice arithmetic check")


def spam_phishing_tool(ctx):
    result = spam_phishing_check(ctx.require_text("message text"))
    return _result(json.dumps(result, indent=2, ensure_ascii=False),
                   data=result,
                   method="deterministic signal heuristics; "
                          "URLs are never fetched")


def table_stats_tool(ctx):
    result = table_stats(ctx.require_text("table text"))
    return _result(json.dumps(result, indent=2, ensure_ascii=False),
                   data=result,
                   method="deterministic column statistics")


def document_qa_tool(ctx):
    question = str(ctx.p("question", "") or ctx.prompt or "").strip()
    result = document_qa_extractive(
        question, ctx.require_text("document text"))
    return _result(json.dumps(result, indent=2, ensure_ascii=False),
                   data=result,
                   method="extractive sentence match with abstention")


def document_xray_tool(ctx):
    result = document_xray(str(ctx.p("title", "Document")),
                           ctx.require_text("document text"))
    return _result(json.dumps(result, indent=2, ensure_ascii=False),
                   data=result, method=result.get("method", "extractive X-Ray"))


def zip_create(ctx):
    files = ctx.require_files(1)
    entries = [(item.name, item.data) for item in files]
    if ctx.text.strip():
        entries.append(("wisentry-note.txt", ctx.text.encode()))
    return _result(f"Created ZIP with {len(entries)} file(s).",
                   file=ToolFile("wisentry-archive.zip", _zip_bytes(entries),
                                 "application/zip"),
                   method="stdlib zipfile with safe basenames")


def zip_list(ctx):
    item = ctx.require_file((".zip", ".docx", ".xlsx"))
    entries = _safe_zip_entries(item)
    data = [{"name": name, "bytes": len(data)} for name, data in entries]
    return _result(json.dumps(data, indent=2), data={"entries": data},
                   method="zipfile listing with traversal/size guards")


def zip_extract(ctx):
    # Browser download model: return a cleaned ZIP containing only
    # safe basenames; never extract paths on the server.
    item = ctx.require_file((".zip",))
    entries = _safe_zip_entries(item)
    return _result(f"Validated {len(entries)} entries and repacked them "
                   "with safe filenames. Nothing was extracted to disk.",
                   file=ToolFile(f"{_stem(item.name)}-safe.zip",
                                 _zip_bytes(entries), "application/zip"),
                   method="safe ZIP validation/repack")


# ------------------------------------------------------------------
# Image handlers (Pillow)
# ------------------------------------------------------------------

_IMAGE_FORMATS = {
    "png": ("PNG", "image/png", ".png"),
    "jpg": ("JPEG", "image/jpeg", ".jpg"),
    "jpeg": ("JPEG", "image/jpeg", ".jpg"),
    "webp": ("WEBP", "image/webp", ".webp"),
    "bmp": ("BMP", "image/bmp", ".bmp"),
    "gif": ("GIF", "image/gif", ".gif"),
    "tiff": ("TIFF", "image/tiff", ".tiff"),
}


def _open_image(item: ToolFile):
    Image, *_ = _pillow()
    try:
        image = Image.open(io.BytesIO(item.data))
        image.verify()
        image = Image.open(io.BytesIO(item.data))
        image.load()
    except Exception as exc:
        raise ToolError(f"Could not decode image {item.name}: {exc}") from exc
    if image.width * image.height > MAX_IMAGE_PIXELS:
        raise ToolError("Image exceeds the pixel safety limit.")
    return image


def _image_result(ctx, image, suffix, text, *, fmt=None, quality=88,
                  data=None):
    source = ctx.files[0].name if ctx.files else "image.png"
    fmt_name = str(fmt or ctx.p("format", "png")).lower().lstrip(".")
    if fmt_name not in _IMAGE_FORMATS:
        raise ToolError("Image format must be png, jpg, webp, bmp, gif or tiff.")
    pil_format, mime, extension = _IMAGE_FORMATS[fmt_name]
    if pil_format == "JPEG" and image.mode not in {"RGB", "L", "CMYK"}:
        background = _pillow()[0].new("RGB", image.size, "white")
        rgba = image.convert("RGBA")
        background.paste(rgba, mask=rgba.split()[-1])
        image = background
    buf = io.BytesIO()
    save_kw = {}
    if pil_format in {"JPEG", "WEBP"}:
        save_kw["quality"] = max(1, min(100, int(quality)))
    if pil_format == "PNG":
        save_kw["optimize"] = True
    image.save(buf, pil_format, **save_kw)
    return _result(text, data=data or {"width": image.width,
                                       "height": image.height,
                                       "mode": image.mode,
                                       "format": fmt_name},
                   file=ToolFile(f"{_stem(source)}-{suffix}{extension}",
                                 buf.getvalue(), mime),
                   method="Pillow image processing on the server")


def image_info(ctx):
    item = ctx.require_file()
    image = _open_image(item)
    exif = {}
    try:
        from PIL.ExifTags import TAGS
        exif = {str(TAGS.get(k, k)): str(v)[:300]
                for k, v in image.getexif().items()}
    except Exception:
        exif = {}
    data = {"filename": item.name, "format": image.format,
            "width": image.width, "height": image.height,
            "mode": image.mode, "bytes": len(item.data),
            "has_transparency": image.mode in {"RGBA", "LA", "P"},
            "exif": exif}
    return _result(json.dumps(data, indent=2), data=data,
                   method="Pillow image/EXIF inspection")


def image_convert(ctx):
    return _image_result(ctx, _open_image(ctx.require_file()), "converted",
                         "Converted image format.")


def image_resize(ctx):
    image = _open_image(ctx.require_file())
    width = _int(ctx, "width", image.width, minimum=1, maximum=12000)
    height = ctx.params.get("height")
    if height is None and ctx.p("keep_aspect", True):
        height = max(1, round(image.height * width / image.width))
    height = _int(ctx, "height", int(height or image.height),
                  minimum=1, maximum=12000)
    if width * height > MAX_IMAGE_PIXELS:
        raise ToolError("Requested image exceeds the pixel safety limit.")
    Image, *_ = _pillow()
    return _image_result(ctx, image.resize((width, height), Image.LANCZOS),
                         "resized", f"Resized image to {width} x {height}.")


def image_crop(ctx):
    image = _open_image(ctx.require_file())
    left = _int(ctx, "left", 0, minimum=0, maximum=image.width - 1)
    top = _int(ctx, "top", 0, minimum=0, maximum=image.height - 1)
    width = _int(ctx, "width", image.width - left, minimum=1)
    height = _int(ctx, "height", image.height - top, minimum=1)
    box = (left, top, min(image.width, left + width),
           min(image.height, top + height))
    return _image_result(ctx, image.crop(box), "cropped",
                         f"Cropped image to {box[2]-box[0]} x {box[3]-box[1]}.")


def image_rotate(ctx):
    image = _open_image(ctx.require_file())
    angle = _num(ctx, "angle", 90, minimum=-360, maximum=360)
    Image, *_ = _pillow()
    rotated = image.rotate(-angle, expand=True, resample=Image.BICUBIC,
                           fillcolor=(255, 255, 255, 0)
                           if image.mode == "RGBA" else "white")
    return _image_result(ctx, rotated, "rotated",
                         f"Rotated image by {angle:g} degrees clockwise.")


def _image_flip(horizontal=True):
    def handler(ctx):
        Image, *_ = _pillow()
        image = _open_image(ctx.require_file())
        flipped = image.transpose(
            Image.FLIP_LEFT_RIGHT if horizontal else Image.FLIP_TOP_BOTTOM)
        return _image_result(ctx, flipped,
                             "flipped-horizontal" if horizontal else "flipped-vertical",
                             "Flipped image "
                             + ("horizontally." if horizontal else "vertically."))
    return handler


def image_grayscale(ctx):
    _, _, _, _, ImageOps = _pillow()
    return _image_result(ctx, ImageOps.grayscale(
        _open_image(ctx.require_file())).convert("RGB"),
        "grayscale", "Converted image to grayscale.")


def image_invert(ctx):
    _, _, _, _, ImageOps = _pillow()
    image = _open_image(ctx.require_file()).convert("RGBA")
    rgb = ImageOps.invert(image.convert("RGB"))
    rgb.putalpha(image.split()[-1])
    return _image_result(ctx, rgb, "inverted", "Inverted image colours.")


def image_blur(ctx):
    _, _, _, ImageFilter, _ = _pillow()
    radius = _num(ctx, "radius", 3, minimum=0.1, maximum=100)
    return _image_result(ctx, _open_image(ctx.require_file()).filter(
        ImageFilter.GaussianBlur(radius)), "blurred",
        f"Applied Gaussian blur radius {radius:g}.")


def image_sharpen(ctx):
    _, _, ImageEnhance, ImageFilter, _ = _pillow()
    image = _open_image(ctx.require_file()).filter(ImageFilter.UnsharpMask(
        radius=_num(ctx, "radius", 2, minimum=0.1, maximum=20),
        percent=_int(ctx, "percent", 150, minimum=1, maximum=500),
        threshold=_int(ctx, "threshold", 3, minimum=0, maximum=255)))
    return _image_result(ctx, image, "sharpened", "Sharpened image.")


def _image_enhance(kind):
    def handler(ctx):
        _, _, ImageEnhance, _, _ = _pillow()
        factor = _num(ctx, "factor", 1.2, minimum=0, maximum=5)
        enhancer = {"brightness": ImageEnhance.Brightness,
                    "contrast": ImageEnhance.Contrast,
                    "color": ImageEnhance.Color,
                    "sharpness": ImageEnhance.Sharpness}[kind]
        return _image_result(ctx, enhancer(
            _open_image(ctx.require_file())).enhance(factor), kind,
            f"Adjusted {kind} by factor {factor:g}.")
    return handler


def image_compress(ctx):
    image = _open_image(ctx.require_file())
    quality = _int(ctx, "quality", 72, minimum=1, maximum=100)
    max_width = _int(ctx, "max_width", image.width, minimum=1, maximum=12000)
    if image.width > max_width:
        Image, *_ = _pillow()
        image = image.resize((max_width, max(
            1, round(image.height * max_width / image.width))), Image.LANCZOS)
    result = _image_result(ctx, image, "compressed",
                           f"Compressed image as JPEG quality {quality}.",
                           fmt="jpg", quality=quality)
    result["data"]["before_bytes"] = len(ctx.files[0].data)
    result["data"]["after_bytes"] = result["file"]["size"]
    return result


def image_thumbnail(ctx):
    image = _open_image(ctx.require_file())
    size = _int(ctx, "size", 320, minimum=16, maximum=4000)
    image.thumbnail((size, size), _pillow()[0].LANCZOS)
    return _image_result(ctx, image, "thumbnail",
                         f"Created thumbnail within {size} x {size}.")


def image_watermark(ctx):
    Image, ImageDraw, *_ = _pillow()
    image = _open_image(ctx.require_file()).convert("RGBA")
    text = str(ctx.p("watermark") or ctx.text or "WiseNtry AI")[:120]
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _font(max(16, image.width // 18))
    bbox = draw.textbbox((0, 0), text, font=font)
    x = image.width - (bbox[2] - bbox[0]) - 24
    y = image.height - (bbox[3] - bbox[1]) - 24
    draw.text((x + 2, y + 2), text, font=font, fill=(0, 0, 0, 140))
    draw.text((x, y), text, font=font, fill=(255, 255, 255, 210))
    return _image_result(ctx, Image.alpha_composite(image, overlay),
                         "watermarked", f"Added watermark '{text}'.")


def image_border(ctx):
    _, _, _, _, ImageOps = _pillow()
    width = _int(ctx, "width", 24, minimum=1, maximum=1000)
    color = str(ctx.p("color", "#111827"))
    return _image_result(ctx, ImageOps.expand(
        _open_image(ctx.require_file()), border=width, fill=color),
        "border", f"Added a {width}px border.")


def image_strip_metadata(ctx):
    image = _open_image(ctx.require_file())
    clean = _pillow()[0].new(image.mode, image.size)
    clean.putdata(list(image.getdata()))
    return _image_result(ctx, clean, "clean",
                         "Re-encoded image without EXIF/metadata.")


def image_palette(ctx):
    image = _open_image(ctx.require_file()).convert("RGB")
    small = image.resize((min(160, image.width), min(160, image.height)))
    colors = Counter(small.getdata()).most_common(
        _int(ctx, "count", 8, minimum=1, maximum=32))
    palette = [{"hex": "#%02x%02x%02x" % color, "rgb": list(color),
                "pixels_sampled": count} for color, count in colors]
    return _result(json.dumps(palette, indent=2), data={"palette": palette},
                   method="Pillow sampled colour palette")


def image_collage(ctx):
    Image, *_ = _pillow()
    files = ctx.require_files(2)
    columns = _int(ctx, "columns", 2, minimum=1, maximum=10)
    cell = _int(ctx, "cell_size", 480, minimum=64, maximum=2000)
    rows = math.ceil(len(files) / columns)
    if columns * cell * rows * cell > MAX_IMAGE_PIXELS:
        raise ToolError("Collage would exceed the pixel safety limit.")
    canvas = Image.new("RGB", (columns * cell, rows * cell), "white")
    for index, item in enumerate(files):
        image = _open_image(item).convert("RGB")
        image.thumbnail((cell, cell), Image.LANCZOS)
        x = (index % columns) * cell + (cell - image.width) // 2
        y = (index // columns) * cell + (cell - image.height) // 2
        canvas.paste(image, (x, y))
    return _image_result(ctx, canvas, "collage",
                         f"Created a {columns} x {rows} collage.")


def image_split_grid(ctx):
    image = _open_image(ctx.require_file())
    rows = _int(ctx, "rows", 2, minimum=1, maximum=20)
    cols = _int(ctx, "columns", 2, minimum=1, maximum=20)
    entries = []
    for row in range(rows):
        for col in range(cols):
            box = (col * image.width // cols, row * image.height // rows,
                   (col + 1) * image.width // cols,
                   (row + 1) * image.height // rows)
            buf = io.BytesIO()
            image.crop(box).save(buf, "PNG")
            entries.append((f"tile-{row+1}-{col+1}.png", buf.getvalue()))
    return _result(f"Split image into {len(entries)} tiles.",
                   file=ToolFile("image-tiles.zip", _zip_bytes(entries),
                                 "application/zip"),
                   method="Pillow grid split; output ZIP")


def image_favicon(ctx):
    image = _open_image(ctx.require_file()).convert("RGBA")
    entries = []
    for size in (16, 32, 48, 64, 128, 180, 192, 512):
        buf = io.BytesIO()
        image.resize((size, size), _pillow()[0].LANCZOS).save(buf, "PNG")
        entries.append((f"favicon-{size}x{size}.png", buf.getvalue()))
    ico = io.BytesIO()
    image.save(ico, "ICO", sizes=[(16, 16), (32, 32), (48, 48), (64, 64)])
    entries.append(("favicon.ico", ico.getvalue()))
    return _result("Generated favicon ICO and PNG sizes.",
                   file=ToolFile("favicons.zip", _zip_bytes(entries),
                                 "application/zip"),
                   method="Pillow favicon generation")


def image_caption(ctx):
    Image, ImageDraw, *_ = _pillow()
    image = _open_image(ctx.require_file()).convert("RGB")
    top = str(ctx.p("top", "") or "")
    bottom = str(ctx.p("bottom", "") or ctx.text or "")
    if not top and not bottom:
        raise ToolError("Provide caption text.")
    draw = ImageDraw.Draw(image)
    font = _font(max(20, image.width // 14))
    for label, y in ((top, 18), (bottom, image.height - max(48, image.width // 10))):
        if not label:
            continue
        bbox = draw.textbbox((0, 0), label, font=font, stroke_width=2)
        x = (image.width - (bbox[2] - bbox[0])) / 2
        draw.text((x, y), label, font=font, fill="white",
                  stroke_width=2, stroke_fill="black")
    return _image_result(ctx, image, "captioned", "Added image caption text.")


def image_round_corners(ctx):
    Image, ImageDraw, *_ = _pillow()
    image = _open_image(ctx.require_file()).convert("RGBA")
    radius = _int(ctx, "radius", 48, minimum=1, maximum=2000)
    mask = Image.new("L", image.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        [0, 0, image.width, image.height], radius=radius, fill=255)
    image.putalpha(mask)
    return _image_result(ctx, image, "rounded",
                         "Rounded image corners with transparency.", fmt="png")


def image_background(ctx):
    Image, *_ = _pillow()
    image = _open_image(ctx.require_file()).convert("RGBA")
    color = str(ctx.p("color", "#ffffff"))
    background = Image.new("RGBA", image.size, color)
    return _image_result(ctx, Image.alpha_composite(background, image),
                         "background", f"Placed image on {color} background.")


def image_exif_rotate(ctx):
    _, _, _, _, ImageOps = _pillow()
    return _image_result(ctx, ImageOps.exif_transpose(
        _open_image(ctx.require_file())), "oriented",
        "Applied EXIF orientation to image pixels.")


# ------------------------------------------------------------------
# Text handlers
# ------------------------------------------------------------------

def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?।])\s+|\n+", text)
            if len(s.strip()) > 20]


def text_word_count(ctx):
    text = ctx.require_text()
    words = re.findall(r"\b[\w'-]+\b", text, re.UNICODE)
    data = {"characters": len(text), "characters_no_spaces":
            len(re.sub(r"\s", "", text)), "words": len(words),
            "sentences": len(_sentences(text)),
            "paragraphs": len([p for p in re.split(r"\n\s*\n", text) if p.strip()]),
            "lines": len(text.splitlines()),
            "reading_minutes": round(len(words) / 200, 2)}
    return _result(json.dumps(data, indent=2), data=data,
                   method="deterministic text counting")


def text_summarize(ctx):
    text = ctx.require_text()
    sentences = _sentences(text)
    if not sentences:
        raise ToolError("Provide at least a few sentences to summarize.")
    limit = _int(ctx, "sentences", 5, minimum=1, maximum=30)
    freq = Counter(w.lower() for w in re.findall(r"[A-Za-z]{3,}", text))
    scored = sorted(enumerate(sentences),
                    key=lambda pair: sum(freq[w.lower()] for w in
                                         re.findall(r"[A-Za-z]{3,}", pair[1])),
                    reverse=True)[:limit]
    summary = " ".join(s for _, s in sorted(scored))
    return _result(summary, data={"source_sentences": len(sentences),
                                  "summary_sentences": len(scored)},
                   method="extractive frequency summary; no invented text")


def text_keywords(ctx):
    text = ctx.require_text()
    stop = set("the a an and or of to in is are was were for with on at by "
               "this that it as be from der die das und ist ein eine mit".split())
    words = [w.lower() for w in re.findall(r"[A-Za-zÄÖÜäöüß]{3,}", text)
             if w.lower() not in stop]
    keywords = [{"keyword": word, "count": count}
                for word, count in Counter(words).most_common(
                    _int(ctx, "count", 20, minimum=1, maximum=100))]
    return _result(json.dumps(keywords, indent=2, ensure_ascii=False),
                   data={"keywords": keywords},
                   method="frequency keyword extraction")


def text_readability(ctx):
    text = ctx.require_text()
    words = re.findall(r"[A-Za-z]+", text)
    sentences = max(1, len(_sentences(text)))
    syllables = sum(max(1, len(re.findall(r"[aeiouy]+", w.lower())))
                    for w in words)
    flesch = 206.835 - 1.015 * (len(words) / sentences) \
        - 84.6 * (syllables / max(1, len(words)))
    grade = 0.39 * (len(words) / sentences) \
        + 11.8 * (syllables / max(1, len(words))) - 15.59
    data = {"words": len(words), "sentences": sentences,
            "flesch_reading_ease": round(flesch, 1),
            "flesch_kincaid_grade": round(grade, 1),
            "note": "English-oriented estimate"}
    return _result(json.dumps(data, indent=2), data=data,
                   method="Flesch/Flesch-Kincaid formulas")


def text_sentiment(ctx):
    text = ctx.require_text().lower()
    positive = set("good great excellent amazing love happy best success "
                   "beautiful helpful fast easy win positive glad".split())
    negative = set("bad terrible awful hate sad worst fail failure broken "
                   "slow hard poor negative angry problem".split())
    words = re.findall(r"[a-z]+", text)
    pos = sum(w in positive for w in words)
    neg = sum(w in negative for w in words)
    label = "positive" if pos > neg else "negative" if neg > pos else "neutral"
    data = {"label": label, "positive_hits": pos, "negative_hits": neg,
            "note": "small lexicon signal, not a trained sentiment model"}
    return _result(json.dumps(data, indent=2), data=data,
                   method="transparent lexicon sentiment")


def text_language(ctx):
    result = detect_language(ctx.require_text())
    return _result(json.dumps(result, indent=2, ensure_ascii=False),
                   data=result, method="WiseNtry script/language detector")


def text_case(ctx):
    text = ctx.require_text()
    mode = str(ctx.p("mode", "title")).lower()
    transforms = {
        "upper": str.upper, "lower": str.lower, "title": str.title,
        "sentence": lambda s: ". ".join(p.strip().capitalize()
                                         for p in s.split(".")),
        "camel": lambda s: "".join(w.capitalize() for w in
                                   re.findall(r"[A-Za-z0-9]+", s)),
        "pascal": lambda s: "".join(w.capitalize() for w in
                                    re.findall(r"[A-Za-z0-9]+", s)),
        "snake": lambda s: "_".join(re.findall(r"[a-z0-9]+", s.lower())),
        "kebab": lambda s: "-".join(re.findall(r"[a-z0-9]+", s.lower())),
        "constant": lambda s: "_".join(
            re.findall(r"[A-Z0-9]+", s.upper())),
    }
    if mode == "camel":
        pascal = transforms["pascal"](text)
        result = pascal[:1].lower() + pascal[1:]
    elif mode in transforms:
        result = transforms[mode](text)
    else:
        raise ToolError("mode must be upper/lower/title/sentence/camel/"
                        "pascal/snake/kebab/constant.")
    return _result(result, data={"mode": mode}, method="case transformation")


def text_slug(ctx):
    text = unicodedata.normalize("NFKD", ctx.require_text())
    slug = re.sub(r"[^a-z0-9]+", "-",
                  text.encode("ascii", "ignore").decode().lower()).strip("-")
    return _result(slug or "untitled", method="Unicode-normalised slug")


def _lines_tool(mode):
    def handler(ctx):
        lines = ctx.require_text().splitlines()
        if mode == "dedupe":
            seen, out = set(), []
            for line in lines:
                if line not in seen:
                    seen.add(line); out.append(line)
        elif mode == "sort":
            out = sorted(lines, key=str.lower)
        elif mode == "sort-desc":
            out = sorted(lines, key=str.lower, reverse=True)
        elif mode == "reverse":
            out = list(reversed(lines))
        elif mode == "trim":
            out = [line.strip() for line in lines if line.strip()]
        elif mode == "number":
            out = [f"{i}. {line}" for i, line in enumerate(lines, 1)]
        else:
            out = lines
        return _result("\n".join(out), data={"lines": len(out)},
                       method=f"line operation: {mode}")
    return handler


def text_find_replace(ctx):
    text = ctx.require_text()
    find = str(ctx.p("find", "") or "")
    if not find:
        raise ToolError("Provide params.find.")
    replacement = str(ctx.p("replace", "") or "")
    if ctx.p("regex"):
        try:
            result, count = re.subn(find, replacement, text)
        except re.error as exc:
            raise ToolError(f"Invalid regex: {exc}") from exc
    else:
        count = text.count(find)
        result = text.replace(find, replacement)
    return _result(result, data={"replacements": count},
                   method="find/replace" + (" regex" if ctx.p("regex") else ""))


def _extract_pattern(pattern, label):
    def handler(ctx):
        values = []
        for match in re.finditer(pattern, ctx.require_text(), re.I):
            value = match.group(0)
            if value not in values:
                values.append(value)
        return _result("\n".join(values) or f"No {label} found.",
                       data={label: values, "count": len(values)},
                       method=f"regex {label} extraction")
    return handler


def text_clean(ctx):
    text = ctx.require_text()
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = "\n".join(line.strip() for line in text.splitlines()).strip()
    return _result(text, method="whitespace/Unicode cleanup")


def markdown_to_html(ctx):
    text = ctx.require_text("Markdown")
    out, in_list = [], False
    for raw in text.splitlines():
        line = raw.rstrip()
        line = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)",
                      r'<a href="\2">\1</a>', html.escape(line))
        line = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", line)
        line = re.sub(r"`([^`]+)`", r"<code>\1</code>", line)
        heading = re.match(r"(#{1,6})\s+(.*)", line)
        if heading:
            level = len(heading.group(1))
            out.append(f"<h{level}>{heading.group(2)}</h{level}>")
        elif line.startswith(("- ", "* ")):
            if not in_list:
                out.append("<ul>"); in_list = True
            out.append(f"<li>{line[2:]}</li>")
            continue
        elif line.strip():
            out.append(f"<p>{line}</p>")
        if in_list and not line.startswith(("- ", "* ")):
            out.append("</ul>"); in_list = False
    if in_list:
        out.append("</ul>")
    document = "<!doctype html><html><head><meta charset='utf-8'>" \
        "<title>WiseNtry document</title></head><body>" + "\n".join(out) + \
        "</body></html>"
    return _result(document, file=_text_file("document.html", document,
                                             "text/html"),
                   method="safe subset Markdown-to-HTML converter")


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts, self.skip = [], False
    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.skip = True
        if tag in {"p", "br", "div", "li", "h1", "h2", "h3"}:
            self.parts.append("\n")
    def handle_endtag(self, tag):
        if tag in {"script", "style"}:
            self.skip = False
    def handle_data(self, data):
        if not self.skip and data.strip():
            self.parts.append(data.strip())


def html_to_text(ctx):
    parser = _TextExtractor()
    parser.feed(ctx.require_text("HTML"))
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(parser.parts)).strip()
    return _result(text, method="HTMLParser text extraction; scripts ignored")


def text_diff(ctx):
    a, b = ctx.text, ctx.secondary_text
    if len(ctx.files) >= 2:
        a, b = file_text(ctx.files[0]), file_text(ctx.files[1])
    if not a or not b:
        raise ToolError("Provide text and secondary_text, or two files.")
    diff = "\n".join(difflib.unified_diff(
        a.splitlines(), b.splitlines(), fromfile="before",
        tofile="after", lineterm=""))
    return _result(diff or "Texts are identical.",
                   data={"similarity": difflib.SequenceMatcher(
                       None, a, b).ratio()},
                   method="difflib unified diff")


def text_grammar_check(ctx):
    text = ctx.require_text()
    issues = []
    checks = [
        (r"\b(\w+)\s+\1\b", "Repeated word"),
        (r"\s+[,.!?;:]", "Space before punctuation"),
        (r"[.!?][A-Z]", "Missing space after sentence punctuation"),
        (r"\bi\b", "Lowercase standalone 'i'"),
        (r"\s{2,}", "Multiple spaces"),
    ]
    for pattern, label in checks:
        for match in re.finditer(pattern, text, re.I):
            issues.append({"issue": label, "text": match.group(0),
                           "position": match.start()})
    if text and text[-1] not in ".!?":
        issues.append({"issue": "No ending punctuation", "text": text[-20:],
                       "position": len(text) - 1})
    return _result(json.dumps(issues, indent=2) if issues else "No basic issues found.",
                   data={"issues": issues},
                   method="basic deterministic grammar/style checks")


def text_flashcards(ctx):
    result = exam_cards(str(ctx.p("title", "Notes")),
                        ctx.require_text("study notes"))
    return _result(json.dumps(result, indent=2, ensure_ascii=False),
                   data=result, method="WiseNtry Exam Mode extractive cards")


def text_outline(ctx):
    text = ctx.require_text()
    headings = [line.strip("# ").strip() for line in text.splitlines()
                if line.strip().startswith("#")]
    if not headings:
        headings = [s[:90] for s in _sentences(text)[:8]]
    outline = "\n".join(f"{i}. {h}" for i, h in enumerate(headings, 1))
    return _result(outline, data={"sections": headings},
                   method="heading/sentence outline extraction")


# ------------------------------------------------------------------
# Data handlers
# ------------------------------------------------------------------

def _csv_rows(text: str) -> tuple[list[str], list[dict]]:
    sample = text[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = ","
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    if not reader.fieldnames:
        raise ToolError("CSV needs a header row.")
    rows = []
    for row in reader:
        rows.append({str(k): ("" if v is None else str(v))
                     for k, v in row.items() if k is not None})
        if len(rows) > MAX_CSV_ROWS:
            raise ToolError(f"CSV exceeds {MAX_CSV_ROWS} rows.")
    return [str(x) for x in reader.fieldnames if x is not None], rows


def _rows_csv(fields: list[str], rows: list[dict]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def _data_text(ctx, label="CSV/data text") -> str:
    if ctx.text.strip():
        return ctx.text
    if ctx.files:
        return file_text(ctx.files[0])
    raise ToolError(f"Provide {label} or upload a data file.")


def data_csv_analyze(ctx):
    result = analyze_table(_data_text(ctx, "CSV text"))
    return _result(json.dumps(result, indent=2, ensure_ascii=False),
                   data=result, method=result.get("method", "CSV analysis"))


def data_csv_to_json(ctx):
    fields, rows = _csv_rows(_data_text(ctx))
    text = json.dumps(rows, indent=2, ensure_ascii=False)
    return _result(text, data={"rows": len(rows), "columns": fields},
                   file=_text_file("data.json", text, "application/json"),
                   method="CSV DictReader to JSON")


def data_json_to_csv(ctx):
    try:
        value = json.loads(_data_text(ctx, "JSON text"))
    except json.JSONDecodeError as exc:
        raise ToolError(f"Invalid JSON: {exc}") from exc
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(x, dict) for x in value):
        raise ToolError("JSON must be an object or a list of objects.")
    fields = []
    for row in value:
        for key in row:
            if key not in fields:
                fields.append(str(key))
    rows = [{k: json.dumps(v, ensure_ascii=False)
             if isinstance(v, (dict, list)) else v for k, v in row.items()}
            for row in value]
    text = _rows_csv(fields, rows)
    return _result(text, data={"rows": len(rows), "columns": fields},
                   file=_text_file("data.csv", text, "text/csv"),
                   method="JSON objects to CSV")


def data_csv_clean(ctx):
    fields, rows = _csv_rows(_data_text(ctx))
    seen, cleaned = set(), []
    for row in rows:
        clean = {k: re.sub(r"\s+", " ", v).strip() for k, v in row.items()}
        key = tuple(clean.get(f, "") for f in fields)
        if key not in seen and any(key):
            seen.add(key); cleaned.append(clean)
    text = _rows_csv(fields, cleaned)
    return _result(text, data={"before_rows": len(rows),
                               "after_rows": len(cleaned)},
                   file=_text_file("cleaned.csv", text, "text/csv"),
                   method="trim whitespace + remove empty/duplicate rows")


def data_csv_sort(ctx):
    fields, rows = _csv_rows(_data_text(ctx))
    column = str(ctx.p("column") or fields[0])
    if column not in fields:
        raise ToolError(f"Column '{column}' not found. Columns: {fields}")
    def key(row):
        value = row.get(column, "")
        try:
            return (0, float(value.replace(",", "")))
        except ValueError:
            return (1, value.lower())
    rows.sort(key=key, reverse=bool(ctx.p("descending")))
    text = _rows_csv(fields, rows)
    return _result(text, file=_text_file("sorted.csv", text, "text/csv"),
                   method=f"CSV sort by {column}")


def data_csv_filter(ctx):
    fields, rows = _csv_rows(_data_text(ctx))
    column = str(ctx.p("column") or fields[0])
    if column not in fields:
        raise ToolError(f"Column '{column}' not found.")
    operator_name = str(ctx.p("operator", "contains")).lower()
    expected = str(ctx.p("value", "") or "")
    def keep(row):
        value = row.get(column, "")
        if operator_name == "equals":
            return value == expected
        if operator_name == "not_equals":
            return value != expected
        if operator_name in {"gt", "lt", "gte", "lte"}:
            try:
                left, right = float(value), float(expected)
            except ValueError:
                return False
            return {"gt": left > right, "lt": left < right,
                    "gte": left >= right, "lte": left <= right}[operator_name]
        return expected.lower() in value.lower()
    filtered = [row for row in rows if keep(row)]
    text = _rows_csv(fields, filtered)
    return _result(text, data={"matched_rows": len(filtered)},
                   file=_text_file("filtered.csv", text, "text/csv"),
                   method=f"CSV filter {column} {operator_name} {expected}")


def data_csv_select(ctx):
    fields, rows = _csv_rows(_data_text(ctx))
    raw = ctx.p("columns") or ctx.prompt
    selected = raw if isinstance(raw, list) else [
        x.strip() for x in re.split(r"[,;]", str(raw)) if x.strip()]
    selected = [x for x in selected if x in fields]
    if not selected:
        raise ToolError(f"Select valid columns from {fields}.")
    text = _rows_csv(selected, rows)
    return _result(text, file=_text_file("selected.csv", text, "text/csv"),
                   method="CSV column selection")


def data_csv_merge(ctx):
    texts = []
    if ctx.text.strip():
        texts.append(ctx.text)
    texts.extend(file_text(item) for item in ctx.files)
    if len(texts) < 2:
        raise ToolError("Upload at least two CSV files to merge.")
    all_fields, all_rows = [], []
    for text in texts:
        fields, rows = _csv_rows(text)
        for field_name in fields:
            if field_name not in all_fields:
                all_fields.append(field_name)
        all_rows.extend(rows)
    text = _rows_csv(all_fields, all_rows)
    return _result(text, data={"rows": len(all_rows), "columns": all_fields},
                   file=_text_file("merged.csv", text, "text/csv"),
                   method="CSV union merge by column name")


def data_csv_split(ctx):
    fields, rows = _csv_rows(_data_text(ctx))
    every = _int(ctx, "rows_per_file", 1000, minimum=1, maximum=MAX_CSV_ROWS)
    entries = [(f"part-{i // every + 1}.csv",
                _rows_csv(fields, rows[i:i + every]).encode())
               for i in range(0, len(rows), every)] or [("part-1.csv", b"")]
    return _result(f"Split CSV into {len(entries)} file(s).",
                   file=ToolFile("csv-split.zip", _zip_bytes(entries),
                                 "application/zip"),
                   method="CSV row split; output ZIP")


def data_json_format(ctx):
    try:
        value = json.loads(_data_text(ctx, "JSON text"))
    except json.JSONDecodeError as exc:
        raise ToolError(f"Invalid JSON: {exc}") from exc
    indent = _int(ctx, "indent", 2, minimum=0, maximum=8)
    text = json.dumps(value, indent=indent, ensure_ascii=False,
                      sort_keys=bool(ctx.p("sort_keys")))
    return _result(text, file=_text_file("formatted.json", text,
                                         "application/json"),
                   method="JSON parse + pretty-print")


def data_json_schema(ctx):
    try:
        value = json.loads(_data_text(ctx, "JSON text"))
    except json.JSONDecodeError as exc:
        raise ToolError(f"Invalid JSON: {exc}") from exc
    def schema(item):
        if isinstance(item, dict):
            return {"type": "object",
                    "properties": {k: schema(v) for k, v in item.items()},
                    "required": list(item)}
        if isinstance(item, list):
            return {"type": "array",
                    "items": schema(item[0]) if item else {}}
        if isinstance(item, bool):
            return {"type": "boolean"}
        if isinstance(item, int):
            return {"type": "integer"}
        if isinstance(item, float):
            return {"type": "number"}
        if item is None:
            return {"type": "null"}
        return {"type": "string"}
    result = schema(value)
    return _result(json.dumps(result, indent=2), data=result,
                   method="JSON structure inference")


def _xml_to_obj(element):
    children = list(element)
    if not children:
        return (element.text or "").strip()
    result = {}
    for child in children:
        value = _xml_to_obj(child)
        tag = child.tag.split("}")[-1]
        if tag in result:
            if not isinstance(result[tag], list):
                result[tag] = [result[tag]]
            result[tag].append(value)
        else:
            result[tag] = value
    return result


def data_xml_to_json(ctx):
    try:
        root = ET.fromstring(_data_text(ctx, "XML text"))
    except ET.ParseError as exc:
        raise ToolError(f"Invalid XML: {exc}") from exc
    value = {root.tag.split("}")[-1]: _xml_to_obj(root)}
    text = json.dumps(value, indent=2, ensure_ascii=False)
    return _result(text, data=value,
                   file=_text_file("data.json", text, "application/json"),
                   method="XML ElementTree to JSON")


def data_json_to_xml(ctx):
    try:
        value = json.loads(_data_text(ctx, "JSON text"))
    except json.JSONDecodeError as exc:
        raise ToolError(f"Invalid JSON: {exc}") from exc
    def build(tag, item):
        safe_tag = re.sub(r"[^A-Za-z0-9_.-]", "_", str(tag)) or "item"
        if isinstance(item, dict):
            inner = "".join(build(k, v) for k, v in item.items())
        elif isinstance(item, list):
            inner = "".join(build("item", v) for v in item)
        else:
            inner = html.escape("" if item is None else str(item))
        return f"<{safe_tag}>{inner}</{safe_tag}>"
    text = '<?xml version="1.0" encoding="UTF-8"?>\n' + build("root", value)
    return _result(text, file=_text_file("data.xml", text, "application/xml"),
                   method="JSON to XML with escaped values")


def data_json_to_yaml(ctx):
    try:
        value = json.loads(_data_text(ctx, "JSON text"))
    except json.JSONDecodeError as exc:
        raise ToolError(f"Invalid JSON: {exc}") from exc
    def dump(item, indent=0):
        pad = "  " * indent
        if isinstance(item, dict):
            if not item:
                return "{}"
            lines = []
            for key, val in item.items():
                if isinstance(val, (dict, list)) and val:
                    lines.append(f"{pad}{key}:\n{dump(val, indent + 1)}")
                else:
                    lines.append(f"{pad}{key}: {dump(val, indent + 1)}")
            return "\n".join(lines)
        if isinstance(item, list):
            if not item:
                return "[]"
            return "\n".join(f"{pad}- {dump(v, indent + 1).lstrip()}"
                             if not isinstance(v, (dict, list))
                             else f"{pad}-\n{dump(v, indent + 1)}"
                             for v in item)
        if isinstance(item, str):
            return json.dumps(item, ensure_ascii=False)
        if item is None:
            return "null"
        return str(item).lower() if isinstance(item, bool) else str(item)
    text = dump(value)
    return _result(text, file=_text_file("data.yaml", text, "text/yaml"),
                   method="JSON to YAML subset writer")


def data_yaml_to_json(ctx):
    # Safe flat/nested subset: mappings, lists of scalars, scalar values.
    root: dict = {}
    stack: list[tuple[int, object]] = [(-1, root)]
    for raw in _data_text(ctx, "YAML text").splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        line = raw.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if line.startswith("- "):
            if not isinstance(parent, list):
                raise ToolError("YAML subset parser: list item outside list.")
            parent.append(_yaml_scalar(line[2:]))
            continue
        if ":" not in line or not isinstance(parent, dict):
            raise ToolError("YAML subset parser supports mappings and scalar lists.")
        key, value = line.split(":", 1)
        value = value.strip()
        if value:
            parent[key.strip()] = _yaml_scalar(value)
        else:
            child: dict = {}
            parent[key.strip()] = child
            stack.append((indent, child))
    text = json.dumps(root, indent=2, ensure_ascii=False)
    return _result(text, data=root,
                   file=_text_file("data.json", text, "application/json"),
                   method="safe YAML subset parser (no arbitrary tags/objects)")


def _yaml_scalar(value: str):
    value = value.strip()
    if value in {"null", "~"}:
        return None
    if value in {"true", "false"}:
        return value == "true"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value.strip("\"'")


def _xlsx_rows(data: bytes) -> list[list[str]]:
    entries = dict(_safe_zip_entries(ToolFile("book.xlsx", data)))
    if "sheet1.xml" not in entries and not any(
            name.startswith("sheet") for name in entries):
        # _safe_zip_entries flattens names; find the first sheet part.
        raise ToolError("XLSX worksheet not found.")
    shared = []
    if "sharedStrings.xml" in entries:
        root = ET.fromstring(entries["sharedStrings.xml"])
        ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        for item in root.findall("m:si", ns):
            shared.append("".join(t.text or "" for t in item.findall(".//m:t", ns)))
    sheet_name = "sheet1.xml" if "sheet1.xml" in entries else next(
        name for name in entries if name.startswith("sheet"))
    root = ET.fromstring(entries[sheet_name])
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    rows = []
    for row in root.findall(".//m:row", ns):
        values = []
        for cell in row.findall("m:c", ns):
            value_node = cell.find("m:v", ns)
            inline = cell.find(".//m:t", ns)
            value = ""
            if cell.get("t") == "s" and value_node is not None:
                index = int(value_node.text or 0)
                value = shared[index] if index < len(shared) else ""
            elif inline is not None:
                value = inline.text or ""
            elif value_node is not None:
                value = value_node.text or ""
            values.append(value)
        rows.append(values)
        if len(rows) > MAX_CSV_ROWS:
            raise ToolError("Spreadsheet exceeds row limit.")
    return rows


def data_xlsx_to_csv(ctx):
    item = ctx.require_file((".xlsx",))
    rows = _xlsx_rows(item.data)
    buf = io.StringIO()
    csv.writer(buf).writerows(rows)
    text = buf.getvalue()
    return _result(text, data={"rows": len(rows)},
                   file=_text_file(f"{_stem(item.name)}.csv", text, "text/csv"),
                   method="XLSX zip/XML first-sheet extraction")


def _xlsx_bytes(fields, rows) -> bytes:
    def cell_ref(col, row):
        letters = ""
        col += 1
        while col:
            col, rem = divmod(col - 1, 26)
            letters = chr(65 + rem) + letters
        return f"{letters}{row}"
    sheet_rows = []
    all_rows = [fields] + [[row.get(f, "") for f in fields] for row in rows]
    for r, values in enumerate(all_rows, 1):
        cells = []
        for c, value in enumerate(values):
            ref = cell_ref(c, r)
            try:
                number = float(str(value).replace(",", ""))
                cells.append(f'<c r="{ref}"><v>{number:g}</v></c>')
            except ValueError:
                cells.append(f'<c r="{ref}" t="inlineStr"><is><t>'
                             f'{html.escape(str(value))}</t></is></c>')
        sheet_rows.append(f'<row r="{r}">{"".join(cells)}</row>')
    sheet = ('<?xml version="1.0" encoding="UTF-8"?>'
             '<worksheet xmlns="http://schemas.openxmlformats.org/'
             'spreadsheetml/2006/main"><sheetData>' + "".join(sheet_rows) +
             "</sheetData></worksheet>")
    workbook = ('<?xml version="1.0" encoding="UTF-8"?>'
                '<workbook xmlns="http://schemas.openxmlformats.org/'
                'spreadsheetml/2006/main" xmlns:r="http://schemas.'
                'openxmlformats.org/officeDocument/2006/relationships">'
                '<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/>'
                "</sheets></workbook>")
    content_types = ('<?xml version="1.0" encoding="UTF-8"?>'
                     '<Types xmlns="http://schemas.openxmlformats.org/'
                     'package/2006/content-types"><Default Extension="rels" '
                     'ContentType="application/vnd.openxmlformats-package.'
                     'relationships+xml"/><Default Extension="xml" '
                     'ContentType="application/xml"/><Override PartName='
                     '"/xl/workbook.xml" ContentType="application/vnd.'
                     'openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
                     '<Override PartName="/xl/worksheets/sheet1.xml" '
                     'ContentType="application/vnd.openxmlformats-officedocument.'
                     'spreadsheetml.worksheet+xml"/></Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/'
            'package/2006/relationships"><Relationship Id="rId1" Type='
            '"http://schemas.openxmlformats.org/officeDocument/2006/'
            'relationships/officeDocument" Target="xl/workbook.xml"/>'
            "</Relationships>")
    workbook_rels = ('<?xml version="1.0" encoding="UTF-8"?>'
                     '<Relationships xmlns="http://schemas.openxmlformats.org/'
                     'package/2006/relationships"><Relationship Id="rId1" '
                     'Type="http://schemas.openxmlformats.org/officeDocument/'
                     '2006/relationships/worksheet" Target="worksheets/'
                     'sheet1.xml"/></Relationships>')
    return _zip_bytes([("[Content_Types].xml", content_types.encode()),
                       ("_rels/.rels", rels.encode()),
                       ("xl/workbook.xml", workbook.encode()),
                       ("xl/_rels/workbook.xml.rels", workbook_rels.encode()),
                       ("xl/worksheets/sheet1.xml", sheet.encode())])


def data_csv_to_xlsx(ctx):
    fields, rows = _csv_rows(_data_text(ctx))
    return _result(f"Converted {len(rows)} CSV rows to XLSX.",
                   file=ToolFile("data.xlsx", _xlsx_bytes(fields, rows),
                                 "application/vnd.openxmlformats-officedocument."
                                 "spreadsheetml.sheet"),
                   method="stdlib XLSX writer")


def data_table_markdown(ctx):
    fields, rows = _csv_rows(_data_text(ctx))
    def clean(value):
        return str(value).replace("|", "\\|").replace("\n", " ")
    lines = ["| " + " | ".join(map(clean, fields)) + " |",
             "| " + " | ".join("---" for _ in fields) + " |"]
    lines.extend("| " + " | ".join(clean(row.get(f, "")) for f in fields) + " |"
                 for row in rows[:1000])
    text = "\n".join(lines)
    return _result(text, file=_text_file("table.md", text, "text/markdown"),
                   method="CSV to Markdown table")


def data_groupby(ctx):
    fields, rows = _csv_rows(_data_text(ctx))
    group = str(ctx.p("group_by") or fields[0])
    value_col = str(ctx.p("value") or (fields[1] if len(fields) > 1 else fields[0]))
    if group not in fields or value_col not in fields:
        raise ToolError(f"Choose group_by/value from {fields}.")
    groups: dict[str, list[float]] = defaultdict(list)
    counts: Counter = Counter()
    for row in rows:
        counts[row[group]] += 1
        try:
            groups[row[group]].append(float(row[value_col].replace(",", "")))
        except ValueError:
            pass
    result = [{"group": key, "count": counts[key],
               "sum": round(sum(groups[key]), 6),
               "mean": round(statistics.fmean(groups[key]), 6)
               if groups[key] else None}
              for key in sorted(counts)]
    return _result(json.dumps(result, indent=2), data={"groups": result},
                   method=f"CSV group-by {group}, aggregate {value_col}")


def data_chart_svg(ctx):
    fields, rows = _csv_rows(_data_text(ctx))
    label_col = str(ctx.p("label") or fields[0])
    value_col = str(ctx.p("value") or (fields[1] if len(fields) > 1 else fields[0]))
    points = []
    for row in rows[:50]:
        try:
            points.append((row[label_col], float(row[value_col].replace(",", ""))))
        except (KeyError, ValueError):
            continue
    if not points:
        raise ToolError("No numeric chart values found.")
    width, height, pad = 900, 520, 70
    maximum = max(abs(v) for _, v in points) or 1
    bar_w = (width - 2 * pad) / len(points)
    bars = []
    for i, (label, value) in enumerate(points):
        bar_h = abs(value) / maximum * (height - 2 * pad)
        x, y = pad + i * bar_w, height - pad - bar_h
        bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w*0.7:.1f}" '
                    f'height="{bar_h:.1f}" fill="#7c3aed"/>'
                    f'<text x="{x+bar_w*0.35:.1f}" y="{height-pad+22}" '
                    f'text-anchor="middle" font-size="12">'
                    f'{html.escape(str(label)[:18])}</text>'
                    f'<text x="{x+bar_w*0.35:.1f}" y="{y-6:.1f}" '
                    f'text-anchor="middle" font-size="12">{value:g}</text>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
           f'height="{height}" viewBox="0 0 {width} {height}">'
           f'<rect width="100%" height="100%" fill="white"/>'
           f'<text x="{width/2}" y="36" text-anchor="middle" '
           f'font-size="20" font-family="sans-serif">'
           f'{html.escape(value_col)} by {html.escape(label_col)}</text>'
           + "".join(bars) + "</svg>")
    return _result("Created an SVG bar chart.",
                   file=_text_file("chart.svg", svg, "image/svg+xml"),
                   method="CSV to deterministic SVG chart")


def data_statistics(ctx):
    values = _param_numbers(ctx, "values", "numbers")
    if not values:
        raise ToolError("Provide numbers in text or params.values.")
    data = {"count": len(values), "sum": sum(values),
            "mean": statistics.fmean(values),
            "median": statistics.median(values),
            "min": min(values), "max": max(values),
            "range": max(values) - min(values),
            "stdev_population": statistics.pstdev(values)
            if len(values) > 1 else 0}
    return _result(json.dumps(data, indent=2), data=data,
                   method="statistics module")


# ------------------------------------------------------------------
# Code / developer handlers
# ------------------------------------------------------------------

def _codec(mode):
    def handler(ctx):
        text = ctx.require_text()
        if mode == "base64-encode":
            result = base64.b64encode(text.encode()).decode()
        elif mode == "base64-decode":
            try:
                result = base64.b64decode(text, validate=True).decode()
            except Exception as exc:
                raise ToolError("Input is not valid Base64 UTF-8.") from exc
        elif mode == "url-encode":
            result = urllib.parse.quote(text, safe="")
        elif mode == "url-decode":
            result = urllib.parse.unquote_plus(text)
        elif mode == "html-encode":
            result = html.escape(text, quote=True)
        else:
            result = html.unescape(text)
        return _result(result, method=f"{mode} codec")
    return handler


def code_hash(ctx):
    algorithm = str(ctx.p("algorithm", "sha256")).lower()
    if algorithm not in hashlib.algorithms_guaranteed:
        raise ToolError("Choose md5, sha1, sha224, sha256, sha384 or sha512.")
    data = ctx.files[0].data if ctx.files else ctx.require_text().encode()
    digest = hashlib.new(algorithm, data).hexdigest()
    return _result(digest, data={"algorithm": algorithm, "digest": digest,
                                 "bytes": len(data)},
                   method=f"hashlib {algorithm}")


def code_uuid(ctx):
    count = _int(ctx, "count", 1, minimum=1, maximum=100)
    values = [str(uuid.uuid4()) for _ in range(count)]
    return _result("\n".join(values), data={"uuids": values},
                   method="uuid4 generation")


def code_password_generate(ctx):
    length = _int(ctx, "length", 20, minimum=8, maximum=128)
    alphabet = string.ascii_letters + string.digits + "!@#$%^&*()-_=+"
    password = "".join(secrets.choice(alphabet) for _ in range(length))
    return _result(password, data={"length": length},
                   method="secrets module CSPRNG; not stored")


def code_password_strength(ctx):
    password = ctx.require_text("password")
    classes = sum(bool(re.search(pattern, password)) for pattern in
                  (r"[a-z]", r"[A-Z]", r"\d", r"[^A-Za-z0-9]"))
    score = min(100, len(password) * 4 + classes * 12)
    label = "strong" if score >= 80 else "medium" if score >= 50 else "weak"
    return _result(json.dumps({"label": label, "score": score,
                               "length": len(password),
                               "character_classes": classes}, indent=2),
                   data={"label": label, "score": score},
                   method="length/character-class estimate; password not stored")


def code_regex_test(ctx):
    pattern = str(ctx.p("pattern") or "")
    if not pattern:
        raise ToolError("Provide params.pattern.")
    if len(pattern) > 1000:
        raise ToolError("Regex pattern is too long.")
    try:
        matches = [{"match": m.group(0), "start": m.start(),
                    "end": m.end(), "groups": list(m.groups())}
                   for m in re.finditer(pattern, ctx.require_text())]
    except re.error as exc:
        raise ToolError(f"Invalid regex: {exc}") from exc
    return _result(json.dumps(matches, indent=2), data={"matches": matches},
                   method="Python re finditer")


def code_cron_explain(ctx):
    expression = ctx.require_text("cron expression").strip()
    parts = expression.split()
    if len(parts) != 5:
        raise ToolError("Cron expression needs 5 fields: minute hour day month weekday.")
    names = ["minute", "hour", "day of month", "month", "day of week"]
    explanation = "; ".join(f"{name}: {value}" for name, value in zip(names, parts))
    return _result(f"Cron '{expression}' means {explanation}.",
                   data={"fields": dict(zip(names, parts))},
                   method="cron field explanation")


def code_timestamp(ctx):
    raw = str(ctx.p("timestamp") or ctx.text or "").strip()
    if not raw:
        now = _dt.datetime.now(_dt.timezone.utc)
        return _result(now.isoformat(), data={"unix": int(now.timestamp())},
                       method="current UTC timestamp")
    try:
        value = float(raw)
        moment = _dt.datetime.fromtimestamp(
            value / 1000 if value > 10_000_000_000 else value,
            tz=_dt.timezone.utc)
        return _result(moment.isoformat(),
                       data={"unix": int(moment.timestamp()),
                             "utc": moment.isoformat()},
                       method="Unix timestamp conversion")
    except ValueError:
        try:
            moment = _dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ToolError("Provide a Unix timestamp or ISO date/time.") from exc
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=_dt.timezone.utc)
        return _result(str(int(moment.timestamp())),
                       data={"unix": int(moment.timestamp()),
                             "utc": moment.astimezone(_dt.timezone.utc).isoformat()},
                       method="ISO date/time conversion")


def code_color_convert(ctx):
    raw = str(ctx.p("color") or ctx.text or "").strip()
    match = re.fullmatch(r"#?([0-9a-fA-F]{6})", raw)
    if match:
        value = match.group(1)
        rgb = tuple(int(value[i:i+2], 16) for i in (0, 2, 4))
    else:
        nums = _numbers_from_text(raw)
        if len(nums) != 3:
            raise ToolError("Provide #RRGGBB or R,G,B.")
        rgb = tuple(max(0, min(255, int(x))) for x in nums)
    hsl = colorsys.rgb_to_hls(*(x / 255 for x in rgb))
    data = {"hex": "#%02x%02x%02x" % rgb, "rgb": list(rgb),
            "hsl": [round(hsl[0] * 360), round(hsl[2] * 100),
                    round(hsl[1] * 100)]}
    return _result(json.dumps(data, indent=2), data=data,
                   method="HEX/RGB/HSL conversion")


def code_jwt_decode(ctx):
    token = ctx.require_text("JWT").strip()
    parts = token.split(".")
    if len(parts) != 3:
        raise ToolError("JWT must have header.payload.signature.")
    decoded = []
    for part in parts[:2]:
        padded = part + "=" * (-len(part) % 4)
        try:
            decoded.append(json.loads(base64.urlsafe_b64decode(padded)))
        except Exception as exc:
            raise ToolError("JWT header/payload is not valid Base64 JSON.") from exc
    data = {"header": decoded[0], "payload": decoded[1],
            "signature_verified": False}
    return _result(json.dumps(data, indent=2), data=data,
                   method="JWT decode only; signature NOT verified")


def code_sql_format(ctx):
    sql = re.sub(r"\s+", " ", ctx.require_text("SQL")).strip()
    for keyword in ("SELECT", "FROM", "WHERE", "GROUP BY", "ORDER BY",
                    "HAVING", "LIMIT", "JOIN", "LEFT JOIN", "RIGHT JOIN",
                    "INNER JOIN", "VALUES", "SET"):
        sql = re.sub(rf"\b{keyword}\b", f"\n{keyword}", sql, flags=re.I)
    return _result(sql.strip(), method="basic SQL keyword formatter")


def code_python_check(ctx):
    code = ctx.require_text("Python code")
    try:
        tree = ast.parse(code)
        compile(tree, "<wisentry>", "exec")
    except SyntaxError as exc:
        return _result(f"Syntax error at line {exc.lineno}: {exc.msg}",
                       data={"valid": False, "line": exc.lineno,
                             "error": exc.msg},
                       method="Python AST parse/compile check; code not executed")
    functions = [node.name for node in ast.walk(tree)
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    classes = [node.name for node in ast.walk(tree)
               if isinstance(node, ast.ClassDef)]
    return _result("Python syntax is valid. Code was not executed.",
                   data={"valid": True, "functions": functions,
                         "classes": classes},
                   method="Python AST parse/compile check; code not executed")


def code_minify(ctx):
    code = ctx.require_text("CSS/JS code")
    language = str(ctx.p("language", "css")).lower()
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    if language in {"js", "javascript"}:
        code = re.sub(r"(?m)^\s*//.*$", "", code)
    code = re.sub(r"\s+", " ", code)
    code = re.sub(r"\s*([{}:;,>])\s*", r"\1", code).strip()
    return _result(code, data={"before_chars": len(ctx.text),
                               "after_chars": len(code)},
                   method="basic CSS/JS minifier; test before production use")


def code_markdown_table(ctx):
    return data_table_markdown(ctx)


def code_qr(ctx):
    # QR generation needs a dedicated encoder; use segno only if the
    # deployment installed it, otherwise fail honestly.
    try:
        import segno
    except ImportError as exc:
        raise ToolError(
            "QR generation needs the segno package on the server.",
            code="dependency_missing", status=503) from exc
    text = ctx.require_text("QR text/URL")
    buf = io.BytesIO()
    segno.make(text, error="m").save(buf, kind="png", scale=8)
    return _result("Generated QR code.", file=ToolFile(
        "qr-code.png", buf.getvalue(), "image/png"),
        method="segno QR encoder")


# ------------------------------------------------------------------
# Web handlers
# ------------------------------------------------------------------

def web_url_parse(ctx):
    raw = str(ctx.p("url") or ctx.text or "").strip()
    parsed = urllib.parse.urlparse(raw)
    if not parsed.scheme or not parsed.netloc:
        raise ToolError("Provide a full URL including https://.")
    data = {"scheme": parsed.scheme, "host": parsed.hostname,
            "port": parsed.port, "path": parsed.path,
            "query": dict(urllib.parse.parse_qsl(parsed.query)),
            "fragment": parsed.fragment}
    return _result(json.dumps(data, indent=2), data=data,
                   method="urllib URL parsing")


def web_url_build(ctx):
    base = str(ctx.p("url") or ctx.text or "").strip()
    params = ctx.p("query") or {}
    if not isinstance(params, dict):
        raise ToolError("params.query must be an object.")
    parsed = urllib.parse.urlparse(base)
    query = dict(urllib.parse.parse_qsl(parsed.query))
    query.update({str(k): str(v) for k, v in params.items()})
    url = urllib.parse.urlunparse(parsed._replace(
        query=urllib.parse.urlencode(query)))
    return _result(url, data={"url": url}, method="URL query builder")


def web_robots(ctx):
    domain = str(ctx.p("domain") or ctx.text or "").strip().rstrip("/")
    disallow = ctx.p("disallow") or ["/admin/", "/private/"]
    if isinstance(disallow, str):
        disallow = [x.strip() for x in disallow.split(",") if x.strip()]
    lines = ["User-agent: *"]
    lines.extend(f"Disallow: {path}" for path in disallow)
    if domain:
        lines.append(f"Sitemap: {domain}/sitemap.xml")
    text = "\n".join(lines)
    return _result(text, file=_text_file("robots.txt", text),
                   method="robots.txt generator")


def web_sitemap(ctx):
    urls = [line.strip() for line in ctx.require_text("URLs, one per line").splitlines()
            if line.strip().startswith(("http://", "https://"))]
    if not urls:
        raise ToolError("Provide at least one full URL.")
    entries = "".join(f"<url><loc>{html.escape(url)}</loc></url>"
                      for url in urls[:5000])
    text = ('<?xml version="1.0" encoding="UTF-8"?>'
            '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
            + entries + "</urlset>")
    return _result(text, data={"urls": len(urls)},
                   file=_text_file("sitemap.xml", text, "application/xml"),
                   method="sitemap.xml generator")


def web_meta_tags(ctx):
    title = html.escape(str(ctx.p("title") or ctx.text or "WiseNtry AI"))
    description = html.escape(str(ctx.p("description", "") or ""))
    url = html.escape(str(ctx.p("url", "") or ""))
    image = html.escape(str(ctx.p("image", "") or ""))
    lines = [f"<title>{title}</title>",
             f'<meta name="description" content="{description}">',
             f'<meta property="og:title" content="{title}">',
             f'<meta property="og:description" content="{description}">']
    if url:
        lines.append(f'<meta property="og:url" content="{url}">')
    if image:
        lines.append(f'<meta property="og:image" content="{image}">')
    lines.append('<meta name="twitter:card" content="summary_large_image">')
    return _result("\n".join(lines), method="SEO/Open Graph meta generator")


class _LinkParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links, self.meta = [], {}
    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == "a" and values.get("href"):
            self.links.append(values["href"])
        if tag == "meta":
            key = values.get("property") or values.get("name")
            if key and values.get("content"):
                self.meta[key] = values["content"]
        if tag == "title":
            self.meta["_in_title"] = True
    def handle_data(self, data):
        if self.meta.get("_in_title") and data.strip():
            self.meta["title"] = data.strip()
            self.meta.pop("_in_title", None)


def web_extract_links(ctx):
    text = ctx.require_text("HTML or text")
    parser = _LinkParser()
    parser.feed(text)
    links = parser.links or re.findall(r"https?://[^\s\"'<>]+", text)
    unique = list(dict.fromkeys(links))
    return _result("\n".join(unique), data={"links": unique,
                                            "count": len(unique)},
                   method="HTML/text link extraction")


def web_html_preview_info(ctx):
    parser = _LinkParser()
    parser.feed(ctx.require_text("HTML"))
    return _result(json.dumps(parser.meta, indent=2), data=parser.meta,
                   method="HTML title/meta extraction")


def web_html_validate(ctx):
    text = ctx.require_text("HTML")
    issues = []
    for tag in ("html", "head", "body", "title"):
        if f"<{tag}" not in text.lower():
            issues.append(f"Missing <{tag}> element")
    if "<meta charset" not in text.lower():
        issues.append("Missing charset meta")
    if re.search(r"<img(?![^>]*\balt=)", text, re.I):
        issues.append("Image without alt attribute")
    return _result("\n".join(issues) if issues else "Basic HTML checks passed.",
                   data={"issues": issues},
                   method="basic HTML structure/accessibility checks")


def _validate_public_url(url: str) -> urllib.parse.ParseResult:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ToolError("Only public http/https URLs can be fetched.")
    if parsed.username or parsed.password:
        raise ToolError("URLs with embedded credentials are rejected.")
    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or
                                   (443 if parsed.scheme == "https" else 80),
                                   type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ToolError("Could not resolve that hostname.") from exc
    for info in infos:
        address = ipaddress.ip_address(info[4][0])
        if not address.is_global:
            raise ToolError("Private/local network URLs are blocked (SSRF guard).",
                            code="ssrf_blocked")
    return parsed


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def web_fetch(ctx):
    url = str(ctx.p("url") or ctx.text or "").strip()
    opener = urllib.request.build_opener(_NoRedirect)
    for _ in range(4):
        _validate_public_url(url)
        request = urllib.request.Request(
            url, headers={"User-Agent": "WiseNtryAI-Tools/1.0",
                          "Accept": "text/html,text/plain,application/json"})
        try:
            with opener.open(request, timeout=8) as response:
                data = response.read(2_000_001)
                if len(data) > 2_000_000:
                    raise ToolError("Fetched page exceeds 2 MB limit.")
                content_type = response.headers.get_content_type()
                text = data.decode("utf-8", "replace")
                return _result(text[:200_000],
                               data={"url": url, "status": response.status,
                                     "content_type": content_type,
                                     "bytes": len(data)},
                               method="SSRF-guarded public URL fetch; "
                                      "2 MB / 8s limits")
        except urllib.error.HTTPError as exc:
            if exc.code in {301, 302, 303, 307, 308} and exc.headers.get("Location"):
                url = urllib.parse.urljoin(url, exc.headers["Location"])
                continue
            raise ToolError(f"URL returned HTTP {exc.code}.") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise ToolError(f"Could not fetch URL: {exc}") from exc
    raise ToolError("Too many redirects.")


def web_research_sources(ctx):
    query = str(ctx.p("query") or ctx.text or ctx.prompt).strip()
    if not query:
        raise ToolError("Provide a research query.")
    info = understand_query(query)
    candidates = []
    for sub in info.subqueries:
        candidates.extend(search_sources(
            sub[:300], limit=8, timeout=8.0,
            language=str(ctx.p("language", "en"))))
    sources = filter_sources(info, candidates, limit=6)
    return _result(json.dumps(sources, indent=2, ensure_ascii=False),
                   data={"sources": sources},
                   method="Wikipedia API citations; empty means no result, "
                          "never invented")


# ------------------------------------------------------------------
# Productivity / finance / maths handlers
# ------------------------------------------------------------------

_SAFE_OPS = {ast.Add: operator.add, ast.Sub: operator.sub,
             ast.Mult: operator.mul, ast.Div: operator.truediv,
             ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
             ast.Pow: operator.pow, ast.USub: operator.neg,
             ast.UAdd: operator.pos}
_SAFE_FUNCS = {"sqrt": math.sqrt, "abs": abs, "round": round,
               "min": min, "max": max, "sin": math.sin, "cos": math.cos,
               "tan": math.tan, "log": math.log, "log10": math.log10,
               "ceil": math.ceil, "floor": math.floor}


def _safe_eval(expression: str) -> float:
    tree = ast.parse(expression, mode="eval")
    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ToolError("Exponent is too large.")
            return _SAFE_OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return _SAFE_OPS[type(node.op)](visit(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in _SAFE_FUNCS and not node.keywords:
            return float(_SAFE_FUNCS[node.func.id](
                *[visit(arg) for arg in node.args]))
        if isinstance(node, ast.Name) and node.id in {"pi", "e"}:
            return math.pi if node.id == "pi" else math.e
        raise ToolError("Only arithmetic expressions are allowed.")
    value = visit(tree)
    if not math.isfinite(value):
        raise ToolError("Result is not finite.")
    return value


def calc_calculator(ctx):
    expression = str(ctx.p("expression") or ctx.text or "").strip()
    expression = re.sub(r"^(calculate|compute|what is)\s+", "",
                        expression, flags=re.I).rstrip("?")
    if not expression:
        raise ToolError("Provide an arithmetic expression.")
    value = _safe_eval(expression)
    return _result(f"{expression} = {value:g}",
                   data={"expression": expression, "result": value},
                   method="safe AST arithmetic evaluator; no code execution")


def _finance_result(title, data, formula):
    lines = [title, f"Formula: {formula}"]
    lines.extend(f"{k}: {v}" for k, v in data.items())
    return _result("\n".join(lines), data=data, method=formula)


def calc_percentage(ctx):
    mode = str(ctx.p("mode", "part_of_whole"))
    if mode == "percent_of":
        percent = ctx.p("percent", ctx.p("part"))
        value = ctx.p("value", ctx.p("whole"))
        if percent is None or value is None:
            numbers = _numbers_from_text(ctx.prompt or ctx.text)
            if len(numbers) >= 2:
                percent, value = numbers[0], numbers[1]
        if percent is None or value is None:
            raise ToolError("Provide percent and value.")
        percent, value = float(percent), float(value)
        result = percent / 100 * value
        return _finance_result(
            "Percentage",
            {"percent": percent, "value": value,
             "result": round(result, 6)},
            f"{percent}% of {value} = {percent}/100 x {value}")
    values = _param_numbers(ctx, "part", "whole")
    if len(values) < 2:
        raise ToolError("Provide part and whole, or percent and value.")
    result = values[0] / values[1] * 100 if values[1] else 0
    return _finance_result("Percentage", {"percent": round(result, 6)},
                           f"{values[0]} / {values[1]} x 100")


def calc_emi(ctx):
    principal = _num(ctx, "principal", (_param_numbers(ctx, "principal") or [0])[0],
                     minimum=0)
    annual = _num(ctx, "annual_rate", 10, minimum=0, maximum=100)
    months = _int(ctx, "months", 12, minimum=1, maximum=600)
    if principal <= 0:
        raise ToolError("Provide principal amount.")
    monthly = annual / 1200
    emi = principal / months if monthly == 0 else \
        principal * monthly * (1 + monthly) ** months / ((1 + monthly) ** months - 1)
    return _finance_result("EMI", {
        "principal": principal, "annual_rate_percent": annual,
        "months": months, "emi": round(emi, 2),
        "total_payment": round(emi * months, 2),
        "total_interest": round(emi * months - principal, 2)},
        "P*r*(1+r)^n / ((1+r)^n - 1), r = annual rate / 1200")


def calc_sip(ctx):
    monthly = _num(ctx, "monthly", (_param_numbers(ctx, "monthly") or [0])[0],
                   minimum=0)
    annual = _num(ctx, "annual_return", 12, minimum=-50, maximum=100)
    years = _num(ctx, "years", 10, minimum=0.1, maximum=60)
    if monthly <= 0:
        raise ToolError("Provide monthly SIP amount.")
    months = int(round(years * 12))
    rate = annual / 1200
    future = monthly * months if rate == 0 else \
        monthly * (((1 + rate) ** months - 1) / rate) * (1 + rate)
    invested = monthly * months
    return _finance_result("SIP projection (not a guarantee)", {
        "monthly": monthly, "years": years, "invested": round(invested, 2),
        "estimated_value": round(future, 2),
        "estimated_gain": round(future - invested, 2)},
        "monthly annuity-due future value formula")


def calc_compound(ctx):
    principal = _num(ctx, "principal", (_param_numbers(ctx, "principal") or [0])[0],
                     minimum=0)
    annual = _num(ctx, "annual_rate", 8, minimum=-50, maximum=100)
    years = _num(ctx, "years", 5, minimum=0, maximum=100)
    compounds = _int(ctx, "compounds_per_year", 1, minimum=1, maximum=365)
    future = principal * (1 + annual / 100 / compounds) ** (compounds * years)
    return _finance_result("Compound interest", {
        "principal": principal, "future_value": round(future, 2),
        "interest": round(future - principal, 2)},
        "P(1 + r/n)^(nt)")


def calc_gst(ctx):
    amount = _num(ctx, "amount", (_param_numbers(ctx, "amount") or [0])[0],
                  minimum=0)
    rate = _num(ctx, "rate", 18, minimum=0, maximum=100)
    inclusive = bool(ctx.p("inclusive"))
    if inclusive:
        base = amount / (1 + rate / 100)
        tax = amount - base
        total = amount
    else:
        base, tax, total = amount, amount * rate / 100, amount * (1 + rate / 100)
    return _finance_result("GST/VAT", {
        "base_amount": round(base, 2), "rate_percent": rate,
        "tax": round(tax, 2), "total": round(total, 2),
        "cgst": round(tax / 2, 2), "sgst": round(tax / 2, 2)},
        "tax = base x rate%; CGST/SGST split shown for intra-state India")


def calc_discount(ctx):
    price = _num(ctx, "price", (_param_numbers(ctx, "price") or [0])[0],
                 minimum=0)
    percent = _num(ctx, "percent", 10, minimum=0, maximum=100)
    saving = price * percent / 100
    return _finance_result("Discount", {
        "original": price, "discount_percent": percent,
        "saving": round(saving, 2), "final_price": round(price - saving, 2)},
        "saving = price x percent%")


def calc_bmi(ctx):
    weight = _num(ctx, "weight_kg", (_param_numbers(ctx, "weight_kg") or [0])[0],
                  minimum=1, maximum=500)
    height = _num(ctx, "height_m", 1.7, minimum=0.5, maximum=2.8)
    if height > 3:
        height /= 100
    bmi = weight / height ** 2
    label = ("underweight" if bmi < 18.5 else "healthy range" if bmi < 25
             else "overweight" if bmi < 30 else "obesity range")
    return _finance_result("BMI", {"weight_kg": weight, "height_m": height,
                                   "bmi": round(bmi, 2), "category": label},
                           "weight kg / height m^2; screening only")


def calc_age(ctx):
    raw = str(ctx.p("birth_date") or ctx.text or "").strip()
    try:
        birth = _dt.date.fromisoformat(raw[:10])
    except ValueError as exc:
        raise ToolError("Provide birth_date as YYYY-MM-DD.") from exc
    today = _dt.date.today()
    years = today.year - birth.year - ((today.month, today.day) <
                                       (birth.month, birth.day))
    return _result(f"Age: {years} years ({(today-birth).days} days).",
                   data={"years": years, "days": (today - birth).days},
                   method="calendar age calculation")


def calc_date_difference(ctx):
    start_raw = str(ctx.p("start") or "")
    end_raw = str(ctx.p("end") or "")
    if not start_raw or not end_raw:
        dates = re.findall(r"\d{4}-\d{2}-\d{2}", ctx.text)
        if len(dates) >= 2:
            start_raw, end_raw = dates[:2]
    try:
        start, end = _dt.date.fromisoformat(start_raw), _dt.date.fromisoformat(end_raw)
    except ValueError as exc:
        raise ToolError("Provide start/end as YYYY-MM-DD.") from exc
    days = (end - start).days
    return _result(f"{days} days between {start} and {end}.",
                   data={"days": days, "weeks": round(days / 7, 2)},
                   method="calendar date subtraction")


def calc_add_days(ctx):
    raw = str(ctx.p("date") or _dt.date.today().isoformat())
    days = _int(ctx, "days", 1, minimum=-36500, maximum=36500)
    try:
        start = _dt.date.fromisoformat(raw[:10])
    except ValueError as exc:
        raise ToolError("Provide date as YYYY-MM-DD.") from exc
    result = start + _dt.timedelta(days=days)
    return _result(result.isoformat(), data={"date": result.isoformat(),
                                             "weekday": result.strftime("%A")},
                   method="calendar day addition")


def calc_timezone(ctx):
    raw = str(ctx.p("datetime") or ctx.text or "").strip()
    source = str(ctx.p("from_timezone", "Europe/Berlin"))
    target = str(ctx.p("to_timezone", "Asia/Kolkata"))
    try:
        moment = _dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=ZoneInfo(source))
        converted = moment.astimezone(ZoneInfo(target))
    except (ValueError, ZoneInfoNotFoundError) as exc:
        raise ToolError(f"Invalid datetime/timezone: {exc}") from exc
    return _result(converted.isoformat(),
                   data={"from": moment.isoformat(),
                         "to": converted.isoformat(),
                         "from_timezone": source, "to_timezone": target},
                   method="zoneinfo timezone conversion")


_UNIT_FACTORS = {
    "length": {"mm": .001, "cm": .01, "m": 1, "km": 1000,
               "inch": .0254, "ft": .3048, "yard": .9144, "mile": 1609.344},
    "mass": {"g": .001, "kg": 1, "tonne": 1000, "lb": .45359237,
             "oz": .028349523125},
    "data": {"byte": 1, "kb": 1000, "mb": 1000**2, "gb": 1000**3,
             "kib": 1024, "mib": 1024**2, "gib": 1024**3},
    "time": {"second": 1, "minute": 60, "hour": 3600, "day": 86400},
}


def calc_unit_convert(ctx):
    value = _num(ctx, "value", (_param_numbers(ctx, "value") or [1])[0])
    source = str(ctx.p("from", "km")).lower()
    target = str(ctx.p("to", "mile")).lower()
    if source in {"c", "celsius", "f", "fahrenheit", "k", "kelvin"}:
        celsius = {"c": value, "celsius": value,
                   "f": (value - 32) * 5 / 9, "fahrenheit": (value - 32) * 5 / 9,
                   "k": value - 273.15, "kelvin": value - 273.15}[source]
        result = {"c": celsius, "celsius": celsius,
                  "f": celsius * 9 / 5 + 32,
                  "fahrenheit": celsius * 9 / 5 + 32,
                  "k": celsius + 273.15, "kelvin": celsius + 273.15}[target]
    else:
        family = next((units for units in _UNIT_FACTORS.values()
                       if source in units and target in units), None)
        if not family:
            raise ToolError("Unsupported unit pair. Try km->mile, kg->lb, "
                            "GB->MiB, hour->minute, C->F.")
        result = value * family[source] / family[target]
    return _result(f"{value:g} {source} = {result:g} {target}",
                   data={"value": value, "from": source, "to": target,
                         "result": result},
                   method="unit conversion factors")


def productivity_pomodoro(ctx):
    task = str(ctx.p("task") or ctx.text or "Focus task")
    sessions = _int(ctx, "sessions", 4, minimum=1, maximum=20)
    focus = _int(ctx, "focus_minutes", 25, minimum=5, maximum=120)
    break_minutes = _int(ctx, "break_minutes", 5, minimum=1, maximum=60)
    lines = [f"Pomodoro plan for: {task}"]
    minute = 0
    for i in range(1, sessions + 1):
        lines.append(f"Session {i}: {minute}-{minute+focus} min focus")
        minute += focus
        if i < sessions:
            lines.append(f"Break: {minute}-{minute+break_minutes} min")
            minute += break_minutes
    return _result("\n".join(lines), data={"total_minutes": minute},
                   method="Pomodoro schedule generator")


def productivity_todo(ctx):
    tasks = [line.strip(" -") for line in ctx.require_text("tasks").splitlines()
             if line.strip()]
    scored = []
    for task in tasks:
        lower = task.lower()
        urgent = any(w in lower for w in ("urgent", "today", "deadline", "asap"))
        important = any(w in lower for w in ("exam", "job", "client", "pay",
                                             "submit", "project", "health"))
        quadrant = ("Do first" if urgent and important else
                    "Schedule" if important else
                    "Delegate/quick" if urgent else "Later")
        scored.append({"task": task, "quadrant": quadrant})
    order = {"Do first": 0, "Schedule": 1, "Delegate/quick": 2, "Later": 3}
    scored.sort(key=lambda x: order[x["quadrant"]])
    return _result("\n".join(f"[{x['quadrant']}] {x['task']}" for x in scored),
                   data={"tasks": scored},
                   method="Eisenhower keyword prioritisation")


def productivity_meeting(ctx):
    notes = ctx.require_text("meeting notes/topic")
    title = str(ctx.p("title", "Meeting"))
    actions = [s for s in _sentences(notes)
               if any(w in s.lower() for w in ("will", "action", "todo",
                                               "deadline", "follow up"))]
    text = (f"# {title}\n\n## Agenda / notes\n{notes}\n\n"
            "## Decisions\n- \n\n## Action items\n" +
            ("\n".join(f"- {a}" for a in actions) or "- ") +
            "\n\n## Next meeting\n- ")
    return _result(text, file=_text_file("meeting-notes.md", text,
                                         "text/markdown"),
                   method="meeting notes template + action extraction")


def productivity_invoice(ctx):
    seller = str(ctx.p("seller", "Seller"))
    buyer = str(ctx.p("buyer", "Buyer"))
    amount = _num(ctx, "amount", (_param_numbers(ctx, "amount") or [0])[0],
                  minimum=0)
    tax_rate = _num(ctx, "tax_rate", 0, minimum=0, maximum=100)
    currency = str(ctx.p("currency", "INR"))
    number = str(ctx.p("invoice_number") or
                 f"INV-{_dt.date.today():%Y%m%d}-{secrets.randbelow(9000)+1000}")
    tax = amount * tax_rate / 100
    body = (f"Invoice number: {number}\nDate: {_dt.date.today().isoformat()}\n"
            f"From: {seller}\nTo: {buyer}\n\n"
            f"Description: {ctx.text or 'Services'}\n"
            f"Subtotal: {currency} {amount:.2f}\n"
            f"Tax ({tax_rate:g}%): {currency} {tax:.2f}\n"
            f"Total due: {currency} {amount+tax:.2f}")
    return _result(body, data={"invoice_number": number,
                               "total": round(amount + tax, 2)},
                   file=ToolFile(f"{number}.pdf",
                                 export_pdf(f"Invoice {number}", body),
                                 "application/pdf"),
                   method="invoice generator + WiseNtry PDF writer")


def productivity_cv_match(ctx):
    cv = ctx.text
    job = ctx.secondary_text
    if len(ctx.files) >= 2:
        cv, job = file_text(ctx.files[0]), file_text(ctx.files[1])
    if not cv.strip() or not job.strip():
        raise ToolError("Provide CV text and job description (secondary_text).")
    result = cv_job_match(cv, job)
    return _result(json.dumps(result, indent=2, ensure_ascii=False),
                   data=result, method="WiseNtry CV-to-job skill matching")


def productivity_roman(ctx):
    raw = str(ctx.p("number") or ctx.text or "").strip().upper()
    if raw.isdigit():
        number = int(raw)
        if not 1 <= number <= 3999:
            raise ToolError("Roman numerals support 1-3999.")
        pairs = [(1000,"M"),(900,"CM"),(500,"D"),(400,"CD"),(100,"C"),
                 (90,"XC"),(50,"L"),(40,"XL"),(10,"X"),(9,"IX"),
                 (5,"V"),(4,"IV"),(1,"I")]
        result = ""
        for value, symbol in pairs:
            while number >= value:
                result += symbol; number -= value
        return _result(result, method="Roman numeral conversion")
    values = {"I":1,"V":5,"X":10,"L":50,"C":100,"D":500,"M":1000}
    if not raw or any(c not in values for c in raw):
        raise ToolError("Provide a number or Roman numeral.")
    total = 0
    for i, char in enumerate(raw):
        value = values[char]
        total += -value if i + 1 < len(raw) and values[raw[i+1]] > value else value
    return _result(str(total), data={"number": total},
                   method="Roman numeral conversion")


def productivity_number_words(ctx):
    value = _int(ctx, "number", int((_param_numbers(ctx, "number") or [0])[0]),
                 minimum=0, maximum=999_999_999)
    ones = ["zero","one","two","three","four","five","six","seven","eight",
            "nine","ten","eleven","twelve","thirteen","fourteen","fifteen",
            "sixteen","seventeen","eighteen","nineteen"]
    tens = ["","","twenty","thirty","forty","fifty","sixty","seventy",
            "eighty","ninety"]
    def under1000(n):
        parts = []
        if n >= 100:
            parts.append(ones[n//100] + " hundred"); n %= 100
        if n >= 20:
            parts.append(tens[n//10] + (("-" + ones[n%10]) if n%10 else ""))
        elif n:
            parts.append(ones[n])
        return " ".join(parts)
    if value == 0:
        return _result("zero", method="number-to-words")
    scales = [(10**7, "crore"), (10**5, "lakh"), (1000, "thousand")]
    parts, remaining = [], value
    for scale, name in scales:
        if remaining >= scale:
            parts.append(under1000(remaining//scale) + " " + name)
            remaining %= scale
    if remaining:
        parts.append(under1000(remaining))
    return _result(" ".join(parts), data={"number": value},
                   method="Indian-system number-to-words")


def productivity_random_picker(ctx):
    options = [line.strip() for line in ctx.require_text("options").splitlines()
               if line.strip()]
    if len(options) < 2:
        options = [x.strip() for x in ctx.text.split(",") if x.strip()]
    if len(options) < 2:
        raise ToolError("Provide at least two options.")
    choice = secrets.choice(options)
    return _result(choice, data={"choice": choice, "options": options},
                   method="secrets module random choice")


def productivity_decision_matrix(ctx):
    # Params: options=[{name, scores:[...]}], weights=[...]
    options = ctx.p("options")
    if not isinstance(options, list) or not options:
        raise ToolError("Provide params.options with name/scores.")
    weights = ctx.p("weights") or []
    ranked = []
    for option in options:
        scores = [float(x) for x in option.get("scores", [])]
        use_weights = [float(weights[i]) if i < len(weights) else 1
                       for i in range(len(scores))]
        total = sum(s*w for s, w in zip(scores, use_weights))
        ranked.append({"name": str(option.get("name", "Option")),
                       "weighted_score": round(total, 4), "scores": scores})
    ranked.sort(key=lambda x: x["weighted_score"], reverse=True)
    return _result(json.dumps(ranked, indent=2), data={"ranking": ranked},
                   method="weighted decision matrix")


# ------------------------------------------------------------------
# Registry
# ------------------------------------------------------------------

_REGISTRY: dict[str, Tool] = {}


def _add(tool_id, name, category, description, handler, keywords=(),
         accepts=("text",), requires=(), params_hint="", icon="tool",
         dependency=None):
    if tool_id in _REGISTRY:
        raise ValueError(f"Duplicate tool id {tool_id}")
    _REGISTRY[tool_id] = Tool(
        tool_id, name, category, description, handler, tuple(keywords),
        tuple(accepts), tuple(requires), params_hint, icon, dependency)


def _register_tools() -> None:
    pdf = ("files",); pdf_req = ("files",)
    # PDF & documents (30)
    _add("pdf_merge", "Merge PDF", "PDF & Documents",
         "Combine multiple PDFs into one file.", pdf_merge,
         ("merge pdf", "combine pdf", "join pdf"), pdf, pdf_req,
         "Upload 2+ PDFs", "book", "pypdf")
    _add("pdf_split", "Split PDF", "PDF & Documents",
         "Split a PDF into parts or single pages (ZIP).", pdf_split,
         ("split pdf", "separate pdf pages"), pdf, pdf_req,
         "every or ranges e.g. 1-3;4-6", "book", "pypdf")
    _add("pdf_extract_pages", "Extract PDF Pages", "PDF & Documents",
         "Keep only selected pages.", _pdf_pages_tool("extracted", "Extracted"),
         ("extract pages", "keep pages"), pdf, pdf_req,
         "pages: 1,3-5 / even / odd", "book", "pypdf")
    _add("pdf_delete_pages", "Delete PDF Pages", "PDF & Documents",
         "Remove selected pages.", _pdf_pages_tool("without-pages", "Kept"),
         ("delete pdf pages", "remove pdf pages"), pdf, pdf_req,
         "pages: 2,5-7", "book", "pypdf")
    _add("pdf_rotate", "Rotate PDF", "PDF & Documents",
         "Rotate all or selected pages.", pdf_rotate,
         ("rotate pdf", "turn pdf pages"), pdf, pdf_req,
         "angle: 90/180/270; pages optional", "refresh", "pypdf")
    _add("pdf_reorder", "Reorder PDF Pages", "PDF & Documents",
         "Put pages in a new order.", _pdf_pages_tool("reordered", "Reordered"),
         ("reorder pdf", "rearrange pdf pages"), pdf, pdf_req,
         "pages: 3,1,2", "book", "pypdf")
    _add("pdf_reverse", "Reverse PDF Pages", "PDF & Documents",
         "Reverse the page order.", _pdf_pages_tool("reversed", "Reversed"),
         ("reverse pdf", "flip pdf order"), pdf, pdf_req, "", "refresh", "pypdf")
    _add("pdf_insert_blank", "Insert Blank Page", "PDF & Documents",
         "Insert blank pages at a position.", pdf_insert_blank,
         ("insert blank page", "add blank pdf page"), pdf, pdf_req,
         "position, count", "plus", "pypdf")
    _add("pdf_page_numbers", "Add Page Numbers", "PDF & Documents",
         "Stamp page numbers on every page.", pdf_page_numbers,
         ("page numbers", "number pdf pages"), pdf, pdf_req,
         "format: Page {page} of {total}", "book", "pypdf")
    _add("pdf_watermark", "Watermark PDF", "PDF & Documents",
         "Add a diagonal text watermark.", pdf_watermark,
         ("watermark pdf", "add watermark"), ("files", "text"), pdf_req,
         "watermark text, opacity, angle", "shield", "pypdf")
    _add("pdf_header_footer", "PDF Header & Footer", "PDF & Documents",
         "Add header/footer text to every page.", pdf_header_footer,
         ("pdf header", "pdf footer"), pdf, pdf_req,
         "header, footer; {page}/{total} supported", "book", "pypdf")
    _add("pdf_metadata_view", "PDF Metadata", "PDF & Documents",
         "View pages, sizes, metadata and form fields.", pdf_metadata_view,
         ("pdf metadata", "pdf info", "pdf details"), pdf, pdf_req,
         "", "search", "pypdf")
    _add("pdf_metadata_set", "Edit PDF Metadata", "PDF & Documents",
         "Set title, author, subject and keywords.", pdf_metadata_set,
         ("edit pdf metadata", "set pdf title"), pdf, pdf_req,
         "title, author, subject, keywords", "edit", "pypdf")
    _add("pdf_compress", "Compress PDF", "PDF & Documents",
         "Recompress streams and remove duplicate objects.", pdf_compress,
         ("compress pdf", "compress this pdf", "reduce pdf size", "shrink pdf", "pdf compress"), pdf, pdf_req,
         "", "download", "pypdf")
    _add("pdf_extract_text", "PDF to Text", "PDF & Documents",
         "Extract embedded text page by page.", pdf_extract_text,
         ("pdf to text", "extract pdf text"), pdf, pdf_req,
         "pages optional", "book", "pypdf")
    _add("pdf_extract_images", "Extract PDF Images", "PDF & Documents",
         "Extract embedded images as ZIP.", pdf_extract_images,
         ("extract pdf images", "pdf images"), pdf, pdf_req,
         "", "image", "pypdf")
    _add("images_to_pdf", "Images to PDF", "PDF & Documents",
         "Convert images into one PDF.", images_to_pdf,
         ("images to pdf", "jpg to pdf", "png to pdf"), pdf, pdf_req,
         "Upload images in order", "image", "pypdf")
    _add("text_to_pdf", "Text to PDF", "PDF & Documents",
         "Create a PDF from text.", text_to_pdf,
         ("text to pdf", "make pdf from text"), ("text",), ("text",),
         "title", "book")
    _add("markdown_to_pdf", "Markdown to PDF", "PDF & Documents",
         "Create a PDF from Markdown.", markdown_to_pdf,
         ("markdown to pdf", "md to pdf"), ("text",), ("text",),
         "title", "book")
    _add("docx_to_text", "DOCX to Text", "PDF & Documents",
         "Extract Word document text.", docx_to_text,
         ("docx to text", "word to text"), pdf, pdf_req, "", "book")
    _add("docx_to_pdf", "DOCX to PDF", "PDF & Documents",
         "Convert DOCX text layout to PDF.", docx_to_pdf,
         ("docx to pdf", "word to pdf"), pdf, pdf_req, "", "book")
    _add("pdf_to_docx", "PDF to DOCX", "PDF & Documents",
         "Convert embedded PDF text to Word paragraphs.", pdf_to_docx,
         ("pdf to docx", "pdf to word"), pdf, pdf_req, "", "book", "pypdf")
    _add("text_to_docx", "Text to DOCX", "PDF & Documents",
         "Create a Word document from text.", text_to_docx,
         ("text to docx", "make word document"), ("text",), ("text",),
         "title", "book")
    _add("pdf_encrypt", "Protect PDF", "PDF & Documents",
         "Encrypt a PDF with AES-256 password.", pdf_encrypt,
         ("protect pdf", "encrypt pdf", "pdf password"), pdf, pdf_req,
         "password", "lock", "pypdf")
    _add("pdf_decrypt", "Unlock PDF", "PDF & Documents",
         "Remove password using the correct password.", pdf_decrypt,
         ("unlock pdf", "remove pdf password", "decrypt pdf"), pdf, pdf_req,
         "password", "lock", "pypdf")
    _add("pdf_crop", "Crop PDF", "PDF & Documents",
         "Crop page margins in points.", pdf_crop,
         ("crop pdf", "trim pdf margins"), pdf, pdf_req,
         "left, bottom, right, top", "edit", "pypdf")
    _add("pdf_resize_pages", "Resize PDF Pages", "PDF & Documents",
         "Scale pages to a target size.", pdf_resize_pages,
         ("resize pdf", "pdf page size", "a4 pdf"), pdf, pdf_req,
         "width, height in points (A4=595x842)", "book", "pypdf")
    _add("pdf_redact_area", "Redact PDF Area", "PDF & Documents",
         "Cover an area with an opaque rectangle.", pdf_redact_area,
         ("redact pdf", "black out pdf"), pdf, pdf_req,
         "x, y, width, height, pages", "shield", "pypdf")
    _add("pdf_sign_text", "Sign PDF (Stamp)", "PDF & Documents",
         "Add a visible name/date signature stamp.", pdf_sign_text,
         ("sign pdf", "add signature pdf"), ("files", "text"), pdf_req,
         "name, date", "edit", "pypdf")
    _add("pdf_form_info", "PDF Form Fields", "PDF & Documents",
         "List AcroForm fields and values.", pdf_form_info,
         ("pdf form fields", "inspect pdf form"), pdf, pdf_req,
         "", "search", "pypdf")
    _add("pdf_form_fill", "Fill PDF Form", "PDF & Documents",
         "Fill AcroForm field values.", pdf_form_fill,
         ("fill pdf form", "complete pdf form"), pdf, pdf_req,
         "fields: {field_name: value}", "edit", "pypdf")
    _add("pdf_outline", "PDF Bookmarks", "PDF & Documents",
         "List PDF outline/bookmarks.", pdf_outline,
         ("pdf bookmarks", "pdf outline"), pdf, pdf_req, "", "bookmark", "pypdf")
    _add("pdf_add_bookmark", "Add PDF Bookmark", "PDF & Documents",
         "Add an outline bookmark.", pdf_add_bookmark,
         ("add pdf bookmark",), ("files", "text"), pdf_req,
         "title, page", "bookmark", "pypdf")
    _add("pdf_repair", "Repair / Rewrite PDF", "PDF & Documents",
         "Rewrite PDF structure for minor corruption.", pdf_repair,
         ("repair pdf", "fix pdf"), pdf, pdf_req, "", "tool", "pypdf")
    _add("document_compare", "Compare Documents", "PDF & Documents",
         "Diff two documents: lines, numbers and dates.",
         document_compare_tool, ("compare documents", "document diff"),
         ("text", "secondary_text", "files"), (), "", "search")
    _add("extract_fields", "Invoice Field Extractor", "PDF & Documents",
         "Extract dates, amounts, invoice numbers and contacts.",
         extract_fields_tool, ("extract invoice", "invoice fields"),
         ("text", "files"), ("text",), "", "search")
    _add("invoice_validate", "Invoice Arithmetic Validator",
         "PDF & Documents",
         "Recompute invoice lines, subtotal, tax and total.",
         invoice_validate_tool,
         ("validate invoice", "check invoice total",
          "invoice arithmetic"),
         ("text", "files"), ("text",), "", "search")
    _add("spam_phishing_check", "Spam / Phishing Check", "Text",
         "Signal-based risk check; abstains when uncertain.",
         spam_phishing_tool,
         ("spam check", "phishing check", "is this spam"),
         ("text", "files"), ("text",), "", "shield")
    _add("table_stats", "Table Statistics", "Data",
         "Mean, median, spread and change per numeric column.",
         table_stats_tool,
         ("table statistics", "table stats", "column statistics"),
         ("text", "files"), ("text",), "", "chart")
    _add("document_qa_extractive", "Document QA (Extractive)",
         "PDF & Documents",
         "Best supporting sentence from a document, or abstain.",
         document_qa_tool,
         ("document question", "answer from document"),
         ("text", "files"), ("text",),
         "question", "search")
    _add("document_xray", "Document X-Ray", "PDF & Documents",
         "Summary, risks, dates, entities and questions.",
         document_xray_tool, ("document xray", "x-ray document"),
         ("text", "files"), ("text",), "", "search")
    _add("zip_create", "Create ZIP", "PDF & Documents",
         "Bundle uploaded files into a ZIP.", zip_create,
         ("create zip", "zip files", "compress files"), pdf, pdf_req,
         "", "folder")
    _add("zip_list", "List ZIP Contents", "PDF & Documents",
         "Inspect archive entries safely.", zip_list,
         ("list zip", "zip contents"), pdf, pdf_req, "", "folder")
    _add("zip_extract_safe", "Validate / Repack ZIP", "PDF & Documents",
         "Reject unsafe paths and repack with safe names.", zip_extract,
         ("extract zip", "unzip safely"), pdf, pdf_req, "", "folder")

    # Image (22)
    img = ("files",); img_req = ("files",)
    for tool_id, name, desc, handler, keywords, hint in [
        ("image_info", "Image Info & EXIF", "Format, size, mode and EXIF.",
         image_info, ("image info", "exif"), ""),
        ("image_convert", "Convert Image", "PNG/JPG/WebP/BMP/GIF/TIFF conversion.",
         image_convert, ("convert image", "convert this image", "image to jpg", "image to png", "png to jpg", "jpg to png"),
         "format: png/jpg/webp"),
        ("image_resize", "Resize Image", "Resize with optional aspect ratio.",
         image_resize, ("resize image",), "width, height"),
        ("image_crop", "Crop Image", "Crop a rectangle.", image_crop,
         ("crop image",), "left, top, width, height"),
        ("image_rotate", "Rotate Image", "Rotate by any angle.", image_rotate,
         ("rotate image",), "angle"),
        ("image_flip_horizontal", "Flip Image Horizontally", "Mirror left-right.",
         _image_flip(True), ("flip image horizontal", "mirror image"), ""),
        ("image_flip_vertical", "Flip Image Vertically", "Mirror top-bottom.",
         _image_flip(False), ("flip image vertical",), ""),
        ("image_grayscale", "Grayscale Image", "Convert to black and white tones.",
         image_grayscale, ("grayscale image", "black and white image"), ""),
        ("image_invert", "Invert Image", "Invert colours.", image_invert,
         ("invert image", "negative image"), ""),
        ("image_blur", "Blur Image", "Gaussian blur.", image_blur,
         ("blur image",), "radius"),
        ("image_sharpen", "Sharpen Image", "Unsharp-mask sharpening.",
         image_sharpen, ("sharpen image",), "radius, percent"),
        ("image_brightness", "Image Brightness", "Adjust brightness factor.",
         _image_enhance("brightness"), ("brighten image", "image brightness"),
         "factor 0-5"),
        ("image_contrast", "Image Contrast", "Adjust contrast factor.",
         _image_enhance("contrast"), ("image contrast",), "factor 0-5"),
        ("image_saturation", "Image Saturation", "Adjust colour saturation.",
         _image_enhance("color"), ("image saturation", "more colorful image"),
         "factor 0-5"),
        ("image_compress", "Compress Image", "JPEG compression and max width.",
         image_compress, ("compress image", "reduce image size"),
         "quality, max_width"),
        ("image_thumbnail", "Image Thumbnail", "Create a bounded thumbnail.",
         image_thumbnail, ("thumbnail image",), "size"),
        ("image_watermark", "Watermark Image", "Add text watermark.",
         image_watermark, ("watermark image",), "watermark text"),
        ("image_border", "Image Border", "Add a coloured border.", image_border,
         ("image border", "add border image"), "width, color"),
        ("image_strip_metadata", "Remove Image Metadata",
         "Re-encode without EXIF.", image_strip_metadata,
         ("remove exif", "strip image metadata"), ""),
        ("image_palette", "Image Colour Palette", "Dominant sampled colours.",
         image_palette, ("image palette", "dominant colors"), "count"),
        ("image_collage", "Image Collage", "Grid collage from multiple images.",
         image_collage, ("image collage", "photo collage"),
         "columns, cell_size"),
        ("image_split_grid", "Split Image Grid", "Split into tiles ZIP.",
         image_split_grid, ("split image", "image grid"), "rows, columns"),
        ("image_favicon", "Favicon Generator", "ICO plus PNG icon sizes.",
         image_favicon, ("favicon", "generate favicon"), ""),
        ("image_caption", "Caption Image", "Top/bottom caption text.",
         image_caption, ("caption image", "meme text"), "top, bottom"),
        ("image_round_corners", "Round Image Corners",
         "Transparent rounded corners.", image_round_corners,
         ("round image corners",), "radius"),
        ("image_background", "Image Background Colour",
         "Place transparency on a solid background.", image_background,
         ("image background color",), "color"),
        ("image_exif_rotate", "Fix Image Orientation",
         "Apply EXIF rotation to pixels.", image_exif_rotate,
         ("fix image orientation", "exif rotate"), ""),
    ]:
        _add(tool_id, name, "Image", desc, handler, keywords, img, img_req,
             hint, "image", "Pillow")

    # Text (24)
    for tool_id, name, desc, handler, keywords, hint in [
        ("text_word_count", "Word Counter", "Words, sentences, reading time.",
         text_word_count, ("word count", "count words"), ""),
        ("text_summarize", "Summarize Text", "Extractive summary, no invented text.",
         text_summarize, ("summarize text", "summarise text"), "sentences"),
        ("text_keywords", "Keyword Extractor", "Frequent meaningful keywords.",
         text_keywords, ("extract keywords",), "count"),
        ("text_readability", "Readability Score", "Flesch reading ease/grade.",
         text_readability, ("readability score",), ""),
        ("text_sentiment", "Sentiment Check", "Transparent lexicon sentiment.",
         text_sentiment, ("sentiment analysis", "text sentiment"), ""),
        ("text_language", "Language Detector", "Detect language/script.",
         text_language, ("detect language", "which language"), ""),
        ("text_case", "Case Converter", "Upper/lower/title/camel/snake/kebab.",
         text_case, ("case converter", "convert case"), "mode"),
        ("text_slug", "Slug Generator", "URL-safe slug.", text_slug,
         ("slug generator", "url slug"), ""),
        ("text_dedupe_lines", "Remove Duplicate Lines", "Keep first occurrence.",
         _lines_tool("dedupe"), ("remove duplicate lines",), ""),
        ("text_sort_lines", "Sort Lines A-Z", "Alphabetical line sort.",
         _lines_tool("sort"), ("sort lines",), ""),
        ("text_sort_lines_desc", "Sort Lines Z-A", "Reverse alphabetical sort.",
         _lines_tool("sort-desc"), ("sort lines descending",), ""),
        ("text_reverse_lines", "Reverse Lines", "Reverse line order.",
         _lines_tool("reverse"), ("reverse lines",), ""),
        ("text_trim_lines", "Trim Lines", "Trim and drop blank lines.",
         _lines_tool("trim"), ("trim lines", "remove blank lines"), ""),
        ("text_number_lines", "Number Lines", "Add line numbers.",
         _lines_tool("number"), ("number lines",), ""),
        ("text_find_replace", "Find & Replace", "Plain or regex replacement.",
         text_find_replace, ("find and replace",), "find, replace, regex"),
        ("text_extract_emails", "Extract Emails", "Find email addresses.",
         _extract_pattern(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
                          "emails"), ("extract emails",), ""),
        ("text_extract_urls", "Extract URLs", "Find web links.",
         _extract_pattern(r"https?://[^\s\"'<>]+", "urls"),
         ("extract urls", "extract links"), ""),
        ("text_extract_phones", "Extract Phone Numbers", "Find phone-like numbers.",
         _extract_pattern(r"\+?\d[\d\s-]{7,}\d", "phones"),
         ("extract phone numbers",), ""),
        ("text_extract_dates", "Extract Dates", "Find date patterns.",
         _extract_pattern(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b",
                          "dates"), ("extract dates",), ""),
        ("text_clean", "Clean Text", "Normalize whitespace and Unicode.",
         text_clean, ("clean text", "fix spacing"), ""),
        ("markdown_to_html", "Markdown to HTML", "Safe subset HTML export.",
         markdown_to_html, ("markdown to html", "md to html"), ""),
        ("html_to_text", "HTML to Text", "Strip tags/scripts to readable text.",
         html_to_text, ("html to text", "strip html"), ""),
        ("text_diff", "Text Diff", "Unified diff of two texts.", text_diff,
         ("text diff", "compare text"), "secondary_text"),
        ("text_grammar_check", "Basic Grammar Check",
         "Repeated words, spacing and punctuation checks.",
         text_grammar_check, ("grammar check", "check grammar"), ""),
        ("text_flashcards", "Flashcards & Quiz", "Exam cards from notes.",
         text_flashcards, ("make flashcards", "quiz from notes"), "title"),
        ("text_outline", "Text Outline", "Headings/key-sentence outline.",
         text_outline, ("make outline", "text outline"), ""),
    ]:
        accepts = ("text", "files") if tool_id != "text_diff" else \
            ("text", "secondary_text", "files")
        _add(tool_id, name, "Text", desc, handler, keywords, accepts,
             ("text",), hint, "edit")

    # Data (18)
    for tool_id, name, desc, handler, keywords, hint in [
        ("data_csv_analyze", "CSV Analyzer", "Column types, missing, stats.",
         data_csv_analyze, ("analyze csv", "csv analyzer"), ""),
        ("data_csv_to_json", "CSV to JSON", "Rows as JSON objects.",
         data_csv_to_json, ("csv to json",), ""),
        ("data_json_to_csv", "JSON to CSV", "Objects to spreadsheet rows.",
         data_json_to_csv, ("json to csv",), ""),
        ("data_csv_clean", "Clean CSV", "Trim, drop empty/duplicate rows.",
         data_csv_clean, ("clean csv", "dedupe csv"), ""),
        ("data_csv_sort", "Sort CSV", "Sort by a column.", data_csv_sort,
         ("sort csv",), "column, descending"),
        ("data_csv_filter", "Filter CSV", "Contains/equals/numeric filters.",
         data_csv_filter, ("filter csv",), "column, operator, value"),
        ("data_csv_select", "Select CSV Columns", "Keep chosen columns.",
         data_csv_select, ("select csv columns",), "columns"),
        ("data_csv_merge", "Merge CSV Files", "Union merge by column name.",
         data_csv_merge, ("merge csv", "combine csv"), "Upload 2+ CSVs"),
        ("data_csv_split", "Split CSV", "Split rows into ZIP parts.",
         data_csv_split, ("split csv",), "rows_per_file"),
        ("data_json_format", "JSON Formatter", "Validate and pretty-print JSON.",
         data_json_format, ("format json", "json formatter"), "indent"),
        ("data_json_schema", "JSON Schema Infer", "Infer structure/types.",
         data_json_schema, ("json schema", "infer schema"), ""),
        ("data_xml_to_json", "XML to JSON", "Convert XML tree to JSON.",
         data_xml_to_json, ("xml to json",), ""),
        ("data_json_to_xml", "JSON to XML", "Convert JSON to escaped XML.",
         data_json_to_xml, ("json to xml",), ""),
        ("data_json_to_yaml", "JSON to YAML", "Convert JSON to YAML.",
         data_json_to_yaml, ("json to yaml",), ""),
        ("data_yaml_to_json", "YAML to JSON", "Safe YAML subset to JSON.",
         data_yaml_to_json, ("yaml to json",), ""),
        ("data_xlsx_to_csv", "Excel to CSV", "First XLSX sheet to CSV.",
         data_xlsx_to_csv, ("xlsx to csv", "excel to csv"), ""),
        ("data_csv_to_xlsx", "CSV to Excel", "Create an XLSX workbook.",
         data_csv_to_xlsx, ("csv to xlsx", "csv to excel"), ""),
        ("data_table_markdown", "CSV to Markdown Table", "Markdown table export.",
         data_table_markdown, ("csv to markdown table", "markdown table"), ""),
        ("data_groupby", "CSV Group By", "Count/sum/mean by group.",
         data_groupby, ("csv group by", "pivot csv"), "group_by, value"),
        ("data_chart_svg", "CSV Bar Chart", "Deterministic SVG chart.",
         data_chart_svg, ("csv chart", "bar chart from csv"), "label, value"),
        ("data_statistics", "Number Statistics", "Mean/median/min/max/stdev.",
         data_statistics, ("statistics calculator", "mean median"), "values"),
    ]:
        _add(tool_id, name, "Data", desc, handler, keywords,
             ("text", "files"), (), hint, "database")

    # Code & developer (20)
    for tool_id, name, desc, handler, keywords, hint in [
        ("code_base64_encode", "Base64 Encode", "Encode text to Base64.",
         _codec("base64-encode"), ("base64 encode",), ""),
        ("code_base64_decode", "Base64 Decode", "Decode Base64 text.",
         _codec("base64-decode"), ("base64 decode",), ""),
        ("code_url_encode", "URL Encode", "Percent-encode text.",
         _codec("url-encode"), ("url encode",), ""),
        ("code_url_decode", "URL Decode", "Decode percent-encoding.",
         _codec("url-decode"), ("url decode",), ""),
        ("code_html_encode", "HTML Encode", "Escape HTML entities.",
         _codec("html-encode"), ("html encode", "escape html"), ""),
        ("code_html_decode", "HTML Decode", "Unescape HTML entities.",
         _codec("html-decode"), ("html decode", "unescape html"), ""),
        ("code_hash", "Hash Generator", "MD5/SHA hashes for text/files.",
         code_hash, ("hash generator", "sha256 hash"), "algorithm"),
        ("code_uuid", "UUID Generator", "Generate UUID4 values.", code_uuid,
         ("generate uuid", "uuid generator"), "count"),
        ("code_password_generate", "Password Generator",
         "Cryptographically random password.", code_password_generate,
         ("generate password", "strong password"), "length"),
        ("code_password_strength", "Password Strength",
         "Length/class strength estimate.", code_password_strength,
         ("password strength",), ""),
        ("code_regex_test", "Regex Tester", "Find regex matches/groups.",
         code_regex_test, ("regex tester", "test regex"), "pattern"),
        ("code_cron_explain", "Cron Explainer", "Explain 5-field cron.",
         code_cron_explain, ("cron explainer", "explain cron"), ""),
        ("code_timestamp", "Timestamp Converter", "Unix <-> ISO UTC.",
         code_timestamp, ("timestamp converter", "unix time"), "timestamp"),
        ("code_color_convert", "Colour Converter", "HEX/RGB/HSL conversion.",
         code_color_convert, ("color converter", "hex to rgb"), "color"),
        ("code_jwt_decode", "JWT Decoder", "Decode header/payload, no verify.",
         code_jwt_decode, ("jwt decode", "decode jwt"), ""),
        ("code_sql_format", "SQL Formatter", "Basic keyword formatting.",
         code_sql_format, ("format sql", "sql formatter"), ""),
        ("code_python_check", "Python Syntax Check",
         "AST validation without executing code.", code_python_check,
         ("check python syntax", "python validator"), ""),
        ("code_minify", "CSS/JS Minifier", "Basic minification.",
         code_minify, ("minify css", "minify javascript"), "language"),
        ("code_markdown_table", "Markdown Table Generator",
         "CSV data to Markdown table.", code_markdown_table,
         ("markdown table generator",), ""),
        ("code_qr", "QR Code Generator", "QR PNG when segno is installed.",
         code_qr, ("qr code", "generate qr"), ""),
    ]:
        dependency = "segno" if tool_id == "code_qr" else None
        _add(tool_id, name, "Code & Developer", desc, handler, keywords,
             ("text", "files"), (), hint, "code", dependency)

    # Web (9)
    for tool_id, name, desc, handler, keywords, hint in [
        ("web_url_parse", "URL Parser", "Scheme/host/path/query breakdown.",
         web_url_parse, ("parse url", "url parser"), "url"),
        ("web_url_build", "URL Query Builder", "Add/update query parameters.",
         web_url_build, ("build url", "add query params"), "url, query"),
        ("web_robots", "robots.txt Generator", "Generate robots rules.",
         web_robots, ("robots txt", "generate robots"), "domain, disallow"),
        ("web_sitemap", "Sitemap Generator", "Generate sitemap.xml.",
         web_sitemap, ("sitemap generator", "make sitemap"), "URLs one per line"),
        ("web_meta_tags", "SEO Meta Tags", "Title/description/OG/Twitter tags.",
         web_meta_tags, ("meta tags", "seo tags", "open graph tags"),
         "title, description, url, image"),
        ("web_extract_links", "Extract Web Links", "Links from HTML/text.",
         web_extract_links, ("extract web links",), ""),
        ("web_html_preview_info", "HTML Preview Info", "Title and meta preview.",
         web_html_preview_info, ("html preview info", "og preview"), ""),
        ("web_html_validate", "HTML Basic Validator",
         "Structure/meta/alt checks.", web_html_validate,
         ("validate html", "html validator"), ""),
        ("web_fetch", "Fetch Public URL",
         "SSRF-guarded public page fetch, 2 MB limit.", web_fetch,
         ("fetch url", "download webpage text"), "url"),
        ("web_research_sources", "Cited Source Finder",
         "Real Wikipedia citations, never invented.", web_research_sources,
         ("find cited sources", "research sources"), "query, language"),
    ]:
        _add(tool_id, name, "Web", desc, handler, keywords,
             ("text",), (), hint, "globe")

    # Productivity, finance & maths (20)
    for tool_id, name, desc, handler, keywords, hint in [
        ("calc_calculator", "Calculator", "Safe arithmetic expression evaluator.",
         calc_calculator, ("calculate", "calculator"), "expression"),
        ("calc_percentage", "Percentage Calculator", "Part/whole or percent-of.",
         calc_percentage, ("percentage calculator", "what percent"),
         "part, whole / percent, value"),
        ("calc_emi", "EMI Calculator", "Loan EMI, total and interest.",
         calc_emi, ("emi calculator", "loan emi", "calculate emi", "emi for"), "principal, annual_rate, months"),
        ("calc_sip", "SIP Calculator", "Monthly investment projection.",
         calc_sip, ("sip calculator", "calculate sip"), "monthly, annual_return, years"),
        ("calc_compound", "Compound Interest", "Future value and interest.",
         calc_compound, ("compound interest",), "principal, annual_rate, years"),
        ("calc_gst", "GST / VAT Calculator", "Tax inclusive/exclusive + CGST/SGST.",
         calc_gst, ("gst calculator", "vat calculator", "calculate gst", "calculate vat"), "amount, rate, inclusive"),
        ("calc_discount", "Discount Calculator", "Saving and final price.",
         calc_discount, ("discount calculator", "calculate discount"), "price, percent"),
        ("calc_bmi", "BMI Calculator", "Body mass index screening.",
         calc_bmi, ("bmi calculator", "calculate bmi"), "weight_kg, height_m"),
        ("calc_age", "Age Calculator", "Age in years/days.", calc_age,
         ("age calculator", "how old"), "birth_date"),
        ("calc_date_difference", "Date Difference", "Days/weeks between dates.",
         calc_date_difference, ("date difference", "days between"),
         "start, end"),
        ("calc_add_days", "Add Days to Date", "Future/past date + weekday.",
         calc_add_days, ("add days to date",), "date, days"),
        ("calc_timezone", "Timezone Converter", "Convert date/time zones.",
         calc_timezone, ("timezone converter", "convert timezone"),
         "datetime, from_timezone, to_timezone"),
        ("calc_unit_convert", "Unit Converter",
         "Length/mass/data/time/temperature.", calc_unit_convert,
         ("unit converter", "convert units"), "value, from, to"),
        ("productivity_pomodoro", "Pomodoro Planner", "Focus/break schedule.",
         productivity_pomodoro, ("pomodoro plan",), "task, sessions"),
        ("productivity_todo", "Todo Prioritizer", "Eisenhower quadrant sorting.",
         productivity_todo, ("prioritize tasks", "todo priority"), "tasks one per line"),
        ("productivity_meeting", "Meeting Notes", "Agenda/decisions/actions template.",
         productivity_meeting, ("meeting notes", "meeting agenda"), "title"),
        ("productivity_invoice", "Invoice Generator", "Invoice PDF with tax/total.",
         productivity_invoice, ("generate invoice", "make invoice"),
         "seller, buyer, amount, tax_rate, currency"),
        ("productivity_cv_match", "CV-to-Job Match", "Skill match and gaps.",
         productivity_cv_match, ("cv match", "resume match job"),
         "CV text + job in secondary_text"),
        ("productivity_roman", "Roman Numerals", "Number <-> Roman numeral.",
         productivity_roman, ("roman numerals", "convert roman"), "number"),
        ("productivity_number_words", "Number to Words",
         "Indian lakh/crore wording.", productivity_number_words,
         ("number to words", "amount in words"), "number"),
        ("productivity_random_picker", "Random Picker", "Secure random choice.",
         productivity_random_picker, ("random picker", "pick randomly"),
         "options one per line"),
        ("productivity_decision_matrix", "Decision Matrix",
         "Weighted option ranking.", productivity_decision_matrix,
         ("decision matrix", "compare options weighted"),
         "options, weights"),
    ]:
        _add(tool_id, name, "Productivity & Finance", desc, handler, keywords,
             ("text", "secondary_text", "files"), (), hint, "chart")


_register_tools()
TOOLS = _REGISTRY


def tool_catalog(category: str | None = None,
                 query: str | None = None) -> dict:
    tools = []
    for tool in TOOLS.values():
        if category and tool.category.lower() != category.lower():
            continue
        haystack = f"{tool.name} {tool.description} {' '.join(tool.keywords)}".lower()
        if query and query.lower() not in haystack:
            continue
        tools.append({
            "id": tool.id, "name": tool.name, "category": tool.category,
            "description": tool.description, "keywords": list(tool.keywords),
            "accepts": list(tool.accepts), "requires": list(tool.requires),
            "params_hint": tool.params_hint, "icon": tool.icon,
            "dependency": tool.dependency,
            "available": dependency_available(tool.dependency)
            if tool.dependency != "segno" else _segno_available(),
        })
    categories = Counter(tool.category for tool in TOOLS.values())
    return {"count": len(TOOLS), "shown": len(tools),
            "categories": dict(categories), "tools": tools,
            "limits": TOOL_LIMITS}


def _segno_available() -> bool:
    try:
        import segno  # noqa: F401
        return True
    except ImportError:
        return False


def _validate_params(value, depth=0):
    if depth > 5:
        raise ToolError("Params are nested too deeply.")
    if isinstance(value, dict):
        if len(value) > 100:
            raise ToolError("Too many params.")
        return {str(k)[:100]: _validate_params(v, depth + 1)
                for k, v in value.items()}
    if isinstance(value, list):
        if len(value) > 1000:
            raise ToolError("Param list is too large.")
        return [_validate_params(v, depth + 1) for v in value]
    if isinstance(value, str):
        if len(value) > 50_000:
            raise ToolError("Param string is too large.")
        return value
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    raise ToolError("Params must be JSON values.")


def parse_tool_payload(payload) -> tuple[str, ToolContext]:
    if not isinstance(payload, dict):
        raise ToolError("Request body must be a JSON object.")
    tool_id = str(payload.get("tool_id") or payload.get("tool") or "").strip()
    if tool_id not in TOOLS:
        raise ToolError(f"Unknown tool '{tool_id}'. See GET /api/tools.",
                        code="unknown_tool", status=404)
    text = payload.get("text") or ""
    secondary = payload.get("secondary_text") or ""
    prompt = payload.get("prompt") or ""
    for label, value in (("text", text), ("secondary_text", secondary)):
        if not isinstance(value, str) or len(value) > MAX_TOOL_TEXT_CHARS:
            raise ToolError(f"Field '{label}' is too large or not text.",
                            status=413)
    if not isinstance(prompt, str) or len(prompt) > MAX_TOOL_PROMPT_CHARS:
        raise ToolError("Field 'prompt' is too large or not text.", status=413)
    params = _validate_params(payload.get("params") or {})
    if not isinstance(params, dict):
        raise ToolError("Field 'params' must be an object.")
    raw_files = payload.get("files") or []
    if not isinstance(raw_files, list) or len(raw_files) > MAX_TOOL_FILES:
        raise ToolError(f"Upload at most {MAX_TOOL_FILES} files.", status=413)
    files, total = [], 0
    for raw in raw_files:
        if not isinstance(raw, dict):
            raise ToolError("Each file must be an object.")
        try:
            name = safe_filename(raw.get("filename"))
        except Exception as exc:
            raise ToolError(str(exc)) from exc
        encoded = raw.get("content_base64")
        if not isinstance(encoded, str):
            raise ToolError(f"File {name} needs content_base64.")
        try:
            data = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ToolError(f"File {name} is not valid base64.") from exc
        if not data or len(data) > MAX_TOOL_FILE_BYTES:
            raise ToolError(f"File {name} must be 1 byte to 10 MB.",
                            status=413)
        total += len(data)
        if total > MAX_TOOL_TOTAL_BYTES:
            raise ToolError("Total uploaded files exceed 20 MB.", status=413)
        files.append(ToolFile(name, data,
                              str(raw.get("mime") or "application/octet-stream")[:100]))
    return tool_id, ToolContext(text=text, secondary_text=secondary,
                                prompt=prompt, params=params, files=files)


def run_tool(payload) -> dict:
    tool_id, ctx = parse_tool_payload(payload)
    tool = TOOLS[tool_id]
    # Prompt-derived params fill gaps; explicit params always win.
    routed = route_prompt(ctx.prompt) if ctx.prompt else None
    if routed and routed["tool_id"] == tool_id:
        for key, value in routed["params"].items():
            ctx.params.setdefault(key, value)
    try:
        result = tool.handler(ctx)
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(f"{tool.name} failed: {exc}") from exc
    result["tool"] = {"id": tool.id, "name": tool.name,
                      "category": tool.category}
    return result


def _extract_prompt_params(prompt: str) -> dict:
    text = prompt or ""
    lower = text.lower()
    params: dict = {}
    pages = re.search(r"\bpages?\s+([0-9,\- ]+|even|odd|all)\b", lower)
    if pages:
        params["pages"] = pages.group(1).strip()
    angle = re.search(r"\b(90|180|270|45|360)\s*(?:degrees?|°)?\b", lower)
    if angle and any(w in lower for w in ("rotate", "turn")):
        params["angle"] = int(angle.group(1))
    dimensions = re.search(r"\b(\d{2,5})\s*x\s*(\d{2,5})\b", lower)
    if dimensions:
        params["width"] = int(dimensions.group(1))
        params["height"] = int(dimensions.group(2))
    fmt = re.search(r"\bto\s+(png|jpg|jpeg|webp|bmp|gif|tiff|pdf|docx|"
                    r"json|csv|html|xml|yaml)\b", lower)
    if fmt:
        params["format"] = fmt.group(1)
    quality = re.search(r"quality\s+(\d{1,3})", lower)
    if quality:
        params["quality"] = int(quality.group(1))
    watermark = re.search(r"watermark(?:\s+text)?\s+['\"]([^'\"]+)['\"]", text, re.I)
    if watermark:
        params["watermark"] = watermark.group(1)
    numbers = _numbers_from_text(text)
    if numbers:
        params["_numbers"] = numbers
    return params


def route_prompt(prompt: str, filenames: list[str] | None = None) -> dict | None:
    """Deterministic intent router for explicit tool requests.

    Returns None for ordinary questions (including how-to questions),
    so chat answers are not hijacked.  Confidence is a transparent
    keyword/file-extension score, not a fabricated model probability.
    """
    text = re.sub(r"\s+", " ", (prompt or "").strip().lower())
    if not text:
        return None
    if re.match(r"^(how|why|when|where|who|explain|tell me about)\b", text):
        return None
    if re.match(r"^(what|which)\b", text) and not re.search(
            r"\d\s*%|\d+\s*[-+*/]\s*\d+", text):
        return None
    filenames = filenames or []
    suffixes = {Path(name).suffix.lower() for name in filenames}
    best = None
    for tool in TOOLS.values():
        score = 0.0
        matched = []
        for keyword in tool.keywords:
            if keyword in text:
                score += 3 + min(2, len(keyword.split()) - 1)
                matched.append(keyword)
        if tool.id.replace("_", " ") in text:
            score += 5
            matched.append(tool.id)
        if ".pdf" in suffixes and tool.category == "PDF & Documents":
            score += 0.6
        if suffixes & {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"} \
                and tool.category == "Image":
            score += 0.6
        if ".csv" in suffixes and tool.category == "Data":
            score += 0.6
        if score and (best is None or score > best[0]):
            best = (score, tool, matched)
    if re.search(r"\d+(?:\.\d+)?\s*%\s+of\s+\d", text) or \
            "percentage" in text or "what percent" in text:
        tool = TOOLS["calc_percentage"]
        best = (10, tool, ["percentage"])
    # Arithmetic / percentage without the word calculate.
    if best is None and re.fullmatch(
            r"(?:calculate\s+)?[-+*/().\d\s%]+", text) and re.search(r"\d", text):
        tool = TOOLS["calc_calculator"]
        best = (4, tool, ["arithmetic expression"])
    if best is None or best[0] < 3:
        return None
    score, tool, matched = best
    confidence = min(0.99, 0.55 + score * 0.09)
    params = _extract_prompt_params(prompt)
    numbers = params.pop("_numbers", [])
    # Fill common finance params in spoken order when unambiguous.
    if tool.id == "calc_emi" and len(numbers) >= 3:
        params.update({"principal": numbers[0], "annual_rate": numbers[1],
                       "months": int(numbers[2])})
    elif tool.id == "calc_percentage" and len(numbers) >= 2:
        if "% of" in text:
            params.update({"mode": "percent_of", "percent": numbers[0],
                           "value": numbers[1], "part": numbers[0],
                           "whole": numbers[1]})
        else:
            params.update({"part": numbers[0], "whole": numbers[1]})
    elif tool.id == "calc_calculator":
        expr = re.sub(r"^calculate\s+", "", text).strip(" ?=")
        if re.fullmatch(r"[-+*/().\d\s%]+", expr):
            params.setdefault("expression", expr)
    elif tool.id in {"calc_gst", "calc_discount"} and numbers:
        params.setdefault("amount" if tool.id == "calc_gst" else "price",
                          numbers[0])
        if len(numbers) > 1:
            params.setdefault("rate" if tool.id == "calc_gst" else "percent",
                              numbers[1])
    return {
        "tool_id": tool.id, "tool_name": tool.name,
        "category": tool.category, "confidence": round(confidence, 3),
        "matched": matched, "params": params,
        "requires": list(tool.requires), "accepts": list(tool.accepts),
        "reason": "explicit tool phrase" + (f" '{matched[0]}'" if matched else ""),
    }


__all__ = ["TOOLS", "ToolError", "ToolContext", "ToolFile", "TOOL_LIMITS",
           "tool_catalog", "run_tool", "route_prompt", "parse_tool_payload",
           "dependency_available"]
