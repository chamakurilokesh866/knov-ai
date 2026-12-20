"""User uploads: CVs, PDFs and documents, indexed per session in memory.

Everything here is standard library only, so it runs unchanged on a
free Python host with no system packages (no tesseract binary, no PDF
library):

- ``.pdf`` text extraction parses FlateDecode content streams and the
  ``Tj`` / ``TJ`` / ``'`` / ``"`` text operators, literal and hex
  strings, and ``ToUnicode`` CMaps (bfchar/bfrange) when present.
  Scanned/image-only PDFs yield no text; the caller then asks the
  browser to OCR (see ``needs_ocr`` in the web API).
- ``.docx`` is a zip of XML: paragraphs are read with ``zipfile`` +
  ``xml.etree``.
- ``.txt`` / ``.md`` / ``.csv`` / ``.json`` / ``.jsonl`` are decoded as
  text (CSV/JSON records rendered column-aware like the datasets).
- Images are never OCRed on the server; the browser runs OCR and
  uploads the extracted text instead.

Uploaded chunks live only in process memory, keyed by a random
session id, with a TTL and hard caps. Nothing is written to disk.
"""

from __future__ import annotations

import csv
import io
import json
import re
import threading
import time
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree

from .ingest import Chunk, Document, chunk_document, is_squad_payload, squad_documents
from .ocr_benchmark import normalize_ocr_text
from .retrieval import HybridRetriever

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB per file
MAX_TEXT_CHARS = 2_000_000  # pasted / OCR text
SESSION_TTL_SECONDS = 2 * 60 * 60
MAX_SESSIONS = 50
MAX_DOCS_PER_SESSION = 20
MAX_CHUNKS_PER_SESSION = 2000
# DOCX zip-bomb guards: a real .docx has a handful of entries and a
# document.xml well under a few MB uncompressed.
MAX_DOCX_ENTRIES = 500
MAX_DOCX_UNCOMPRESSED_BYTES = 50 * 1024 * 1024
MAX_DOCX_ENTRY_BYTES = 20 * 1024 * 1024
MAX_FILENAME_CHARS = 120

TEXT_SUFFIXES = {".txt", ".md", ".csv", ".json", ".jsonl"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | IMAGE_SUFFIXES | {".pdf", ".docx"}

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


def clean_ocr_text(text: str) -> str:
    """Conservative cleanup for browser-OCR text before indexing.

    Native-script digits become ASCII, ``₨`` becomes ``₹``, broken
    spacing around numeric separators is joined and digit/letter
    confusions are repaired only inside numeric tokens
    (``₹l2,5OO`` -> ``₹12,500``, ``l5/O1/2O26`` -> ``15/01/2026``);
    ordinary words and short codes are left alone.  Applied only
    when a document is added with ``kind="ocr"`` -- pasted or
    file-extracted text is indexed exactly as supplied.
    """
    lines = [line.strip() for line in
             normalize_ocr_text(text).splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


class UploadError(ValueError):
    """User-facing upload problem (message is safe to show)."""


def valid_session_id(session_id: object) -> bool:
    # v10 P0: "user-<id>" is the internal signed-in namespace; a
    # guest must never claim it to read/plant/clear user documents.
    return (isinstance(session_id, str)
            and bool(_SESSION_ID_RE.match(session_id))
            and not session_id.lower().startswith("user-"))


def safe_filename(filename: object) -> str:
    """Basename only, no path traversal, sane length and characters.

    Strips directory components (``../../etc/passwd.txt`` ->
    ``passwd.txt``), control characters and anything outside a small
    allowlist, and caps the length while preserving the suffix so
    the file type survives truncation.
    """
    if not isinstance(filename, str) or not filename.strip():
        raise UploadError("Field 'filename' must be a non-empty string.")
    name = Path(filename.strip().replace("\\", "/")).name
    name = "".join(ch for ch in name if ord(ch) >= 32 and ord(ch) != 127)
    name = re.sub(r"[^A-Za-z0-9._ ()-]", "_", name).strip(" .")
    name = re.sub(r"\.{2,}", ".", name)  # no ".." sequences left
    if not name:
        raise UploadError("Filename is not usable.")
    if len(name) > MAX_FILENAME_CHARS:
        suffix = Path(name).suffix
        stem = name[: MAX_FILENAME_CHARS - len(suffix)].rstrip(" .")
        name = (stem or "file") + suffix
    return name


# Magic-byte signatures per image suffix. The extension alone is
# never trusted: a renamed executable must not pass as an image/PDF.
_IMAGE_SIGNATURES: dict[str, tuple[bytes, ...]] = {
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".gif": (b"GIF87a", b"GIF89a"),
    ".bmp": (b"BM",),
    ".tif": (b"II*\x00", b"MM\x00*"),
    ".tiff": (b"II*\x00", b"MM\x00*"),
}


def _signature_matches(data: bytes, signatures: tuple[bytes, ...]) -> bool:
    # Accept a truncated-but-consistent prefix (tiny test fixtures,
    # partial headers) but never a contradicting one.
    return any(
        data[: len(sig)] == sig[: len(data)] and len(data) >= min(4, len(sig))
        for sig in signatures
    )


def validate_upload_bytes(filename: str, data: bytes) -> None:
    """Extension allowlist + magic-byte check. Raises UploadError.

    Text formats must decode as UTF-8 (BOM allowed); binary formats
    must carry their real signature. This runs before any parsing,
    so a mislabelled file is rejected cheaply and generically.
    """
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise UploadError(
            f"Unsupported file type '{suffix or filename}'. Supported: "
            "PDF, DOCX, TXT, MD, CSV, JSON, JSONL and images (OCR)."
        )
    if not data:
        raise UploadError("That file is empty.")
    if suffix == ".pdf":
        if not data.startswith(b"%PDF-"):
            raise UploadError("That file does not look like a PDF.")
    elif suffix == ".docx":
        if not data.startswith(b"PK\x03\x04"):
            raise UploadError("That file does not look like a .docx document.")
    elif suffix == ".webp":
        if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
            raise UploadError("That file does not look like a WebP image.")
    elif suffix in IMAGE_SUFFIXES:
        if not _signature_matches(data, _IMAGE_SIGNATURES.get(suffix, ())):
            raise UploadError("That file does not look like the image type it claims to be.")
    else:  # text formats
        try:
            data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise UploadError(
                "That file is not valid UTF-8 text. Re-save it as UTF-8 and try again."
            ) from exc


# ---------------------------------------------------------------------------
# PDF text extraction (pure stdlib)
# ---------------------------------------------------------------------------

_STREAM_RE = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.DOTALL)
_BFCHAR_RE = re.compile(rb"beginbfchar(.*?)endbfchar", re.DOTALL)
_BFRANGE_RE = re.compile(rb"beginbfrange(.*?)endbfrange", re.DOTALL)
_HEX_PAIR_RE = re.compile(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>")
_HEX_TRIPLE_RE = re.compile(
    rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*(?:<([0-9A-Fa-f]+)>|\[(.*?)\])",
    re.DOTALL,
)


def _decode_pdf_bytes(raw: bytes) -> str:
    if raw.startswith(b"\xfe\xff"):
        return raw[2:].decode("utf-16-be", errors="replace")
    if b"\x00" in raw[:64]:  # UTF-16BE without BOM (common for hex strings)
        try:
            return raw.decode("utf-16-be")
        except UnicodeDecodeError:
            pass
    return raw.decode("cp1252", errors="replace")


def _parse_tounicode(streams: list[bytes]) -> dict[int, str]:
    """Collect code -> unicode mappings from ToUnicode CMaps."""
    mapping: dict[int, str] = {}
    for stream in streams:
        if b"beginbf" not in stream:
            continue
        for block in _BFCHAR_RE.findall(stream):
            for src, dst in _HEX_PAIR_RE.findall(block):
                try:
                    mapping[int(src, 16)] = _decode_pdf_bytes(bytes.fromhex(dst.decode()))
                except ValueError:
                    continue
        for block in _BFRANGE_RE.findall(stream):
            for lo, hi, dst, array in _HEX_TRIPLE_RE.findall(block):
                try:
                    lo_i, hi_i = int(lo, 16), int(hi, 16)
                except ValueError:
                    continue
                if array:
                    targets = re.findall(rb"<([0-9A-Fa-f]+)>", array)
                    for offset, target in enumerate(targets):
                        if lo_i + offset <= hi_i:
                            mapping[lo_i + offset] = _decode_pdf_bytes(
                                bytes.fromhex(target.decode())
                            )
                elif dst:
                    base = _decode_pdf_bytes(bytes.fromhex(dst.decode()))
                    if len(base) == 1:
                        for code in range(lo_i, min(hi_i, lo_i + 0xFFFF) + 1):
                            mapping[code] = chr(ord(base) + (code - lo_i))
    return mapping


def _decode_hex_string(hex_text: str, tounicode: dict[int, str]) -> str:
    hex_text = re.sub(r"\s+", "", hex_text)
    if len(hex_text) % 2:
        hex_text += "0"
    try:
        raw = bytes.fromhex(hex_text)
    except ValueError:
        return ""
    if tounicode and len(raw) >= 2 and len(raw) % 2 == 0:
        codes = [int.from_bytes(raw[i:i + 2], "big") for i in range(0, len(raw), 2)]
        if any(code in tounicode for code in codes):
            return "".join(
                tounicode.get(code, chr(code) if 32 <= code < 0xD800 else "")
                for code in codes
            )
    return _decode_pdf_bytes(raw)


_LITERAL_ESCAPES = {
    ord("n"): "\n", ord("r"): "\r", ord("t"): "\t",
    ord("b"): "\b", ord("f"): "\f",
    ord("("): "(", ord(")"): ")", ord("\\"): "\\",
}


def _parse_literal_string(data: bytes, start: int) -> tuple[str, int]:
    """Parse a PDF ``(...)`` literal string starting at ``start`` (= '(')."""
    out = bytearray()
    depth = 1
    i = start + 1
    while i < len(data) and depth:
        byte = data[i]
        if byte == 0x5C:  # backslash escape
            i += 1
            if i >= len(data):
                break
            esc = data[i]
            if esc in _LITERAL_ESCAPES:
                out.extend(_LITERAL_ESCAPES[esc].encode())
                i += 1
            elif 0x30 <= esc <= 0x37:  # up to 3 octal digits
                octal = bytes([esc])
                for _ in range(2):
                    if i + 1 < len(data) and 0x30 <= data[i + 1] <= 0x37:
                        i += 1
                        octal += bytes([data[i]])
                    else:
                        break
                out.append(int(octal, 8) & 0xFF)
                i += 1
            elif esc in (0x0D, 0x0A):  # line continuation
                if esc == 0x0D and i + 1 < len(data) and data[i + 1] == 0x0A:
                    i += 1
                i += 1
            else:
                out.append(esc)
                i += 1
        elif byte == 0x28:
            depth += 1
            out.append(byte)
            i += 1
        elif byte == 0x29:
            depth -= 1
            if depth:
                out.append(byte)
            i += 1
        else:
            out.append(byte)
            i += 1
    return _decode_pdf_bytes(bytes(out)), i


_TOKEN_RE = re.compile(
    rb"""
    (?P<hex><[0-9A-Fa-f\s]*>)
  | (?P<array>\[)
  | (?P<array_end>\])
  | (?P<number>-?\d+(?:\.\d+)?)
  | (?P<name>/[^\s<>\[\]()/%]+)
  | (?P<op>[A-Za-z'"*]{1,3})
    """,
    re.VERBOSE,
)


def _extract_content_stream(data: bytes, tounicode: dict[int, str]) -> str:
    """Extract shown text from one PDF content stream."""
    parts: list[str] = []
    # Operand stack: strings and numbers, in order. Arrays (TJ) collect
    # their string/number members as a list operand.
    stack: list[object] = []
    array_stack: list[list[object]] = []
    i = 0
    in_text = False
    while i < len(data):
        byte = data[i]
        if byte in b" \t\r\n\x0c\x00":
            i += 1
            continue
        if byte == 0x25:  # % comment to end of line
            end = data.find(b"\n", i)
            i = len(data) if end == -1 else end + 1
            continue
        if byte == 0x28:  # literal string
            text, i = _parse_literal_string(data, i)
            (array_stack[-1] if array_stack else stack).append(text)
            continue
        match = _TOKEN_RE.match(data, i)
        if not match:
            i += 1
            continue
        i = match.end()
        if match.group("hex") is not None:
            text = _decode_hex_string(match.group("hex")[1:-1].decode("ascii", "ignore"), tounicode)
            (array_stack[-1] if array_stack else stack).append(text)
        elif match.group("array") is not None:
            array_stack.append([])
        elif match.group("array_end") is not None:
            finished = array_stack.pop() if array_stack else []
            (array_stack[-1] if array_stack else stack).append(finished)
        elif match.group("number") is not None:
            try:
                value: object = float(match.group("number"))
            except ValueError:
                value = 0.0
            (array_stack[-1] if array_stack else stack).append(value)
        elif match.group("name") is not None:
            (array_stack[-1] if array_stack else stack).append(match.group("name"))
        else:
            op = match.group("op").decode("ascii", "ignore")
            if op == "BT":
                in_text = True
            elif op == "ET":
                in_text = False
                parts.append("\n")
            elif in_text and op in ("Tj", "'", '"'):
                strings = [s for s in stack if isinstance(s, str)]
                if op in ("'", '"'):
                    parts.append("\n")
                if strings:
                    parts.append(strings[-1])
            elif in_text and op == "TJ":
                arrays = [a for a in stack if isinstance(a, list)]
                if arrays:
                    for item in arrays[-1]:
                        if isinstance(item, str):
                            parts.append(item)
                        elif isinstance(item, float) and item < -120:
                            parts.append(" ")  # large kern gap = word space
            elif in_text and op in ("Td", "TD", "T*"):
                parts.append("\n")
            stack.clear()
    return "".join(parts)


def extract_pdf_text(data: bytes) -> str:
    """Extract text from a PDF's content streams (stdlib only).

    Returns "" for scanned/image-only PDFs — the signal to run OCR.
    """
    if not data.startswith(b"%PDF-"):
        raise UploadError("That file does not look like a PDF.")
    streams: list[bytes] = []
    for raw in _STREAM_RE.findall(data):
        try:
            streams.append(zlib.decompress(raw))
        except zlib.error:
            # Uncompressed stream, or a filter we cannot decode (e.g.
            # image XObjects). Keep it only if it looks like content.
            if b"BT" in raw or b"beginbf" in raw:
                streams.append(raw)
    tounicode = _parse_tounicode(streams)
    pages = [
        _extract_content_stream(stream, tounicode)
        for stream in streams
        if b"BT" in stream
    ]
    text = "\n".join(page.strip() for page in pages if page.strip())
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------------
# DOCX + plain-text formats
# ---------------------------------------------------------------------------

_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def extract_docx_text(data: bytes) -> str:
    """Extract paragraph text from a .docx (zip + XML, stdlib only)."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise UploadError("That file does not look like a .docx document.") from exc
    infos = archive.infolist()
    if len(infos) > MAX_DOCX_ENTRIES:
        raise UploadError("That .docx file has too many parts to process safely.")
    total_uncompressed = sum(info.file_size for info in infos)
    if total_uncompressed > MAX_DOCX_UNCOMPRESSED_BYTES or any(
        info.file_size > MAX_DOCX_ENTRY_BYTES for info in infos
    ):
        raise UploadError("That .docx file expands to too much data to process safely.")
    names = [
        name for name in archive.namelist()
        if name == "word/document.xml"
        or re.match(r"word/(header|footer)\d*\.xml$", name)
    ]
    if "word/document.xml" not in names:
        raise UploadError("No document.xml found inside that .docx file.")
    paragraphs: list[str] = []
    for name in sorted(names, key=lambda n: n != "word/document.xml"):
        try:
            root = ElementTree.fromstring(archive.read(name))
        except ElementTree.ParseError:
            continue
        for paragraph in root.iter(f"{_W_NS}p"):
            pieces: list[str] = []
            for node in paragraph.iter():
                if node.tag == f"{_W_NS}t" and node.text:
                    pieces.append(node.text)
                elif node.tag in (f"{_W_NS}tab",):
                    pieces.append("\t")
                elif node.tag in (f"{_W_NS}br", f"{_W_NS}cr"):
                    pieces.append("\n")
            line = "".join(pieces).strip()
            if line:
                paragraphs.append(line)
    return "\n".join(paragraphs).strip()


def _records_text(records: list) -> str:
    lines: list[str] = []
    for record in records:
        if isinstance(record, dict):
            parts = [
                f"{key}: {', '.join(str(v) for v in value) if isinstance(value, list) else value}"
                for key, value in record.items()
                if not str(key).startswith("_") and value not in (None, "", [])
            ]
            if parts:
                lines.append(". ".join(parts) + ".")
        elif str(record).strip():
            lines.append(str(record))
    return "\n".join(lines)


def extract_upload_text(filename: str, data: bytes) -> str:
    """Extract indexable text from an uploaded file's bytes.

    Raises UploadError with a user-facing message. An empty return
    means "no extractable text" (scanned PDF / image) -> OCR path.
    """
    suffix = Path(filename).suffix.lower()
    validate_upload_bytes(filename, data)
    if suffix in IMAGE_SUFFIXES:
        return ""
    if suffix == ".pdf":
        text = extract_pdf_text(data)
        # Font-encoding failures extract as runs of '?' (garbled).
        # Treat as no extractable text so the OCR path runs instead
        # of indexing/reporting nonsense.
        compact = [c for c in text if not c.isspace()]
        if compact and sum(c in "?\ufffd" for c in compact) / len(compact) > 0.08:
            return ""
        return text
    if suffix == ".docx":
        return extract_docx_text(data)
    raw = data.decode("utf-8-sig")
    if suffix == ".csv":
        rows = list(csv.DictReader(io.StringIO(raw)))
        return _records_text(rows) or raw.strip()
    if suffix == ".jsonl":
        records = []
        for line in raw.splitlines():
            if line.strip():
                try:
                    records.append(json.loads(line))
                except ValueError:
                    records.append(line)
        return _records_text(records)
    if suffix == ".json":
        try:
            payload = json.loads(raw)
        except ValueError:
            return raw.strip()
        if is_squad_payload(payload):
            # SQuAD upload: deduped contexts + QA records, rendered
            # as indexable text (smaller caps than dataset-folder
            # ingestion; the session text cap applies on top).
            documents = squad_documents(
                payload, source=filename, kind="upload",
                max_contexts=500, max_qa=1000,
            )
            return "\n\n".join(doc.text for doc in documents).strip()
        if isinstance(payload, list):
            return _records_text(payload)
        if isinstance(payload, dict):
            body = payload.get("text") or payload.get("content")
            if body:
                return str(body).strip()
            return _records_text(
                [{"role": k, "keywords": v} for k, v in payload.items()]
            )
        return str(payload)
    return raw.strip()


# ---------------------------------------------------------------------------
# Per-session in-memory index
# ---------------------------------------------------------------------------


@dataclass
class _Session:
    chunks: list[Chunk] = field(default_factory=list)
    documents: list[dict] = field(default_factory=list)
    retriever: HybridRetriever | None = None
    updated_at: float = field(default_factory=time.time)


class SessionStore:
    """Uploaded documents per session: memory only, TTL + caps.

    The session retriever is the base corpus plus the session's
    uploaded chunks, rebuilt on each upload (the base corpus is
    small; this keeps BM25/TF-IDF statistics correct).
    """

    def __init__(
        self,
        base_chunks: list[Chunk],
        *,
        ttl_seconds: int = SESSION_TTL_SECONDS,
        max_sessions: int = MAX_SESSIONS,
    ):
        self._base_chunks = list(base_chunks)
        self._ttl = ttl_seconds
        self._max_sessions = max_sessions
        self._sessions: dict[str, _Session] = {}
        self._lock = threading.Lock()

    def _prune(self, now: float) -> None:
        expired = [
            sid for sid, s in self._sessions.items()
            if now - s.updated_at > self._ttl
        ]
        for sid in expired:
            del self._sessions[sid]
        while len(self._sessions) > self._max_sessions:
            oldest = min(self._sessions, key=lambda sid: self._sessions[sid].updated_at)
            del self._sessions[oldest]

    def add_document(
        self, session_id: str, filename: str, text: str, *, kind: str = "upload"
    ) -> dict:
        """Chunk and index one uploaded document. Returns its metadata.

        ``kind="ocr"`` runs :func:`clean_ocr_text` first; every
        other kind is indexed verbatim.
        """
        if kind == "ocr":
            text = clean_ocr_text(text)
        text = text.strip()
        if not text:
            raise UploadError("No text could be extracted from that file.")
        if len(text) > MAX_TEXT_CHARS:
            raise UploadError("Extracted text is too large (max 2M characters).")
        stem = Path(filename).stem.replace("-", " ").replace("_", " ").strip()
        document = Document(
            source=filename,
            title=stem.title() or filename,
            text=f"# {stem.title() or filename}\n\n{text}",
            metadata={"kind": kind, "uploaded": True},
        )
        new_chunks = chunk_document(document)
        if not new_chunks:
            raise UploadError("No indexable text could be extracted from that file.")
        with self._lock:
            now = time.time()
            self._prune(now)
            session = self._sessions.setdefault(session_id, _Session())
            # Re-uploading the same filename replaces the old version.
            session.chunks = [c for c in session.chunks if c.source != filename]
            session.documents = [
                d for d in session.documents if d["source"] != filename
            ]
            if len(session.documents) >= MAX_DOCS_PER_SESSION:
                raise UploadError(
                    f"Session document limit reached ({MAX_DOCS_PER_SESSION}). "
                    "Clear your uploads to add more."
                )
            if len(session.chunks) + len(new_chunks) > MAX_CHUNKS_PER_SESSION:
                raise UploadError("Session document size limit reached.")
            session.chunks.extend(new_chunks)
            meta = {
                "source": filename,
                "title": document.title,
                "kind": kind,
                "chunks": len(new_chunks),
                "characters": len(text),
            }
            session.documents.append(meta)
            session.updated_at = now
            session.retriever = HybridRetriever(self._base_chunks + session.chunks)
            return dict(meta)

    def retriever_for(self, session_id: str | None) -> HybridRetriever | None:
        """Session retriever, or None if the session has no uploads."""
        if not session_id:
            return None
        with self._lock:
            self._prune(time.time())
            session = self._sessions.get(session_id)
            if session is None or not session.chunks:
                return None
            session.updated_at = time.time()
            return session.retriever

    def documents_for(self, session_id: str | None) -> list[dict]:
        if not session_id:
            return []
        with self._lock:
            self._prune(time.time())
            session = self._sessions.get(session_id)
            return [dict(d) for d in session.documents] if session else []

    def clear(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None
