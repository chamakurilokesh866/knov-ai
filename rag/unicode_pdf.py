"""Unicode PDF writer with embedded Noto fonts + HarfBuzz shaping.

Why this exists: the old stdlib PDF writer used Helvetica/Latin-1,
so Telugu/Hindi/Tamil/... text became '?' in generated PDFs.
This writer embeds the bundled Noto Sans fonts (rag/fonts, SIL
OFL 1.1), shapes complex scripts with HarfBuzz (uharfbuzz) so
conjuncts/matras render correctly, and writes a ToUnicode CMap
per font so the text also *extracts* correctly (copy/search/OCR
pipelines see the real characters, not glyph ids).

Honest limits: scripts without a bundled font (CJK, Thai, Hebrew,
Meitei Mayek, Ol Chiki, ...) cannot render here.  Checked against
the bundled font cmaps: Devanagari (Bodo/Dogri/Konkani/Maithili/
Nepali) and Arabic (Kashmiri/Sindhi) samples are fully covered,
while Meitei Mayek (Manipuri) and Ol Chiki (Santali) have zero
glyphs in every bundled font.  ``make_unicode_pdf`` therefore
raises ``UnicodePdfUnavailable`` for text in a known unsupported
script instead of silently emitting .notdef boxes; callers keep
their honest fallbacks (Latin-1 writer with a footer note, or
skipping the caption page).  Adding Noto Sans Meetei Mayek /
Noto Sans Ol Chiki under rag/fonts and _FONTS is the fix.
No fake claim: ``available()`` reports whether the real path
can run, ``unsupported_scripts_in()`` names the gaps in a text.
"""

from __future__ import annotations

import re
import zlib
from pathlib import Path

FONT_DIR = Path(__file__).resolve().parent / "fonts"

# script name -> bundled font file
_FONTS = {
    "latin": "NotoSans-Regular.ttf",
    "devanagari": "NotoSansDevanagari-Regular.ttf",
    "telugu": "NotoSansTelugu-Regular.ttf",
    "tamil": "NotoSansTamil-Regular.ttf",
    "kannada": "NotoSansKannada-Regular.ttf",
    "malayalam": "NotoSansMalayalam-Regular.ttf",
    "bengali": "NotoSansBengali-Regular.ttf",
    "gujarati": "NotoSansGujarati-Regular.ttf",
    "gurmukhi": "NotoSansGurmukhi-Regular.ttf",
    "oriya": "NotoSansOriya-Regular.ttf",
    "arabic": "NotoSansArabic-Regular.ttf",
}

_RANGES = [
    ("devanagari", 0x0900, 0x097F), ("devanagari", 0xA8E0, 0xA8FF),
    ("bengali", 0x0980, 0x09FF),
    ("gurmukhi", 0x0A00, 0x0A7F),
    ("gujarati", 0x0A80, 0x0AFF),
    ("oriya", 0x0B00, 0x0B7F),
    ("tamil", 0x0B80, 0x0BFF),
    ("telugu", 0x0C00, 0x0C7F),
    ("kannada", 0x0C80, 0x0CFF),
    ("malayalam", 0x0D00, 0x0D7F),
    ("arabic", 0x0600, 0x06FF), ("arabic", 0x0750, 0x077F),
    ("arabic", 0x08A0, 0x08FF), ("arabic", 0xFB50, 0xFDFF),
    ("arabic", 0xFE70, 0xFEFF),
    # Recognised but NOT bundled (no font): named so callers can
    # refuse honestly instead of rendering boxes.
    ("meetei-mayek", 0xABC0, 0xABFF),
    ("ol-chiki", 0x1C50, 0x1C7F),
]
UNSUPPORTED_SCRIPTS = frozenset({"meetei-mayek", "ol-chiki"})


class UnicodePdfUnavailable(RuntimeError):
    pass


def script_of(ch: str) -> str:
    cp = ord(ch)
    for name, lo, hi in _RANGES:
        if lo <= cp <= hi:
            return name
    return "latin"


def scripts_in(text: str) -> set[str]:
    return {script_of(c) for c in text if not c.isspace()}


def unsupported_scripts_in(text: str) -> set[str]:
    """Known scripts in ``text`` with no bundled font (PDF gap)."""
    return scripts_in(text) & UNSUPPORTED_SCRIPTS


def available() -> bool:
    try:
        import uharfbuzz  # noqa: F401
    except ImportError:
        return False
    return all((FONT_DIR / f).exists() for f in _FONTS.values())


def _hb():
    try:
        import uharfbuzz as hb
    except ImportError as exc:
        raise UnicodePdfUnavailable(
            "uharfbuzz is not installed; Unicode PDF shaping "
            "unavailable") from exc
    return hb


class _Font:
    def __init__(self, script: str):
        hb = _hb()
        path = FONT_DIR / _FONTS[script]
        if not path.exists():
            raise UnicodePdfUnavailable(f"bundled font missing: {path.name}")
        self.script = script
        self.data = path.read_bytes()
        self.face = hb.Face(self.data)
        self.font = hb.Font(self.face)
        self.upem = self.face.upem or 1000
        self.font.scale = (self.upem, self.upem)
        ext = self.font.get_font_extents("ltr")
        self.ascent = ext.ascender / self.upem * 1000
        self.descent = ext.descender / self.upem * 1000
        self.used: dict[int, str] = {}      # gid -> unicode text
        self.widths: dict[int, float] = {}  # gid -> width/1000em

    def shape(self, text: str):
        """Return [(gid, advance_pt_factor, xoff, yoff)] + width factor.

        Advances are in em fractions; multiply by font size in pt.
        Clusters map glyphs back to the source substring for the
        ToUnicode CMap (first glyph of a cluster carries the text,
        later glyphs map to a zero-width space).
        """
        hb = _hb()
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(self.font, buf)
        glyphs = []
        total = 0.0
        seen_clusters: set[int] = set()
        infos = buf.glyph_infos
        # Cluster boundaries in source order (RTL clusters descend
        # in glyph order, so sort the unique values).
        bounds = sorted({info.cluster for info in infos})
        piece_of = {}
        for j, cluster in enumerate(bounds):
            end = bounds[j + 1] if j + 1 < len(bounds) else len(text)
            piece_of[cluster] = text[cluster:end]
        for info, pos in zip(infos, buf.glyph_positions):
            gid = info.codepoint
            adv = pos.x_advance / self.upem
            total += adv
            glyphs.append((gid, adv, pos.x_offset / self.upem,
                           pos.y_offset / self.upem))
            self.widths[gid] = adv * 1000
            if info.cluster in seen_clusters:
                self.used.setdefault(gid, "\u200b")
            else:
                seen_clusters.add(info.cluster)
                # A gid reused for different text keeps the first
                # mapping; extraction of repeats may differ in rare
                # ligature cases, rendering stays correct.
                self.used.setdefault(gid, piece_of[info.cluster])
        return glyphs, total


def _segment(text: str) -> list[tuple[str, str]]:
    """Split into (script, run) keeping neutrals with neighbours."""
    runs: list[list] = []
    for ch in text:
        script = script_of(ch)
        if ch.isspace() or ch in ".,;:!?()[]{}\"'|/\\@#%&*+-_=<>~`":
            script = runs[-1][0] if runs else "latin"
        if runs and runs[-1][0] == script:
            runs[-1][1] += ch
        else:
            runs.append([script, ch])
    return [(s, t) for s, t in runs if t]


class _Line:
    __slots__ = ("runs", "size", "width")

    def __init__(self, runs, size, width):
        self.runs = runs      # [(script, glyphs, width_em)]
        self.size = size
        self.width = width    # pt


def _layout(text: str, fonts: dict[str, _Font], size: float,
            max_width: float) -> list[_Line]:
    lines: list[_Line] = []
    for para in (text or "").split("\n"):
        if not para.strip():
            lines.append(_Line([], size, 0))
            continue
        words = para.split(" ")
        cur: list[tuple[str, list, float]] = []
        cur_w = 0.0

        def flush():
            nonlocal cur, cur_w
            lines.append(_Line(cur, size, cur_w))
            cur, cur_w = [], 0.0

        for word in words:
            if word == "":
                continue
            pieces = []
            word_w = 0.0
            for script, run in _segment(word):
                font = fonts.setdefault(script, _Font(script))
                glyphs, w = font.shape(run)
                pieces.append((script, glyphs, w))
                word_w += w * size
            space_w = 0.28 * size if cur else 0.0
            if cur and cur_w + space_w + word_w > max_width:
                flush()
                space_w = 0.0
            if cur:
                # inter-word space in the previous run's font
                script = cur[-1][0]
                font = fonts[script]
                glyphs, w = font.shape(" ")
                cur.append((script, glyphs, w))
                cur_w += w * size
            cur.extend(pieces)
            cur_w += word_w
        flush()
    return lines


def make_unicode_pdf(title: str, body: str, *, footer: str = "",
                     title_size: float = 16, body_size: float = 11,
                     page_w: float = 595.28, page_h: float = 841.89,
                     margin: float = 48) -> bytes:
    """A4 PDF, embedded subset-free Noto fonts, shaped + extractable.

    Raises UnicodePdfUnavailable when the text uses a script with
    no bundled font (Meitei Mayek / Ol Chiki) rather than
    emitting .notdef boxes.
    """
    gaps = unsupported_scripts_in(
        "\n".join([title or "", body or "", footer or ""]))
    if gaps:
        raise UnicodePdfUnavailable(
            "no bundled PDF font for script(s): "
            + ", ".join(sorted(gaps))
            + " (Markdown export keeps full Unicode)")
    fonts: dict[str, _Font] = {}
    max_w = page_w - 2 * margin
    blocks: list[tuple[list[_Line], float]] = []
    if title.strip():
        blocks.append((_layout(title.strip(), fonts, title_size, max_w),
                       title_size * 1.6))
        blocks.append((_layout("", fonts, body_size, max_w),
                       body_size * 0.8))
    blocks.append((_layout(body or "", fonts, body_size, max_w),
                   body_size * 1.55))
    if footer.strip():
        blocks.append((_layout("", fonts, 9, max_w), 14))
        blocks.append((_layout(footer.strip(), fonts, 9, max_w), 13))

    # Paginate.
    pages: list[list[tuple[_Line, float]]] = [[]]
    y = page_h - margin
    for lines, leading in blocks:
        for line in lines:
            if y - leading < margin:
                pages.append([])
                y = page_h - margin
            y -= leading
            pages[-1].append((line, y))
    if not any(pages):
        pages = [[]]

    objects: list[bytes] = []

    def add(body_bytes: bytes) -> int:
        objects.append(body_bytes)
        return len(objects)

    def stream_obj(data: bytes, extra: bytes = b"") -> int:
        comp = zlib.compress(data)
        return add(b"<< /Length %d /Filter /FlateDecode %s >>\nstream\n"
                   % (len(comp), extra) + comp + b"\nendstream")

    # Font objects (only scripts actually used).
    font_res: dict[str, int] = {}
    for idx, (script, font) in enumerate(sorted(fonts.items())):
        name = re.sub(r"[^A-Za-z0-9]", "", Path(_FONTS[script]).stem)
        file_id = stream_obj(font.data,
                             b"/Length1 %d" % len(font.data))
        desc_id = add(
            b"<< /Type /FontDescriptor /FontName /%s /Flags 4 "
            b"/FontBBox [0 %d 1000 %d] /Ascent %d /Descent %d "
            b"/CapHeight 700 /StemV 80 /FontFile2 %d 0 R >>"
            % (name.encode(), int(font.descent), int(font.ascent),
               int(font.ascent), int(font.descent), file_id))
        widths = b" ".join(
            b"%d [%d]" % (gid, round(w))
            for gid, w in sorted(font.widths.items()))
        cid_id = add(
            b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /%s "
            b"/CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) "
            b"/Supplement 0 >> /FontDescriptor %d 0 R /DW 500 "
            b"/W [%s] >>" % (name.encode(), desc_id, widths))
        cmap_lines = [
            "/CIDInit /ProcSet findresource begin",
            "12 dict begin", "begincmap",
            "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) "
            "/Supplement 0 >> def",
            "/CMapName /Adobe-Identity-UCS def", "/CMapType 2 def",
            "1 begincodespacerange", "<0000> <FFFF>",
            "endcodespacerange",
        ]
        items = sorted(font.used.items())
        for i in range(0, len(items), 100):
            chunk = items[i:i + 100]
            cmap_lines.append(f"{len(chunk)} beginbfchar")
            for gid, text in chunk:
                hex_text = text.encode("utf-16-be").hex().upper()
                cmap_lines.append(f"<{gid:04X}> <{hex_text}>")
            cmap_lines.append("endbfchar")
        cmap_lines += ["endcmap", "CMapName currentdict /CMap "
                       "defineresource pop", "end", "end"]
        cmap_id = stream_obj("\n".join(cmap_lines).encode("ascii"))
        type0_id = add(
            b"<< /Type /Font /Subtype /Type0 /BaseFont /%s "
            b"/Encoding /Identity-H /DescendantFonts [%d 0 R] "
            b"/ToUnicode %d 0 R >>"
            % (name.encode(), cid_id, cmap_id))
        font_res[script] = type0_id

    res = b" ".join(b"/F%d %d 0 R" % (i, font_res[s])
                    for i, s in enumerate(sorted(font_res)))
    script_tag = {s: f"F{i}" for i, s in enumerate(sorted(font_res))}

    page_ids = []
    content_ids = []
    for page in pages:
        ops: list[str] = []
        for line, ly in page:
            x = margin
            for script, glyphs, _w in line.runs:
                if not glyphs:
                    continue
                hexs = "".join(f"{gid:04X}" for gid, *_ in glyphs)
                # Per-glyph offsets: emit TJ with adjustments only
                # when shaping produced non-zero offsets; the common
                # case is one Tj run positioned absolutely.
                if any(abs(xo) > 0.001 or abs(yo) > 0.001
                       for _g, _a, xo, yo in glyphs):
                    cx = x
                    for gid, adv, xo, yo in glyphs:
                        ops.append(
                            f"BT /{script_tag[script]} {line.size:g} Tf "
                            f"1 0 0 1 {cx + xo * line.size:.2f} "
                            f"{ly + yo * line.size:.2f} Tm "
                            f"<{gid:04X}> Tj ET")
                        cx += adv * line.size
                    x = cx
                else:
                    ops.append(
                        f"BT /{script_tag[script]} {line.size:g} Tf "
                        f"1 0 0 1 {x:.2f} {ly:.2f} Tm <{hexs}> Tj ET")
                    x += sum(a for _g, a, _x, _y in glyphs) * line.size
        content_ids.append(stream_obj("\n".join(ops).encode("ascii")))

    pages_id_placeholder = len(objects) + len(content_ids) + 1
    for cid in content_ids:
        page_ids.append(add(
            b"<< /Type /Page /Parent %d 0 R /MediaBox [0 0 %.2f %.2f] "
            b"/Contents %d 0 R /Resources << /Font << %s >> >> >>"
            % (pages_id_placeholder, page_w, page_h, cid, res)))
    kids = b" ".join(b"%d 0 R" % i for i in page_ids)
    pages_id = add(b"<< /Type /Pages /Kids [%s] /Count %d >>"
                   % (kids, len(page_ids)))
    assert pages_id == pages_id_placeholder
    info_id = add(b"<< /Title <%s> /Producer (WiseNtry AI) >>"
                  % (title or "WiseNtry document").encode("utf-16-be").hex()
                  .upper().encode())
    catalog_id = add(b"<< /Type /Catalog /Pages %d 0 R >>" % pages_id)

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for i, body_bytes in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (i, body_bytes)
    xref = len(out)
    out += b"xref\n0 %d\n" % (len(objects) + 1)
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += (b"trailer\n<< /Size %d /Root %d 0 R /Info %d 0 R >>\n"
            b"startxref\n%d\n%%%%EOF\n"
            % (len(objects) + 1, catalog_id, info_id, xref))
    return bytes(out)


__all__ = ["make_unicode_pdf", "available", "scripts_in", "script_of",
           "unsupported_scripts_in", "UNSUPPORTED_SCRIPTS",
           "UnicodePdfUnavailable", "FONT_DIR"]
