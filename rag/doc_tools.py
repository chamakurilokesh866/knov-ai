"""Deterministic document tools: compare, field extraction, tables.

Three pure-standard-library helpers over plain text / CSV text:

- ``compare_documents(a, b)`` -- line diff (``difflib``), similarity,
  added/removed/changed lines, and number/date changes.
- ``extract_fields(text)`` -- invoice/receipt fields: dates, currency
  amounts, e-mails, phone numbers, invoice numbers, GSTIN/PAN-like
  identifiers (returned **masked** only), and labelled totals.
- ``analyze_table(csv_text)`` -- row/column counts, per-column type,
  missing cells, top values, and numeric statistics.

Honest scope: everything here is deterministic pattern matching and
arithmetic (regex, ``difflib``, ``csv``, ``statistics``).  No AI/LLM
is involved and no semantic understanding is claimed -- a field is
reported only when a stated pattern matches, and each result carries
a ``method`` field naming exactly what produced it.  Date and
currency-amount extraction reuse ``rag.ocr_benchmark`` when it is
importable (it handles Indian/German formats and OCR noise); a small
regex fallback covers the common formats if it is not.
"""
from __future__ import annotations

import csv
import datetime
import difflib
import io
import re
import statistics
from collections import Counter

try:  # Reuse the benchmark extractors when available.
    from rag.ocr_benchmark import (
        extract_amounts as _ocr_extract_amounts,
        extract_dates as _ocr_extract_dates,
        parse_amount_token as _ocr_parse_amount_token,
    )
    _OCR_AVAILABLE = True
except Exception:  # pragma: no cover - exercised only without the module
    _OCR_AVAILABLE = False


# --- shared fallbacks / helpers -------------------------------------

_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_DAY_FIRST_RE = re.compile(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{4})\b")


def _fallback_extract_dates(text: str) -> list[str]:
    found: list[tuple[int, str]] = []
    for pattern, order in ((_ISO_DATE_RE, (0, 1, 2)),
                           (_DAY_FIRST_RE, (2, 1, 0))):
        for m in pattern.finditer(text):
            parts = [int(m[i + 1]) for i in order]
            try:
                iso = datetime.date(*parts).isoformat()
            except ValueError:
                continue
            found.append((m.start(), iso))
    out: list[str] = []
    for _, iso in sorted(found):
        if iso not in out:
            out.append(iso)
    return out


def _extract_dates(text: str) -> list[str]:
    if _OCR_AVAILABLE:
        return _ocr_extract_dates(text)
    return _fallback_extract_dates(text)


def _extract_amounts(text: str) -> list[dict]:
    if _OCR_AVAILABLE:
        return _ocr_extract_amounts(text)
    amounts = []
    for m in re.finditer(
            r"(₹|Rs\.?|INR|€|EUR|\$|USD|£|GBP)\s*([\d][\d.,]*)",
            text, re.IGNORECASE):
        value = _parse_number(m.group(2))
        if value is not None and value > 0:
            currency = {"₹": "INR", "rs": "INR", "rs.": "INR",
                        "inr": "INR", "€": "EUR", "eur": "EUR",
                        "$": "USD", "usd": "USD", "£": "GBP",
                        "gbp": "GBP"}[m.group(1).lower()]
            amounts.append({"amount": round(value, 2),
                            "currency": currency})
    return amounts


def _parse_number(token: str) -> float | None:
    """Parse a localised number token; None when it is not a number."""
    if token is None:
        return None
    token = str(token).strip()
    if _OCR_AVAILABLE:
        value = _ocr_parse_amount_token(token)
        if value is not None:
            return value
    token = token.replace(" ", "").strip(".,")
    if not token or not any(ch.isdigit() for ch in token):
        return None
    if "," in token and "." in token:
        if token.rfind(",") > token.rfind("."):
            token = token.replace(".", "").replace(",", ".")
        else:
            token = token.replace(",", "")
    elif "," in token:
        head, _, tail = token.rpartition(",")
        if len(tail) == 3 and head:
            token = token.replace(",", "")
        else:
            token = token.replace(",", ".")
    try:
        return float(token)
    except ValueError:
        return None


def _as_int_if_whole(value: float):
    return int(value) if float(value).is_integer() else round(value, 6)


def _multiset_diff(before: list, after: list) -> tuple[list, list]:
    """(added, removed) preserving order of first appearance."""
    added_counter = Counter(after) - Counter(before)
    removed_counter = Counter(before) - Counter(after)
    added, seen = [], Counter()
    for item in after:
        seen[item] += 1
        if seen[item] <= added_counter[item]:
            added.append(item)
    removed, seen = [], Counter()
    for item in before:
        seen[item] += 1
        if seen[item] <= removed_counter[item]:
            removed.append(item)
    return added, removed


# --- compare_documents ----------------------------------------------

_NUMBER_RE = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?![\w])")
# Date-shaped spans are masked before number extraction so a changed
# date is reported once (as a date), not also as three numbers.
_DATE_SPAN_RE = re.compile(
    r"\b\d{4}-\d{1,2}-\d{1,2}\b"
    r"|\b\d{1,2}[./-]\d{1,2}[./-](?:\d{4}|\d{2})\b")


def _numbers_in(text: str) -> list:
    masked = _DATE_SPAN_RE.sub(" ", text)
    numbers = []
    for m in _NUMBER_RE.finditer(masked):
        value = _parse_number(m.group(0))
        if value is not None:
            numbers.append(_as_int_if_whole(value))
    return numbers


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower(), re.UNICODE)


def compare_documents(a: str, b: str) -> dict:
    """Deterministic line/number/date diff of two document texts.

    Lines are compared as-is apart from trailing whitespace.  A
    ``replace`` block from ``difflib`` pairs lines up as ``changed``
    only when the paired lines are at least 0.5 similar
    (``SequenceMatcher`` ratio); dissimilar pairs and extra lines in
    the longer side count as removed + added.
    ``similarity`` is the ``SequenceMatcher`` ratio over the whole
    normalised text; ``line_similarity`` the same over lines and
    ``word_jaccard`` the Jaccard index of the word sets.
    """
    a = a or ""
    b = b or ""
    a_lines = [line.rstrip() for line in a.splitlines()]
    b_lines = [line.rstrip() for line in b.splitlines()]

    added: list[dict] = []
    removed: list[dict] = []
    changed: list[dict] = []
    unchanged = 0
    matcher = difflib.SequenceMatcher(a=a_lines, b=b_lines,
                                      autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            unchanged += i2 - i1
        elif tag == "delete":
            removed += [{"line": i + 1, "text": a_lines[i]}
                        for i in range(i1, i2)]
        elif tag == "insert":
            added += [{"line": j + 1, "text": b_lines[j]}
                      for j in range(j1, j2)]
        else:  # replace: pair up, leftovers are added/removed
            paired = min(i2 - i1, j2 - j1)
            for k in range(paired):
                a_line, b_line = a_lines[i1 + k], b_lines[j1 + k]
                if difflib.SequenceMatcher(
                        a=a_line, b=b_line, autojunk=False).ratio() \
                        >= 0.5:
                    changed.append({
                        "a_line": i1 + k + 1, "b_line": j1 + k + 1,
                        "a": a_line, "b": b_line})
                else:
                    removed.append({"line": i1 + k + 1,
                                    "text": a_line})
                    added.append({"line": j1 + k + 1,
                                  "text": b_line})
            removed += [{"line": i + 1, "text": a_lines[i]}
                        for i in range(i1 + paired, i2)]
            added += [{"line": j + 1, "text": b_lines[j]}
                      for j in range(j1 + paired, j2)]

    a_words, b_words = set(_words(a)), set(_words(b))
    union = a_words | b_words
    word_jaccard = (len(a_words & b_words) / len(union)
                    if union else 1.0)

    a_numbers, b_numbers = _numbers_in(a), _numbers_in(b)
    numbers_added, numbers_removed = _multiset_diff(a_numbers,
                                                    b_numbers)
    a_dates, b_dates = _extract_dates(a), _extract_dates(b)
    dates_added, dates_removed = _multiset_diff(a_dates, b_dates)

    unified = "\n".join(difflib.unified_diff(
        a_lines, b_lines, fromfile="a", tofile="b", lineterm=""))

    return {
        "method": ("deterministic: difflib.SequenceMatcher/"
                   "unified_diff on lines + regex number extraction "
                   "(date spans masked) + "
                   + ("rag.ocr_benchmark.extract_dates"
                      if _OCR_AVAILABLE else "regex date fallback")
                   + "; no AI/LLM"),
        "identical": a == b,
        "similarity": round(difflib.SequenceMatcher(
            a=a, b=b, autojunk=False).ratio(), 6),
        "line_similarity": round(matcher.ratio(), 6),
        "word_jaccard": round(word_jaccard, 6),
        "a": {"chars": len(a), "words": len(_words(a)),
              "lines": len(a_lines)},
        "b": {"chars": len(b), "words": len(_words(b)),
              "lines": len(b_lines)},
        "unchanged_lines": unchanged,
        "added_lines": added,
        "removed_lines": removed,
        "changed_lines": changed,
        "counts": {"added": len(added), "removed": len(removed),
                   "changed": len(changed),
                   "unchanged": unchanged},
        "numbers": {"a": a_numbers, "b": b_numbers,
                    "added": numbers_added,
                    "removed": numbers_removed},
        "dates": {"a": a_dates, "b": b_dates,
                  "added": dates_added, "removed": dates_removed},
        "unified_diff": unified,
    }


# --- extract_fields --------------------------------------------------

_EMAIL_RE = re.compile(
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_PATTERNS = (
    # International: +91 98765 43210 / +49 30 12345678 / +1-202-555-0147
    re.compile(r"(?<![\d+])\+\d{1,3}[\s-]?(?:\(\d{2,5}\)[\s-]?)?"
               r"\d[\d\s-]{5,}\d(?!\d)"),
    # Bare Indian mobile: 10 digits starting 6-9.
    re.compile(r"(?<!\d)[6-9]\d{9}(?!\d)"),
    # Trunk-prefixed grouped number: 030 12345678 / 040-1234567.
    re.compile(r"(?<!\d)0\d{2,4}[\s/-]\d{5,8}(?!\d)"),
)
_INVOICE_LABEL_RE = re.compile(
    r"(?:invoice|bill|receipt|rechnungsnummer|rechnung)"
    r"\s*(?:no\.?|number|num\.?|nr\.?|#)?\s*[:#]?\s*"
    r"(?=[A-Za-z0-9/_-]*\d)([A-Za-z0-9][A-Za-z0-9/_-]*)",
    re.IGNORECASE)
_INVOICE_CODE_RE = re.compile(r"\bINV[-/]?\d[A-Za-z0-9/_-]*\b",
                              re.IGNORECASE)
_GSTIN_RE = re.compile(
    r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b", re.IGNORECASE)
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.IGNORECASE)
_TOTAL_LABELS = (
    "grand total", "amount due", "balance due", "total due",
    "gesamtbetrag", "subtotal", "sub-total", "total",
    "cgst", "sgst", "igst", "gst", "vat", "tax", "discount",
    "summe",
)


def _mask(identifier: str, keep_start: int, keep_end: int) -> str:
    if len(identifier) <= keep_start + keep_end:
        return "*" * len(identifier)
    return (identifier[:keep_start]
            + "*" * (len(identifier) - keep_start - keep_end)
            + identifier[len(identifier) - keep_end:])


def _extract_phones(text: str) -> list[str]:
    phones: list[str] = []
    seen_digits: set[str] = set()
    claimed: list[tuple[int, int]] = []
    for pattern in _PHONE_PATTERNS:
        for m in pattern.finditer(text):
            if any(m.start() < end and start < m.end()
                   for start, end in claimed):
                continue
            raw = re.sub(r"\s+", " ", m.group(0)).strip(" -")
            digits = re.sub(r"\D", "", raw)
            if not 10 <= len(digits) <= 15:
                continue
            if digits in seen_digits:
                continue
            seen_digits.add(digits)
            claimed.append(m.span())
            phones.append(raw)
    return phones


def _extract_invoice_numbers(text: str) -> list[str]:
    numbers: list[str] = []
    for m in _INVOICE_LABEL_RE.finditer(text):
        value = m.group(1).strip(".,;:")
        # "Invoice Date: ..." must not yield the date as a number;
        # the label pattern already requires a digit in the token,
        # and a bare year/date fragment is rejected here.
        if value and not re.fullmatch(r"\d{1,2}[./-].*", value) \
                and value not in numbers:
            numbers.append(value)
    for m in _INVOICE_CODE_RE.finditer(text):
        if m.group(0) not in numbers:
            numbers.append(m.group(0))
    return numbers


def _labelled_totals(text: str) -> list[dict]:
    totals: list[dict] = []
    for line in text.splitlines():
        lowered = line.lower()
        tax_total = re.search(r"total\s+(gst|vat|tax)\b", lowered)
        label = tax_total.group(1) if tax_total else next(
            (name for name in _TOTAL_LABELS
                      if re.search(r"(?<![a-z])" + re.escape(name)
                                   + r"(?![a-z])", lowered)), None)
        if label is None:
            continue
        if label == "total" and re.search(
                r"total\s+(items?|quantity|qty|count)\b", lowered):
            continue
        amounts = _extract_amounts(line)
        if amounts:
            entry = {"label": label,
                     "amount": amounts[-1]["amount"],
                     "currency": amounts[-1]["currency"],
                     "line": line.strip()}
        else:
            bare = _NUMBER_RE.findall(_DATE_SPAN_RE.sub(" ", line))
            # Drop a bare percentage (e.g. "GST 18%: 225" -> 225).
            bare = [n for n in bare
                    if not re.search(re.escape(n) + r"\s*%", line)]
            if not bare:
                continue
            value = _parse_number(bare[-1])
            if value is None:
                continue
            entry = {"label": label, "amount": round(value, 2),
                     "currency": None, "line": line.strip()}
        totals.append(entry)
    return totals


def extract_fields(text: str) -> dict:
    """Extract invoice/receipt fields from *text* by pattern matching.

    GSTIN/PAN-like identifiers are returned masked (state code / first
    two and last characters kept, the rest ``*``); the full values are
    never included in the result.  ``total`` prefers a grand-total /
    amount-due / total labelled line, else the largest currency
    amount, else ``None`` -- the ``method`` field states the rule.
    """
    text = text or ""
    dates = _extract_dates(text)
    amounts = _extract_amounts(text)

    emails: list[str] = []
    for m in _EMAIL_RE.finditer(text):
        email = m.group(0).strip(".,;:")
        if email.lower() not in {e.lower() for e in emails}:
            emails.append(email)

    gstin_spans = []
    gstins = []
    for m in _GSTIN_RE.finditer(text):
        gstin_spans.append(m.span())
        masked = _mask(m.group(0).upper(), keep_start=2, keep_end=2)
        if masked not in gstins:
            gstins.append(masked)
    pans = []
    for m in _PAN_RE.finditer(text):
        # The PAN embedded in a GSTIN is not a separate PAN.
        if any(m.start() < end and start < m.end()
               for start, end in gstin_spans):
            continue
        masked = _mask(m.group(0).upper(), keep_start=2, keep_end=1)
        if masked not in pans:
            pans.append(masked)

    invoice_numbers = _extract_invoice_numbers(text)
    totals = _labelled_totals(text)
    total = None
    for preferred in ("grand total", "amount due", "balance due",
                      "total due", "gesamtbetrag", "total", "summe"):
        match = next((t for t in totals if t["label"] == preferred),
                     None)
        if match is not None:
            total = {"amount": match["amount"],
                     "currency": match["currency"],
                     "label": match["label"]}
            break
    if total is None and amounts:
        largest = max(amounts, key=lambda item: item["amount"])
        total = {"amount": largest["amount"],
                 "currency": largest["currency"],
                 "label": "largest_amount"}

    lowered = text.lower()
    if "invoice" in lowered or "rechnung" in lowered:
        document_type = "invoice"
    elif "receipt" in lowered or "quittung" in lowered:
        document_type = "receipt"
    else:
        document_type = "unknown"

    return {
        "method": ("deterministic regex field extraction; dates/"
                   "amounts via "
                   + ("rag.ocr_benchmark extractors"
                      if _OCR_AVAILABLE else "regex fallback")
                   + "; GSTIN/PAN returned masked only; document_type "
                     "by keyword; total = labelled grand-total/"
                     "amount-due/total line else largest amount; "
                     "no AI/LLM"),
        "document_type": document_type,
        "dates": dates,
        "date": dates[0] if dates else None,
        "amounts": amounts,
        "emails": emails,
        "phones": _extract_phones(text),
        "invoice_numbers": invoice_numbers,
        "invoice_number": invoice_numbers[0] if invoice_numbers
        else None,
        "gstins_masked": gstins,
        "pans_masked": pans,
        "totals": totals,
        "total": total,
    }


# --- analyze_table ---------------------------------------------------

_MISSING_TOKENS = {"", "na", "n/a", "null", "none", "-", "--",
                   "nan", "nil"}
_CURRENCY_STRIP_RE = re.compile(r"^[₹€$£\s]+|[₹€$£\s]+$")


def _cell_number(cell: str) -> float | None:
    cell = cell.strip()
    if cell.lower() in _MISSING_TOKENS:
        return None
    negative = cell.startswith("(") and cell.endswith(")")
    if negative:
        cell = cell[1:-1]
    cell = _CURRENCY_STRIP_RE.sub("", cell).rstrip("%").strip()
    cell = re.sub(r"(?i)^(rs\.?|inr|eur|usd|gbp)\s*", "", cell)
    cell = re.sub(r"(?i)\s*(rs\.?|inr|eur|usd|gbp)$", "", cell)
    if not re.fullmatch(r"-?[\d][\d., ]*", cell):
        return None
    value = _parse_number(cell)
    if value is None:
        return None
    return -value if negative else value


def _is_missing(cell: str) -> bool:
    return cell.strip().lower() in _MISSING_TOKENS


def analyze_table(csv_text: str) -> dict:
    """Deterministic CSV table summary.

    The delimiter is sniffed among comma/semicolon/tab/pipe (comma
    fallback).  The first row is treated as a header when any cell is
    non-numeric and non-missing; otherwise columns are named
    ``col_1``... and every row is data.  Ragged rows are padded with
    missing cells (and counted).  Numeric statistics use
    ``statistics`` (population stdev); percent cells count as their
    face value (``12%`` -> 12) and ``(1,200)`` as -1200.
    """
    text = (csv_text or "").strip("\n\r")
    if not text.strip():
        return {"method": "deterministic csv+statistics; no AI/LLM",
                "delimiter": ",", "rows": 0, "columns": 0,
                "column_names": [], "column_stats": [],
                "missing_cells": 0, "duplicate_rows": 0,
                "ragged_rows": 0}
    try:
        dialect = csv.Sniffer().sniff(text[:4096],
                                      delimiters=",;\t|")
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = ","
    raw_rows = [row for row in csv.reader(io.StringIO(text),
                                          delimiter=delimiter)
                if any(cell.strip() for cell in row)]
    if not raw_rows:
        return analyze_table("")

    first = raw_rows[0]
    has_header = any(not _is_missing(cell)
                     and _cell_number(cell) is None for cell in first)
    if has_header:
        names, data_rows = list(first), raw_rows[1:]
    else:
        names = [f"col_{i + 1}" for i in range(len(first))]
        data_rows = raw_rows
    width = max([len(names)] + [len(row) for row in data_rows])
    names += [f"col_{i + 1}" for i in range(len(names), width)]
    # De-duplicate header names deterministically.
    seen: Counter = Counter()
    unique_names = []
    for name in names:
        name = name.strip() or "col"
        seen[name] += 1
        unique_names.append(name if seen[name] == 1
                            else f"{name}_{seen[name]}")

    ragged = sum(1 for row in data_rows if len(row) != width)
    padded = [(row + [""] * width)[:width] for row in data_rows]
    duplicate_rows = len(padded) - len({tuple(r) for r in padded})

    column_stats = []
    missing_cells = 0
    for index, name in enumerate(unique_names):
        cells = [row[index] for row in padded]
        present = [c.strip() for c in cells if not _is_missing(c)]
        missing = len(cells) - len(present)
        missing_cells += missing
        numbers = [value for value in
                   (_cell_number(c) for c in present)
                   if value is not None]
        if not present:
            column_type = "empty"
        elif len(numbers) == len(present):
            column_type = "numeric"
        elif numbers:
            column_type = "mixed"
        else:
            column_type = "text"
        top = Counter(present).most_common(5)
        stats = None
        if numbers:
            stats = {
                "count": len(numbers),
                "sum": round(sum(numbers), 6),
                "min": _as_int_if_whole(min(numbers)),
                "max": _as_int_if_whole(max(numbers)),
                "mean": round(statistics.fmean(numbers), 6),
                "median": _as_int_if_whole(
                    statistics.median(numbers)),
                "stdev": round(statistics.pstdev(numbers), 6)
                if len(numbers) > 1 else 0.0,
            }
        column_stats.append({
            "name": name,
            "type": column_type,
            "count": len(present),
            "missing": missing,
            "missing_pct": round(100 * missing / len(cells), 2)
            if cells else 0.0,
            "unique": len(set(present)),
            "top_values": [{"value": value, "count": count}
                           for value, count in top],
            "numeric": stats,
        })

    return {
        "method": ("deterministic: csv module (delimiter sniffed "
                   "among , ; tab |) + statistics; header = first "
                   "row with a non-numeric cell; no AI/LLM"),
        "delimiter": delimiter,
        "rows": len(padded),
        "columns": width,
        "column_names": unique_names,
        "column_stats": column_stats,
        "missing_cells": missing_cells,
        "duplicate_rows": duplicate_rows,
        "ragged_rows": ragged,
    }


__all__ = ["compare_documents", "extract_fields", "analyze_table"]
