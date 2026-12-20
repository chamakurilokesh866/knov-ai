"""Per-language OCR field-extraction benchmark.

Implements the benchmark suggested in review: a small labelled set of
sample documents per language (Telugu, Hindi, German, English), scored
field by field -- date and amount -- with accuracy reported separately
per language instead of one overall score, so a regression in one
language cannot hide inside a good average.

What is measured: given OCR *output text* for a labelled document, can
the date and the amount (value + currency) be extracted correctly?
That is the part downstream answers depend on.  Extraction first
normalises OCR noise (all Indian digit scripts, O/0 and l/1
confusions in numeric contexts, broken spacing, ₹ misreads,
two-digit years, lakh/crore/thousand and word amounts; see
``normalize_ocr_text`` and docs/OCR_BENCHMARK.md).  It does not measure
the OCR engine's character accuracy; feed real engine output in as
predictions to score a real engine end to end::

    python -m rag.ocr_benchmark \
        --predictions ocr_output.jsonl \
        --baseline previous_report.json \
        --out report.json --markdown report.md --fail-on-regression

Predictions are JSONL rows ``{"id": ..., "ocr_text": ...}`` (``text``
is also accepted).  Without ``--predictions`` the labelled reference
text in the dataset is scored, which sanity-checks the extractor and
the labels themselves.

Pure standard library, deterministic, offline.  Honest scope: the
shipped set is small and author-labelled (see
docs/OCR_BENCHMARK.md); it is a regression harness, not a claim about
OCR quality on arbitrary real-world scans.
"""
from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import re
import sys
import unicodedata

DEFAULT_PATH = pathlib.Path("training/eval/ocr_benchmark.jsonl")
LANGUAGES = ("te", "hi", "de", "en")
FIELDS = ("date", "amount")

# Native-script digits -> ASCII: every digit block used by Indian
# scripts (Devanagari, Bengali/Assamese, Gurmukhi/Punjabi, Gujarati,
# Odia, Tamil, Telugu, Kannada, Malayalam), Arabic-Indic digits as
# used for Urdu, and fullwidth digits.
_DIGIT_ZEROS = (
    0x0966,  # Devanagari ०
    0x09E6,  # Bengali ০
    0x0A66,  # Gurmukhi ੦
    0x0AE6,  # Gujarati ૦
    0x0B66,  # Odia ୦
    0x0BE6,  # Tamil ௦
    0x0C66,  # Telugu ౦
    0x0CE6,  # Kannada ೦
    0x0D66,  # Malayalam ൦
    0x0660,  # Arabic-Indic ٠ (Urdu)
    0x06F0,  # Extended Arabic-Indic ۰
    0xFF10,  # fullwidth ０
)
_DIGIT_MAP = {}
for _zero in _DIGIT_ZEROS:
    for _i in range(10):
        _DIGIT_MAP[chr(_zero + _i)] = str(_i)


def normalize_digits(text: str) -> str:
    return "".join(_DIGIT_MAP.get(ch, ch) for ch in text or "")


# --- OCR confusion repair (numeric contexts only) --------------------
# Classic look-alikes may be repaired in a digit-bearing token that is
# long enough, contains a numeric separator, or sits next to a
# currency marker -- so "l2,5OO" and "l5/O1/2O26" are fixed while
# ordinary words and short codes ("loss", "O2", "B2B", "S3") are not.
# Weaker look-alikes (S->5, B->8, ...) need a separator plus at least
# three real digits, or a currency marker, before they are trusted.
_CLASSIC_CONFUSIONS = {"O": "0", "o": "0", "Q": "0",
                       "l": "1", "I": "1", "|": "1", "!": "1"}
_WEAK_CONFUSIONS = {"Z": "2", "z": "2", "S": "5", "s": "5",
                    "B": "8", "G": "6", "q": "9", "g": "9"}
_CONFUSIONS = {**_CLASSIC_CONFUSIONS, **_WEAK_CONFUSIONS}
_CONF_CHARS = "".join(re.escape(c) for c in _CONFUSIONS)
# A token made only of digits / confusion letters / numeric
# separators, not glued to a preceding letter or digit (so the "O2"
# in "CO2" is never even a candidate).
_NUMERIC_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])[0-9" + _CONF_CHARS + r"]+"
    r"(?:[.,/-][0-9" + _CONF_CHARS + r"]+)*"
    r"(?![A-Za-z])")
_CURRENCY_MARKERS = "₹₨€$£"
# All-confusion amounts with no real digit at all ("₹lOO", "lOO ₹")
# are only repaired when a currency marker anchors them.
_CLASSIC_CHARS = "".join(re.escape(c) for c in _CLASSIC_CONFUSIONS)
_ANCHORED_CONFUSION_RE = re.compile(
    r"(?P<pre>[" + _CURRENCY_MARKERS + r"]\s*|"
    r"(?<![A-Za-z])(?:Rs\.?|INR)\s+)"
    r"(?P<tok>[" + _CLASSIC_CHARS + r"]"
    r"[\d" + _CLASSIC_CHARS + r".,]+)(?![A-Za-z])"
    r"|(?<![A-Za-z])"
    r"(?P<tok2>[" + _CLASSIC_CHARS + r"]"
    r"[\d" + _CLASSIC_CHARS + r".,]+)"
    r"(?P<post>\s*[" + _CURRENCY_MARKERS + r"])",
    re.IGNORECASE)


def _repair_token(match: re.Match, text: str) -> str:
    token = match.group(0)
    digits = sum(ch.isdigit() for ch in token)
    classic = any(ch in _CLASSIC_CONFUSIONS for ch in token)
    weak = any(ch in _WEAK_CONFUSIONS for ch in token)
    if not digits or not (classic or weak):
        return token
    before = text[max(0, match.start() - 3):match.start()]
    after = text[match.end():match.end() + 3]
    near_currency = (any(c in before + after
                         for c in _CURRENCY_MARKERS)
                     or re.search(r"(?:Rs\.?|INR)\s*$", before,
                                  re.IGNORECASE))
    has_separator = any(c in token for c in ".,/-")
    if weak and not (near_currency
                     or (has_separator and digits >= 3)):
        # e.g. "B2B", "S3": leave weak look-alikes alone.
        if not classic:
            return token
        return "".join(_CLASSIC_CONFUSIONS.get(c, c) for c in token)
    if not (has_separator or near_currency or len(token) >= 3):
        # "O2" alone is too ambiguous, but "January l5, 2026" is a
        # date: a month name nearby anchors a short token.
        window = text[max(0, match.start() - 16):
                      match.end() + 16].lower()
        months = globals().get("_MONTHS", {})
        if not any(re.search(r"(?<![a-z])" + re.escape(month)
                             + r"(?![a-z])", window)
                   for month in months):
            return token
    return "".join(_CONFUSIONS.get(c, c) for c in token)


def normalize_ocr_text(text: str) -> str:
    """Conservative OCR cleanup for field extraction / indexing.

    NFC, native-script digits to ASCII, ``₨`` to ``₹``, broken
    spacing around numeric separators (``15 . 01 . 2026``,
    ``₹ 12 , 500 . 00``), spaced-out digits after a currency marker
    (``₹ 1 2 5 0 0``), and confusion repair in numeric contexts
    (``l2,5OO`` -> ``12,500``).  Words are never rewritten: a token
    must bear digits (or a currency anchor) to be touched.
    """
    text = unicodedata.normalize("NFC", text or "")
    text = re.sub(r"[\u00a0\u2007\u2009\u202f]", " ", text)
    text = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", text)
    text = text.replace("₨", "₹").replace("／", "/") \
        .replace("−", "-")
    text = re.sub(r"(?<=\d)[–—](?=\d)", "-", text)
    text = normalize_digits(text)

    def _anchored(m: re.Match) -> str:
        token = m.group("tok") or m.group("tok2")
        fixed = "".join(_CONFUSIONS.get(c, c) for c in token)
        return (m.group("pre") or "") + fixed + (m.group("post") or "")

    text = _ANCHORED_CONFUSION_RE.sub(_anchored, text)
    text = _NUMERIC_TOKEN_RE.sub(
        lambda m: _repair_token(m, text), text)
    # Broken spacing around a separator between digits.  Commas are
    # only joined when the following group looks like an amount
    # group (3-digit thousands, or a short decimal group after a
    # longer number), never for "January 15, 2026".
    text = re.sub(r"(?<=\d)[ \t]*([./-])[ \t]*(?=\d)", r"\1", text)

    def _comma(m: re.Match) -> str:
        before, after = m.group(1), m.group(2)
        if len(after) == 3 or (len(after) <= 2 and len(before) >= 3):
            return f"{before},{after}"
        return m.group(0)

    text = re.sub(r"(\d+)[ \t]*,[ \t]*(\d+)", _comma, text)
    # Spaced-out single digits anchored to a currency marker.
    text = re.sub(
        r"([" + _CURRENCY_MARKERS + r"]\s*)((?:\d[ ]){3,}\d)(?!\d)",
        lambda m: m.group(1) + m.group(2).replace(" ", ""), text)
    text = re.sub(
        r"(?<!\d)((?:\d[ ]){3,}\d)(\s*[" + _CURRENCY_MARKERS + r"])",
        lambda m: m.group(1).replace(" ", "") + m.group(2), text)
    return re.sub(r"[ \t]{2,}", " ", text)


_MONTHS = {
    # English
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5,
    "june": 6, "july": 7, "august": 8, "september": 9, "october": 10,
    "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7,
    "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
    # German
    "januar": 1, "februar": 2, "märz": 3, "maerz": 3, "mai": 5,
    "juni": 6, "juli": 7, "oktober": 10, "dezember": 12,
    "mär": 3, "okt": 10, "dez": 12,
    # Umlaut lost in OCR ("Marz" for März) and Austrian variants.
    "marz": 3, "jänner": 1, "jaenner": 1, "feber": 2,
    # Hindi (Devanagari)
    "जनवरी": 1, "फ़रवरी": 2, "फरवरी": 2, "मार्च": 3, "अप्रैल": 4,
    "मई": 5, "जून": 6, "जुलाई": 7, "अगस्त": 8, "सितंबर": 9,
    "सितम्बर": 9, "अक्टूबर": 10, "नवंबर": 11, "नवम्बर": 11,
    "दिसंबर": 12, "दिसम्बर": 12,
    # Telugu
    "జనవరి": 1, "ఫిబ్రవరి": 2, "మార్చి": 3, "ఏప్రిల్": 4, "మే": 5,
    "జూన్": 6, "జులై": 7, "ఆగస్టు": 8, "సెప్టెంబర్": 9,
    "సెప్టెంబరు": 9, "అక్టోబర్": 10, "అక్టోబరు": 10,
    "నవంబర్": 11, "నవంబరు": 11, "డిసెంబర్": 12, "డిసెంబరు": 12,
}
_MONTH_ALT = "|".join(sorted((re.escape(m) for m in _MONTHS),
                             key=len, reverse=True))


def _iso(year: int, month: int, day: int) -> str | None:
    try:
        return datetime.date(year, month, day).isoformat()
    except ValueError:
        return None


def _expand_year(year: int) -> int:
    """Two-digit years: 00-49 -> 2000s, 50-99 -> 1900s (pivot 50)."""
    if year >= 100:
        return year
    return 2000 + year if year <= 49 else 1900 + year


def extract_dates(text: str) -> list[str]:
    """All valid dates in *text*, normalised to ISO ``YYYY-MM-DD``.

    Numeric dates are day-first (``DD.MM.YYYY`` / ``DD/MM/YYYY`` /
    ``DD-MM-YYYY``), matching German and Indian convention; ISO and
    month-name dates (English/German/Hindi/Telugu) are unambiguous.
    Two-digit years (``15/01/26``, ``15 Jan '26``) use a pivot of 50:
    00-49 are 2000s, 50-99 are 1900s.  OCR noise is normalised first
    (native digits, ``l5/O1/2O26``, ``15 . 01 . 2026``).  Invalid
    calendar dates are ignored, not guessed.
    """
    text = normalize_ocr_text(text)
    found: list[tuple[int, str]] = []
    for m in re.finditer(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", text):
        iso = _iso(int(m[1]), int(m[2]), int(m[3]))
        if iso:
            found.append((m.start(), iso))
    # Day-first numeric, 4- or 2-digit year.  The \b after a 2-digit
    # year keeps "15/01/2026" from also matching as year "20".
    for m in re.finditer(
            r"\b(\d{1,2})[./-](\d{1,2})[./-]'?(\d{4}|\d{2})\b", text):
        iso = _iso(_expand_year(int(m[3])), int(m[2]), int(m[1]))
        if iso:
            found.append((m.start(), iso))
    # 15 January 2026 / 3. März 2026 / 15 जनवरी 2026 / 15th Jan '26
    for m in re.finditer(
            r"\b(\d{1,2})(?:st|nd|rd|th)?\.?\s+(" + _MONTH_ALT
            + r")\.?,?\s+'?(\d{4}|\d{2})\b", text, re.IGNORECASE):
        iso = _iso(_expand_year(int(m[3])),
                   _MONTHS[m[2].lower()], int(m[1]))
        if iso:
            found.append((m.start(), iso))
    # January 15, 2026 / Jan 15 '26
    for m in re.finditer(
            r"\b(" + _MONTH_ALT + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?"
            r",?\s+'?(\d{4}|\d{2})\b", text, re.IGNORECASE):
        iso = _iso(_expand_year(int(m[3])),
                   _MONTHS[m[1].lower()], int(m[2]))
        if iso:
            found.append((m.start(), iso))
    out: list[str] = []
    for _, iso in sorted(found):
        if iso not in out:
            out.append(iso)
    return out


_CURRENCIES = {
    # ₹ and its common OCR misreads: ₨ (old rupee sign), Rs read as
    # "R5", रु/रू, and the currency spelled out.
    "₹": "INR", "₨": "INR", "rs": "INR", "rs.": "INR",
    "r5": "INR", "r5.": "INR", "inr": "INR", "i.n.r.": "INR",
    "rupee": "INR", "rupees": "INR", "rupaye": "INR",
    "रु": "INR", "रु.": "INR", "रू": "INR", "रू.": "INR",
    "रुपया": "INR", "रुपये": "INR",
    "రూ": "INR", "రూ.": "INR", "రూపాయి": "INR",
    "రూపాయలు": "INR",
    "€": "EUR", "eur": "EUR", "euro": "EUR", "euros": "EUR",
    "$": "USD", "usd": "USD", "dollar": "USD", "dollars": "USD",
    "£": "GBP", "gbp": "GBP", "pound": "GBP", "pounds": "GBP",
}
_CUR_ALT = "|".join(sorted((re.escape(c) for c in _CURRENCIES),
                           key=len, reverse=True))
# Number with optional space-separated thousand groups
# ("12 500", Indian "1 23 456"); a following 4-digit year is not
# swallowed as a group.
_NUMBER = (r"\d(?:[\d.,]*\d)?"
           r"(?: (?:\d{3}|\d{2}(?= \d{3}(?!\d)))(?!\d)"
           r"(?:[.,]\d+)?)*")

# Amount scale words: thousand / lakh / crore (English, common
# transliterations, Hindi and Telugu, German Tausend/Million).
_SCALES = {
    "thousand": 1_000, "thousands": 1_000,
    "hazaar": 1_000, "hazar": 1_000,
    "हज़ार": 1_000, "हजार": 1_000, "వేల": 1_000, "వెయ్యి": 1_000,
    "tausend": 1_000,
    "lakh": 100_000, "lakhs": 100_000, "lac": 100_000,
    "lacs": 100_000, "लाख": 100_000, "లక్ష": 100_000,
    "లక్షలు": 100_000,
    "crore": 10_000_000, "crores": 10_000_000,
    "करोड़": 10_000_000, "కోటి": 10_000_000, "కోట్లు": 10_000_000,
    "million": 1_000_000, "millions": 1_000_000,
    "millionen": 1_000_000,
    "billion": 1_000_000_000, "billions": 1_000_000_000,
}
_SCALE_ALT = "|".join(sorted((re.escape(s) for s in _SCALES),
                             key=len, reverse=True))

# English number words for cheque/invoice style amounts:
# "Rupees two lakh fifty thousand only".
_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_WORD_SCALES = {"hundred": 100, "thousand": 1_000,
                "lakh": 100_000, "lac": 100_000,
                "crore": 10_000_000, "million": 1_000_000,
                "billion": 1_000_000_000}
_WORD_ALT = "|".join(sorted(
    list(_NUMBER_WORDS) + list(_WORD_SCALES), key=len, reverse=True))
_WORD_SEQ = (r"(?:" + _WORD_ALT + r")"
             r"(?:[ -]+(?:and[ -]+)?(?:" + _WORD_ALT + r"))*")


def _parse_number_words(seq: str) -> float | None:
    """``two lakh fifty thousand`` -> 250000; None if not a number."""
    words = [w for w in re.split(r"[ -]+", seq.lower())
             if w and w != "and"]
    if not words or any(w not in _NUMBER_WORDS
                        and w not in _WORD_SCALES for w in words):
        return None
    total = current = 0
    for word in words:
        if word in _NUMBER_WORDS:
            current += _NUMBER_WORDS[word]
        elif word == "hundred":
            current = (current or 1) * 100
        else:
            total += (current or 1) * _WORD_SCALES[word]
            current = 0
    value = total + current
    return float(value) if value > 0 else None


def parse_amount_token(token: str, language: str = "en") -> float | None:
    """Parse a localised number token.

    Handles German ``1.234,56``, Indian/English ``1,23,456.78`` and
    ``12,500``, bare decimal commas ``890,00``, space thousand
    groups ``12 500``, OCR confusions ``l2,5OO``, a trailing
    ``/-``, and scale words ``2.5 lakh`` / ``50 thousand``.  When
    both separators appear, the last one is the decimal separator.
    """
    token = normalize_ocr_text(token).strip()
    multiplier = 1
    scale = re.search(r"\s*(" + _SCALE_ALT + r")\.?\s*$", token,
                      re.IGNORECASE)
    if scale and any(ch.isdigit() for ch in token[:scale.start()]):
        multiplier = _SCALES[scale.group(1).lower()]
        token = token[:scale.start()]
    token = token.replace(" ", "").replace(";", ",") \
        .removesuffix("/-").strip(" .,")
    if not token or not any(ch.isdigit() for ch in token):
        return None
    if "," in token and "." in token:
        if token.rfind(",") > token.rfind("."):
            token = token.replace(".", "").replace(",", ".")
        else:
            token = token.replace(",", "")
    elif "," in token:
        head, _, tail = token.rpartition(",")
        # 890,00 / 1.234,5 style decimal comma vs 12,500 thousands.
        if language == "de" or len(tail) != 3:
            token = token.replace(".", "").replace(",", ".") \
                if token.count(",") == 1 else token.replace(",", "")
        else:
            token = token.replace(",", "")
    elif "." in token and language in ("de", "te", "hi") and \
            re.fullmatch(r"\d{1,3}(?:\.\d{2})*\.\d{3}", token):
        # Dot thousand groups: German 1.234, Indian 1.23.456
        # (comma misread as dot).  English keeps 12.500 = 12.5.
        token = token.replace(".", "")
    try:
        return round(float(token) * multiplier, 2)
    except ValueError:
        return None


def extract_amounts(text: str,
                    language: str = "en") -> list[dict]:
    """Currency-anchored amounts: ``[{"amount": float, "currency": str}]``.

    Only amounts next to a currency symbol/code/word count, so
    invoice numbers, quantities and dates are not mistaken for
    money.  OCR noise is normalised first (native digits,
    ``₹l2,5OO``, ``₹ 12 , 500 . 00``, ``₨4,750/-``, ``R5. 12,500``).
    Scale words (``₹2.5 lakh``, ``1.2 crore rupees``,
    ``50 thousand INR``) and English word amounts (``Rupees two
    lakh fifty thousand only``) are recognised; a bare ``2.5 lakh``
    with no currency anchor is not counted as money.
    """
    text = normalize_ocr_text(text)
    found: list[tuple[int, dict]] = []
    seen_spans: list[tuple[int, int]] = []

    def _add(span, value, currency):
        if value is None or value <= 0:
            return
        if any(span[0] < end and start < span[1]
               for start, end in seen_spans):
            return
        seen_spans.append(span)
        found.append((span[0], {"amount": round(value, 2),
                                "currency": currency}))

    numeric_patterns = (
        # ₹2.5 lakh / Rs 50 thousand
        re.compile(r"(?<![A-Za-z])(?P<cur>" + _CUR_ALT + r")\s*"
                   r"(?P<num>" + _NUMBER + r")\s*"
                   r"(?P<scale>" + _SCALE_ALT + r")(?![A-Za-z])",
                   re.IGNORECASE),
        # 2.5 lakh rupees / 1,5 Tausend Euro
        re.compile(r"(?<![\d.,])(?P<num>" + _NUMBER + r")\s*"
                   r"(?P<scale>" + _SCALE_ALT + r")\s*"
                   r"(?P<cur>" + _CUR_ALT + r")(?![A-Za-z])",
                   re.IGNORECASE),
        # ₹12,500.00 / EUR 890 / రూ. 4,750 / R5. 12,500
        re.compile(r"(?<![A-Za-z])(?P<cur>" + _CUR_ALT + r")\s*"
                   r"(?P<num>" + _NUMBER + r")", re.IGNORECASE),
        # 1.234,56 € / 890,00 EUR / 12,500/- rupees
        re.compile(r"(?<![\d.,])(?P<num>" + _NUMBER + r")"
                   r"(?:\s*/-)?\s*(?P<cur>" + _CUR_ALT
                   + r")(?![A-Za-z])", re.IGNORECASE),
    )
    for pattern in numeric_patterns:
        for m in pattern.finditer(text):
            value = parse_amount_token(m["num"], language)
            if value is not None and m.groupdict().get("scale"):
                value *= _SCALES[m["scale"].lower()]
            _add(m.span(), value, _CURRENCIES[m["cur"].lower()])

    word_patterns = (
        # Rupees two lakh fifty thousand only
        re.compile(r"(?<![A-Za-z])(?P<cur>" + _CUR_ALT + r")"
                   r"[\s:]+(?P<words>" + _WORD_SEQ + r")\b",
                   re.IGNORECASE),
        # fifty thousand rupees
        re.compile(r"\b(?P<words>" + _WORD_SEQ + r")\s+"
                   r"(?P<cur>" + _CUR_ALT + r")(?![A-Za-z])",
                   re.IGNORECASE),
    )
    for pattern in word_patterns:
        for m in pattern.finditer(text):
            _add(m.span(), _parse_number_words(m["words"]),
                 _CURRENCIES[m["cur"].lower()])
    return [item for _, item in sorted(found)]


def score_case(case: dict, ocr_text: str) -> dict:
    """Field-level score for one labelled document."""
    fields = case["fields"]
    language = case["language"]
    dates = extract_dates(ocr_text)
    amounts = extract_amounts(ocr_text, language)
    date_ok = fields["date"] in dates
    amount_ok = any(
        abs(a["amount"] - float(fields["amount"])) < 0.005
        and a["currency"] == fields["currency"] for a in amounts)
    return {
        "id": case["id"],
        "language": language,
        "doc_type": case.get("doc_type"),
        "date": {"expected": fields["date"],
                 "extracted": dates, "correct": date_ok},
        "amount": {"expected": {"amount": float(fields["amount"]),
                                "currency": fields["currency"]},
                   "extracted": amounts, "correct": amount_ok},
        "fields_correct": int(date_ok) + int(amount_ok),
        "fields_total": len(FIELDS),
        "exact": date_ok and amount_ok,
    }


def _summarise(results: list[dict]) -> dict:
    n = len(results)
    if not n:
        return {"documents": 0, "date_accuracy": None,
                "amount_accuracy": None, "field_accuracy": None,
                "exact_rate": None}
    return {
        "documents": n,
        "date_accuracy": round(
            sum(r["date"]["correct"] for r in results) / n, 4),
        "amount_accuracy": round(
            sum(r["amount"]["correct"] for r in results) / n, 4),
        "field_accuracy": round(
            sum(r["fields_correct"] for r in results)
            / sum(r["fields_total"] for r in results), 4),
        "exact_rate": round(sum(r["exact"] for r in results) / n, 4),
    }


def run_benchmark(cases: list[dict],
                  predictions: dict[str, str] | None = None) -> dict:
    """Score *cases*; *predictions* maps id -> OCR output text.

    Cases without a prediction fall back to their labelled reference
    text (extractor/label sanity mode).  The report always carries a
    separate summary per language; ``overall`` is secondary.
    """
    predictions = predictions or {}
    results = []
    for case in cases:
        ocr_text = predictions.get(case["id"],
                                   case.get("ocr_text")
                                   or case["text"])
        result = score_case(case, ocr_text)
        result["source"] = ("prediction" if case["id"] in predictions
                            else "reference")
        results.append(result)
    per_language = {}
    for language in LANGUAGES:
        subset = [r for r in results if r["language"] == language]
        if subset:
            per_language[language] = _summarise(subset)
    for language in sorted({r["language"] for r in results}
                           - set(per_language)):
        per_language[language] = _summarise(
            [r for r in results if r["language"] == language])
    return {
        "benchmark": "ocr-field-extraction",
        "fields": list(FIELDS),
        "per_language": per_language,
        "overall": _summarise(results),
        "failures": [r for r in results if not r["exact"]],
        "results": results,
    }


def compare_reports(baseline: dict, current: dict,
                    tolerance: float = 0.0) -> list[dict]:
    """Per-language regressions of *current* against *baseline*.

    A regression is any per-language field metric dropping by more
    than *tolerance*, or a language disappearing entirely.  Overall
    movement is deliberately not used: it can mask a single-language
    drop, which is exactly what this benchmark exists to catch.
    """
    regressions = []
    base = baseline.get("per_language") or {}
    cur = current.get("per_language") or {}
    for language, base_metrics in sorted(base.items()):
        if language not in cur:
            regressions.append({
                "language": language, "metric": "presence",
                "baseline": base_metrics.get("documents"),
                "current": 0, "delta": None,
                "detail": f"{language}: missing from current report",
            })
            continue
        for metric in ("date_accuracy", "amount_accuracy",
                       "field_accuracy", "exact_rate"):
            before, after = base_metrics.get(metric), \
                cur[language].get(metric)
            if before is None or after is None:
                continue
            if after < before - tolerance:
                regressions.append({
                    "language": language, "metric": metric,
                    "baseline": before, "current": after,
                    "delta": round(after - before, 4),
                    "detail": (f"{language} {metric}: "
                               f"{before:.1%} -> {after:.1%}"),
                })
    return regressions


def render_markdown(report: dict,
                    regressions: list[dict] | None = None) -> str:
    lines = [
        "# OCR benchmark — per-language field extraction",
        "",
        "Field-level date/amount accuracy, reported separately per "
        "language so one language's regression cannot hide in the "
        "overall average. Small author-labelled set; see "
        "`docs/OCR_BENCHMARK.md` for scope and how to score real "
        "OCR engine output.",
        "",
        "| Language | Documents | Date accuracy | Amount accuracy "
        "| Field accuracy | Exact documents |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    names = {"te": "Telugu (te)", "hi": "Hindi (hi)",
             "de": "German (de)", "en": "English (en)"}
    for language, m in report["per_language"].items():
        lines.append(
            f"| {names.get(language, language)} | {m['documents']} "
            f"| {m['date_accuracy']:.1%} | {m['amount_accuracy']:.1%} "
            f"| {m['field_accuracy']:.1%} | {m['exact_rate']:.1%} |")
    m = report["overall"]
    lines.append(
        f"| **Overall** | {m['documents']} | {m['date_accuracy']:.1%} "
        f"| {m['amount_accuracy']:.1%} | {m['field_accuracy']:.1%} "
        f"| {m['exact_rate']:.1%} |")
    if regressions is not None:
        lines += ["", "## Regressions vs baseline", ""]
        if regressions:
            lines += [f"- ⚠️ {r['detail']}" for r in regressions]
        else:
            lines.append("- None. No per-language metric dropped.")
    if report["failures"]:
        lines += ["", "## Failures", ""]
        for r in report["failures"]:
            lines.append(
                f"- `{r['id']}` ({r['language']}): "
                f"date expected {r['date']['expected']}, got "
                f"{r['date']['extracted'] or '—'}; amount expected "
                f"{r['amount']['expected']}, got "
                f"{r['amount']['extracted'] or '—'}")
    lines.append("")
    return "\n".join(lines)


def load_cases(path=None) -> list[dict]:
    path = pathlib.Path(path or DEFAULT_PATH)
    return [json.loads(line) for line in
            path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def load_predictions(path) -> dict[str, str]:
    predictions = {}
    for line in pathlib.Path(path).read_text(
            encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        predictions[row["id"]] = row.get("ocr_text") \
            or row.get("text") or ""
    return predictions


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Per-language OCR date/amount benchmark")
    parser.add_argument("--cases", default=str(DEFAULT_PATH))
    parser.add_argument("--predictions",
                        help="JSONL {id, ocr_text} from a real OCR "
                             "engine; default scores reference text")
    parser.add_argument("--baseline",
                        help="previous report JSON to diff against")
    parser.add_argument("--tolerance", type=float, default=0.0,
                        help="allowed per-language metric drop")
    parser.add_argument("--out", help="write report JSON here")
    parser.add_argument("--markdown", help="write report Markdown here")
    parser.add_argument("--fail-on-regression", action="store_true",
                        help="exit 1 if any language regressed")
    args = parser.parse_args(argv)

    cases = load_cases(args.cases)
    predictions = (load_predictions(args.predictions)
                   if args.predictions else None)
    report = run_benchmark(cases, predictions)
    regressions = None
    if args.baseline:
        baseline = json.loads(pathlib.Path(args.baseline)
                              .read_text(encoding="utf-8"))
        regressions = compare_reports(baseline, report,
                                      args.tolerance)
        report["regressions"] = regressions
    markdown = render_markdown(report, regressions)
    print(markdown)
    if args.out:
        pathlib.Path(args.out).write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8")
    if args.markdown:
        pathlib.Path(args.markdown).write_text(markdown,
                                               encoding="utf-8")
    if regressions and args.fail_on_regression:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
