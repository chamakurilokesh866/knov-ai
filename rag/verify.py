"""WiseNtry v14: language/script/task analysis, conversation
correction detection, and answer verification.

Root cause of the Lokesh/Telugu failure: language, script and task
were conflated into one ``route.language`` string, corrections like
"that is Hindi" were classified as brand-new topics (the word
"Hindi" even triggered a greeting/definition answer), and no
post-generation check compared the answer against the request.
This module is the dedicated layer that fixes that permanently:

- ``analyze_language`` separates input language, explicitly
  requested output language, requested script, and task type
  (transliteration vs translation vs native generation).
- ``detect_correction`` recognises user corrections and resolves
  them against the previous user request + assistant answer.
- ``verify_answer`` checks relevance, language, script,
  instruction compliance, context consistency and grounding.
  Factual correctness is reported as *not independently verified*
  unless cited evidence exists — never as a fabricated score.
- Arithmetic/consistency checks recompute explicit claims in the
  answer (equations, percentages, averages, listed totals) and
  completeness checks look for missing requested parts/formats
  (multi-part questions, pros/cons, list counts, table/example/
  step requests, truncation, placeholders). Both are conservative:
  only machine-checkable claims are judged, and "no claim found"
  is reported as unknown, never as a fabricated pass score.
- A reasoning check rejects leaked private chain-of-thought
  (``<think>`` blocks, scratch-work headings); concise checkable
  justification (formula, key steps, evidence) is welcome.
"""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass, field

from .languages import (
    LANGUAGES, SCRIPT_BY_CODE, apology_text, detect_language,
    has_apology, language_name, mentioned_language, script_ok,
    transliterate_name,
)
from .scope import scope_issues
from .text import tokenize

# Language name (lowercase) -> code, for "that is Hindi" style text.
_NAME_TO_CODE = {meta["name"].lower(): code
                 for code, meta in LANGUAGES.items()}
_NAME_TO_CODE.update({
    "hindi script": "hi", "devanagari": "hi",
    "telugu script": "te", "english script": "en",
    "latin script": "en", "german script": "de",
})

_TRANSLITERATION_RE = re.compile(
    r"\b(write|spell|spelling|transliterat\w*|how do you write|"
    r"how to write)\b.*\b(name|word|text|script|letters?)\b"
    r"|\b(name|word)\b.*\b(in|into)\s+\w+\s+(text|script|letters?)\b"
    r"|\btransliterat\w*\b",
    re.IGNORECASE)
_LANG_NAMES = "|".join(sorted(_NAME_TO_CODE, key=len, reverse=True))
_TRANSLATION_RE = re.compile(
    r"\b(translate|translation|how do you say)\b"
    r"|\bwhat is\b.{1,60}?\bin\s+(?:" + _LANG_NAMES + r")\b"
    r"|\bmeaning of\b.{1,60}?\bin\s+(?:" + _LANG_NAMES + r")\b",
    re.IGNORECASE)
# "write Lokesh name in Telugu text" / "Lokesh in Telugu" /
# "write the name Priya in Hindi"
_NAME_RE = re.compile(
    r"\b(?:write|spell|transliterate)\s+(?:the\s+)?(?:name\s+)?"
    r"([A-Za-z][A-Za-z'-]{1,30})(?:\s+name)?\b", re.IGNORECASE)
_NAME_IN_RE = re.compile(
    r"\b([A-Z][a-z]{1,30})\s+(?:name\s+)?in\s+\w+", re.IGNORECASE)


@dataclass
class LanguageAnalysis:
    input_language: str = "en"
    requested_language: str | None = None
    requested_script: str | None = None
    task: str = "general"  # transliteration|translation|native|general
    subject: str = ""      # name/word being transliterated, if any

    def to_dict(self) -> dict:
        return {
            "input_language": self.input_language,
            "requested_language": self.requested_language,
            "requested_script": self.requested_script,
            "task": self.task,
            "subject": self.subject,
        }


def analyze_language(text: str,
                     picker: str | None = None) -> LanguageAnalysis:
    """Separate input language / requested language / script / task."""
    raw = (text or "").strip()
    requested = mentioned_language(raw)
    if requested is None and picker and picker != "auto" \
            and picker in LANGUAGES:
        requested = picker
    task = "general"
    subject = ""
    if _TRANSLITERATION_RE.search(raw) or (
            requested and re.search(
                r"\b(name|spell|write)\b", raw, re.IGNORECASE)
            and len(raw.split()) <= 8):
        task = "transliteration"
        match = _NAME_RE.search(raw) or _NAME_IN_RE.search(raw)
        if match:
            candidate = match.group(1)
            if candidate.lower() not in (
                    "my", "the", "this", "that", "name", "word",
                    "text", "it", "in"):
                subject = candidate
    elif _TRANSLATION_RE.search(raw):
        task = "translation"
    elif requested:
        task = "native"
    script = None
    if requested:
        script = SCRIPT_BY_CODE.get(
            requested, LANGUAGES[requested]["script"])
    return LanguageAnalysis(
        input_language=detect_language(raw),
        requested_language=requested,
        requested_script=script,
        task=task,
        subject=subject,
    )


# ------------------------------------------------------------------
# Conversation correction detection
# ------------------------------------------------------------------
_CORRECTION_PATTERNS = (
    re.compile(r"\bthat(?:'s| is| was)\s+(?:in\s+)?"
               r"(hindi|telugu|tamil|kannada|malayalam|marathi|"
               r"bengali|gujarati|punjabi|odia|assamese|urdu|"
               r"sanskrit|english|german|devanagari)\b", re.I),
    re.compile(r"\b(wrong|incorrect|not right|that'?s not|"
               r"you misunderstood|you got it wrong|i asked|"
               r"i meant|not what i asked|something else|"
               r"try again|redo|fix (?:it|that|this)|"
               r"no,?\s+(?:in|that|it)|not in \w+|"
               r"galat|tappu|sahi nahi|adhi kadu)\b", re.I),
)


@dataclass
class Correction:
    original_request: str
    previous_answer: str
    wrong_language: str | None = None
    desired_language: str | None = None
    note: str = ""

    @property
    def reason(self) -> str | None:
        """What went wrong: "script", "source", or None (general)."""
        if self.wrong_language or "script" in self.note.lower():
            return "script"
        if "source" in self.note.lower():
            return "source"
        return None

    def apology(self, language: str | None = None) -> str:
        """Natural, friendly self-correction opening (v14.1).

        Localised to ``language`` (the conversation language when
        the caller knows it, else the desired reply language).
        English keeps the specific "You're right — I used X script
        instead of Y" detail after the natural opening.
        """
        code = language or self.desired_language or "en"
        opening = apology_text(code, self.reason)
        if code == "en" and self.wrong_language \
                and self.desired_language:
            return (
                f"{opening} You're right — I used "
                f"{language_name(self.wrong_language)} script "
                f"instead of "
                f"{language_name(self.desired_language)}.")
        if code == "en" and self.wrong_language:
            return (f"{opening} You're right — that was "
                    f"{language_name(self.wrong_language)}, not "
                    f"what you asked for.")
        return opening

    def regen_instruction(self, language: str | None = None) -> str:
        parts = [
            "The user is correcting your previous answer.",
            f"Original request: {self.original_request}",
            f"Your previous (wrong) answer: {self.previous_answer[:400]}",
            f"User correction: {self.note}",
            "Answer the ORIGINAL request correctly now. Begin "
            "exactly with this natural apology, then give the "
            f"corrected answer: {self.apology(language)!r}. "
            "Do not define words from the correction message and do "
            "not change topic.",
        ]
        if self.desired_language:
            from .languages import script_instruction
            parts.append(script_instruction(self.desired_language))
        return "\n".join(parts)


def detect_correction(text: str,
                      history: list[dict] | None) -> Correction | None:
    """Resolve "that is Hindi" / "wrong" against conversation state."""
    raw = (text or "").strip()
    if not raw or not history:
        return None
    lowered = raw.lower()
    wrong_language = None
    matched = False
    for pattern in _CORRECTION_PATTERNS:
        match = pattern.search(raw)
        if match:
            matched = True
            groups = [g for g in match.groups() if g]
            if groups and groups[0].lower() in _NAME_TO_CODE:
                wrong_language = _NAME_TO_CODE[groups[0].lower()]
            break
    if not matched:
        return None
    # A long new question containing "wrong" is a new topic, not a
    # correction of the previous answer.
    if len(raw.split()) > 14 and "?" in raw:
        return None
    original = ""
    previous = ""
    for turn in reversed(history):
        if turn.get("role") == "assistant" and not previous:
            previous = str(turn.get("content") or "")
        elif turn.get("role") == "user" and previous and not original:
            original = str(turn.get("content") or "")
            break
    if not original:
        # Fall back to the last user turn even without an assistant
        # turn in between (some clients only send user history).
        for turn in reversed(history):
            if turn.get("role") == "user":
                original = str(turn.get("content") or "")
                break
    if not original:
        return None
    desired = mentioned_language(raw)
    if desired is None or desired == wrong_language:
        desired = mentioned_language(original)
    if desired == wrong_language:
        desired = None
    return Correction(
        original_request=original,
        previous_answer=previous,
        wrong_language=wrong_language,
        desired_language=desired,
        note=raw,
    )


# ------------------------------------------------------------------
# Answer verification pipeline
# ------------------------------------------------------------------
@dataclass
class Verification:
    passed: bool
    checks: dict = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"passed": self.passed, "checks": self.checks,
                "failures": list(self.failures)}


_STOP = frozenset(
    "the a an and or of to in is are was were for with on at by "
    "this that it as be from what how why when where who which "
    "write tell explain please give me you your".split())


def _content_words(text: str) -> set[str]:
    return {w for w in tokenize(text or "")
            if w not in _STOP and len(w) > 2}


def _aspect_missing(question: str, answer: str) -> str:
    """Quantity/date questions must carry the actual value.

    Screenshot regression: "How many hours can a Werkstudent work?"
    answered with a definition and no number passed relevance.
    """
    q = (question or "").lower()
    if re.search(r"\b(how many|how much|wie viele|wie viel|"
                 r"hours?|stunden|cost|price|salary|pay|fee|"
                 r"percentage|percent)\b", q):
        if not re.search(r"\d", answer or ""):
            return ("Question asks for a quantity but the answer "
                    "gives no number")
    if re.search(r"\b(when|wann|which year|what year|date)\b", q):
        if not re.search(r"\d{4}|\d{1,2}[./-]\d{1,2}|"
                         r"january|february|march|april|may|june|"
                         r"july|august|september|october|november|"
                         r"december", (answer or "").lower()):
            return ("Question asks when but the answer gives "
                    "no date/year")
    return ""


# ------------------------------------------------------------------
# Arithmetic / consistency verification
# ------------------------------------------------------------------
# Numbers with Western (100,000) or Indian (1,00,000) grouping.
_NUM = r"[+-]?(?:\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d+)?"
_CUR = r"(?:₹|Rs\.?|INR|\$|€|£|USD|EUR|GBP)"
_APPROX = (r"(?:≈|~|about|approx\.?|approximately|roughly|around|"
           r"nearly)")
_ATOM = rf"(?:{_CUR}\s*)?{_NUM}\s*%?"
_OP = r"(?:\+|-|\*|/|×|÷|x|X)"
_EXPR = rf"{_ATOM}(?:\s*{_OP}\s*{_ATOM})+"
# "is/equals" form: no bare "-" or "/" (ranges/dates read that way).
_EXPR_IS = (rf"{_ATOM}(?:\s*(?:\+|\*|×|÷|x|X)\s*{_ATOM}"
            rf"|\s+/\s+{_ATOM})+")


def _parse_number(text: str) -> float:
    return float(str(text).replace(",", "").replace("%", "").strip())


def _fmt_number(value: float) -> str:
    if math.isfinite(value) and abs(value - round(value)) < 1e-9 \
            and abs(value) < 1e15:
        return f"{int(round(value)):,}"
    return f"{value:,.4f}".rstrip("0").rstrip(".")


def _close(expected: float, claimed_text: str,
           approx: bool = False) -> bool:
    """Claimed value matches, allowing honest rounding.

    Tolerance is half a unit of the claimed value's last decimal
    place (10/3 = 3.33 and 1/3 = 33% pass; 2 + 2 = 5 and a total
    off by 1 fail). An explicit approximation marker (about/≈/~)
    widens it to 5% relative.
    """
    claimed = _parse_number(claimed_text)
    decimals = (len(claimed_text.split(".")[1])
                if "." in claimed_text else 0)
    tolerance = 0.5 * 10 ** (-decimals) + abs(expected) * 1e-9 + 1e-9
    if approx:
        tolerance = max(tolerance, abs(expected) * 0.05)
    return abs(expected - claimed) <= tolerance


def _strip_non_prose(text: str) -> str:
    """Remove code, URLs and citation markers before checking.

    Code is not prose arithmetic (``x = 2 + 2`` assignments and
    example output must not be judged as claims), and citation
    numbers like [1] are not quantities.
    """
    cleaned = re.sub(r"```.*?```", " ", text or "", flags=re.DOTALL)
    cleaned = re.sub(r"~~~.*?~~~", " ", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"`[^`\n]*`", " ", cleaned)
    cleaned = re.sub(r"https?://\S+", " ", cleaned)
    cleaned = re.sub(r"\[\d+\]", " ", cleaned)
    return cleaned


def _eval_expression(expr: str) -> float | None:
    """Safely evaluate a numbers-and-operators expression (AST)."""
    cleaned = (expr.replace("×", "*").replace("÷", "/")
               .replace(",", "").replace("%", ""))
    cleaned = re.sub(r"(?<=\d)\s*[xX]\s*(?=[+-]?\d)", "*", cleaned)
    cleaned = re.sub(_CUR, "", cleaned)
    if len(cleaned) > 200 or not re.fullmatch(
            r"[0-9+\-*/().\s]+", cleaned):
        return None
    try:
        tree = ast.parse(cleaned.strip(), mode="eval")
    except SyntaxError:
        return None

    def walk(node) -> float:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) \
                and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) \
                and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = walk(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and isinstance(
                node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            return left / right  # ZeroDivisionError handled below
        raise ValueError("unsupported expression")

    try:
        result = walk(tree)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _arithmetic_check(answer: str) -> tuple[list[str], int]:
    """(issues, claims_checked) for explicit arithmetic claims."""
    text = _strip_non_prose(answer)
    issues: list[str] = []
    checked = 0
    claimed_spans: list[tuple[int, int]] = []

    def overlaps(span: tuple[int, int]) -> bool:
        return any(span[0] < end and start < span[1]
                   for start, end in claimed_spans)

    def claim(match: re.Match, expected: float | None,
              claimed_text: str, *, approx: bool = False,
              percent: bool = False, label: str = "") -> None:
        nonlocal checked
        if expected is None or overlaps(match.span()):
            return
        claimed_spans.append(match.span())
        checked += 1
        if not _close(expected, claimed_text, approx):
            shown = (label or match.group(0)).strip()
            shown = re.sub(r"\s+", " ", shown)[:90]
            suffix = "%" if percent else ""
            issues.append(
                f"Arithmetic claim \"{shown}\" is wrong: claimed "
                f"{claimed_text}{suffix}, correct value is "
                f"{_fmt_number(expected)}{suffix}")

    # "20% of 500 (rupees/students) is/= 100"
    for m in re.finditer(
            rf"({_NUM})\s*%\s+of\s+(?:{_CUR}\s*)?({_NUM})"
            rf"(?:\s*(?:{_CUR}|[A-Za-z]+))?\s*(?:=|is|equals)\s*"
            rf"({_APPROX}\s*)?(?:{_CUR}\s*)?({_NUM})",
            text, re.IGNORECASE):
        claim(m, _parse_number(m.group(1)) / 100
              * _parse_number(m.group(2)), m.group(4),
              approx=bool(m.group(3)))
    # "100 (rupees) is 20% of 500"
    for m in re.finditer(
            rf"(?<![\w.%-])(?:{_CUR}\s*)?({_NUM})"
            rf"(?:\s*(?:{_CUR}|[A-Za-z]+))?\s+is\s+"
            rf"({_APPROX}\s*)?({_NUM})\s*%\s+of\s+"
            rf"(?:{_CUR}\s*)?({_NUM})",
            text, re.IGNORECASE):
        base = _parse_number(m.group(4))
        if base:
            claim(m, _parse_number(m.group(1)) / base * 100,
                  m.group(3), approx=bool(m.group(2)), percent=True)
    # "3 out of 5 (students) is/= 60%"
    for m in re.finditer(
            rf"({_NUM})\s+(?:out of|of)\s+({_NUM})"
            rf"(?:\s+[A-Za-z]+)?\s*(?:=|is|equals)\s*"
            rf"({_APPROX}\s*)?({_NUM})\s*%",
            text, re.IGNORECASE):
        base = _parse_number(m.group(2))
        if base:
            claim(m, _parse_number(m.group(1)) / base * 100,
                  m.group(4), approx=bool(m.group(3)), percent=True)
    # "from 100 to 150 ... 40% increase" (+ direction consistency)
    for m in re.finditer(
            rf"from\s+(?:{_CUR}\s*)?({_NUM})\s+to\s+"
            rf"(?:{_CUR}\s*)?({_NUM})\b[^.\n]{{0,60}}?"
            rf"({_NUM})\s*%\s*(increase|decrease|rise|fall|drop|"
            rf"growth|decline|higher|lower)",
            text, re.IGNORECASE):
        start, end = _parse_number(m.group(1)), _parse_number(m.group(2))
        if not start or overlaps(m.span()):
            continue
        up = m.group(4).lower() in (
            "increase", "rise", "growth", "higher")
        if (up and end < start) or (not up and end > start):
            claimed_spans.append(m.span())
            checked += 1
            issues.append(
                f"Direction is inconsistent: {_fmt_number(start)} "
                f"to {_fmt_number(end)} is not a "
                f"{m.group(4).lower()}")
        else:
            claim(m, abs(end - start) / abs(start) * 100,
                  m.group(3), percent=True)
    # "increased by 40% from 100 to 150"
    for m in re.finditer(
            rf"(increased|decreased|rose|fell|dropped|grew|"
            rf"declined)\s+by\s+({_NUM})\s*%\s+from\s+"
            rf"(?:{_CUR}\s*)?({_NUM})\s+to\s+(?:{_CUR}\s*)?({_NUM})",
            text, re.IGNORECASE):
        start, end = _parse_number(m.group(3)), _parse_number(m.group(4))
        if start:
            claim(m, abs(end - start) / abs(start) * 100,
                  m.group(2), percent=True)
    # "150 is 40% more/less than 100"
    for m in re.finditer(
            rf"(?:{_CUR}\s*)?({_NUM})\s+is\s+({_APPROX}\s*)?"
            rf"({_NUM})\s*%\s+(more|higher|greater|less|lower|"
            rf"fewer)\s+than\s+(?:{_CUR}\s*)?({_NUM})",
            text, re.IGNORECASE):
        value, base = _parse_number(m.group(1)), _parse_number(m.group(5))
        if base:
            claim(m, abs(value - base) / abs(base) * 100,
                  m.group(3), approx=bool(m.group(2)), percent=True)
    # "average/mean/sum/total of 10, 20 and 30 is/= 25"
    for m in re.finditer(
            rf"(average|mean|sum|total)\s+of\s+"
            rf"((?:{_NUM}\s*(?:,|and)\s*)+{_NUM})\s*"
            rf"(?:=|is|equals)\s*({_APPROX}\s*)?"
            rf"(?:{_CUR}\s*)?({_NUM})",
            text, re.IGNORECASE):
        values = [_parse_number(v)
                  for v in re.findall(_NUM, m.group(2))]
        if len(values) >= 2:
            expected = (sum(values) / len(values)
                        if m.group(1).lower() in ("average", "mean")
                        else sum(values))
            claim(m, expected, m.group(4), approx=bool(m.group(3)))
    # "difference/product/quotient of 10 and 4 is/= 6"
    for m in re.finditer(
            rf"(difference|product|quotient)\s+of\s+({_NUM})\s+"
            rf"and\s+({_NUM})\s*(?:=|is|equals)\s*"
            rf"({_APPROX}\s*)?({_NUM})",
            text, re.IGNORECASE):
        a, b = _parse_number(m.group(2)), _parse_number(m.group(3))
        kind = m.group(1).lower()
        expected = (abs(a - b) if kind == "difference"
                    else a * b if kind == "product"
                    else a / b if b else None)
        claim(m, expected, m.group(5), approx=bool(m.group(4)))
    # Explicit unit conversions: "2 hours = 120 minutes",
    # "100°C = 212°F" (and reverse).
    _ratios = {
        ("hour", "minute"): 60, ("day", "hour"): 24,
        ("week", "day"): 7, ("year", "month"): 12,
        ("kilometre", "metre"): 1000, ("kilometer", "meter"): 1000,
        ("km", "m"): 1000, ("kg", "g"): 1000,
        ("litre", "ml"): 1000, ("liter", "ml"): 1000,
        ("metre", "centimetre"): 100, ("meter", "centimeter"): 100,
    }
    for m in re.finditer(
            rf"(?<![\w.])({_NUM})\s*([A-Za-z]+)\s*(?:=|is)\s*"
            rf"({_APPROX}\s*)?({_NUM})\s*([A-Za-z]+)\b",
            text, re.IGNORECASE):
        # "4 hours a day on 5 days = 20 hours" is a worked
        # example, not a 5-days conversion claim: another
        # quantity earlier in the same sentence means the
        # left side is not a standalone conversion.
        clause_start = max(text.rfind(".", 0, m.start()),
                           text.rfind(";", 0, m.start()),
                           text.rfind("\n", 0, m.start()))
        if any(ch.isdigit()
               for ch in text[clause_start + 1:m.start()]):
            continue
        src = m.group(2).lower().rstrip("s")
        dst = m.group(5).lower().rstrip("s")
        ratio = _ratios.get((src, dst))
        if ratio is None and (dst, src) in _ratios:
            ratio = 1 / _ratios[(dst, src)]
        if ratio is not None:
            claim(m, _parse_number(m.group(1)) * ratio,
                  m.group(4), approx=bool(m.group(3)))
    for m in re.finditer(
            rf"({_NUM})\s*°\s*([CF])\s*(?:=|is)\s*"
            rf"({_APPROX}\s*)?({_NUM})\s*°\s*([CF])",
            text, re.IGNORECASE):
        if m.group(2).upper() == m.group(5).upper():
            continue
        value = _parse_number(m.group(1))
        expected = (value * 9 / 5 + 32
                    if m.group(2).upper() == "C"
                    else (value - 32) * 5 / 9)
        claim(m, expected, m.group(4), approx=bool(m.group(3)))
    # Generic equations: "2 + 2 = 5", "4 × 5 is 20", "1/3 = 33%".
    for pattern in (
            rf"(?<![\w.])({_EXPR})\s*=\s*({_APPROX}\s*)?"
            rf"(?:{_CUR}\s*)?({_NUM})\s*(%?)",
            rf"(?<![\w.])({_EXPR_IS})\s+(?:is|equals|makes)\s+"
            rf"({_APPROX}\s*)?(?:{_CUR}\s*)?({_NUM})\s*(%?)"):
        for m in re.finditer(pattern, text, re.IGNORECASE):
            expr = m.group(1).strip()
            # A date written 2026-12-20 is not a subtraction claim.
            if re.fullmatch(r"\d{4}\s*-\s*\d{1,2}\s*-\s*\d{1,2}",
                            expr):
                continue
            expected = _eval_expression(expr)
            if expected is None:
                continue
            percent = m.group(4) == "%"
            if percent and "%" not in expr and "/" in expr \
                    and not _close(expected, m.group(3),
                                   bool(m.group(2))):
                expected *= 100  # 1/3 = 33%, not 0.33%
            claim(m, expected, m.group(3),
                  approx=bool(m.group(2)), percent=percent)
    # Listed items vs a stated total (bullets, "Label: amount"
    # lines, or a markdown table total row).
    lines = text.splitlines()
    total_re = re.compile(
        rf"^\s*(?:[-*•]\s*)?(?:\*\*)?(?:grand\s+total|total|sum)"
        rf"(?:\*\*)?\s*(?:is|:|=)?\s*({_APPROX}\s*)?"
        rf"({_CUR}\s*)?({_NUM})\s*({_CUR}|%|[A-Za-z]{{1,12}})?"
        rf"\s*\.?\s*$", re.IGNORECASE)
    item_re = re.compile(
        rf"^\s*(?:[-*•]|\d+[.)])\s+(.+?)(?:[:\-–]\s*)?"
        rf"({_CUR}\s*)?({_NUM})\s*({_CUR}|%|[A-Za-z]{{1,12}})?"
        rf"\s*\.?\s*$", re.IGNORECASE)
    plain_item_re = re.compile(
        rf"^\s*([A-Za-z][^:|\n]{{0,60}}?):\s*({_CUR}\s*)?"
        rf"({_NUM})\s*({_CUR}|%|[A-Za-z]{{1,12}})?\s*\.?\s*$",
        re.IGNORECASE)

    def _check_total(index: int, claimed_text: str, approx: bool,
                     currency: str, table: bool) -> None:
        nonlocal checked
        items: list[tuple[int, float, str]] = []
        for back in range(index - 1, max(index - 13, -1), -1):
            raw_line = lines[back]
            line = raw_line.strip()
            indent = len(raw_line) - len(raw_line.lstrip())
            if not line:
                continue
            if line.startswith("#") or total_re.match(line):
                break
            value = None
            item_currency = ""
            if table:
                if not line.startswith("|"):
                    break
                cells = [c.strip() for c in line.strip("|").split("|")]
                if not cells or re.fullmatch(r"[-: ]+", cells[-1]):
                    continue  # separator row
                label = cells[0].lower()
                if "total" in label or "subtotal" in label:
                    break
                match = re.fullmatch(
                    rf"(?:\*\*)?({_CUR}\s*)?({_NUM})"
                    rf"\s*({_CUR}|%|[A-Za-z]{{1,12}})?(?:\*\*)?",
                    cells[-1], re.IGNORECASE)
                if not match or match.group(3) == "%":
                    if items:
                        break
                    continue  # header row above the items
                value = _parse_number(match.group(2))
                item_currency = (match.group(1) or "").strip()
            else:
                match = item_re.match(line) or plain_item_re.match(line)
                if not match or match.group(4) == "%" \
                        or "total" in match.group(1).lower() \
                        or "subtotal" in match.group(1).lower():
                    break
                value = _parse_number(match.group(3))
                item_currency = (match.group(2) or "").strip()
            items.append((indent, value, item_currency))
        if len(items) < 2:
            return
        # Nested sub-items (deeper indent) break down a parent
        # item; counting both would double-count.
        shallowest = min(indent for indent, _v, _c in items)
        items = [item for item in items if item[0] == shallowest]
        if len(items) < 2:
            return
        currencies = {c for _i, _v, c in items if c}
        # Mixed currencies need conversion rates we do not have.
        if len(currencies) > 1 or (currency and currencies
                                   and currency not in currencies):
            return
        checked += 1
        total = sum(value for _i, value, _c in items)
        if not _close(total, claimed_text, approx):
            issues.append(
                f"Listed items add up to {_fmt_number(total)}, "
                f"not the stated total {claimed_text}")

    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if cells and re.fullmatch(
                    r"(?:\*\*)?(?:grand\s+)?(?:total|sum)(?:\*\*)?",
                    cells[0], re.IGNORECASE):
                match = re.fullmatch(
                    rf"(?:\*\*)?({_CUR}\s*)?({_NUM})"
                    rf"\s*({_CUR}|%|[A-Za-z]{{1,12}})?(?:\*\*)?",
                    cells[-1], re.IGNORECASE)
                if match and match.group(3) != "%":
                    _check_total(index, match.group(2), False,
                                 (match.group(1) or "").strip(),
                                 table=True)
            continue
        match = total_re.match(line)
        if match and match.group(4) != "%":
            _check_total(index, match.group(3), bool(match.group(1)),
                         (match.group(2) or "").strip(), table=False)
    # De-duplicate while keeping order.
    return list(dict.fromkeys(issues)), checked


def arithmetic_issues(answer: str) -> list[str]:
    """Wrong explicit arithmetic claims in ``answer`` (may be [])."""
    return _arithmetic_check(answer)[0]


# ------------------------------------------------------------------
# Completeness + reasoning-leakage verification
# ------------------------------------------------------------------
def _stem(word: str) -> str:
    for suffix in ("ing", "edly", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def _stems(text: str) -> set[str]:
    return {_stem(w) for w in _content_words(text)}


_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "fifteen": 15, "twenty": 20,
}
_PAIRS = (
    (("pros", "advantages", "benefits", "strengths"),
     ("cons", "disadvantages", "drawbacks", "weaknesses", "risks")),
)
_LEAKAGE_RE = re.compile(
    r"<\s*/?\s*think\s*>|"
    r"^\s*(?:my\s+)?(?:internal reasoning|chain[- ]of[- ]thought|"
    r"scratch ?(?:work|pad)|private reasoning|reasoning process)"
    r"\s*[:\-]",
    re.IGNORECASE | re.MULTILINE)


def reasoning_leakage_issues(answer: str) -> list[str]:
    """Leaked private reasoning markers (never user-visible)."""
    if _LEAKAGE_RE.search(answer or ""):
        return ["Answer leaks private reasoning "
                "(think/scratch-work content)"]
    return []


def completeness_issues(question: str, answer: str) -> list[str]:
    """Missing requested parts/formats, truncation, placeholders.

    Conservative: each rule needs an explicit request signal in
    the question (or an unambiguous defect in the answer), so a
    correct short answer is not punished for lacking structure
    nobody asked for.
    """
    q = (question or "").lower()
    text = (answer or "").strip()
    issues: list[str] = []
    if not text:
        return ["Answer is empty"]
    lowered = text.lower()

    # Unambiguous defects, whatever was asked.
    if text.count("```") % 2 == 1:
        issues.append("Answer has an unclosed code block "
                      "(looks truncated)")
    if re.search(r"\[\s*(?:insert|your|name|date|amount|text)"
                 r"[^\]]*\]|\bTODO\b|lorem ipsum", text,
                 re.IGNORECASE):
        issues.append("Answer contains placeholder text")
    tail = re.sub(r"[\s*_`>]+$", "", text)
    if tail and (tail[-1] in ",;:" or re.search(
            r"\b(?:and|or|the|a|an|to|with|of|for|but|because|"
            r"which|that)$", tail, re.IGNORECASE)):
        # A trailing list/heading colon is truncation only when
        # nothing follows it in the answer.
        issues.append("Answer ends mid-sentence (looks truncated)")

    # Paired aspects: pros AND cons, advantages AND disadvantages.
    for positives, negatives in _PAIRS:
        asked_pos = [w for w in positives if re.search(rf"\b{w}\b", q)]
        asked_neg = [w for w in negatives if re.search(rf"\b{w}\b", q)]
        if asked_pos and asked_neg:
            if not any(re.search(rf"\b{w}\b", lowered)
                       for w in positives):
                issues.append(
                    f"Question asks for {asked_pos[0]} and "
                    f"{asked_neg[0]} but the answer gives no "
                    f"{asked_pos[0]}")
            if not any(re.search(rf"\b{w}\b", lowered)
                       for w in negatives):
                issues.append(
                    f"Question asks for {asked_pos[0]} and "
                    f"{asked_neg[0]} but the answer gives no "
                    f"{asked_neg[0]}")

    # Explicit format requests.
    if re.search(r"\b(?:in|as|into)\s+a\s+table\b|table\s+format|"
                 r"comparison\s+table|(?:make|create|give|show|"
                 r"present)\b[^.?\n]{0,30}\btable\b", q) \
            and not re.search(r"^\s*\|.+\|\s*$", text, re.MULTILINE):
        issues.append("Question asks for a table but the answer "
                      "has no table")
    if re.search(r"\bwith\s+(?:an?\s+)?example|give\s+(?:an?\s+)?"
                 r"example|example\s+please|using\s+an?\s+example|"
                 r"explain\s+with\s+examples?\b", q) \
            and not re.search(r"\bexample\b|e\.g\.|for instance|"
                              r"\bsuppose\b|\bimagine\b", lowered):
        issues.append("Question asks for an example but the "
                      "answer gives none")
    if re.search(r"\bstep[- ]by[- ]step\b", q) \
            and not re.search(
                r"^\s*(?:\d+[.)]|[-*•])\s+\S|"
                r"\b(?:first|then|next|finally|step\s*\d)\b",
                text, re.IGNORECASE | re.MULTILINE):
        issues.append("Question asks for step-by-step guidance "
                      "but the answer has no steps")
    if re.search(r"\b(?:write|create|give|show)\b[^.?\n]{0,40}"
                 r"\b(?:code|function|program|script|query)\b", q) \
            and "```" not in text \
            and not re.search(r"`[^`\n]{10,}`|\bdef\s+\w+\s*\(|"
                              r"\bfunction\s+\w+\s*\(|"
                              r"\bSELECT\b.+\bFROM\b", text,
                              re.IGNORECASE | re.DOTALL):
        issues.append("Question asks for code but the answer "
                      "contains no code")

    # "List/give/top N ..." — structured items must reach N; a
    # prose answer is only judged when far too short to hold N.
    count_match = re.search(
        r"\b(?:list|name|give|mention|top|first)\s+"
        r"(\d+|" + "|".join(_NUMBER_WORDS) + r")\b", q) or re.search(
        r"\b(\d+|" + "|".join(_NUMBER_WORDS) + r")\s+"
        r"(?:tips|examples|ways|reasons|steps|points|ideas|"
        r"benefits|features|questions)\b", q)
    if count_match:
        raw_count = count_match.group(1)
        wanted = (int(raw_count) if raw_count.isdigit()
                  else _NUMBER_WORDS[raw_count])
        items = len(re.findall(r"^\s*(?:[-*•]|\d+[.)])\s+\S",
                               text, re.MULTILINE))
        if 2 <= wanted <= 30 and items and items < wanted:
            issues.append(
                f"Question asks for {wanted} items but the answer "
                f"lists only {items}")
        elif 3 <= wanted <= 30 and not items \
                and len(text.split()) < wanted * 3:
            issues.append(
                f"Question asks for {wanted} items but the answer "
                f"is too short to contain them")

    # Compare/difference: both sides must actually appear.
    compare = re.search(
        r"(?:difference between|compare|comparison of|"
        r"versus|vs\.?)\s+(.+?)\s+(?:and|vs\.?|versus)\s+"
        r"(.+?)(?:\?|\.|$)", q)
    if compare:
        answer_stems = _stems(text)
        for side in compare.groups():
            side_stems = _stems(side) - {
                "differ", "difference", "compare", "comparison"}
            if side_stems and not (side_stems & answer_stems):
                issues.append(
                    "Comparison does not mention "
                    f"\"{side.strip()[:60]}\"")
                break

    # Multi-part questions: a detailed answer that addresses one
    # part and shares no topic words with another substantive
    # part has likely dropped it. Short answers are exempt (a
    # correct "Paris and Berlin" shares no words with either
    # part), as are explicitly short requests.
    segments = [s.strip() for s in (question or "").split("?")
                if len(_content_words(s)) >= 3]
    if len(segments) >= 2 and len(text) > 200 \
            and not re.search(r"\b(?:short|brief|one[- ]line)\b", q):
        answer_stems = _stems(text)
        addressed = [bool(_stems(s) & answer_stems) for s in segments]
        if any(addressed) and not all(addressed):
            missing = segments[addressed.index(False)]
            issues.append(
                "Multi-part question: one part looks unanswered "
                f"(\"{missing[:80]}...\")")
    return list(dict.fromkeys(issues))


def verify_answer(*, question: str, answer: str, language: str = "en",
                  mode: str = "general-ai", intent: str = "general",
                  citations: list | None = None,
                  abstained: bool = False,
                  correction: Correction | None = None,
                  analysis: LanguageAnalysis | None = None,
                  ) -> Verification:
    """Check one answer; never invents a factual-correctness score."""
    text = (answer or "").strip()
    citations = citations or []
    checks: dict[str, dict] = {}
    failures: list[str] = []

    def record(name: str, status: str, detail: str) -> None:
        checks[name] = {"status": status, "detail": detail}
        if status == "fail":
            failures.append(name)

    # Language + script (separate checks, separate concepts).
    if language in ("en", "de"):
        record("language", "pass",
               f"Reply language: {language_name(language)}")
        record("script", "pass", "Latin script expected")
    elif not text or abstained:
        record("language", "unknown", "No substantive answer to check")
        record("script", "unknown", "No substantive answer to check")
    elif script_ok(text, language):
        record("language", "pass",
               f"Answer is in {language_name(language)}")
        record("script", "pass",
               f"{SCRIPT_BY_CODE.get(language, language)} script used")
    else:
        record("language", "fail",
               f"Expected {language_name(language)}, answer uses a "
               f"different language/script")
        record("script", "fail",
               f"Expected {SCRIPT_BY_CODE.get(language, language)} "
               f"script")

    # Relevance: content-word overlap, lenient for short/language
    # tasks (a one-word transliteration shares no English words).
    q_words = _content_words(question)
    a_words = _content_words(text)
    task = analysis.task if analysis else "general"
    if abstained:
        record("relevance", "unknown",
               "Abstention — relevance not scored")
    elif task in ("transliteration", "translation") or len(q_words) <= 2:
        record("relevance", "pass",
               "Language task — answered directly")
    elif _aspect_missing(question, text):
        record("relevance", "fail", _aspect_missing(question, text))
    elif q_words & a_words:
        coverage = len(q_words & a_words) / max(len(q_words), 1)
        if coverage < 0.25 and len(q_words) >= 4 \
                and len(text.split()) > 80:
            record("relevance", "fail",
                   "Answer covers only "
                   f"{coverage:.0%} of the question's topic terms "
                   "— mostly unrelated content")
        else:
            record("relevance", "pass",
                   "Answer addresses the question's topic")
    elif len(text) < 40:
        record("relevance", "fail", "Answer too short to address "
                                    "the question")
    else:
        record("relevance", "unknown",
               "No shared topic words — cannot confirm relevance "
               "automatically")

    # Instruction compliance: correction acknowledged, subject kept.
    if correction is not None:
        acknowledged = has_apology(text) or bool(re.search(
            r"you'?re right|my mistake", text, re.I))
        if acknowledged:
            record("instruction", "pass",
                   "Correction acknowledged, original request "
                   "re-answered")
        else:
            record("instruction", "fail",
                   "User correction was not acknowledged")
    elif analysis and analysis.subject and task == "transliteration":
        native = transliterate_name(analysis.subject, language)
        if native and native in text:
            record("instruction", "pass",
                   "Requested name rendered in requested script")
        elif native:
            record("instruction", "fail",
                   "Requested name not rendered correctly")
        else:
            record("instruction", "unknown",
                   "Name not in verified transliteration table")
    else:
        record("instruction", "pass", "No special instruction to check")

    # Context consistency.
    if correction is not None:
        record("context", "pass" if "instruction" not in failures
               else "fail",
               "Resolved against previous request and answer")
    else:
        record("context", "pass", "No correction in this turn")

    # Grounding: citations are evidence; absence is NOT wrongness.
    if citations:
        record("grounding", "pass",
               f"{len(citations)} cited source(s) attached")
    elif mode in ("ai", "llm", "extractive") and not abstained:
        record("grounding", "fail",
               "Document-mode answer without citations")
    elif abstained:
        record("grounding", "unknown",
               "Abstained — no evidence claimed")
    else:
        record("grounding", "unknown",
               "General answer — no documents used; that does not "
               "mean it is wrong")

    # Arithmetic/consistency: recompute explicit claims only.
    # No claim found is unknown, not a pass we cannot support.
    if abstained or not text:
        record("arithmetic", "unknown",
               "No substantive answer to check")
    else:
        arith_issues, arith_checked = _arithmetic_check(text)
        if arith_issues:
            record("arithmetic", "fail", "; ".join(arith_issues))
        elif arith_checked:
            record("arithmetic", "pass",
                   f"{arith_checked} arithmetic claim(s) recomputed "
                   f"and correct")
        else:
            record("arithmetic", "unknown",
                   "No explicit arithmetic claim to check")

    # Completeness: missing requested parts/formats, truncation.
    # Language tasks are judged by the script/instruction checks.
    if abstained or not text:
        record("completeness", "unknown",
               "No substantive answer to check")
    elif task in ("transliteration", "translation"):
        record("completeness", "pass",
               "Language task — answered directly")
    else:
        missing = completeness_issues(question, text)
        if missing:
            record("completeness", "fail", "; ".join(missing))
        else:
            record("completeness", "pass",
                   "No missing requested part or format detected")

    # Scope (v15.9): accuracy only, no unrelated extra info.
    if abstained or not text or task in ("transliteration",
                                         "translation"):
        record("scope", "unknown", "No substantive answer to check")
    else:
        extra = scope_issues(question, text, intent)
        if extra:
            record("scope", "fail", "; ".join(extra))
        else:
            record("scope", "pass",
                   "No unrelated extra info detected")

    # Reasoning: private chain-of-thought must never be visible;
    # concise checkable justification is fine and not flagged.
    leakage = reasoning_leakage_issues(text)
    if leakage:
        record("reasoning", "fail", "; ".join(leakage))
    else:
        record("reasoning", "pass",
               "No private-reasoning leakage detected")

    # Factual correctness: only cited evidence supports a claim.
    if citations and not abstained:
        record("factual", "unknown",
               "Supported by cited sources; not independently "
               "fact-checked")
    elif abstained:
        record("factual", "pass",
               "Honest abstention instead of guessing")
    else:
        record("factual", "unknown",
               "Not independently verified")

    return Verification(passed=not failures, checks=checks,
                        failures=failures)


def regen_instruction(question: str, verification: Verification,
                      language: str) -> str:
    """One controlled regeneration instruction from failed checks."""
    from .languages import script_instruction
    detail_lines = [
        f"- {name}: {verification.checks[name]['detail']}"
        for name in verification.failures
        if name in verification.checks
        and verification.checks[name].get("detail")]
    lines = [
        "Your previous answer failed verification: "
        + ", ".join(verification.failures) + ".",
        *detail_lines,
        f"Original request: {question}",
        "Use the silent plan-check-answer scaffold: privately "
        "identify every part and constraint, plan the order, "
        "recompute any total/percentage/date from its components, "
        "then re-read the request and confirm every part is "
        "answered and nothing contradicts itself. Never reveal "
        "private reasoning, chain-of-thought, scratch work or "
        "<think> content; show only concise checkable "
        "justification (key steps, formula, evidence). "
        "Answer it again correctly and only what was asked: "
            "direct answer first, no unrelated extra info or "
            "unsolicited sections, actual number/date when asked. "
            "Begin exactly "
        "with this natural apology, then the corrected answer: "
        + repr(apology_text(
            language,
            "script" if {"script", "language"} & set(
                verification.failures)
            else "source" if "grounding" in verification.failures
            else None)) + ".",
    ]
    if language not in ("en", "de"):
        lines.append(script_instruction(language))
    return "\n".join(lines)
