"""Explicit user-instruction extraction (v15.6 prompt understanding).

The router decides *what kind* of message this is; this module
extracts *how the user asked for it* — format, length, count,
tone, audience and negations ("no table", "without examples") —
so the answer pipeline can obey the user's actual instruction
instead of a generic detailed-answer template.  Deterministic,
no model call.  Extracted instructions outrank style defaults:
"in one sentence" / "JSON only" / "code only" must win over the
detailed-by-default depth instruction.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
              "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
              "ek": 1, "do": 2, "teen": 3, "char": 4, "paanch": 5}


def _num(text: str) -> int | None:
    text = text.strip().lower()
    return int(text) if text.isdigit() else _NUM_WORDS.get(text)


@dataclass
class Instructions:
    format: str | None = None  # table|bullets|numbered|json|code_only|steps|pros_cons|paragraphs
    length: str | None = None  # short|detailed
    count: int | None = None   # N tips/points/items
    words: int | None = None
    sentences: int | None = None
    lines: int | None = None
    tone: str | None = None    # formal|friendly|simple
    audience: str | None = None  # child|beginner|expert
    only: bool = False         # "only JSON" / "code only"
    no_headings: bool = False
    no_table: bool = False
    no_examples: bool = False
    no_emoji: bool = False
    emoji: bool = False        # user asked for emojis
    raw: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {k: v for k, v in vars(self).items() if v not in (None, False, [])}

    @property
    def any(self) -> bool:
        return bool(self.to_dict())

    def prompt_block(self) -> str:
        """System-prompt block; empty when user gave no instruction."""
        if not self.any:
            return ""
        parts = []
        if self.format == "table":
            parts.append("present the main content as a markdown table")
        elif self.format == "bullets":
            parts.append("use bullet points")
        elif self.format == "numbered":
            parts.append("use a numbered list")
        elif self.format == "json":
            parts.append("output valid JSON")
        elif self.format == "code_only":
            parts.append("output only the code block, no explanation")
        elif self.format == "steps":
            parts.append("show numbered step-by-step working "
                         "(formula, substitution, calculation, check "
                         "for maths) before the final answer")
        elif self.format == "pros_cons":
            parts.append("give both pros and cons")
        elif self.format == "paragraphs":
            parts.append("write in plain paragraphs")
        if self.count:
            parts.append(f"give exactly {self.count} items/points")
        if self.words:
            parts.append(f"keep it to about {self.words} words")
        if self.sentences:
            parts.append(f"use exactly {self.sentences} sentence(s)")
        if self.lines:
            parts.append(f"use exactly {self.lines} line(s)")
        if self.length == "short":
            parts.append("be brief and direct, no extra sections")
        elif self.length == "detailed":
            parts.append("be detailed with explanation and examples")
        if self.tone:
            parts.append(f"use a {self.tone} tone")
        if self.audience == "child":
            parts.append("explain like to a 10-year-old, very simple words")
        elif self.audience == "beginner":
            parts.append("explain for a beginner")
        elif self.audience == "expert":
            parts.append("explain at expert level, technical detail welcome")
        if self.no_headings:
            parts.append("do not use headings")
        if self.no_table:
            parts.append("do not use a table")
        if self.no_examples:
            parts.append("do not give examples")
        if self.no_emoji:
            parts.append("do not use emojis")
        elif self.emoji:
            parts.append("use a few friendly emojis in the text")
        if self.only:
            parts.append("output ONLY what was asked, nothing before or after")
        return ("\n\nUser's explicit instructions for THIS reply "
                "(these outrank every style/length default above): "
                + "; ".join(parts) + ". Follow them exactly and "
                "check before sending.")


def extract_instructions(text: str) -> Instructions:
    raw = (text or "").strip()
    low = f" {raw.lower()} "
    ins = Instructions()

    # Negations first — they cancel positive format words.
    if re.search(r"\b(no|without|don't use|do not use|avoid)\s+"
                 r"(a\s+)?headings?\b", low):
        ins.no_headings = True
    if re.search(r"\b(no|without|don't use|do not use|avoid)\s+"
                 r"(a\s+)?tables?\b", low):
        ins.no_table = True
    if re.search(r"\b(no|without|don't give|do not give|avoid)\s+"
                 r"(any\s+)?examples?\b", low):
        ins.no_examples = True
    if re.search(r"\b(no|without)\s+emojis?\b", low):
        ins.no_emoji = True
    elif re.search(r"\b(use|add|with)\s+(some\s+|a few\s+)?emojis?\b", low):
        ins.emoji = True

    if re.search(r"\b(code only|only (the )?code|just (the )?code|"
                 r"no explanation)\b", low):
        ins.format, ins.only = "code_only", True
    elif re.search(r"\b(json only|only (a |an |the )?(in )?json|"
                   r"only json object|json object|json array|in json|"
                   r"as json|json format)\b", low):
        ins.format = "json"
        ins.only = bool(re.search(r"\bonly\b", low))
    elif re.search(r"\bpros and cons\b|\badvantages and disadvantages\b", low):
        ins.format = "pros_cons"
    elif re.search(r"\bstep by step\b|\bstep-by-step\b|"
                   r"\beach step\b|\bshow (the |your )?working\b", low):
        ins.format = "steps"
    elif not ins.no_table and re.search(
            r"\b(in a table|as a table|table format|tabular|"
            r"and a table|with a table)\b", low):
        ins.format = "table"
    elif re.search(r"\bbullet points?\b|\bbullets\b|"
                   r"one bullet|starting with '- '", low):
        ins.format = "bullets"
    elif re.search(r"\bnumbered list\b|\bnumbered points?\b", low):
        ins.format = "numbered"
    elif ins.no_table and "paragraph" in low:
        ins.format = "paragraphs"

    m = re.search(r"\b(\d+|one|two|three|four|five|six|seven|eight|"
                  r"nine|ten)\s+(tips|points|items|benefits|reasons|"
                  r"examples|ways|steps|lines|sentences|words)\b", low)
    if m:
        n, unit = _num(m.group(1)), m.group(2)
        if unit == "words":
            ins.words = n
        elif unit == "sentences":
            ins.sentences = n
        elif unit == "lines":
            ins.lines = n
        elif unit == "steps" and ins.format is None:
            ins.format = "steps"
        else:
            ins.count = n
    m = re.search(r"\bin (\d+) words\b|\b(\d+) words (only|or less|max)\b", low)
    if m:
        ins.words = int(m.group(1) or m.group(2))
    m = re.search(r"\b(?:at most|within|under|max(?:imum)? of?)\s+"
                  r"(\d+)\s+words\b", low)
    if m:
        ins.words = int(m.group(1))
    if re.search(r"\bone word only\b|\bonly one word\b|"
                 r"\bin one word\b", low):
        ins.words, ins.only = 1, True
    if ins.count is None:
        m = re.search(
            r"\bexactly\s+(\d+|one|two|three|four|five|six|seven|"
            r"eight|nine|ten)\s+([a-z]+)", low)
        if m and m.group(2) not in ("words", "sentences", "lines"):
            ins.count = _num(m.group(1))
    if re.search(r"\bnothing else\b|\bno other text\b|"
                 r"\banswer only\b|\bonly that\b|\bonly the name\b|"
                 r"\bdo not explain\b|\bno introduction\b", low):
        ins.only = True
    if re.search(r"\bone sentence\b|\bsingle sentence\b|\bone line\b|"
                 r"\bone-line\b", low):
        ins.sentences = ins.sentences or 1
    if re.search(r"\bonly\b", low) and (ins.format or ins.lines
                                        or ins.sentences or ins.words):
        ins.only = True

    if re.search(r"\b(short|brief|briefly|shorter|in short|tldr|"
                 r"just the answer|only the answer|kurz|knapp|"
                 r"short mein|short ga)\b", low) or ins.sentences == 1 \
            or (ins.words and ins.words <= 60) or (ins.lines and ins.lines <= 3):
        ins.length = "short"
    if re.search(r"\b(in detail|detailed|detail ga|explain fully|"
                 r"elaborate|long answer|more detail)\b", low):
        ins.length = "detailed"
    if re.search(r"\bformal(ly)?\b", low):
        ins.tone = "formal"
    elif re.search(r"\bfriendly\b|\bcasual\b|\bfun tone\b", low):
        ins.tone = "friendly"
    elif re.search(r"\bsimple words\b|\bsimply\b|\beasy words\b|"
                   r"\bplain words\b", low):
        ins.tone = "simple"
    if re.search(r"\blike i('m| am) (5|10|a kid|a child)\b|"
                 r"\bfor kids\b|\bfor children\b|\beli5\b", low):
        ins.audience = "child"
    elif re.search(r"\bfor beginners?\b|\bbeginner[- ]friendly\b", low):
        ins.audience = "beginner"
    elif re.search(r"\bexpert level\b|\btechnical detail\b", low):
        ins.audience = "expert"
    return ins
