"""Text normalisation, tokenisation and bilingual query expansion.

Everything here is standard-library only. German text is folded to an
ASCII form (ä -> ae, ö -> oe, ü -> ue, ß -> ss) so that a query typed
without umlauts still matches documents that contain them, and vice versa.
"""

from __future__ import annotations

import re
import unicodedata

_UMLAUT_MAP = str.maketrans(
    {"ä": "ae", "ö": "oe", "ü": "ue", "Ä": "ae", "Ö": "oe", "Ü": "ue", "ß": "ss"}
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[./-][a-z0-9]+)*")

STOPWORDS = frozenset(
    """
    a an the and or of to in on for with is are was were be been being
    i you he she it we they me my your our their this that these those
    what which who whom when where why how can could should would do does did
    have has had will shall may might must as at by from into about over under
    der die das den dem des ein eine einen einem einer und oder ist sind war
    ich du er sie es wir ihr mein meine dein ihre unser euer
    was wer wen wem wo wann warum wie kann koennen soll sollte
    mit von zu zur zum in im am an auf fuer ueber unter bei nach vor
    sich auch noch nur schon sehr mehr als ob wenn dann da so
    viele vielen welche welcher welchem darf duerfen pro wofuer
    """.split()
)

# Each group lists equivalent terms across English and German. Query
# expansion adds the other members of a group so a German question can
# retrieve an English document and the other way round.
SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("werkstudent", "working student", "studentische hilfskraft"),
    ("gehalt", "salary", "pay", "lohn", "verguetung", "hourly rate", "stundenlohn"),
    ("bewerbung", "application", "apply", "applying", "bewerben"),
    ("lebenslauf", "cv", "resume"),
    ("praktikum", "internship", "intern"),
    ("steuer", "tax", "taxes", "steueridentifikationsnummer", "tax id"),
    ("krankenversicherung", "health insurance", "insurance"),
    ("anmeldung", "registration", "register", "buergeramt", "meldebescheinigung"),
    ("wohnung", "apartment", "flat", "housing"),
    ("universitaet", "university", "hochschule"),
    ("studium", "studies", "degree", "studying"),
    ("semesterferien", "semester break", "semester breaks", "lecture free"),
    ("vorlesungszeit", "lecture period", "semester", "term time"),
    ("stunden", "hours", "hour"),
    ("woche", "week", "weekly"),
    ("vorstellungsgespraech", "interview", "interviews"),
    ("anschreiben", "cover letter"),
    ("zeugnis", "certificate", "transcript"),
    ("immatrikulation", "enrolment", "enrollment", "enrolled", "immatrikulationsbescheinigung"),
    ("arbeitgeber", "employer"),
    ("vertrag", "contract"),
    ("kuendigung", "notice period", "termination"),
    ("quiz", "mock exam", "probepruefung", "exam", "pruefung"),
    ("videochat", "video chat", "video call"),
    ("termin", "appointment"),
    ("krankenhaus", "hospital"),
    ("daten", "data"),
    ("bewerbungsgespraech", "job interview"),
    ("sprachen", "languages", "language", "sprache"),
    ("laender", "laendern", "countries", "country", "land"),
    ("laeuft", "runs", "running", "available"),
    ("arbeiten", "work", "working", "job"),
    ("fragen", "questions", "question", "ask"),
    ("bescheinigung", "certificate", "certificates", "proof"),
    ("braucht", "need", "needs", "required", "requirement"),
    ("optimiere", "optimise", "optimize", "improve"),
    ("bedeutet", "mean", "means", "meaning", "translation", "uebersetzung"),
    ("englisch", "english"),
    ("deutsch", "german"),
    ("database", "datenbank", "data", "daten"),
    ("authentication", "auth", "login", "authentifizierung"),
    ("service", "services", "dienst"),
    ("technische", "technical", "technischen"),
    ("gruppenanrufe", "group calls", "group call", "gruppenanruf"),
)


def normalize(text: str) -> str:
    """Lower-case, fold umlauts/accents, and collapse whitespace."""
    text = text.translate(_UMLAUT_MAP).lower()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    """Split text into normalised tokens.

    Tokens keep inner ``.``, ``/`` or ``-`` so identifiers such as
    ``roledost.app`` or ``20h/week`` survive as single tokens, and the
    split parts are added as extra tokens for recall.
    """
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(normalize(text)):
        token = match.group(0).strip("./-")
        if not token:
            continue
        parts = re.split(r"[./-]", token)
        candidates = [token, *parts] if len(parts) > 1 else [token]
        for candidate in candidates:
            if remove_stopwords and candidate in STOPWORDS:
                continue
            if len(candidate) == 1 and not candidate.isdigit():
                continue
            tokens.append(candidate)
    return tokens


def edit_distance(a: str, b: str) -> int:
    """Damerau-Levenshtein (optimal string alignment) distance.

    Counts insertions, deletions, substitutions and one adjacent
    transposition, so common typos such as ``lebensluaf`` ->
    ``lebenslauf`` and ``werkstudnet`` -> ``werkstudent`` are distance 1.
    """
    la, lb = len(a), len(b)
    if abs(la - lb) > 2:
        # Callers only care about small distances; avoid wasted work.
        return abs(la - lb)
    rows = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        rows[i][0] = i
    for j in range(lb + 1):
        rows[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            rows[i][j] = min(
                rows[i - 1][j] + 1,          # deletion
                rows[i][j - 1] + 1,          # insertion
                rows[i - 1][j - 1] + cost,   # substitution / match
            )
            if (
                i > 1 and j > 1
                and a[i - 1] == b[j - 2]
                and a[i - 2] == b[j - 1]
            ):
                rows[i][j] = min(rows[i][j], rows[i - 2][j - 2] + 1)
    return rows[la][lb]


def is_fuzzy_match(token: str, candidate: str) -> bool:
    """True when ``token`` is a plausible typo/prefix of ``candidate``.

    Only applied to tokens of length >= 5 so short words (``tax``,
    ``cv``) never match unrelated terms. A token also matches when one
    form is a prefix of the other (``anmeld`` / ``anmeldung``).
    """
    if token == candidate:
        return True
    if min(len(token), len(candidate)) < 5:
        return False
    if candidate.startswith(token) or token.startswith(candidate):
        return True
    return edit_distance(token, candidate) <= 1


def fuzzy_corrections(token: str, vocabulary) -> list[str]:
    """Vocabulary terms that ``token`` is likely a typo of (best first)."""
    if len(token) < 5 or token in vocabulary:
        return []
    matches = [term for term in vocabulary if is_fuzzy_match(token, term)]
    matches.sort(key=lambda term: (edit_distance(token, term), abs(len(term) - len(token)), term))
    return matches


def _group_index() -> dict[str, tuple[str, ...]]:
    index: dict[str, tuple[str, ...]] = {}
    for group in SYNONYM_GROUPS:
        for term in group:
            index[normalize(term)] = group
    return index


_GROUP_INDEX = _group_index()


def expand_query(query: str) -> list[str]:
    """Return query tokens plus EN/DE synonym expansions (de-duplicated).

    Multi-word synonyms are matched against the normalised query first,
    then single tokens are expanded individually.
    """
    normalized = normalize(query)
    expanded: list[str] = []
    seen: set[str] = set()

    def add(term: str) -> None:
        for token in tokenize(term):
            if token not in seen:
                seen.add(token)
                expanded.append(token)

    # Original tokens first, so they keep their natural weight/order.
    for token in tokenize(query):
        if token not in seen:
            seen.add(token)
            expanded.append(token)

    # Multi-word phrases present in the query.
    for term, group in _GROUP_INDEX.items():
        if " " in term and term in normalized:
            for synonym in group:
                add(synonym)

    # Single-token synonyms.
    for token in list(expanded):
        group = _GROUP_INDEX.get(token)
        if group:
            for synonym in group:
                add(synonym)
    return expanded
