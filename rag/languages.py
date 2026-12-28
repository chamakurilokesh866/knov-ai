"""WiseNtry v11 language system: English first, India's major
languages next, German last (worldwide, India-first audience).
Languages: English, India's major
languages (Hindi, Telugu, Tamil, Kannada, Malayalam, Marathi,
Bengali, Gujarati, Punjabi, Odia, Assamese, Urdu, Sanskrit).

Script-first detection (Unicode blocks), with keyword disambiguation
for shared scripts (Devanagari: Hindi/Marathi/Sanskrit; Bengali-
Assamese: Bengali/Assamese) and common Roman transliteration for
chat-style input ("ela unnaru", "kaise ho", "eppadi irukkinga").

Honest scope: detection + localised greeting/help/thanks/suggestion
templates + reply-language instruction to the AI engine + voice/TTS
locale codes.  Fluent answers in every language come from the
configured server AI model (or the fine-tuned WiseNtry-1B once its
Indian-language training mix lands — see
training/INDIAN_LANGUAGES.md); offline extractive answers stay in
the document's language and are labelled as such by the caller.
"""

from __future__ import annotations

import re

# code -> metadata.  Order is the UI picker order (v11): English,
# then Indian languages by speaker population (approx.), German
# last — the audience is worldwide and mainly Indian.
LANGUAGES: dict[str, dict] = {
    "en": {"name": "English", "native": "English", "tts": "en-US",
           "script": "Latin"},
    "hi": {"name": "Hindi", "native": "हिन्दी", "tts": "hi-IN",
           "script": "Devanagari"},
    "te": {"name": "Telugu", "native": "తెలుగు", "tts": "te-IN",
           "script": "Telugu"},
    "ta": {"name": "Tamil", "native": "தமிழ்", "tts": "ta-IN",
           "script": "Tamil"},
    "kn": {"name": "Kannada", "native": "ಕನ್ನಡ", "tts": "kn-IN",
           "script": "Kannada"},
    "ml": {"name": "Malayalam", "native": "മലയാളം", "tts": "ml-IN",
           "script": "Malayalam"},
    "mr": {"name": "Marathi", "native": "मराठी", "tts": "mr-IN",
           "script": "Devanagari"},
    "bn": {"name": "Bengali", "native": "বাংলা", "tts": "bn-IN",
           "script": "Bengali-Assamese"},
    "gu": {"name": "Gujarati", "native": "ગુજરાતી", "tts": "gu-IN",
           "script": "Gujarati"},
    "pa": {"name": "Punjabi", "native": "ਪੰਜਾਬੀ", "tts": "pa-IN",
           "script": "Gurmukhi"},
    "or": {"name": "Odia", "native": "ଓଡ଼ିଆ", "tts": "or-IN",
           "script": "Odia"},
    "as": {"name": "Assamese", "native": "অসমীয়া", "tts": "as-IN",
           "script": "Bengali-Assamese"},
    "ur": {"name": "Urdu", "native": "اردو", "tts": "ur-PK",
           "script": "Arabic (Nastaliq)"},
    "sa": {"name": "Sanskrit", "native": "संस्कृतम्", "tts": "sa-IN",
           "script": "Devanagari"},
    "de": {"name": "German", "native": "Deutsch", "tts": "de-DE",
           "script": "Latin"},
}

LANGUAGE_CODES = tuple(LANGUAGES)
INDIAN_LANGUAGE_CODES = tuple(
    c for c in LANGUAGES if c not in ("en", "de"))


def language_name(code: str) -> str:
    return LANGUAGES.get(code, LANGUAGES["en"])["name"]


def tts_locale(code: str) -> str:
    return LANGUAGES.get(code, LANGUAGES["en"])["tts"]


def public_languages() -> list[dict]:
    """Picker metadata for the UI (no backend internals)."""
    return [{"code": code, **meta} for code, meta in LANGUAGES.items()]


# ------------------------------------------------------------------
# Detection
# ------------------------------------------------------------------
_SCRIPT_RANGES = [
    ("pa", "਀-੿"), ("gu", "઀-૿"), ("or", "଀-୿"),
    ("ta", "஀-௿"), ("te", "ఀ-౿"), ("kn", "ಀ-೿"),
    ("ml", "ഀ-ൿ"),
]
_SCRIPT_RES = [(code, re.compile(f"[{rng}]"))
               for code, rng in _SCRIPT_RANGES]
_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_BENGALI = re.compile(r"[ঀ-৿]")
_ARABIC = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿ]")

# Shared-script disambiguation keywords (native script).
_MARATHI_WORDS = ("आहे", "नाही", "कसे", "काय", "मला", "तुम्ही",
                  "मराठी", "आणि", "होते")
_SANSKRIT_WORDS = ("संस्कृत", "भवति", "अस्ति", "कथम्",
                   "धन्यवादः", "श्लोक", "मन्त्र", "वेद", "योगः",
                   "अहम्", "त्वम्", "किम्")
_ASSAMESE_CHARS = "ৰৱ"
_ASSAMESE_WORDS = ("অসমীয়া", "কেনে", "আছে", "ধন্যবাদ", "নমস্কাৰ",
                   "মই", "আপুনি", "কি", "হয়")

# Roman transliteration (chat style) per language.  Distinctive
# words only; "namaste" alone is shared, so it is not decisive.
_TRANSLIT: dict[str, frozenset] = {
    "hi": frozenset({
        "kaise", "kaisa", "kaisi", "aap", "mera", "meri", "mujhe",
        "kya", "hai", "hain", "nahi", "nahin", "dhanyavaad",
        "shukriya", "batao", "bataiye", "kyun", "kyunki", "accha",
        "theek", "bahut", "chahiye", "karo", "karna", "hindi",
        "samajh", "aaya", "boliye", "kahan", "kab", "kaun"}),
    "te": frozenset({
        "nenu", "meeru", "ela", "undi", "unnaru", "cheppu",
        "cheppandi", "dhanyavadalu", "bagunnara", "emi", "enduku",
        "ekkada", "eppudu", "avunu", "kadu", "ledu", "chala",
        "konchem", "ippudu", "repu", "ninna", "ivvala", "naaku",
        "neeku", "maaku", "vaallu", "istunnaru", "chestunnaru",
        "vastunnaru", "telugu", "sare", "enti", "elaa"}),
    "ta": frozenset({
        "eppadi", "irukkinga", "irukkeenga", "nandri", "vanakkam",
        "enna", "eppo", "enga", "yaar", "sollunga", "puriyala",
        "tamil", "romba", "konjam", "naan", "neenga", "avan",
        "aval", "seyya", "venum", "illa", "aama", "epdi"}),
    "kn": frozenset({
        "hegiddira", "hege", "dhanyavadagalu", "namaskara", "enu",
        "yelli", "yaaru", "helu", "heli", "gottilla", "kannada",
        "tumba", "swalpa", "naanu", "neevu", "beku", "illa",
        "howdu", "yavaga", "yaake"}),
    "ml": frozenset({
        "sukhamano", "sughamano", "nandi", "namaskaram", "entha",
        "evide", "aara", "parayu", "ariyilla", "malayalam",
        "valare", "kurachu", "njan", "ningal", "venam", "illa",
        "athe", "eppol", "enthukondu"}),
    "mr": frozenset({
        "kasa", "kashi", "aahat", "dhanyavaad", "namaskar",
        "marathi", "mala", "tumhi", "kaay", "kuthe", "kevha",
        "sanga", "samjat", "nahi", "ahe", "khup", "thoda"}),
    "bn": frozenset({
        "kemon", "achen", "dhonnobad", "nomoskar", "bangla",
        "ami", "apni", "ki", "kothay", "kokhon", "bolun",
        "bujhte", "parchi", "na", "khub", "ektu", "keno"}),
    "gu": frozenset({
        "kem", "cho", "aabhar", "namaste", "gujarati", "hu",
        "tame", "shu", "kya", "kyare", "kaho", "samajatu",
        "nathi", "bau", "thodu", "kemcho", "majama"}),
    "pa": frozenset({
        "sat", "sri", "akaal", "dhannvaad", "punjabi", "main",
        "tusi", "ki", "kithe", "kado", "dasso", "samajh",
        "nahi", "bahut", "thoda", "kive", "haal"}),
    "or": frozenset({
        "kemiti", "achha", "dhanyabad", "namaskar", "odia",
        "mu", "apana", "kana", "kouthi", "kebe", "kuhantu",
        "bujhiparuni", "nahi", "bahut", "tike", "kahinki"}),
    "as": frozenset({
        "kenekua", "ase", "dhonyobad", "nomoskar", "axomiya",
        "assamese", "moi", "apuni", "ki", "kot", "ketia",
        "kouk", "buji", "powa", "nai", "bohut", "olop"}),
    "ur": frozenset({
        "kaise", "aap", "mera", "mujhe", "kya", "hai", "nahi",
        "shukriya", "bataiye", "kyun", "urdu", "samajh",
        "boliye", "kahan", "kab", "kaun", "theek", "bahut"}),
    "sa": frozenset({
        "samskritam", "sanskrit", "bhavati", "asti", "katham",
        "shloka", "mantra", "veda", "aham", "tvam", "kim"}),
}
_GERMAN_WORDS = frozenset({
    "und", "die", "der", "das", "ist", "ich", "nicht", "wie",
    "was", "warum", "wann", "wo", "wer", "kann", "mit", "für",
    "von", "zu", "den", "ein", "eine", "hallo", "danke", "bitte",
    "guten", "tschüss", "servus", "moin", "dir", "dich", "geht",
    "machst", "heute",
})


def detect_language(text: str) -> str:
    """Best language code for ``text`` (script first, then words)."""
    raw = text or ""
    if not raw.strip():
        return "en"
    for code, pattern in _SCRIPT_RES:
        if pattern.search(raw):
            return code
    if _DEVANAGARI.search(raw):
        if any(w in raw for w in _SANSKRIT_WORDS):
            return "sa"
        if any(w in raw for w in _MARATHI_WORDS):
            return "mr"
        return "hi"
    if _BENGALI.search(raw):
        if any(c in raw for c in _ASSAMESE_CHARS) or \
                any(w in raw for w in _ASSAMESE_WORDS):
            return "as"
        return "bn"
    if _ARABIC.search(raw):
        return "ur"
    words = re.findall(r"[a-zäöüß]+", raw.lower())
    if not words:
        return "en"
    if any(c in raw for c in "äöüßÄÖÜ") or \
            sum(w in _GERMAN_WORDS for w in words) >= 2 or \
            (len(words) <= 3 and any(
                w in ("hallo", "servus", "moin", "danke", "tschüss")
                for w in words)):
        return "de"
    word_set = words
    best_code, best_hits = None, 0
    # Hindi/Urdu transliteration overlaps heavily; Hindi wins ties
    # (Urdu script input is detected above).  Order matters only
    # for equal hit counts.
    for code in ("te", "ta", "kn", "ml", "mr", "bn", "gu", "pa",
                 "or", "as", "sa", "hi"):
        hits = sum(w in _TRANSLIT[code] for w in word_set)
        if hits > best_hits:
            best_code, best_hits = code, hits
    if best_code and (best_hits >= 2
                      or (best_hits == 1 and len(words) <= 4)):
        return best_code
    return "en"


# ------------------------------------------------------------------
# Explicit reply-language requests (v11)
# ------------------------------------------------------------------
# "answer in Telugu", "explain in simple English", "telugulo cheppu",
# "hindi mein batao", native names ("తెలుగులో చెప్పు").  An explicit
# mention in the prompt always wins over the picker and detection;
# a bare topic mention ("Hindi cinema", "movies in Hindi") does not.
_LANGUAGE_ALIASES: dict[str, tuple[str, ...]] = {
    "en": ("english", "angrezi", "inglish"),
    "hi": ("hindi", "हिन्दी", "हिंदी"),
    "te": ("telugu", "తెలుగు"),
    "ta": ("tamil", "tamizh", "தமிழ்"),
    "kn": ("kannada", "ಕನ್ನಡ"),
    "ml": ("malayalam", "മലയാളം"),
    "mr": ("marathi", "मराठी"),
    "bn": ("bengali", "bangla", "বাংলা"),
    "gu": ("gujarati", "ગુજરાતી"),
    "pa": ("punjabi", "panjabi", "ਪੰਜਾਬੀ"),
    "or": ("odia", "oriya", "ଓଡ଼ିଆ"),
    "as": ("assamese", "axomiya", "অসমীয়া"),
    "ur": ("urdu", "اردو"),
    "sa": ("sanskrit", "samskritam", "संस्कृत", "संस्कृतम्"),
    "de": ("german", "deutsch", "deutsche"),
}
# Fused transliterations: language + locative suffix in one word.
_FUSED_FORMS: dict[str, str] = {
    "telugulo": "te", "telugulone": "te", "teluguloo": "te",
    "hindimein": "hi", "hindime": "hi", "hindimain": "hi",
    "tamilil": "ta", "tamizhil": "ta",
    "kannadadalli": "kn", "kannadalli": "kn",
    "malayalathil": "ml", "marathit": "mr", "marathimadhe": "mr",
    "banglay": "bn", "banglate": "bn", "gujaratima": "gu",
    "punjabich": "pa", "punjabivich": "pa", "odi re": "or",
    "urdule": "ur", "urdumein": "ur",
}
_REQUEST_VERBS = (
    "answer|reply|respond|explain|tell|write|speak|say|translate|"
    "continue|describe|summarise|summarize|give|use|chat|talk|"
    "cheppu|cheppandi|batao|bataiye|samjhao|sollu|sollunga|"
    "helu|heli|parayu|bolo|boliye|sanga|kuhantu|kouk|dasso|kaho"
)
_ALIAS_TO_CODE: dict[str, str] = {}
for _code, _aliases in _LANGUAGE_ALIASES.items():
    for _alias in _aliases:
        _ALIAS_TO_CODE[_alias] = _code
_ALIAS_PATTERN = "|".join(
    re.escape(a) for a in sorted(_ALIAS_TO_CODE, key=len, reverse=True))


def mentioned_language(text: str) -> str | None:
    """Language explicitly requested in ``text``, else None.

    Covers "answer/explain/reply in Telugu/Hindi/...", "in simple
    English", native names and transliterated requests such as
    "telugulo cheppu" / "hindi mein batao".  When several requests
    appear ("not in Hindi, answer in Telugu") the last one wins.
    """
    raw = (text or "").strip()
    if not raw:
        return None
    lowered = raw.lower()
    found: list[tuple[int, str]] = []

    def note(pos: int, alias: str) -> None:
        code = _ALIAS_TO_CODE.get(alias.strip().lower())
        if code:
            found.append((pos, code))

    # Fused transliteration, optionally with a request verb nearby.
    for form, code in _FUSED_FORMS.items():
        for match in re.finditer(r"\b" + re.escape(form) + r"\b",
                                 lowered):
            found.append((match.start(), code))
    patterns = (
        # verb ... in/into/to (simple|easy|plain) <language>
        r"\b(?:" + _REQUEST_VERBS + r")\b[^.?!]{0,40}?"
        r"\b(?:in|into|to)\s+(?:simple\s+|easy\s+|plain\s+)?"
        r"(" + _ALIAS_PATTERN + r")\b",
        # speak/chat/talk (in) <language>; use <language>
        r"\b(?:speak|chat|talk|use)\s+(?:in\s+)?"
        r"(" + _ALIAS_PATTERN + r")\b",
        # <language> lo/mein/il/alli/... + request verb nearby
        r"\b(" + _ALIAS_PATTERN + r")\s+"
        r"(?:lo|lone|mein|mai|me|il|alli|yil|madhe|te|ma|vich|"
        r"re|t|లో|में|இல்|ದಲ್ಲಿ|യിൽ|मध्ये|তে|માં|ਵਿੱਚ|ରେ|ত|میں)\b"
        r"[^.?!]{0,30}?\b(?:" + _REQUEST_VERBS + r")\b",
        # request verb right after the language name
        r"\b(" + _ALIAS_PATTERN + r")\s+"
        r"(?:cheppu|cheppandi|batao|samjhao|sollu|sollunga|helu|"
        r"heli|parayu|bolo|please)\b",
        # "in <language>" at the end / before please|only|now
        r"\b(?:in|into)\s+(?:simple\s+|easy\s+|plain\s+)?"
        r"(" + _ALIAS_PATTERN + r")"
        r"(?:\s+(?:please|only|now|language))?\s*[.?!…]*\s*$",
        # "language: Telugu" / "reply language Telugu"
        r"\blanguage\s*[:=]?\s*(" + _ALIAS_PATTERN + r")\b",
        # native name + locative suffix (తెలుగులో, हिन्दी में, ...)
        r"(" + _ALIAS_PATTERN + r")"
        r"(?:లో|में|இல்|ದಲ್ಲಿ|യിൽ|मध्ये|তে|માં|ਵਿੱਚ|ରେ|ত|میں)",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, lowered):
            note(match.start(1), match.group(1))
    if not found:
        return None
    found.sort()
    return found[-1][1]


def resolve_reply_language(text: str, picker: str | None = None) -> str:
    """Reply language for one prompt (v11 auto-language).

    Explicit mention in the prompt wins; otherwise the picker when
    it is set to a language (not "auto"); otherwise script /
    transliteration detection of the prompt; English by default.
    """
    return resolve_reply_language_detail(text, picker)[0]


def resolve_reply_language_detail(
        text: str, picker: str | None = None) -> tuple[str, str | None]:
    """(code, script): explicit mention > picker > optional indic
    LID pre-router (romanized Indic only, fallback-safe, see
    rag.lid) > deterministic detection.  Script "Latn" means reply
    in romanized form of the language."""
    mentioned = mentioned_language(text)
    if mentioned:
        return mentioned, None
    if picker and picker != "auto" and picker in LANGUAGES:
        return picker, None
    from .lid import route_language
    result = route_language(text, detect_language)
    return result.code or "en", result.script


# ------------------------------------------------------------------
# Localised templates: greeting / thanks / help / suggestions
# ------------------------------------------------------------------
_TEMPLATES: dict[str, dict] = {
    "en": {
        "greeting": "Hi there! 😊 I'm WiseNtry-1B — how can I help you today?",
        "thanks": "You're welcome! Anything else you'd like to "
                  "know or make?",
        "help": "I can explain topics simply with sources, research "
                "current questions online, write and debug code, "
                "generate images, read a document if you share one, "
                "and chat — in English, Hindi, Telugu, Tamil, "
                "Kannada, Malayalam, Marathi, Bengali, Gujarati, "
                "Punjabi, Odia, Assamese, Urdu, Sanskrit and German. "
                "Just ask in your language, or say e.g. 'answer in "
                "Telugu'. Try a suggestion below.",
        "suggestions": [
            "How does UPI work in India?",
            "Why does the monsoon matter for India?",
            "Write a Python function to check prime numbers",
            "Generate an image of the Taj Mahal at sunrise"],
    },
    "de": {
        "greeting": "Hallo! 😊 Ich bin WiseNtry-1B — wie kann ich dir heute helfen?",
        "thanks": "Gern geschehen! Möchtest du noch etwas wissen "
                  "oder erstellen?",
        "help": "Ich erkläre Themen einfach mit Quellen, "
                "recherchiere aktuelle Fragen online, schreibe "
                "und debugge Code, generiere Bilder, lese ein "
                "Dokument, wenn du eins teilst, und chatte — auf "
                "Englisch, in indischen Sprachen und auf Deutsch.",
        "suggestions": [
            "Wie funktioniert UPI in Indien?",
            "Warum ist der Monsun für Indien wichtig?",
            "Schreib eine Python-Funktion für Primzahlen",
            "Generiere ein Bild vom Taj Mahal bei Sonnenaufgang"],
    },
    "hi": {
        "greeting": "नमस्ते! 😊 मैं WiseNtry-1B हूँ — आज मैं आपकी कैसे मदद करूँ?",
        "thanks": "आपका स्वागत है! और कुछ — कोई सवाल, आपका CV, "
                  "या कोई दस्तावेज़ देखें?",
        "help": "मैं स्रोतों के साथ जवाब दे सकता हूँ, CV/PDF पढ़ "
                "सकता हूँ, कोड लिख और ठीक कर सकता हूँ, शोध कर "
                "सकता हूँ, तस्वीरें बना सकता हूँ और बातचीत कर "
                "सकता हूँ — हिन्दी समेत कई भाषाओं में।",
        "suggestions": [
            "भारत में UPI कैसे काम करता है?",
            "मानसून भारत के लिए क्यों ज़रूरी है?",
            "Python में prime number का function लिखो",
            "सूर्योदय पर ताज महल की तस्वीर बनाओ"],
    },
    "te": {
        "greeting": "నమస్కారం! 😊 నేను WiseNtry-1B — ఈరోజు మీకు ఎలా సహాయం చేయగలను?",
        "thanks": "స్వాగతం! ఇంకేమైనా — ప్రశ్న, మీ CV, లేదా "
                  "పత్రం చూద్దామా?",
        "help": "నేను ఆధారాలతో సమాధానం ఇవ్వగలను, CV/PDF "
                "చదవగలను, కోడ్ రాయగలను, పరిశోధన చేయగలను, "
                "చిత్రాలు తయారు చేయగలను, మాట్లాడగలను — "
                "తెలుగుతో సహా అనేక భాషల్లో.",
        "suggestions": [
            "భారతదేశంలో UPI ఎలా పనిచేస్తుంది?",
            "రుతుపవనాలు భారతదేశానికి ఎందుకు ముఖ్యం?",
            "Python లో prime number function రాయండి",
            "సూర్యోదయం వేళ తాజ్ మహల్ చిత్రం తయారు చేయండి"],
    },
    "ta": {
        "greeting": "வணக்கம்! 😊 நான் WiseNtry-1B — இன்று உங்களுக்கு எப்படி உதவலாம்?",
        "thanks": "நன்றி! வேறு ஏதாவது — கேள்வி, உங்கள் CV, "
                  "அல்லது ஆவணம் பார்க்கலாமா?",
        "help": "நான் ஆதாரங்களுடன் பதில் அளிக்கலாம், CV/PDF "
                "படிக்கலாம், குறியீடு எழுதலாம், ஆராய்ச்சி "
                "செய்யலாம், படங்கள் உருவாக்கலாம், பேசலாம் — "
                "தமிழ் உட்பட பல மொழிகளில்.",
        "suggestions": [
            "இந்தியாவில் UPI எப்படி வேலை செய்கிறது?",
            "பருவமழை இந்தியாவுக்கு ஏன் முக்கியம்?",
            "Python இல் prime number function எழுதுங்கள்",
            "சூரிய உதயத்தில் தாஜ் மஹால் படம் உருவாக்குங்கள்"],
    },
    "kn": {
        "greeting": "ನಮಸ್ಕಾರ! 😊 ನಾನು WiseNtry-1B — ಇಂದು ನಿಮಗೆ ಹೇಗೆ ಸಹಾಯ ಮಾಡಲಿ?",
        "thanks": "ಸ್ವಾಗತ! ಇನ್ನೇನಾದರೂ — ಪ್ರಶ್ನೆ, ನಿಮ್ಮ CV, "
                  "ಅಥವಾ ದಾಖಲೆ ನೋಡೋಣವೇ?",
        "help": "ನಾನು ಆಧಾರಗಳೊಂದಿಗೆ ಉತ್ತರಿಸಬಹುದು, CV/PDF "
                "ಓದಬಹುದು, ಕೋಡ್ ಬರೆಯಬಹುದು, ಸಂಶೋಧನೆ ಮಾಡಬಹುದು, "
                "ಚಿತ್ರಗಳನ್ನು ರಚಿಸಬಹುದು, ಮಾತನಾಡಬಹುದು — "
                "ಕನ್ನಡ ಸೇರಿದಂತೆ ಹಲವು ಭಾಷೆಗಳಲ್ಲಿ.",
        "suggestions": [
            "ಭಾರತದಲ್ಲಿ UPI ಹೇಗೆ ಕೆಲಸ ಮಾಡುತ್ತದೆ?",
            "ಮಾನ್ಸೂನ್ ಭಾರತಕ್ಕೆ ಏಕೆ ಮುಖ್ಯ?",
            "Python ನಲ್ಲಿ prime number function ಬರೆಯಿರಿ",
            "ಸೂರ್ಯೋದಯದಲ್ಲಿ ತಾಜ್ ಮಹಲ್ ಚಿತ್ರ ರಚಿಸಿ"],
    },
    "ml": {
        "greeting": "നമസ്കാരം! 😊 ഞാൻ WiseNtry-1B — ഇന്ന് നിങ്ങളെ എങ്ങനെ സഹായിക്കാം?",
        "thanks": "സ്വാഗതം! വേറെ എന്തെങ്കിലും — ചോദ്യം, "
                  "നിങ്ങളുടെ CV, അല്ലെങ്കിൽ രേഖ നോക്കാമോ?",
        "help": "എനിക്ക് തെളിവുകളോടെ ഉത്തരം നൽകാം, CV/PDF "
                "വായിക്കാം, കോഡ് എഴുതാം, ഗവേഷണം ചെയ്യാം, "
                "ചിത്രങ്ങൾ ഉണ്ടാക്കാം, സംസാരിക്കാം — "
                "മലയാളം ഉൾപ്പെടെ പല ഭാഷകളിൽ.",
        "suggestions": [
            "ഇന്ത്യയിൽ UPI എങ്ങനെ പ്രവർത്തിക്കുന്നു?",
            "മൺസൂൺ ഇന്ത്യയ്ക്ക് എന്തുകൊണ്ട് പ്രധാനമാണ്?",
            "Python ൽ prime number function എഴുതൂ",
            "സൂര്യോദയത്തിൽ താജ് മഹൽ ചിത്രം ഉണ്ടാക്കൂ"],
    },
    "mr": {
        "greeting": "नमस्कार! 😊 मी WiseNtry आहे — आज मी तुम्हाला कशी मदत करू?",
        "thanks": "स्वागत आहे! आणखी काही — प्रश्न, तुमचा CV, "
                  "किंवा कागदपत्र पाहूया का?",
        "help": "मी पुराव्यांसह उत्तरे देऊ शकतो, CV/PDF वाचू "
                "शकतो, कोड लिहू शकतो, संशोधन करू शकतो, "
                "चित्रे बनवू शकतो आणि बोलू शकतो — मराठीसह "
                "अनेक भाषांमध्ये.",
        "suggestions": [
            "भारतात UPI कसे काम करते?",
            "मान्सून भारतासाठी का महत्त्वाचा आहे?",
            "Python मध्ये prime number function लिहा",
            "सूर्योदयाला ताज महालचे चित्र बनवा"],
    },
    "bn": {
        "greeting": "নমস্কার! 😊 আমি WiseNtry-1B — আজ আপনাকে কীভাবে সাহায্য করতে পারি?",
        "thanks": "স্বাগতম! আর কিছু — প্রশ্ন, আপনার CV, বা "
                  "নথি দেখব?",
        "help": "আমি প্রমাণসহ উত্তর দিতে পারি, CV/PDF পড়তে "
                "পারি, কোড লিখতে পারি, গবেষণা করতে পারি, "
                "ছবি বানাতে পারি এবং কথা বলতে পারি — বাংলা "
                "সহ অনেক ভাষায়।",
        "suggestions": [
            "ভারতে UPI কীভাবে কাজ করে?",
            "বর্ষা ভারতের জন্য কেন গুরুত্বপূর্ণ?",
            "Python-এ prime number function লিখুন",
            "সূর্যোদয়ে তাজ মহলের ছবি বানান"],
    },
    "gu": {
        "greeting": "નમસ્તે! 😊 હું WiseNtry છું — આજે હું તમને કેવી રીતે મદદ કરી શકું?",
        "thanks": "સ્વાગત છે! બીજું કંઈ — પ્રશ્ન, તમારું CV, "
                  "કે દસ્તાવેજ જોઈએ?",
        "help": "હું પુરાવા સાથે જવાબ આપી શકું છું, CV/PDF "
                "વાંચી શકું છું, કોડ લખી શકું છું, સંશોધન "
                "કરી શકું છું, ચિત્રો બનાવી શકું છું અને "
                "વાત કરી શકું છું — ગુજરાતી સહિત ઘણી ભાષાઓમાં.",
        "suggestions": [
            "ભારતમાં UPI કેવી રીતે કામ કરે છે?",
            "ચોમાસું ભારત માટે કેમ મહત્વનું છે?",
            "Python માં prime number function લખો",
            "સૂર્યોદયે તાજ મહેલનું ચિત્ર બનાવો"],
    },
    "pa": {
        "greeting": "ਸਤਿ ਸ੍ਰੀ ਅਕਾਲ! 😊 ਮੈਂ WiseNtry ਹਾਂ — ਅੱਜ ਮੈਂ ਤੁਹਾਡੀ ਕਿਵੇਂ ਮਦਦ ਕਰ ਸਕਦਾ ਹਾਂ?",
        "thanks": "ਜੀ ਆਇਆਂ ਨੂੰ! ਹੋਰ ਕੁਝ — ਸਵਾਲ, ਤੁਹਾਡਾ CV, "
                  "ਜਾਂ ਦਸਤਾਵੇਜ਼ ਵੇਖੀਏ?",
        "help": "ਮੈਂ ਸਬੂਤਾਂ ਨਾਲ ਜਵਾਬ ਦੇ ਸਕਦਾ ਹਾਂ, CV/PDF ਪੜ੍ਹ "
                "ਸਕਦਾ ਹਾਂ, ਕੋਡ ਲਿਖ ਸਕਦਾ ਹਾਂ, ਖੋਜ ਕਰ ਸਕਦਾ ਹਾਂ, "
                "ਤਸਵੀਰਾਂ ਬਣਾ ਸਕਦਾ ਹਾਂ ਅਤੇ ਗੱਲ ਕਰ ਸਕਦਾ ਹਾਂ — "
                "ਪੰਜਾਬੀ ਸਮੇਤ ਕਈ ਭਾਸ਼ਾਵਾਂ ਵਿੱਚ।",
        "suggestions": [
            "ਭਾਰਤ ਵਿੱਚ UPI ਕਿਵੇਂ ਕੰਮ ਕਰਦਾ ਹੈ?",
            "ਮਾਨਸੂਨ ਭਾਰਤ ਲਈ ਕਿਉਂ ਮਹੱਤਵਪੂਰਨ ਹੈ?",
            "Python ਵਿੱਚ prime number function ਲਿਖੋ",
            "ਸੂਰਜ ਚੜ੍ਹਨ ਵੇਲੇ ਤਾਜ ਮਹਿਲ ਦੀ ਤਸਵੀਰ ਬਣਾਓ"],
    },
    "or": {
        "greeting": "ନମସ୍କାର! 😊 ମୁଁ WiseNtry-1B — ଆଜି ମୁଁ ଆପଣଙ୍କୁ କିପରି ସାହାଯ୍ୟ କରିପାରିବି?",
        "thanks": "ସ୍ୱାଗତ! ଆଉ କିଛି — ପ୍ରଶ୍ନ, ଆପଣଙ୍କ CV, "
                  "କିମ୍ବା ଦସ୍ତାବିଜ ଦେଖିବା?",
        "help": "ମୁଁ ପ୍ରମାଣ ସହ ଉତ୍ତର ଦେଇପାରେ, CV/PDF "
                "ପଢ଼ିପାରେ, କୋଡ୍ ଲେଖିପାରେ, ଗବେଷଣା "
                "କରିପାରେ, ଚିତ୍ର ତିଆରି କରିପାରେ ଏବଂ "
                "କଥା ହୋଇପାରେ — ଓଡ଼ିଆ ସହ ଅନେକ ଭାଷାରେ।",
        "suggestions": [
            "ଭାରତରେ UPI କିପରି କାମ କରେ?",
            "ବର୍ଷା ଭାରତ ପାଇଁ କାହିଁକି ଗୁରୁତ୍ୱପୂର୍ଣ୍ଣ?",
            "Python ରେ prime number function ଲେଖନ୍ତୁ",
            "ସୂର୍ଯ୍ୟୋଦୟରେ ତାଜ ମହଲ ଚିତ୍ର ତିଆରି କରନ୍ତୁ"],
    },
    "as": {
        "greeting": "নমস্কাৰ! 😊 মই WiseNtry-1B — আজি মই আপোনাক কেনেকৈ সহায় কৰিব পাৰোঁ?",
        "thanks": "স্বাগতম! আৰু কিবা — প্ৰশ্ন, আপোনাৰ CV, "
                  "বা নথি চাম?",
        "help": "মই প্ৰমাণসহ উত্তৰ দিব পাৰোঁ, CV/PDF পঢ়িব "
                "পাৰোঁ, ক’ড লিখিব পাৰোঁ, গৱেষণা কৰিব পাৰোঁ, "
                "ছবি বনাব পাৰোঁ আৰু কথা পাতিব পাৰোঁ — "
                "অসমীয়া সহ বহু ভাষাত।",
        "suggestions": [
            "ভাৰতত UPI কেনেকৈ কাম কৰে?",
            "বৰষুণ ভাৰতৰ বাবে কিয় গুৰুত্বপূৰ্ণ?",
            "Python-ত prime number function লিখক",
            "সূৰ্যোদয়ত তাজ মহলৰ ছবি বনাওক"],
    },
    "ur": {
        "greeting": "السلام علیکم! 😊 میں WiseNtry-1B ہوں — آج میں آپ کی کیسے مدد کر سکتا ہوں؟",
        "thanks": "خوش آمدید! اور کچھ — سوال، آپ کا CV، یا "
                  "دستاویز دیکھیں؟",
        "help": "میں ثبوت کے ساتھ جواب دے سکتا ہوں، CV/PDF "
                "پڑھ سکتا ہوں، کوڈ لکھ سکتا ہوں، تحقیق کر "
                "سکتا ہوں، تصاویر بنا سکتا ہوں اور بات کر "
                "سکتا ہوں — اردو سمیت کئی زبانوں میں۔",
        "suggestions": [
            "بھارت میں UPI کیسے کام کرتا ہے؟",
            "مانسون بھارت کے لیے کیوں اہم ہے؟",
            "Python میں prime number function لکھیں",
            "طلوع آفتاب پر تاج محل کی تصویر بنائیں"],
    },
    "sa": {
        "greeting": "नमस्ते! 😊 अहं WiseNtry-1B अस्मि — अद्य अहं भवन्तं कथं साहाय्यं कर्तुं शक्नोमि?",
        "thanks": "स्वागतम्! अन्यत् किम् — प्रश्नः, भवतः CV, "
                  "अथवा दस्तावेजः पश्याम?",
        "help": "अहं प्रमाणैः सह उत्तरं दातुं शक्नोमि, CV/PDF "
                "पठितुं, कोडं लेखितुं, शोधं कर्तुं, चित्राणि "
                "निर्मातुं, वार्तां कर्तुं च शक्नोमि — "
                "संस्कृतेन सह अनेकासु भाषासु।",
        "suggestions": [
            "भारते UPI कथं कार्यं करोति?",
            "वर्षाकालः भारताय किमर्थं महत्त्वपूर्णः?",
            "Python भाषायां prime number function लिखतु",
            "सूर्योदये ताजमहलस्य चित्रं निर्मातु"],
    },
}


# Romanized (Latin-script) local templates.  When the user types
# "meeru ela unnaru" the reply must stay in romanized Telugu, not
# switch to Telugu script just because a local template fired.
_ROMANIZED_TEMPLATES: dict[str, dict] = {
    "hi": {
        "greeting": "Namaste! 😊 Main WiseNtry-1B hoon — aaj main aapki kaise madad karun?",
        "thanks": "Aapka swagat hai! Aur kuch — koi sawaal, aapka CV, ya koi document dekhen?",
        "help": "Main sources ke saath jawaab de sakta hoon, CV/PDF padh sakta hoon, code likh aur theek kar sakta hoon, research kar sakta hoon, tasveeren bana sakta hoon aur baat-cheet kar sakta hoon — Hindi samet kai bhashaon mein.",
        "suggestions": ["Bharat mein UPI kaise kaam karta hai?",
                        "Mausam (monsoon) Bharat ke liye kyun zaroori hai?",
                        "Python mein prime number ka function likho",
                        "Suraj ugte samay Taj Mahal ki tasveer banao"]},
    "te": {
        "greeting": "Namaskaram! 😊 Nenu WiseNtry-1B — eeroju meeku ela sahayam cheyagalanu?",
        "thanks": "Swagatham! Inkemi — prashna, mee CV, leda patram chooddaama?",
        "help": "Nenu aadhaaralatho samaadhaanam ivvagalanu, CV/PDF chadavagalanu, code raayagalanu, parishodhana cheyagalanu, chitraalu tayaru cheyagalanu, maatlaadagalanu — Telugu tho saha aneka bhaashallo.",
        "suggestions": ["Bharatadesham lo UPI ela panichestundi?",
                        "Rutupavanalu Bharatadeshaniki enduku mukhyam?",
                        "Python lo prime number function raayandi",
                        "Suryodayam vela Taj Mahal chitram tayaru cheyandi"]},
    "ta": {
        "greeting": "Vanakkam! 😊 Naan WiseNtry-1B — indru ungalukku eppadi udhavalam?",
        "thanks": "Nandri! Vera edhavadhu — kelvi, ungal CV, alladhu aavanam paarkalama?",
        "help": "Naan aadhaarangaludan badhil alikkalam, CV/PDF padikkalam, code ezhudhalam, aaraaichi seiyalam, padangal uruvaakkalam, pesalam — Tamil udpada pala mozhigalil.",
        "suggestions": ["Indiyavil UPI eppadi velai seigiradhu?",
                        "Paruvamazhai Indiyavukku en mukkiyam?",
                        "Python il prime number function ezhudhungal",
                        "Suriya udhayathil Taj Mahal padam uruvaakkungal"]},
    "kn": {
        "greeting": "Namaskara! 😊 Naanu WiseNtry-1B — indu nimage hege sahaaya maadali?",
        "thanks": "Swagatha! Innenu — prashne, nimma CV, athava daakhale nodonave?",
        "help": "Naanu aadhaaragalondige uttarisabahudu, CV/PDF odabahudu, code bareyabahudu, samshodhane maadabahudu, chitragalannu rachisabahudu, maathanaadabahudu — Kannada seridante halavu bhaashegalalli.",
        "suggestions": ["Bharatadalli UPI hege kelasa maaduttade?",
                        "Monsoon Bharatake eke mukhya?",
                        "Python nalli prime number function bareyiri",
                        "Suryodayadalli Taj Mahal chitra rachisi"]},
    "ml": {
        "greeting": "Namaskaram! 😊 Njan WiseNtry-1B — innu ningale engane sahaayikkaam?",
        "thanks": "Swagatham! Vere enthenkilum — chodyam, ningalude CV, allenkil rekha nokkaamo?",
        "help": "Enikku thelivukalode utharam nalkaam, CV/PDF vaayikkaam, code ezhuthaam, gaveshanam cheyyaam, chithrangal undaakkaam, samsaarikkaam — Malayalam ulpede pala bhaashakalil.",
        "suggestions": ["Indiayil UPI engane pravarthikkunnu?",
                        "Monsoon Indiaykku enthukondu pradhaanam?",
                        "Python il prime number function ezhuthu",
                        "Suryodayathil Taj Mahal chithram undaakku"]},
    "mr": {
        "greeting": "Namaskar! 😊 Mi WiseNtry aahe — aaj mi tumhala kashi madat karu?",
        "thanks": "Swagat aahe! Aankhi kahi — prashna, tumcha CV, kinva kaagadpatra pahu ya ka?",
        "help": "Mi puravyansah uttare deu shakto, CV/PDF vaachu shakto, code lihu shakto, sanshodhan karu shakto, chitre banvu shakto aani bolu shakto — Marathisah anek bhashanmadhye.",
        "suggestions": ["Bharatat UPI kase kaam karte?",
                        "Monsoon Bharatasathi ka mahatvacha aahe?",
                        "Python madhye prime number function liha",
                        "Suryodayala Taj Mahalche chitra banva"]},
    "bn": {
        "greeting": "Nomoskar! 😊 Ami WiseNtry-1B — aaj apnake kibhabe sahajjo korte pari?",
        "thanks": "Shagotom! Aar kichu — proshno, apnar CV, ba nothi dekhbo?",
        "help": "Ami proman shoho uttor dite pari, CV/PDF porte pari, code likhte pari, gobeshona korte pari, chhobi banate pari ebong kotha bolte pari — Bangla shoho onek bhashay.",
        "suggestions": ["Bharote UPI kibhabe kaaj kore?",
                        "Borsha Bharoter jonno keno guruttopurno?",
                        "Python-e prime number function likhun",
                        "Surjodaye Taj Moholer chhobi banan"]},
    "gu": {
        "greeting": "Namaste! 😊 Hu WiseNtry chhu — aaje hu tamne kevi rite madad kari shaku?",
        "thanks": "Swagat chhe! Biju kai — prashna, tamaru CV, ke dastavej joie?",
        "help": "Hu purava sathe javab aapi shaku chhu, CV/PDF vaanchi shaku chhu, code lakhi shaku chhu, sanshodhan kari shaku chhu, chitro banavi shaku chhu ane vaat kari shaku chhu — Gujarati sahit ghani bhashaoma.",
        "suggestions": ["Bharatma UPI kevi rite kaam kare chhe?",
                        "Chomasu Bharat mate kem mahatvanu chhe?",
                        "Python ma prime number function lakho",
                        "Suryodaye Taj Mahel nu chitra banavo"]},
    "pa": {
        "greeting": "Sat Sri Akal! 😊 Main WiseNtry haan — ajj main tuhadi kiven madad kar sakda haan?",
        "thanks": "Ji aayan nu! Hor kuchh — sawaal, tuhada CV, jaan dastavej vekhiye?",
        "help": "Main sabootan naal jawaab de sakda haan, CV/PDF padh sakda haan, code likh sakda haan, khoj kar sakda haan, tasveeran bana sakda haan ate gall kar sakda haan — Punjabi samet kayi bhashavan vich.",
        "suggestions": ["Bharat vich UPI kiven kaam karda hai?",
                        "Monsoon Bharat layi kyun mahatvapooran hai?",
                        "Python vich prime number function likho",
                        "Suraj chadhan vele Taj Mahal di tasveer banao"]},
    "ur": {
        "greeting": "Assalam-o-Alaikum! 😊 Main WiseNtry-1B hoon — aaj main aapki kaise madad kar sakta hoon?",
        "thanks": "Khush aamdeed! Aur kuchh — sawaal, aapka CV, ya dastaveez dekhen?",
        "help": "Main saboot ke saath jawaab de sakta hoon, CV/PDF padh sakta hoon, code likh sakta hoon, tehqeeq kar sakta hoon, tasveeren bana sakta hoon aur baat kar sakta hoon — Urdu samet kayi zabanon mein.",
        "suggestions": ["Bharat mein UPI kaise kaam karta hai?",
                        "Monsoon Bharat ke liye kyun ahem hai?",
                        "Python mein prime number function likhen",
                        "Tuloo-e-aftab par Taj Mahal ki tasveer banayen"]},
    "or": {
        "greeting": "Namaskar! 😊 Mun WiseNtry-1B — aaji mun apananku kipari sahajya kariparibi?",
        "thanks": "Swagata! Au kichhi — prashna, apananka CV, kimba dastabij dekhiba?",
        "help": "Mun pramana saha uttara deipare, CV/PDF padhipare, code lekhipare, gabeshana karipare, chitra tairi karipare ebong katha heipare — Odia saha aneka bhashare.",
        "suggestions": ["Bharatare UPI kipari kaama kare?",
                        "Barsha Bharata pain kahinki gurutwapurna?",
                        "Python re prime number function lekhantu",
                        "Suryodayare Taj Mahal chitra tairi karantu"]},
    "as": {
        "greeting": "Nomoskar! 😊 Moi WiseNtry-1B — aaji moi apunak kenekoi xohay korib paron?",
        "thanks": "Swagotom! Aru kiba — prosno, apunar CV, ba nothi sam?",
        "help": "Moi proman xoho uttor dibo paron, CV/PDF porhibo paron, code likhibo paron, gobexona koribo paron, sobi bonabo paron aru kotha patibo paron — Asomiya xoho bohu bhaxat.",
        "suggestions": ["Bharotot UPI kenekoi kaam kore?",
                        "Boroxun Bharotor babe kio guruttopurno?",
                        "Python-ot prime number function likhok",
                        "Suryodayot Taj Moholor sobi bonao"]},
    "sa": {
        "greeting": "Namaste! 😊 Aham WiseNtry-1B asmi — adya aham bhavantam katham sahayyam kartum shaknomi?",
        "thanks": "Swagatam! Anyat kim — prashnah, bhavatah CV, athava dastavejah pashyama?",
        "help": "Aham pramanaih saha uttaram datum shaknomi, CV/PDF pathitum, code lekhitum, shodham kartum, chitrani nirmatum, vartam kartum cha shaknomi — Sanskritena saha anekasu bhashasu.",
        "suggestions": ["Bharate UPI katham karyam karoti?",
                        "Varshakalah Bharataya kimartham mahatvapurnah?",
                        "Python bhashayam prime number function likhatu",
                        "Suryodaye Tajmahalasya chitram nirmatu"]},
}

# Honest abstention in the reply language/script.  Research and
# document fallbacks used to answer in English even when the user
# asked in (romanized) Telugu/Hindi/etc.
_ABSTAIN: dict[str, str] = {
    "en": "I don't have reliable evidence for that yet, so I won't guess. Try asking in a different way, or ask ResearchMind-1B to investigate it with online sources.",
    "de": "Dafür habe ich noch keine verlässlichen Belege, also rate ich nicht. Frag es anders, oder bitte ResearchMind-1B, es mit Online-Quellen zu recherchieren.",
    "hi": "इसके लिए मेरे पास अभी विश्वसनीय प्रमाण नहीं है, इसलिए मैं अंदाज़ा नहीं लगाऊँगा। दूसरे तरीके से पूछकर देखें, या ResearchMind-1B से ऑनलाइन स्रोतों के साथ जाँच करवाएँ।",
    "te": "దీనికి నా దగ్గర ఇంకా నమ్మకమైన ఆధారాలు లేవు, కాబట్టి నేను ఊహించను. వేరే విధంగా అడగండి, లేదా ఆన్‌లైన్ ఆధారాలతో పరిశోధించమని ResearchMind-1B ని అడగండి.",
    "ta": "இதற்கு என்னிடம் இன்னும் நம்பகமான ஆதாரம் இல்லை, அதனால் நான் ஊகிக்க மாட்டேன். வேறு விதமாகக் கேளுங்கள், அல்லது ஆன்லைன் ஆதாரங்களுடன் ஆராய ResearchMind-1B ஐக் கேளுங்கள்.",
    "kn": "ಇದಕ್ಕೆ ನನ್ನ ಬಳಿ ಇನ್ನೂ ವಿಶ್ವಾಸಾರ್ಹ ಆಧಾರವಿಲ್ಲ, ಆದ್ದರಿಂದ ನಾನು ಊಹಿಸುವುದಿಲ್ಲ. ಬೇರೆ ರೀತಿಯಲ್ಲಿ ಕೇಳಿ, ಅಥವಾ ಆನ್‌ಲೈನ್ ಮೂಲಗಳೊಂದಿಗೆ ಸಂಶೋಧಿಸಲು ResearchMind-1B ಅನ್ನು ಕೇಳಿ.",
    "ml": "ഇതിന് എന്റെ പക്കൽ ഇതുവരെ വിശ്വസനീയമായ തെളിവില്ല, അതിനാൽ ഞാൻ ഊഹിക്കില്ല. മറ്റൊരു രീതിയിൽ ചോദിക്കൂ, അല്ലെങ്കിൽ ഓൺലൈൻ ഉറവിടങ്ങളോടെ അന്വേഷിക്കാൻ ResearchMind-1B യോട് ചോദിക്കൂ.",
    "mr": "यासाठी माझ्याकडे अजून विश्वासार्ह पुरावा नाही, म्हणून मी अंदाज लावणार नाही. वेगळ्या प्रकारे विचारून पहा, किंवा ऑनलाइन स्रोतांसह तपासायला ResearchMind-1B ला सांगा.",
    "bn": "এর জন্য আমার কাছে এখনো নির্ভরযোগ্য প্রমাণ নেই, তাই আমি অনুমান করব না। অন্যভাবে জিজ্ঞেস করে দেখুন, বা অনলাইন উৎস দিয়ে খতিয়ে দেখতে ResearchMind-1B-কে বলুন।",
    "gu": "આ માટે મારી પાસે હજુ વિશ્વસનીય પુરાવો નથી, એટલે હું અંદાજ નહીં લગાવું. બીજી રીતે પૂછી જુઓ, અથવા ઓનલાઇન સ્ત્રોતો સાથે તપાસ કરવા ResearchMind-1B ને કહો.",
    "pa": "ਇਸ ਲਈ ਮੇਰੇ ਕੋਲ ਅਜੇ ਭਰੋਸੇਯੋਗ ਸਬੂਤ ਨਹੀਂ ਹੈ, ਇਸ ਲਈ ਮੈਂ ਅੰਦਾਜ਼ਾ ਨਹੀਂ ਲਗਾਵਾਂਗਾ। ਕਿਸੇ ਹੋਰ ਤਰੀਕੇ ਨਾਲ ਪੁੱਛੋ, ਜਾਂ ਆਨਲਾਈਨ ਸਰੋਤਾਂ ਨਾਲ ਜਾਂਚ ਕਰਨ ਲਈ ResearchMind-1B ਨੂੰ ਕਹੋ।",
    "or": "ଏଥିପାଇଁ ମୋ ପାଖରେ ଏପର୍ଯ୍ୟନ୍ତ ନିର୍ଭରଯୋଗ୍ୟ ପ୍ରମାଣ ନାହିଁ, ତେଣୁ ମୁଁ ଅନୁମାନ କରିବି ନାହିଁ। ଅଲଗା ଭାବେ ପଚାରନ୍ତୁ, କିମ୍ବା ଅନଲାଇନ୍ ଉତ୍ସ ସହ ଯାଞ୍ଚ କରିବାକୁ ResearchMind-1B କୁ କୁହନ୍ତୁ।",
    "as": "ইয়াৰ বাবে মোৰ ওচৰত এতিয়াও নিৰ্ভৰযোগ্য প্ৰমাণ নাই, সেয়েহে মই অনুমান নকৰোঁ। বেলেগ ধৰণে সুধি চাওক, বা অনলাইন উৎসৰে অনুসন্ধান কৰিবলৈ ResearchMind-1B ক কওক।",
    "ur": "اس کے لیے میرے پاس ابھی قابلِ اعتماد ثبوت نہیں ہے، اس لیے میں اندازہ نہیں لگاؤں گا۔ کسی اور طرح پوچھ کر دیکھیں، یا آن لائن ذرائع کے ساتھ تحقیق کے لیے ResearchMind-1B سے کہیں۔",
    "sa": "अस्य कृते मम समीपे अद्यापि विश्वसनीयं प्रमाणं नास्ति, अतः अहं न अनुमास्यामि। अन्यथा पृच्छतु, अथवा ऑनलाइन-स्रोतैः सह अन्वेष्टुं ResearchMind-1B इति वदतु।",
}
_ROMANIZED_ABSTAIN: dict[str, str] = {
    "hi": "Iske liye mere paas abhi vishwasniya pramaan nahi hai, isliye main andaaza nahi lagaunga. Doosre tareeke se poochh kar dekhen, ya ResearchMind-1B se online sources ke saath jaanch karwayen.",
    "te": "Deeniki naa daggara inkaa nammakamaina aadhaaraalu levu, kaabatti nenu oohinchanu. Vere vidhanga adagandi, leda online aadhaaraalatho parishodhinchamani ResearchMind-1B ni adagandi.",
    "ta": "Idharku ennidam innum nambagamaana aadhaaram illai, adhanaal naan oogikka maatten. Vera vidhamaagak kelungal, alladhu online aadhaarangaludan aaraaya ResearchMind-1B ai kelungal.",
    "kn": "Idakke nanna bali innu vishvasaarha aadhaaravilla, aaddarinda naanu oohisuvudilla. Bere reetiyalli keli, athava online moolagalondige samshodhisalu ResearchMind-1B annu keli.",
    "ml": "Ithinu ente pakkal ithuvare vishwasaneeyamaaya thelivilla, athinaal njan oohikkilla. Mattoru reethiyil chodikkoo, allenkil online uravidangalode anveshikkaan ResearchMind-1B yodu chodikkoo.",
    "mr": "Yasaathi majhyakade ajun vishvasaarha puraava naahi, mhanun mi andaaj laavnaar naahi. Veglya prakaare vichaarun pahaa, kinva online srotaansah tapaasayla ResearchMind-1B la sanga.",
    "bn": "Er jonno amar kachhe ekhono nirbhorjoggo proman nei, tai ami onuman korbo na. Onnobhabe jiggesh kore dekhun, ba online utso diye khotiye dekhte ResearchMind-1B-ke bolun.",
    "gu": "Aa mate mari pase haju vishvasniya puravo nathi, etle hu andaaj nahi lagaavu. Biji rite poochhi juo, athava online strot o sathe tapaas karva ResearchMind-1B ne kaho.",
    "pa": "Is layi mere kol aje bharoseyog saboot nahi hai, is layi main andaaza nahi lagaavanga. Kise hor tareeke naal puchho, jaan online srotaan naal jaanch karan layi ResearchMind-1B nu kaho.",
    "ur": "Iske liye mere paas abhi qabil-e-aitmaad saboot nahi hai, is liye main andaaza nahi lagaunga. Kisi aur tarah poochh kar dekhen, ya online zaraaye ke saath tehqeeq ke liye ResearchMind-1B se kahen.",
    "or": "Ethipain mo paakhare eparjyanta nirbharajogya pramana naahin, tenu mun anumana karibi naahin. Alagaa bhaabe pacharantu, kimba online utsa saha jaanch karibaaku ResearchMind-1B ku kuhantu.",
    "as": "Iyar babe mur osorot etiyao nirbhorjugyo proman nai, xehe moi onuman nokoron. Beleg dhorone xudhi saok, ba online utxore onuxondhan koriboloi ResearchMind-1B k koouk.",
    "sa": "Asya krute mama sameepe adyaapi vishvasaneeyam pramaanam naasti, atah aham na anumaasyaami. Anyathaa prichchhatu, athavaa online-srotaih saha anveshtum ResearchMind-1B iti vadatu.",
}


def abstain_message(code: str = "en",
                    script: str | None = None) -> str:
    """Honest no-evidence message in the reply language/script."""
    if script == "Latn" and code in _ROMANIZED_ABSTAIN:
        return _ROMANIZED_ABSTAIN[code]
    return _ABSTAIN.get(code or "en", _ABSTAIN["en"])


def research_abstention(code: str = "en",
                        script: str | None = None,
                        topic: str = "", found: int = 0) -> str:
    """Structured research abstention in the reply language/script.

    Headings/body follow the user's language; the topic itself is
    quoted as typed.  English output is byte-identical to the
    previous synthesize() abstention.
    """
    topic = topic or "this topic"
    if code == "en" or code not in _ABSTAIN:
        found_text = (f" I found {found} relevant source"
                      f"{'s' if found != 1 else ''}, which is "
                      "not enough to compare options fairly."
                      if found else
                      " I could not find sources that are actually "
                      "about this topic.")
        return (
            "**Answer**\n"
            f"I don't have enough relevant evidence on "
            f"**{topic}** to give a reliable researched answer "
            f"yet.{found_text} I won't pad this with unrelated "
            "pages.\n\n"
            "**What to verify next**\n"
            "1. Try adding the exact product/place name or a "
            "narrower question.\n"
            "2. Check a primary source (official site, regulator "
            "or documentation) for this topic.")
    body = abstain_message(code, script)
    heading = {"te": ("Samaadhaanam", "Tarvata emi verify cheyaali")
               if script == "Latn" else
               ("సమాధానం", "తర్వాత ఏమి ధృవీకరించాలి"),
               "hi": ("Jawaab", "Aage kya verify karen")
               if script == "Latn" else
               ("उत्तर", "आगे क्या सत्यापित करें"),
               "de": ("Antwort", "Was als Nächstes zu prüfen ist"),
               }.get(code, ("Answer", "What to verify next"))
    return (f"**{heading[0]}**\n{body}\n\n"
            f"**{heading[1]}**\n"
            f"**{topic}**")


def template(code: str, kind: str, script: str | None = None) -> str:
    """Localised greeting/thanks/help text (English fallback).

    ``script="Latn"`` returns the romanized form so a user who
    typed in Latin letters is not answered in native script.
    """
    if script == "Latn" and code in _ROMANIZED_TEMPLATES:
        entry = _ROMANIZED_TEMPLATES[code]
        if entry.get(kind):
            return entry[kind]
    entry = _TEMPLATES.get(code) or _TEMPLATES["en"]
    return entry.get(kind) or _TEMPLATES["en"][kind]


def suggestions_for(code: str,
                    script: str | None = None) -> list[str]:
    if script == "Latn" and code in _ROMANIZED_TEMPLATES:
        return list(_ROMANIZED_TEMPLATES[code]["suggestions"])
    entry = _TEMPLATES.get(code) or _TEMPLATES["en"]
    return list(entry["suggestions"])

# --- v13 script validation + deterministic name transliteration ---
SCRIPT_BY_CODE = {"hi":"Devanagari","mr":"Devanagari","sa":"Devanagari",
 "te":"Telugu","ta":"Tamil","kn":"Kannada","ml":"Malayalam",
 "bn":"Bengali","as":"Assamese","gu":"Gujarati","pa":"Gurmukhi",
 "or":"Odia","ur":"Urdu (Nastaliq)"}
_NAME_TABLE = {
 "lokesh": {"te":"లోకేష్","hi":"लोकेश","mr":"लोकेश","sa":"लोकेशः","ta":"லோகேஷ்","kn":"ಲೋಕೇಶ್","ml":"ലോകേഷ്","bn":"লোকেশ","as":"লোকেশ","gu":"લોકેશ","pa":"ਲੋਕੇਸ਼","or":"ଲୋକେଶ","ur":"لوکیش"},
 "chamakuri": {"te":"చమకూరి","hi":"चमकुरी","ta":"சமகூரி","kn":"ಚಮಕೂರಿ","ml":"ചമകൂരി","bn":"চমকুরি","gu":"ચમકુરી","pa":"ਚਮਕੁਰੀ","or":"ଚମକୁରି","ur":"چمکوری"},
 "india": {"te":"భారతదేశం","hi":"भारत","ta":"இந்தியா","kn":"ಭಾರತ","ml":"ഇന്ത്യ","bn":"ভারত","gu":"ભારત","pa":"ਭਾਰਤ","or":"ଭାରତ","ur":"بھارت"},
 "hyderabad": {"te":"హైదరాబాద్","hi":"हैदराबाद","ta":"ஹைதராபாத்","kn":"ಹೈದರಾಬಾದ್","ml":"ഹൈദരാബാദ്","bn":"হায়দরাবাদ","gu":"હૈદરાબાદ","pa":"ਹੈਦਰਾਬਾਦ","or":"ହାଇଦ୍ରାବାଦ","ur":"حیدرآباد"},
 "berlin": {"te":"బెర్లిన్","hi":"बर्लिन","ta":"பெர்லின்","kn":"ಬರ್ಲಿನ್","ml":"ബെർലിൻ","bn":"বার্লিন","gu":"બર્લિન","pa":"ਬਰਲਿਨ","or":"ବର୍ଲିନ","ur":"برلن"},
}
def transliterate_name(name: str, code: str) -> str | None:
    return _NAME_TABLE.get(str(name).strip().lower(), {}).get(code)

def script_ok(text: str, code: str) -> bool:
    """True if text uses expected script (Latin names/numbers allowed).

    Bug: Telugu request answered in Devanagari. For Indic codes the
    dominant Indic script must match; pure-Latin short answers fail
    for non-Latin languages.
    """
    if code in ("en", "de") or not text:
        return True
    detected = detect_language(text)
    if code in ("hi", "mr", "sa"):
        return bool(_DEVANAGARI.search(text))
    if code in ("bn", "as"):
        return bool(_BENGALI.search(text))
    if code == "ur":
        return bool(_ARABIC.search(text))
    return detected == code

def script_instruction(code: str, script: str | None = None) -> str:
    name = language_name(code)
    if script == "Latn" and code not in ("en", "de"):
        return (f"Write in romanized {name} using the Latin "
                f"alphabet, matching how the user typed. Do not "
                f"use {SCRIPT_BY_CODE.get(code, name)} script.")
    script = SCRIPT_BY_CODE.get(code, name)
    return (f"Write ONLY in {name} using {script} script. "
            f"Never use Devanagari/Hindi script unless {name} uses it. "
            f"Example: Lokesh = {transliterate_name('lokesh', code) or 'Lokesh'}.")

# --- v14.1 natural self-correction apologies (all languages) ---
# Friendly, human opening used whenever the app catches its own
# mistake (user correction, failed verification, wrong script or
# wrong source) before giving the corrected answer.  Each entry is
# (base, wrong-script clause, wrong-source clause).
_APOLOGIES: dict[str, tuple[str, str, str]] = {
    "en": ("Oh sorry! I made a mistake — let me fix that.",
           "I used the wrong script.",
           "I used the wrong source."),
    "de": ("Oh, Entschuldigung! Ich habe einen Fehler gemacht — "
           "ich korrigiere das.",
           "Ich habe die falsche Schrift verwendet.",
           "Ich habe die falsche Quelle verwendet."),
    "hi": ("अरे, माफ़ कीजिए! मुझसे गलती हो गई — मैं इसे ठीक करता हूँ।",
           "मैंने गलत लिपि इस्तेमाल की।",
           "मैंने गलत स्रोत इस्तेमाल किया।"),
    "te": ("అయ్యో, మన్నించండి! నేను పొరపాటు చేశాను — దాన్ని సరిచేస్తాను.",
           "నేను తప్పు లిపిని వాడాను.",
           "నేను తప్పు మూలాన్ని వాడాను."),
    "ta": ("அடடா, மன்னிக்கவும்! நான் தவறு செய்துவிட்டேன் — "
           "அதைச் சரிசெய்கிறேன்.",
           "நான் தவறான எழுத்துமுறையைப் பயன்படுத்தினேன்.",
           "நான் தவறான மூலத்தைப் பயன்படுத்தினேன்."),
    "kn": ("ಅಯ್ಯೋ, ಕ್ಷಮಿಸಿ! ನಾನು ತಪ್ಪು ಮಾಡಿದೆ — ಅದನ್ನು ಸರಿಪಡಿಸುತ್ತೇನೆ.",
           "ನಾನು ತಪ್ಪು ಲಿಪಿಯನ್ನು ಬಳಸಿದೆ.",
           "ನಾನು ತಪ್ಪು ಮೂಲವನ್ನು ಬಳಸಿದೆ."),
    "ml": ("അയ്യോ, ക്ഷമിക്കണം! എനിക്ക് തെറ്റ് പറ്റി — ഞാൻ അത് തിരുത്താം.",
           "ഞാൻ തെറ്റായ ലിപി ഉപയോഗിച്ചു.",
           "ഞാൻ തെറ്റായ ഉറവിടം ഉപയോഗിച്ചു."),
    "mr": ("अरे, माफ करा! माझी चूक झाली — मी ते दुरुस्त करतो.",
           "मी चुकीची लिपी वापरली.",
           "मी चुकीचा स्रोत वापरला."),
    "bn": ("আরে, দুঃখিত! আমার ভুল হয়ে গেছে — আমি ঠিক করে দিচ্ছি।",
           "আমি ভুল লিপি ব্যবহার করেছি।",
           "আমি ভুল উৎস ব্যবহার করেছি।"),
    "gu": ("અરે, માફ કરશો! મારી ભૂલ થઈ ગઈ — હું તે સુધારી દઉં છું.",
           "મેં ખોટી લિપિ વાપરી.",
           "મેં ખોટો સ્ત્રોત વાપર્યો."),
    "pa": ("ਓਹ, ਮਾਫ਼ ਕਰੋ! ਮੇਰੇ ਤੋਂ ਗਲਤੀ ਹੋ ਗਈ — ਮੈਂ ਇਸਨੂੰ ਠੀਕ ਕਰਦਾ ਹਾਂ।",
           "ਮੈਂ ਗਲਤ ਲਿਪੀ ਵਰਤੀ।",
           "ਮੈਂ ਗਲਤ ਸਰੋਤ ਵਰਤਿਆ।"),
    "or": ("ଆରେ, ଦୁଃଖିତ! ମୋର ଭୁଲ ହୋଇଗଲା — ମୁଁ ତାକୁ ଠିକ୍ କରୁଛି।",
           "ମୁଁ ଭୁଲ ଲିପି ବ୍ୟବହାର କଲି।",
           "ମୁଁ ଭୁଲ ଉତ୍ସ ବ୍ୟବହାର କଲି।"),
    "as": ("আৰে, দুঃখিত! মোৰ ভুল হৈ গ’ল — মই ঠিক কৰি দিছোঁ।",
           "মই ভুল লিপি ব্যৱহাৰ কৰিলোঁ।",
           "মই ভুল উৎস ব্যৱহাৰ কৰিলোঁ।"),
    "ur": ("ارے، معاف کیجیے! مجھ سے غلطی ہو گئی — میں اسے درست کر دیتا ہوں۔",
           "میں نے غلط رسم الخط استعمال کیا۔",
           "میں نے غلط ماخذ استعمال کیا۔"),
    "sa": ("अहो, क्षम्यताम्! मया त्रुटिः कृता — अहं तत् संशोधयामि।",
           "अहं त्रुटिपूर्णां लिपिं प्रयुक्तवान्।",
           "अहं त्रुटिपूर्णं स्रोतं प्रयुक्तवान्।"),
}

_APOLOGY_MARKERS = (
    "sorry", "apolog", "entschuldigung", "tut mir leid",
    "माफ़", "माफ", "माफी", "क्षमा", "क्षम्यताम्",
    "మన్నించండి", "క్షమించండి", "மன்னிக்கவும்", "ಕ್ಷಮಿಸಿ",
    "ക്ഷമിക്കണം", "दुःखित", "দুঃখিত", "માફ", "ਮਾਫ਼",
    "ଦୁଃଖିତ", "معاف", "manninchandi", "maaf keejiye",
    "maaf karo", "kshamisi", "mannikkavum", "dukkhito",
)


_ROMANIZED_APOLOGIES: dict[str, tuple[str, str, str]] = {
    "hi": ("Arre, maaf keejiye! Mujhse galti ho gayi — main ise theek karta hoon.",
           "Maine galat lipi istemaal ki.", "Maine galat source istemaal kiya."),
    "te": ("Ayyo, manninchandi! Nenu porapaatu chesaanu — daanni sarichestaanu.",
           "Nenu tappu lipini vaadaanu.", "Nenu tappu moolaanni vaadaanu."),
    "ta": ("Adadaa, mannikkavum! Naan thavaru seidhu vitten — adhai sari seigiren.",
           "Naan thavaraana ezhuthumuraiyai payanpaduthinen.",
           "Naan thavaraana moolathai payanpaduthinen."),
    "kn": ("Ayyo, kshamisi! Naanu tappu maadide — adannu sari padisuttene.",
           "Naanu tappu lipiyannu balasidde.", "Naanu tappu moolavannu balasidde."),
    "ml": ("Ayyo, kshamikkanam! Enikku thettu patti — njan athu thiruthaam.",
           "Njan thettaaya lipi upayogichu.", "Njan thettaaya uravidam upayogichu."),
    "mr": ("Are, maaf kara! Majhi chook jhaali — mi te durust karto.",
           "Mi chookichi lipi vaaparli.", "Mi chookicha strot vaaparla."),
    "bn": ("Are, dukkhito! Amar bhul hoye gechhe — ami thik kore dichhi.",
           "Ami bhul lipi byabohar korechhi.", "Ami bhul utso byabohar korechhi."),
    "gu": ("Are, maaf karsho! Mari bhool thai gai — hu tene sudhari dau chhu.",
           "Me khoti lipi vapri.", "Me khoto strot vapryo."),
    "pa": ("Oh, maaf karo! Mere ton galti ho gayi — main isnu theek karda haan.",
           "Main galat lipi varti.", "Main galat srot vartya."),
    "ur": ("Are, maaf keejiye! Mujh se galti ho gayi — main ise durust kar deta hoon.",
           "Maine galat rasm-ul-khat istemaal kiya.",
           "Maine galat maakhaz istemaal kiya."),
}


def apology_text(code: str, reason: str | None = None,
                 script: str | None = None) -> str:
    """Natural localised apology opening for a self-correction.

    ``reason`` is ``"script"`` or ``"source"`` to name what went
    wrong; anything else gives the friendly generic opening.
    """
    if script == "Latn" and code in _ROMANIZED_APOLOGIES:
        base, script_clause, source_clause = \
            _ROMANIZED_APOLOGIES[code]
    else:
        base, script_clause, source_clause = _APOLOGIES.get(
            code or "en", _APOLOGIES["en"])
    if reason == "script":
        return f"{base} {script_clause}"
    if reason == "source":
        return f"{base} {source_clause}"
    return base


def has_apology(text: str) -> bool:
    """True if ``text`` already opens with an apology (any language)."""
    opening = (text or "").strip()[:120].lower()
    return any(marker in opening for marker in _APOLOGY_MARKERS)
