"""WiseNtry language system: English first, all 22 scheduled Indian
languages next, German last (worldwide, India-first audience).
Indian languages: Hindi, Telugu, Tamil, Kannada, Malayalam,
Marathi, Bengali, Gujarati, Punjabi, Odia, Assamese, Urdu,
Maithili, Kashmiri, Santali, Nepali, Dogri, Konkani, Manipuri,
Sindhi, Bodo and Sanskrit.

Script-first detection (Unicode blocks: Meitei Mayek and Ol Chiki
are deterministic), with keyword disambiguation for shared scripts
(Devanagari: Hindi/Marathi/Sanskrit/Bodo/Dogri/Konkani/Maithili/
Nepali plus Devanagari Kashmiri/Sindhi; Bengali-Assamese:
Bengali/Assamese/Bengali-script Manipuri; Perso-Arabic:
Urdu/Kashmiri/Sindhi) and common Roman transliteration for
chat-style input ("ela unnaru", "kaise ho", "eppadi irukkinga").
Shared-script keyword detection is best-effort: a short ambiguous
Devanagari or Perso-Arabic prompt can still land on Hindi/Urdu,
and the picker or an explicit "answer in X" always wins.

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
    "mai": {"name": "Maithili", "native": "मैथिली", "tts": "mai-IN",
            "script": "Devanagari"},
    "ks": {"name": "Kashmiri", "native": "کٲشُر", "tts": "ks-IN",
           "script": "Perso-Arabic"},
    "sat": {"name": "Santali", "native": "ᱥᱟᱱᱛᱟᱲᱤ", "tts": "sat-IN",
            "script": "Ol Chiki"},
    "ne": {"name": "Nepali", "native": "नेपाली", "tts": "ne-IN",
           "script": "Devanagari"},
    "doi": {"name": "Dogri", "native": "डोगरी", "tts": "doi-IN",
            "script": "Devanagari"},
    "kok": {"name": "Konkani", "native": "कोंकणी", "tts": "kok-IN",
            "script": "Devanagari"},
    "mni": {"name": "Manipuri", "native": "ꯃꯩꯇꯩꯂꯣꯟ",
            "tts": "mni-IN", "script": "Meitei Mayek"},
    "sd": {"name": "Sindhi", "native": "سنڌي", "tts": "sd-IN",
           "script": "Arabic (Sindhi)"},
    "brx": {"name": "Bodo", "native": "बर'", "tts": "brx-IN",
            "script": "Devanagari"},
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
    # Meitei Mayek (U+ABC0-U+ABFF) and Ol Chiki (U+1C50-U+1C7F)
    # belong to exactly one scheduled language each: deterministic.
    ("mni", "\uabc0-\uabff"), ("sat", "\u1c50-\u1c7f"),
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
# Bengali-script Manipuri (Meiteilon) distinctive words.
_MANIPURI_BENGALI_WORDS = ("মৈতৈলোন্", "খুরুমজরি", "থাগৎচরি",
                           "কমদৌরি", "নুংঙাইরি", "ঐগী")
# Devanagari shared-script disambiguation.  Distinctive words only;
# scored by distinct hits, specific languages before Hindi (the
# default when nothing distinctive is present).
_DEVANAGARI_WORDS: dict[str, tuple[str, ...]] = {
    "brx": ("खुलुमबाय", "साबायखर", "माबोरै", "नोंथां", "नोंथांखौ",
            "जोबोद", "मोजां", "बर'", "आं", "नों", "दं", "हेफाजाब",
            "बेसेबां", "दाजाबब्ला", "जागोन", "बुंफोर", "आरो"),
    "doi": ("डोगरी", "तुस", "तुंदा", "तुंदी", "मिगी", "केह्", "ऐ",
            "नेईं", "कियां", "धन्नवाद", "गल्ल", "अ'ऊं", "कुत्थें",
            "किन्ना", "होग", "दस्सो", "जोड़ीए", "गी"),
    "kok": ("कोंकणी", "हांव", "म्हाका", "तुका", "कितें", "आसा",
            "बरें", "करूं", "कसो", "कशी", "तुमी", "कित्याक", "नाका",
            "उदक", "मजत", "मेळयल्यार", "कितलें", "जातलें", "सांगात",
            "संक्षेपान", "आनी"),
    "mai": ("मैथिली", "अहाँ", "अहाँक", "छी", "अछि", "हमर", "केहन",
            "केना", "कऽ", "सकैत", "प्रणाम", "कतऽ", "बुझल", "कतेक",
            "होयत", "एहि", "कहू", "जोड़ला"),
    "ne": ("नेपाली", "तपाईं", "तपाईंलाई", "तपाईंको", "हुनुहुन्छ",
           "कस्तो", "सन्चै", "गर्नुहोस्", "भन्नुहोस्", "होइन",
           "सक्छु", "गर्छ", "छ", "जोड्दा", "कति", "हुन्छ"),
    "ks": ("कॉशुर", "छिवा", "वारय", "तोहय", "तुहुंद", "मेहरबॅानी"),
    "sd": ("सिन्धी", "तव्हां", "आहियो", "आहियां", "छा", "मुहिंजो"),
    "mr": _MARATHI_WORDS,
    "sa": _SANSKRIT_WORDS,
}
# Perso-Arabic shared-script disambiguation (Urdu is the default).
# Sindhi-specific letters (implosives etc.) and Kashmiri vowel
# letters are strong signals; keywords break remaining ties.
_SINDHI_CHARS = "ٻڀڄڃڇڱڳڦٽڊڍڙڻڪ"
_SINDHI_WORDS = ("سنڌي", "توهان", "مهرباني", "ڪيئن", "آهيو", "آهيان",
                 "ڀارت", "ٻولي", "ڪجهه", "ٿو")
_KASHMIRI_CHARS = "ٲۄ"
_KASHMIRI_WORDS = ("کٲشُر", "کٲشِر", "چھوٕ", "چھُس", "وارٕ", "توہہِ",
                   "بۄ", "کٔرِتھ", "مَنٛز", "کٔرِو", "یِہ", "کٔتۍ")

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
    "brx": frozenset({
        "khulumbai", "khulumbaay", "sabaikhar", "sabaykhar",
        "nwng", "nongthang", "angni", "maborai", "mwjang",
        "jobod", "bodo", "boro", "hefajab", "gwjwn"}),
    "doi": frozenset({
        "tus", "kiyan", "tunda", "tundi", "migi", "dogri",
        "dhannavad", "khara", "kuthen", "gall", "kehh",
        "aauun"}),
    "ks": frozenset({
        "koshur", "kashmiri", "vaaray", "waarai", "chivaa",
        "chhiva", "tohi", "tohy", "aadab", "meharbani",
        "kith", "kani", "chhus"}),
    "kok": frozenset({
        "hanv", "mhaka", "tuka", "kitem", "asa", "borem",
        "korum", "konkani", "kaso", "kashi", "kiteak", "zai",
        "naka", "udok", "tumhi", "majot"}),
    "mai": frozenset({
        "ahan", "aahan", "kehan", "chhi", "achhi", "hamar",
        "maithili", "kena", "katek", "sakait", "bujhal",
        "anhake", "hamra"}),
    "mni": frozenset({
        "khurumjari", "thagatchari", "meiteilon", "manipuri",
        "nanggi", "kamdouri", "nungaairi", "eigi", "adomgi",
        "mateng", "karamna", "wahang"}),
    "ne": frozenset({
        "tapai", "tapaai", "hunuhunchha", "kasto", "nepali",
        "sanchai", "garnuhunchha", "bhannuhos", "bujhina",
        "sakchhu", "garchha", "hoina", "tapailai"}),
    "sat": frozenset({
        "johar", "sarhaw", "sarhao", "santali", "santhali",
        "chet", "leka", "menama", "amag", "nyutum", "kana",
        "goro", "tehenj", "kukli"}),
    "sd": frozenset({
        "tawhan", "tawhaan", "keeyan", "aahyo", "mehrbani",
        "sindhi", "muhnjo", "tawhanjo", "chha", "aahiyan",
        "aahyo", "bhali", "sutho"}),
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
    if re.search(r"(that is|this is|write|correct spelling|instead of|please answer)", raw, re.I): return "en"
    if not raw.strip():
        return "en"
    for code, pattern in _SCRIPT_RES:
        if pattern.search(raw):
            return code
    if _DEVANAGARI.search(raw):
        # Token-exact hits for short words (Bodo "आं" must not fire
        # inside a longer Hindi word); substring for longer ones.
        tokens = set(re.findall(r"[^\s।,.!?;:()\[\]{}'\"“”]+", raw))
        best_code, best_hits = "hi", 0
        for code, words in _DEVANAGARI_WORDS.items():
            hits = sum(1 for w in words
                       if w in tokens or (len(w) >= 4 and w in raw))
            if hits > best_hits:
                best_code, best_hits = code, hits
        return best_code
    if _BENGALI.search(raw):
        if any(w in raw for w in _MANIPURI_BENGALI_WORDS):
            return "mni"
        if any(c in raw for c in _ASSAMESE_CHARS) or \
                any(w in raw for w in _ASSAMESE_WORDS):
            return "as"
        return "bn"
    if _ARABIC.search(raw):
        sd_hits = (2 if any(c in raw for c in _SINDHI_CHARS) else 0) \
            + sum(1 for w in _SINDHI_WORDS if w in raw)
        ks_hits = (2 if any(c in raw for c in _KASHMIRI_CHARS)
                   else 0) \
            + sum(1 for w in _KASHMIRI_WORDS if w in raw)
        if sd_hits or ks_hits:
            return "sd" if sd_hits >= ks_hits else "ks"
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
    # Romanised Indic: spelling-variant canonicalisation, phrase
    # and ending scoring, English code-mix ignored (rag.romanised).
    from .romanised import detect_romanised
    rom = detect_romanised(raw, _TRANSLIT)
    if rom.code:
        return rom.code
    word_set = words
    best_code, best_hits = None, 0
    # Hindi/Urdu transliteration overlaps heavily; Hindi wins ties
    # (Urdu script input is detected above).  Order matters only
    # for equal hit counts.
    for code in ("brx", "doi", "ks", "kok", "mai", "mni", "ne",
                 "sat", "sd", "te", "ta", "kn", "ml", "mr", "bn",
                 "gu", "pa", "or", "as", "sa", "hi"):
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
    "mai": ("maithili", "मैथिली"),
    "ks": ("kashmiri", "koshur", "کٲشُر", "कॉशुर"),
    "sat": ("santali", "santhali", "ᱥᱟᱱᱛᱟᱲᱤ"),
    "ne": ("nepali", "नेपाली"),
    "doi": ("dogri", "डोगरी"),
    "kok": ("konkani", "कोंकणी"),
    "mni": ("manipuri", "meiteilon", "ꯃꯩꯇꯩꯂꯣꯟ"),
    "sd": ("sindhi", "سنڌي", "सिन्धी"),
    "brx": ("bodo", "boro", "बर'"),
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
    "nepalima": "ne", "nepalime": "ne", "maithilime": "mai",
    "konkanint": "kok", "dogrich": "doi", "sindhimein": "sd",
}
_REQUEST_VERBS = (
    "answer|reply|respond|explain|tell|write|speak|say|translate|"
    "continue|describe|summarise|summarize|give|use|chat|talk|"
    "cheppu|cheppandi|batao|bataiye|samjhao|sollu|sollunga|"
    "helu|heli|parayu|bolo|boliye|sanga|kuhantu|kouk|dasso|kaho|"
    "bhannuhos|bhanus|kahu|bolu"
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
    latin_only = not re.search(
        r"[\u0900-\u097F\u0980-\u09FF\u0A00-\u0A7F\u0A80-\u0AFF"
        r"\u0B00-\u0B7F\u0B80-\u0BFF\u0C00-\u0C7F\u0C80-\u0CFF"
        r"\u0D00-\u0D7F\u0600-\u06FF\u1C50-\u1C7F\uABC0-\uABFF]",
        text or "")
    if mentioned:
        # "telugulo cheppu" typed in Latin = romanised reply,
        # unless native script was explicitly requested.
        native_asked = bool(re.search(
            r"native script|original script|script lo|lipi",
            (text or "").lower()))
        if latin_only and mentioned not in ("en", "de") and not native_asked and detect_language(text) == mentioned:
            return mentioned, "Latn"
        return mentioned, None
    if picker and picker != "auto" and picker in LANGUAGES:
        if latin_only and picker not in ("en", "de") \
                and detect_language(text) == picker:
            return picker, "Latn"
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
                "and chat — in English, all 22 scheduled Indian "
                "languages (Hindi, Telugu, Tamil, Kannada, "
                "Malayalam, Marathi, Bengali, Gujarati, Punjabi, "
                "Odia, Assamese, Urdu, Maithili, Kashmiri, "
                "Santali, Nepali, Dogri, Konkani, Manipuri, "
                "Sindhi, Bodo, Sanskrit) and German. "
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
    'brx': {'greeting': 'खुलुमबाय! 😊 आं WiseNtry-1B — दिनै आं नोंथांखौ माबोरै हेफाजाब होनो हागोन?', 'thanks': 'साबायखर! आरो मा — सोंथि, नोंथांनि CV, एबा document नायनो हागोन ना?', 'help': "आं फोरमानजों फिन होनो हायो, CV/PDF फरायनो हायो, code लिरनो हायो, बिजिरनो हायो, सावगारि बानायनो हायो आरो रायज्लायनो हायो — बर'जों लोगोसे गोबां रावआव।", 'suggestions': ['भारतआव UPI माबोरै खामानि मावो?', 'मोनसुन भारतनि थाखाय मानो गोनांथार?', 'Pythonआव prime number function लिर', 'सान ओंखारनाय समाव ताज महलनि सावगारि बानाय']},
    'doi': {'greeting': "नमस्ते! 😊 अ'ऊं WiseNtry-1B आं — अज्ज अ'ऊं तुंदी किस चाल्ली मदद करी सकना?", 'thanks': 'तुंदा स्वागत ऐ! होर किश — सवाल, तुंदा CV, जां दस्तावेज दिक्खिए?', 'help': "अ'ऊं सबूतां कन्नै जवाब देई सकना, CV/PDF पढ़ी सकना, कोड लिखी सकना, खोज करी सकना, तस्वीरां बनाई सकना ते गल्ल करी सकना — डोगरी समेत कई भाषां च।", 'suggestions': ['भारत च UPI किस चाल्ली कम्म करदा ऐ?', 'मानसून भारत लेई कीं जरूरी ऐ?', 'Python च prime number function लिखो', 'सूरज चढ़दे ताज महल दी तस्वीर बनाओ']},
    'ks': {'greeting': 'آداب! 😊 بۄ چھُس WiseNtry-1B — اَز کِتھ کٔنۍ ہؠکَھ بۄ توہہِ مَدَد کٔرِتھ؟', 'thanks': 'مہربانی! بیٚیِہ کیا — سَوال، تُہٕند CV، یا دَستاویز وٕچھو؟', 'help': 'بۄ ہؠکَھ ثُبوتَس سۭتۍ جَواب دِتھ، CV/PDF پَرِتھ، کوڈ لؠکھِتھ، تَحقیق کٔرِتھ، تَصویر بناوِتھ تہٕ کَتھ کٔرِتھ — کٲشِرِ سۭتۍ واریاہَن زَبانَن مَنٛز۔', 'suggestions': ['ہِندوستانَس مَنٛز UPI کِتھ کٔنۍ کٲم چھُ کَران؟', 'مون سون ہِندوستانَس خٲطرٕ کیاہ چھُ ضٔروٗری؟', 'Python مَنٛز prime number function لؠکھِو', 'صُبحَس تاج محلٕچ تَصویر بنٲوِو']},
    'kok': {'greeting': 'नमस्कार! 😊 हांव WiseNtry-1B — आयज हांव तुमकां कशी मजत करूंक शकता?', 'thanks': 'देव बरें करूं! आनी कितें — प्रस्न, तुमचें CV, वा दस्तावेज पळोवया?', 'help': 'हांव पुराव्यासयत जाप दिवंक शकता, CV/PDF वाचूंक शकता, कोड बरोवंक शकता, संशोधन करूंक शकता, चित्रां घडोवंक शकता आनी उलोवंक शकता — कोंकणीसयत जायत्या भाशांनी.', 'suggestions': ['भारतांत UPI कशें काम करता?', 'पावसाळो भारताक कित्याक म्हत्वाचो?', 'Python-ांत prime number function बरयात', 'सुर्योदयाक ताज म्हालाचें चित्र घडयात']},
    'mai': {'greeting': 'प्रणाम! 😊 हम WiseNtry-1B छी — आइ हम अहाँक कोना सहायता कऽ सकैत छी?', 'thanks': 'धन्यवाद! आर किछु — प्रश्न, अहाँक CV, वा दस्तावेज देखी?', 'help': 'हम प्रमाणक संग उत्तर दऽ सकैत छी, CV/PDF पढ़ि सकैत छी, कोड लिखि सकैत छी, शोध कऽ सकैत छी, चित्र बना सकैत छी आ गप कऽ सकैत छी — मैथिलीक संग बहुत भाषा मे।', 'suggestions': ['भारत मे UPI कोना काज करैत अछि?', 'मानसून भारत लेल किएक महत्वपूर्ण अछि?', 'Python मे prime number function लिखू', 'सूर्योदय मे ताज महलक चित्र बनाउ']},
    'mni': {'greeting': 'ꯈꯨꯔꯨꯝꯖꯔꯤ! 😊 ꯑꯩ WiseNtry-1B ꯅꯤ — ꯉꯁꯤ ꯑꯩꯅꯥ ꯑꯗꯣꯝꯒꯤ ꯃꯇꯦꯡ ꯀꯔꯝꯅꯥ ꯄꯥꯡꯕꯤꯒꯦ?', 'thanks': 'ꯊꯥꯒꯠꯆꯔꯤ! ꯑꯃꯨꯛ ꯀꯔꯤ — ꯋꯥꯍꯪ, ꯑꯗꯣꯝꯒꯤ CV, ꯅꯠꯇꯔꯒꯥ ꯆꯦ-ꯆꯥꯡ ꯌꯦꯡꯁꯤ?', 'help': 'ꯑꯩꯅꯥ ꯄꯔꯃꯥꯟꯒꯥ ꯂꯣꯏꯅꯅꯥ ꯄꯥꯎꯈꯨꯝ ꯄꯤꯕꯥ ꯉꯝꯃꯤ, CV/PDF ꯄꯥꯕꯥ ꯉꯝꯃꯤ, ꯀꯣꯗ ꯏꯕꯥ ꯉꯝꯃꯤ, ꯊꯤꯖꯤꯟꯕꯥ ꯉꯝꯃꯤ, ꯃꯤ ꯁꯦꯝꯕꯥ ꯉꯝꯃꯤ, ꯋꯥꯔꯤ ꯁꯥꯅꯕꯥ ꯉꯝꯃꯤ — ꯃꯩꯇꯩꯂꯣꯟ ꯌꯥꯎꯅꯥ ꯂꯣꯟ ꯀꯌꯥꯗꯥ.', 'suggestions': ['ꯕꯥꯔꯠꯇꯥ UPI ꯀꯔꯝꯅꯥ ꯊꯕꯛ ꯇꯧꯕꯒꯦ?', 'ꯃꯣꯟꯁꯨꯟ ꯑꯁꯤ ꯕꯥꯔꯠꯀꯤꯗꯃꯛ ꯀꯔꯤꯒꯤ ꯃꯔꯨꯑꯣꯏꯕꯒꯦ?', 'Python-ꯗꯥ prime number function ꯏꯕꯤꯌꯨ', 'ꯅꯨꯃꯤꯠ ꯊꯣꯔꯛꯄꯗꯥ ꯇꯥꯖ ꯃꯍꯜꯒꯤ ꯃꯤ ꯁꯦꯝꯕꯤꯌꯨ']},
    'ne': {'greeting': 'नमस्ते! 😊 म WiseNtry-1B हुँ — आज म तपाईंलाई कसरी सहयोग गर्न सक्छु?', 'thanks': 'धन्यवाद! अरू केही — प्रश्न, तपाईंको CV, वा कागजात हेरौं?', 'help': 'म प्रमाणसहित उत्तर दिन सक्छु, CV/PDF पढ्न सक्छु, कोड लेख्न सक्छु, अनुसन्धान गर्न सक्छु, तस्बिर बनाउन सक्छु र कुराकानी गर्न सक्छु — नेपालीसहित धेरै भाषामा।', 'suggestions': ['भारतमा UPI कसरी काम गर्छ?', 'मनसुन भारतका लागि किन महत्त्वपूर्ण छ?', 'Python मा prime number function लेख्नुहोस्', 'सूर्योदयमा ताज महलको तस्बिर बनाउनुहोस्']},
    'sat': {'greeting': 'ᱡᱚᱦᱟᱨ! 😊 ᱤᱧ WiseNtry-1B ᱠᱟᱱᱟ᱾ — ᱛᱮᱦᱮᱧ ᱤᱧ ᱟᱢ ᱪᱮᱫ ᱞᱮᱠᱟ ᱜᱚᱲᱚ ᱮᱢ ᱫᱟᱲᱮᱭᱟᱜᱼᱟ?', 'thanks': 'ᱥᱟᱨᱦᱟᱣ! ᱟᱨᱦᱚᱸ ᱪᱮᱫ — ᱠᱩᱠᱞᱤ, ᱟᱢᱟᱜ CV, ᱥᱮ ᱠᱟᱜᱚᱡ ᱧᱮᱞᱟ?', 'help': 'ᱤᱧ ᱯᱨᱚᱢᱟᱱ ᱥᱟᱶ ᱛᱮᱞᱟ ᱮᱢ ᱫᱟᱲᱮᱭᱟᱜᱼᱟ, CV/PDF ᱯᱟᱲᱦᱟᱣ ᱫᱟᱲᱮᱭᱟᱜᱼᱟ, ᱠᱚᱰ ᱚᱞ ᱫᱟᱲᱮᱭᱟᱜᱼᱟ, ᱥᱮᱸᱫᱽᱨᱟ ᱫᱟᱲᱮᱭᱟᱜᱼᱟ, ᱪᱤᱛᱟᱨ ᱵᱮᱱᱟᱣ ᱫᱟᱲᱮᱭᱟᱜᱼᱟ ᱟᱨ ᱨᱚᱲ ᱫᱟᱲᱮᱭᱟᱜᱼᱟ — ᱥᱟᱱᱛᱟᱲᱤ ᱥᱟᱶ ᱟᱭᱢᱟ ᱯᱟᱹᱨᱥᱤ ᱨᱮ᱾', 'suggestions': ['ᱵᱷᱟᱨᱚᱛ ᱨᱮ UPI ᱪᱮᱫ ᱞᱮᱠᱟ ᱠᱟᱹᱢᱤ ᱠᱟᱱᱟ?', 'ᱢᱚᱱᱥᱩᱱ ᱵᱷᱟᱨᱚᱛ ᱞᱟᱹᱜᱤᱫ ᱪᱮᱫᱟᱜ ᱢᱚᱦᱚᱛᱚᱯᱩᱨᱱᱚ ᱠᱟᱱᱟ?', 'Python ᱨᱮ prime number function ᱚᱞ ᱢᱮ', 'ᱥᱤᱧ ᱨᱟᱠᱟᱵ ᱨᱮ ᱛᱟᱡ ᱢᱚᱦᱚᱞ ᱨᱮᱭᱟᱜ ᱪᱤᱛᱟᱨ ᱵᱮᱱᱟᱣ ᱢᱮ']},
    'sd': {'greeting': 'السلام عليڪم! 😊 مان WiseNtry-1B آهيان — اڄ مان توهان جي ڪيئن مدد ڪري سگهان ٿو؟', 'thanks': 'توهان جي مهرباني! ٻيو ڪجهه — سوال، توهان جو CV، يا دستاويز ڏسون؟', 'help': 'مان ثبوت سان جواب ڏئي سگهان ٿو، CV/PDF پڙهي سگهان ٿو، ڪوڊ لکي سگهان ٿو، تحقيق ڪري سگهان ٿو، تصويرون ٺاهي سگهان ٿو ۽ ڳالهه ٻولهه ڪري سگهان ٿو — سنڌي سميت ڪيترين ئي ٻولين ۾.', 'suggestions': ['ڀارت ۾ UPI ڪيئن ڪم ڪري ٿو؟', 'مون سون ڀارت لاءِ ڇو اهم آهي؟', 'Python ۾ prime number function لکو', 'سج اڀرڻ وقت تاج محل جي تصوير ٺاهيو']},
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
    'brx': {'greeting': 'Khulumbai! 😊 Ang WiseNtry-1B — dinai ang nongthangkhou maborai hefajab hono hagwn?', 'thanks': 'Sabaikhar! Aro ma — songthi, nongthangni CV, eba document naino hagwn na?', 'help': 'Ang forman-jwng fin hono hayw, CV/PDF foraino hayw, code lirno hayw, bijirno hayw, saugari banaino hayw aro raijlaino hayw — Boro-jwng logose gwbang rao-ao.', 'suggestions': ['Bharat-ao UPI maborai khamani mao-w?', 'Monsun Bharat-ni thakhai mano gwnaangthar?', 'Python-ao prime number function lir', 'San ongkharnai somao Taj Mahal-ni saugari banai']},
    'doi': {'greeting': 'Namaste! 😊 Aauun WiseNtry-1B aan — ajj aauun tundi kis challi madad kari sakna?', 'thanks': 'Tunda swagat ae! Hor kish — sawaal, tunda CV, jaan dastaavez dikkhiye?', 'help': 'Aauun sabutaan kannai jawaab dei sakna, CV/PDF padhi sakna, code likhi sakna, khoj kari sakna, tasveeraan banaai sakna te gall kari sakna — Dogri samet kayi bhaashaan ch.', 'suggestions': ['Bharat ch UPI kis challi kamm karda ae?', 'Mansoon Bharat lei keen zaroori ae?', 'Python ch prime number function likho', 'Sooraj chadhde Taj Mahal di tasveer banaao']},
    'ks': {'greeting': 'Aadaab! 😊 Boh chhus WiseNtry-1B — az kith kani hekha boh tohi madad karith?', 'thanks': 'Meharbani! Beyi kya — sawaal, tuhund CV, ya dastaavez vuchho?', 'help': 'Boh hekha sabootas sith jawab dith, CV/PDF parith, code lekhith, tehqeeq karith, tasveer banaavith ti kath karith — Kaashiri sith waariyaahan zabaanan manz.', 'suggestions': ['Hindustanas manz UPI kith kani kaam chhu karaan?', 'Monsoon Hindustanas khaatir kyah chhu zaroori?', 'Python manz prime number function lekhiv', 'Subhas Taj Mahalach tasveer banaaviv']},
    'kok': {'greeting': 'Namaskar! 😊 Hanv WiseNtry-1B — aiz hanv tumkam kashi majot korunk shakta?', 'thanks': 'Dev borem korum! Ani kitem — prosn, tumchem CV, va dastaavez polovya?', 'help': 'Hanv puravya-soit zaap divunk shakta, CV/PDF vachunk shakta, code borovunk shakta, sanshodhan korunk shakta, chitraan ghodovunk shakta ani ulovunk shakta — Konkani-soit zaittya bhashaanni.', 'suggestions': ['Bharataant UPI kashem kaam korta?', 'Pavsallo Bharatak kiteak mhotvacho?', 'Python-aant prime number function boroyat', 'Suryodayak Taj Mhalaachem chitr ghodoyat']},
    'mai': {'greeting': 'Pranaam! 😊 Ham WiseNtry-1B chhi — aai ham ahaank kona sahaayata ka sakait chhi?', 'thanks': 'Dhanyavaad! Aar kichhu — prashn, ahaank CV, va dastaavej dekhi?', 'help': 'Ham pramaanak sang uttar da sakait chhi, CV/PDF padhi sakait chhi, code likhi sakait chhi, shodh ka sakait chhi, chitra bana sakait chhi aa gap ka sakait chhi — Maithilik sang bahut bhasha me.', 'suggestions': ['Bharat me UPI kona kaaj karait achhi?', 'Mansoon Bharat lel kiyek mahatvapurn achhi?', 'Python me prime number function likhu', 'Suryoday me Taj Mahalak chitra banaau']},
    'mni': {'greeting': 'Khurumjari! 😊 Ei WiseNtry-1B ni — ngasi eina adomgi mateng karamna pangbige?', 'thanks': 'Thagatchari! Amuk kari — wahang, adomgi CV, nattraga che-chang yengsi?', 'help': 'Eina parmaanga loinana paokhum piba ngammi, CV/PDF paba ngammi, code iba ngammi, thijinba ngammi, mi semba ngammi, wari sanaba ngammi — Meiteilon yaona lon kayada.', 'suggestions': ['Bharat-ta UPI karamna thabak toubage?', 'Monsoon asi Bharat-kidamak karigi maruoibage?', 'Python-da prime number function ibiyu', 'Numit thorakpada Taj Mahal-gi mi sembiyu']},
    'ne': {'greeting': 'Namaste! 😊 Ma WiseNtry-1B hu — aaja ma tapailai kasari sahayog garna sakchhu?', 'thanks': 'Dhanyabad! Aru kehi — prashna, tapaiko CV, wa kaagajaat herau?', 'help': 'Ma pramaansahit uttar dina sakchhu, CV/PDF padhna sakchhu, code lekhna sakchhu, anusandhaan garna sakchhu, tasbir banauna sakchhu ra kuraakaani garna sakchhu — Nepali-sahit dherai bhashaama.', 'suggestions': ['Bharatma UPI kasari kaam garchha?', 'Mansun Bharatka laagi kina mahatwapurna chha?', 'Python ma prime number function lekhnuhos', 'Suryodayma Taj Mahalko tasbir banaunuhos']},
    'sat': {'greeting': 'Johar! 😊 In WiseNtry-1B kana — tehenj in am chet leka goro em dareyaga?', 'thanks': 'Sarhaw! Arhon chet — kukli, amag CV, se kagoj nyela?', 'help': 'In proman saw tela em dareyaga, CV/PDF parhaw dareyaga, code ol dareyaga, sendra dareyaga, chitar benaw dareyaga ar ror dareyaga — Santali saw ayma parsi re.', 'suggestions': ['Bharot re UPI chet leka kami kana?', 'Monsun Bharot lagid chedag mohotopurno kana?', 'Python re prime number function ol me', 'Sing rakab re Taj Mohol reyag chitar benaw me']},
    'sd': {'greeting': 'Assalam alaikum! 😊 Maan WiseNtry-1B aahiyan — ajj maan tawhan ji keeyan madad kare saghaan tho?', 'thanks': 'Tawhan jee mehrbani! Biyo kujh — sawaal, tawhan jo CV, ya dastaavez disoon?', 'help': 'Maan saboot saan jawaab dei saghaan tho, CV/PDF padhi saghaan tho, code likhi saghaan tho, tehqeeq kare saghaan tho, tasveeroon thaahi saghaan tho ain gaalh bolh kare saghaan tho — Sindhi samet ketriyun ee boliyun mein.', 'suggestions': ['Bharat mein UPI keeyan kamm kare tho?', 'Monsoon Bharat laai chho aham aahay?', 'Python mein prime number function likho', 'Sij ubharan waqt Taj Mahal ji tasveer thaahiyo']},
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
    'brx': 'बेनि थाखाय आंनाव दासिमबो फोथायजाथाव फोरमान गैया, बेनिखायनो आं अंदाज होनाय नङा। गुबुन रोखोमै सों, एबा online फुंखाजों बिजिरनो ResearchMind-1B खौ बुं।',
    'doi': "इस लेई मेरे कोल अजें भरोसेजोग सबूत नेईं ऐ, इस लेई अ'ऊं अंदाजा नेईं लाना। कुसै होर चाल्ली पुछो, जां online स्रोतां कन्नै जांच लेई ResearchMind-1B गी आखो।",
    'ks': 'اَتھ خٲطرٕ چھُ نَہ مؠ پؠٹھ وَنؠ تام قٲبلِ اِعتِماد ثُبوت، تَمؠ سۭتۍ کَرٕ نَہ بۄ اَندازٕ۔ بیٚیِہ طٔریٖقَس سۭتۍ پٔرژھِو، یا آن لائن ماخَذَن سۭتۍ تَحقیق خٲطرٕ ResearchMind-1B س پٔرژھِو۔',
    'kok': 'हाचे खातीर म्हजे कडेन अजून विस्वासाचो पुरावो ना, देखून हांव अंदाज लावचो ना. दुसरे तरेन विचारात, वा online स्रोतां सयत तपासूक ResearchMind-1B क सांगात.',
    'mai': 'एकरा लेल हमरा लग अखन धरि विश्वसनीय प्रमाण नहि अछि, तेँ हम अंदाज नहि लगायब। दोसर तरीकासँ पुछू, वा online स्रोतक संग जाँच लेल ResearchMind-1B केँ कहू।',
    'mni': 'ꯃꯁꯤꯒꯤꯗꯃꯛ ꯑꯩꯒꯤ ꯃꯅꯥꯛꯇꯥ ꯍꯧꯖꯤꯛ ꯐꯥꯎꯕꯥ ꯌꯥꯕꯥ ꯄꯔꯃꯥꯟ ꯂꯩꯇꯦ, ꯃꯔꯝ ꯑꯗꯨꯅꯥ ꯑꯩꯅꯥ ꯑꯅꯤꯡꯕꯥ ꯇꯧꯔꯣꯏ. ꯑꯇꯣꯞꯄꯥ ꯃꯑꯣꯡꯗꯥ ꯍꯪꯕꯤꯌꯨ, ꯅꯠꯇꯔꯒꯥ online ꯍꯧꯔꯛꯐꯝꯁꯤꯡꯒꯥ ꯂꯣꯏꯅꯅꯥ ꯊꯤꯖꯤꯟꯕꯤꯅꯕꯥ ResearchMind-1B ꯗꯥ ꯍꯥꯏꯕꯤꯌꯨ.',
    'ne': 'यसका लागि मसँग अझै भरपर्दो प्रमाण छैन, त्यसैले म अनुमान लगाउँदिनँ। अर्को तरिकाले सोध्नुहोस्, वा online स्रोतहरूसँग अनुसन्धान गर्न ResearchMind-1B लाई भन्नुहोस्।',
    'sat': 'ᱱᱚᱣᱟ ᱞᱟᱹᱜᱤᱫ ᱤᱧ ᱛᱷᱮᱱ ᱱᱤᱛᱚᱜ ᱯᱚᱛᱤᱭᱟᱹᱣ ᱯᱨᱚᱢᱟᱱ ᱵᱟᱹᱱᱩᱜᱼᱟ, ᱚᱱᱟᱛᱮ ᱤᱧ ᱵᱟᱹᱧ ᱟᱸᱫᱟᱡᱟ᱾ ᱮᱴᱟᱜ ᱞᱮᱠᱟ ᱛᱮ ᱠᱩᱠᱞᱤ ᱢᱮ, ᱥᱮ online ᱥᱩᱛᱨᱚ ᱥᱟᱶ ᱥᱮᱸᱫᱽᱨᱟ ᱞᱟᱹᱜᱤᱫ ResearchMind-1B ᱢᱮᱛᱟᱭ ᱢᱮ᱾',
    'sd': 'ان لاءِ مون وٽ اڃا قابلِ اعتماد ثبوت ناهي، ان ڪري مان اندازو نه لڳائيندس. ٻي طرح پڇو، يا online ذريعن سان تحقيق لاءِ ResearchMind-1B کي چئو.',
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
    'brx': 'Beni thakhai angnao dasimbo fothaijathao forman gaiya, benikhainw ang andaaj honai nonga. Gubun rokhome song, eba online fungkhajwng bijirnw ResearchMind-1B khou bung.',
    'doi': 'Is lei mere kol aje bharosejog saboot nein ae, is lei aauun andaaza nein laana. Kusai hor challi puchho, jaan online srotaan kannai jaanch lei ResearchMind-1B gi aakho.',
    'ks': 'Ath khaatir chhu na me peth wani taam qaabil-e-aitmaad saboot, tami sith kara na boh andaaza. Beyi tareeqas sith parchhiv, ya online maakhazan sith tehqeeq khaatir ResearchMind-1B as parchhiv.',
    'kok': 'Haache khaatir mhaje kaden ajun visvaasaacho puraavo naa, dekhun hanv andaaj laavcho naa. Dusre teren vichaaraat, va online srotaan soit tapaasuk ResearchMind-1B k saangaat.',
    'mai': 'Ekra lel hamra lag akhan dhari vishvasniya pramaan nahi achhi, ten ham andaaj nahi lagaayab. Dosar tareekasan puchhu, va online strotak sang jaanch lel ResearchMind-1B ken kahu.',
    'mni': 'Masigidamak eigee manaakta houjik phaoba yaaba parmaan leite, maram aduna eina aningba touroid. Atoppa maongda hangbiyu, nattraga online hourakphamsingga loinana thijinbinaba ResearchMind-1B da haibiyu.',
    'ne': 'Yaska laagi masanga ajhai bharpardo pramaan chhaina, tyasaile ma anumaan lagaaundina. Arko tarikaale sodhnuhos, wa online strotaharusanga anusandhaan garna ResearchMind-1B laai bhannuhos.',
    'sat': 'Nowa lagid in then nitog potiyaw proman banuga, onate in bang andaja. Etag leka te kukli me, se online sutro saw sendra lagid ResearchMind-1B metay me.',
    'sd': 'In laai moon wat ajaan qaabil-e-aitmaad saboot naahay, in kare maan andaazo na lagaaiendus. Bii tarah puchho, ya online zariyun saan tehqeeq laai ResearchMind-1B khe chao.',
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
 "or":"Odia","ur":"Urdu (Nastaliq)",
 "brx":"Devanagari","doi":"Devanagari","kok":"Devanagari",
 "mai":"Devanagari","ne":"Devanagari",
 "ks":"Perso-Arabic (Devanagari also accepted — match the user)",
 "sd":"Arabic (Sindhi; Devanagari also accepted — match the user)",
 "mni":"Meitei Mayek","sat":"Ol Chiki"}
_NAME_TABLE = {
 "lokesh": {"te":"లోకేష్","hi":"लोकेश","mr":"लोकेश","sa":"लोकेशः","ta":"லோகேஷ்","kn":"ಲೋಕೇಶ್","ml":"ലോകേഷ്","bn":"লোকেশ","as":"লোকেশ","gu":"લોકેશ","pa":"ਲੋਕੇਸ਼","or":"ଲୋକେଶ","ur":"لوکیش","brx":"लोकेश","doi":"लोकेश","kok":"लोकेश","mai":"लोकेश","ne":"लोकेश","ks":"لوکیش","sd":"لوڪيش","mni":"ꯂꯣꯀꯦꯁ","sat":"ᱞᱚᱠᱮᱥ"},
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
    if code in ("hi", "mr", "sa", "brx", "doi", "kok", "mai",
                "ne"):
        return bool(_DEVANAGARI.search(text))
    if code in ("bn", "as"):
        return bool(_BENGALI.search(text))
    if code == "mni":
        # Meitei Mayek primary; Bengali-script Manipuri is also
        # legitimate published usage, so accept either script.
        return detected == "mni" or bool(_BENGALI.search(text))
    if code in ("ur", "ks", "sd"):
        return bool(_ARABIC.search(text)
                    or _DEVANAGARI.search(text))
    return detected == code

def script_instruction(code: str, script: str | None = None,
                       user_text: str = "") -> str:
    name = language_name(code)
    if script == "Latn" and code not in ("en", "de"):
        from .romanised import reply_instruction
        return reply_instruction(code, name, user_text)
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
    'brx': ('निमाहा होदो! आं गोरोन्थि खालामबाय — आं बेखौ थार खालामगोन।', 'आं गोरोन्थि हांखो बाहायबाय।', 'आं गोरोन्थि फुंखा बाहायबाय।'),
    'doi': ("माफ करेओ! मेरेआ कोला गलती होई गेई — अ'ऊं इसगी ठीक करदा आं।", 'मैं गलत लिपि बरती।', 'मैं गलत स्रोत बरतेआ।'),
    'ks': ('ماف کٔرِو! مؠ گٔیہِ غَلطی — بۄ کَرٕ یہِ ٹھیٖک۔', 'مؠ اِستِمال کٔر غَلط رَسمُ الخَط۔', 'مؠ اِستِمال کٔر غَلط ماخَذ۔'),
    'kok': ('माफ करात! म्हजी चूक जाली — हांव ती दुरुस्त करता.', 'हांवें चुकीची लिपी वापरली.', 'हांवें चुकीचो स्रोत वापरला.'),
    'mai': ('क्षमा करू! हमरा सँ गलती भऽ गेल — हम एकरा ठीक करैत छी।', 'हम गलत लिपिक प्रयोग केलहुँ।', 'हम गलत स्रोतक प्रयोग केलहुँ।'),
    'mni': ('ꯂꯥꯟꯖꯔꯦ! ꯑꯩ ꯁꯣꯢꯈꯔꯦ — ꯑꯩꯅꯥ ꯃꯁꯤ ꯆꯨꯝꯊꯣꯛꯀꯅꯤ.', 'ꯑꯩꯅꯥ ꯑꯔꯥꯟꯕꯥ ꯃꯌꯦꯛ ꯁꯤꯖꯤꯟꯅꯈꯤ.', 'ꯑꯩꯅꯥ ꯑꯔꯥꯟꯕꯥ ꯍꯧꯔꯛꯐꯝ ꯁꯤꯖꯤꯟꯅꯈꯤ.'),
    'ne': ('माफ गर्नुहोस्! मबाट गल्ती भयो — म यसलाई सच्याउँछु।', 'मैले गलत लिपि प्रयोग गरें।', 'मैले गलत स्रोत प्रयोग गरें।'),
    'sat': ('ᱤᱠᱟᱹ ᱠᱟᱹᱧ ᱢᱮ! ᱤᱧ ᱵᱷᱩᱞ ᱠᱮᱫᱟ᱾ — ᱤᱧ ᱱᱚᱣᱟ ᱛᱷᱤᱠ ᱠᱟᱱᱟ᱾', 'ᱤᱧ ᱵᱷᱩᱞ ᱚᱞᱚᱞ ᱵᱮᱵᱷᱟᱨ ᱠᱮᱫᱟ᱾', 'ᱤᱧ ᱵᱷᱩᱞ ᱥᱩᱛᱨᱚ ᱵᱮᱵᱷᱟᱨ ᱠᱮᱫᱟ᱾'),
    'sd': ('معافي ڏيو! مون کان غلطي ٿي وئي — مان ان کي درست ڪريان ٿو.', 'مون غلط رسم الخط استعمال ڪيو.', 'مون غلط ذريعو استعمال ڪيو.'),
}

_APOLOGY_MARKERS = (
    "sorry", "apolog", "entschuldigung", "tut mir leid",
    "माफ़", "माफ", "माफी", "क्षमा", "क्षम्यताम्",
    "మన్నించండి", "క్షమించండి", "மன்னிக்கவும்", "ಕ್ಷಮಿಸಿ",
    "ക്ഷമിക്കണം", "दुःखित", "দুঃখিত", "માફ", "ਮਾਫ਼",
    "ଦୁଃଖିତ", "معاف", "manninchandi", "maaf keejiye",
    "maaf karo", "kshamisi", "mannikkavum", "dukkhito",
    "निमाहा", "खिमा", "माफ करात", "क्षमा करू", "माफ गर्नुहोस्",
    "ꯂꯥꯟꯖꯔꯦ", "ᱤᱠᱟᱹ", "معافي", "ماف کٔرِو",
    "nimaha hodo", "lanjare", "maaf garnuhos", "ika kanj me",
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
    'brx': ('Nimaha hodo! Ang gwrwnthi khalaambai — ang bekhou thaar khalaamgwn.', 'Ang gwrwnthi haangkho baahaai-bai.', 'Ang gwrwnthi fungkha baahaai-bai.'),
    'doi': ('Maaf kareo! Merea kola galti hoi gei — aauun isgi theek karda aan.', 'Main galat lipi barti.', 'Main galat strot barteaa.'),
    'ks': ('Maaf kariv! Me gai galti — boh kara yi theek.', 'Me istemaal kar galat rasm-ul-khat.', 'Me istemaal kar galat maakhaz.'),
    'kok': ('Maaf koraat! Mhaji chook zaali — hanv ti durust korta.', 'Hanven chukichi lipi vaaparli.', 'Hanven chukicho strot vaaparla.'),
    'mai': ('Kshamaa karu! Hamra san galti bha gel — ham ekra theek karait chhi.', 'Ham galat lipik prayog kelahun.', 'Ham galat strotak prayog kelahun.'),
    'mni': ('Lanjare! Ei soikhre — eina masi chumthokkani.', 'Eina aranba mayek sijinnakhi.', 'Eina aranba hourakpham sijinnakhi.'),
    'ne': ('Maaf garnuhos! Maabaata galti bhayo — ma yaslaai sachyaauchhu.', 'Maile galat lipi prayog garen.', 'Maile galat strot prayog garen.'),
    'sat': ('Ika kanj me! In bhul keda — in nowa thik kana.', 'In bhul olol bebohar keda.', 'In bhul sutro bebohar keda.'),
    'sd': ('Maafi diyo! Moon khaan galti thi wai — maan in khe durust karaan tho.', 'Moon galat rasm-ul-khat istemaal kayo.', 'Moon galat zariyo istemaal kayo.'),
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
