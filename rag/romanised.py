"""Romanised Indic detection and reply-style handling (stdlib only).

Chat romanisation has no single spelling: "meeru/meeru/meeru",
"kaise/kese", "eppadi/epdi", "dhanyavaad/dhanyavad" are the same
words.  This module canonicalises spelling variants before lexicon
matching, scores distinctive function words + phrases + verb
endings per language, ignores English code-mix words instead of
letting them vote for English, and reports a calibrated-ish
confidence with the runner-up margin so ambiguous short text can
fall back honestly instead of guessing.

No provider names, no network, no model call: O(tokens).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_WORD = re.compile(r"[a-z]+")
# English function/code-mix words: present in Hinglish/Tenglish/
# Tanglish etc.  They must not vote for English or against Indic.
_ENGLISH = frozenset("""
the a an and or but if then else when what why how who whom which
where is are was were be been am do does did done can could will
would should may might please tell explain give show write make
about for from with without into this that these those it its i
you he she we they my your his her our their me him us them
in on at by of to today tomorrow yesterday now later here there very much more
most some any all not no yes ok okay thanks thank hello hi
""".split())

# Extra distinctive romanised words beyond rag.languages._TRANSLIT.
# Function words, question words, common verbs, greetings.  Shared
# words are weighted down automatically by document frequency.
EXTRA: dict[str, frozenset] = {
    "hi": frozenset("tum aapko humko isko usko yeh woh ye wo bhi toh "
                    "matlab samjhao samjha dijiye kijiye bata dijiye "
                    "chahiye tha thi the raha rahi rahe hoga hogi "
                    "karenge karunga karungi sakta sakti sakte "
                    "jana aana khana peena padhna likhna seekhna "
                    "dost bhai behen ghar paisa kaam samay subah "
                    "shaam raat kal aaj abhi phir lekin kyunki isliye "
                    "wala wali wale ka ki ke ko se mein par pe ne".split()),
    "te": frozenset("meeru memu manam vaadu aame vaallu naadi needi "
                    "maadi meedi enduku endukante kaani kuda kooda "
                    "ante antega cheppandi cheppava cheppagalava "
                    "ivvandi ivvava teesukondi vellandi randi "
                    "chudandi choodandi ardham ayyinda telusa teliyadu "
                    "baagundi bagundi baagunnanu unnanu unnava "
                    "untundi untadu vastundi vastadu velthundi "
                    "chestundi chestadu antunnaru annaru annadi "
                    "kavali kavali vaddu vaddhu sarle ayyo abba "
                    "anna akka chelli tammudu amma nanna illu "
                    "dabbulu pani roju repu ninna ippudu appudu "
                    "eppudu akkada ikkada ekkada etla elaaga".split()),
    "ta": frozenset("neenga naanga avanga ivanga enaku unaku enakku "
                    "unakku sollu sollunga solluveenga puriyudha "
                    "purinjidha theriyuma theriyadhu theriyala "
                    "venum vendaam venam mudiyuma mudiyadhu "
                    "seyyunga pannunga paarunga vaanga ponga "
                    "irukku irukka irundha iruppa varum pogum "
                    "aagum aachu aagiduchu sari seri romba konjam "
                    "nalla nallaadhu kashtam easy kashtama "
                    "ennaachu eppo enga eppadi epdi edhuku ethuku "
                    "yaaru yaarukku veedu panam velai naalai "
                    "inniki nalaiki nethu ippo appuram munnaadi".split()),
    "kn": frozenset("neevu naavu avaru ivaru nanage ninage namage "
                    "nimge heli heliri helthira gottu gotilla "
                    "beku beda beku agutta agalla maadi madi "
                    "nodi nodu banni hogi hogona iddira iddini "
                    "ide idhe ittu irutte barutte hogutte "
                    "aagide aaytu sari swalpa tumba chennagide "
                    "yaake yake elli yelli yavaga hege hegide "
                    "enu enadru mane hana kelasa naale ivattu "
                    "ninne eega aamele munde hinde".split()),
    "ml": frozenset("ningal njangal avar ivar enikku ninakku "
                    "namukku parayu parayoo parayamo ariyamo "
                    "ariyilla manassilaayo manassilayilla venam "
                    "venda pattumo pattilla cheyyu cheyyamo "
                    "nokku nokkoo vaa vaayo po pooyo undu "
                    "illaayirunnu aayi aayirunnu sari kurachu "
                    "valare nallathu kashtam enthaanu entha "
                    "evide eppol engane aaraanu veedu panam "
                    "joli naale innu innale ippol pinne munpe".split()),
    "mr": frozenset("tumhi aamhi te ti mala tula amhala tumhala "
                    "sanga sanga na kalala kalat nahi samajla "
                    "pahije nako hava havi karu karaycha bagha "
                    "yaa jaa ahe aahe hota hoti hote honar "
                    "zala zali barobar khup thoda changla "
                    "kaay kay kuthe kevha kase kasa kashi "
                    "kon konala ghar paise kaam udya aaj "
                    "kaal ata mag nantar aadhi".split()),
    "bn": frozenset("apni ami amra tara tumi tomake amake apnake "
                    "bolun bolo bolbe bujhte parchi bujhlam "
                    "bujhechi chai lagbe hobe holo hocche "
                    "koro korun dekho dekhun asho asun jao "
                    "jan achi acho ache chilo thakbe bhalo "
                    "kharap khub ektu beshi kom ki keno kothay "
                    "kokhon kivabe ke kara bari taka kaj "
                    "kalke ajke gotokal ekhon pore age".split()),
    "gu": frozenset("tame ame teo mane tane amne tamne kaho "
                    "kahesho samjayu samjatu nathi joiye "
                    "joie nathi thase thayu thay che chhe "
                    "karo karjo juo jovo aavo jao chalo "
                    "saru saras bau thodu vadhu ochhu shu "
                    "kem kya kyare kevi rite kon kone ghar "
                    "paisa kaam kaale aaje gaikale atyare "
                    "pachi pela".split()),
    "pa": frozenset("tusi asi oh mainu tenu sanu tuhanu dasso "
                    "dasso ji samajh aaya samajh nahi aaya "
                    "chahida chahidi nahi hona hoya hunda "
                    "karo karna vekho dekho aao jao chalo "
                    "theek bahut thoda zyada ghat ki kive "
                    "kithe kado kyon kaun kinnu ghar paise "
                    "kamm kal ajj hun baad pehla".split()),
    "or": frozenset("apana mu ame semane mote tumaku amaku "
                    "kuhantu kuha bujhiparili bujhiparuni "
                    "darkar haba hela hauchi karantu kara "
                    "dekhantu dekha asantu asa jantu jaa "
                    "bhala kharap bahut tike adhika kama "
                    "kana kahinki kouthi kebe kemiti kie "
                    "kahaku ghara tanka kama kali aji "
                    "gatakali ebe pare purbaru".split()),
    "as": frozenset("apuni moi ami teolok mok tumak amak "
                    "kouk kuwa buji paisu buji powa nai "
                    "lagibo hobo hol hoise kora korok "
                    "sowa saok aha ahok jowa jaok bhal "
                    "beya bohut olop besi kom ki kio kot "
                    "ketia keneke kun kak ghar taka kam "
                    "kali aji juwakali etiya pisot agote".split()),
    "ur": frozenset("aap tum mujhe tumhe hamein batayein "
                    "batayen samjhaya samajh aya chahiye "
                    "nahi hoga hogi raha rahi karenge "
                    "sakta sakti dost bhai ghar paisa "
                    "kaam kal aaj abhi phir lekin kyunki "
                    "wala wali ka ki ke ko se mein par ne "
                    "shukriya meharbani janab sahab".split()),
    "sa": frozenset("aham tvam vayam bhavan bhavati asti santi "
                    "bhavati bhavanti karoti karomi gachhati "
                    "aagachhati vadati pathati likhati janaati "
                    "kim katham kutra kada kasya kena shobhanam "
                    "kripaya mahyam idam saralam vadatu shvah vrishti "
                    "bhavishyati va dhanyavadah namaskarah suprabhatam".split()),
    "brx": frozenset("ang nwng beo bini angni nwngni khulumbai "
                    "mwjang gwjwn jobod hefajab bujibai "
                    "mwnbai nangou nanga khalam dinwi "
                    "gaham bungbai".split()),
    "doi": frozenset("tus asen migi tunda tundi gallan "
                     "samajh aaya chahida karna dasso "
                     "theek bahut thoda kiyan kuthen "
                     "kado ghar paise kamm ajj kal".split()),
    "ks": frozenset("tohi bu asi tim meharbani vaaray chhiva "
                    "chhus chhi kariv karith vaniv vanith "
                    "samajh aav chahiye ghar paisa kaam "
                    "az pagah yi ti kith kani".split()),
    "kok": frozenset("hanv tumhi ami taka mhaka tuka amkam "
                     "sang sanga kallem kalunk na zai naka "
                     "kor korum polloi yo voch borem "
                     "kiteak khui kedna kaso kashi konn "
                     "ghar poise kaam falea aiz atam".split()),
    "mai": frozenset("ahan ham sab ahank hamra bujhal "
                     "bujhaait chhi achhi chahii karab "
                     "kahab sunu dekhu aau jaau nik "
                     "badhiya bahut thoda ki kena katek "
                     "ghar paisa kaaj kaal aaj akhan".split()),
    "mni": frozenset("ei nang adom eigi nanggi adomgi "
                     "khurumjari thagatchari kamdouri "
                     "nungaairi mateng pangbiyu haiyu "
                     "khangde khangli pammi pamde toubiyu "
                     "yengbiyu lakpiyu chatpiyu phajana "
                     "yamna khara karamna kadaida karam "
                     "yum sel thabak hayeng ngasi houjik".split()),
    "ne": frozenset("tapai ma hami uhaharu malai tapailai "
                    "bhannuhos bhannus bujhe bujhina "
                    "chahinchha pardaina hunchha bhayo "
                    "garnuhos garnus hernuhos aaunuhos "
                    "januhos ramro naramro dherai thorai "
                    "ke kina kaha kahile kasari ko kaslai "
                    "ghar paisa kaam bholi aaja hijo ahile".split()),
    "sat": frozenset("in am do johar sarhaw chet leka "
                     "menama amag nyutum kana goro "
                     "bujhau menak chahiye kamiy "
                     "orak taka kami tehenj gapaa "
                     "setak ayub".split()),
    "sd": frozenset("tawhan maan asan muhnjo tawhanjo "
                    "mehrbani budhayo budhae samajh "
                    "aayo khape naahe thindo thiyo "
                    "kayo kayo diso acho wanjao "
                    "sutho bhali ghano thoro chha "
                    "keeyan kithay kadhen koon ghar "
                    "paisa kam su bhane aju hane".split()),
}

# Distinctive verb/function endings (suffix, weight).
_ENDINGS: dict[str, tuple[tuple[str, float], ...]] = {
    "te": (("unnaru", 2), ("tunnaru", 2), ("andi", 1.5),
           ("galava", 2), ("tundi", 1.5), ("tadu", 1.5),
           ("ledu", 1.5), ("kavali", 2)),
    "ta": (("nga", 1.5), ("iren", 1.5), ("iduchu", 2),
           ("aachu", 1.5), ("veenga", 2), ("mudiyum", 2)),
    "kn": (("iri", 1.5), ("tini", 1.5), ("utte", 1.5),
           ("aagide", 2), ("beku", 2)),
    "ml": (("unnu", 1.5), ("aayi", 1), ("venam", 2),
           ("pattum", 2), ("aano", 1.5)),
    "hi": (("iye", 1), ("ega", 1), ("egi", 1), ("hoga", 1.5),
           ("chahiye", 2), ("kijiye", 2)),
    "ur": (("iye", 1), ("ega", 1), ("chahiye", 2),
           ("meharbani", 2)),
    "mr": (("ahe", 1.5), ("aahe", 1.5), ("pahije", 2),
           ("zala", 1.5), ("karaycha", 2)),
    "bn": (("chen", 1.5), ("chi", 1), ("hobe", 1.5),
           ("lagbe", 2), ("parchi", 2)),
    "gu": (("chhe", 2), ("thase", 1.5), ("joiye", 2),
           ("karjo", 1.5)),
    "pa": (("da", 0.7), ("hunda", 2), ("chahida", 2),
           ("dasso", 2)),
    "or": (("antu", 1.5), ("paruni", 2), ("darkar", 2),
           ("hauchi", 2)),
    "as": (("isu", 1), ("lagibo", 2), ("hobo", 1.5),
           ("powa", 1.5)),
    "ne": (("hunchha", 2), ("nuhos", 2), ("nus", 1.5),
           ("chha", 1), ("bhayo", 1.5)),
    "kok": (("korum", 2), ("zai", 1.5), ("kiteak", 2)),
    "mai": (("chhi", 2), ("achhi", 2), ("bujhal", 2)),
    "mni": (("biyu", 2), ("jari", 1.5), ("douri", 2)),
    "ks": (("chhus", 2), ("chhiva", 2), ("vaaray", 2)),
    "sd": (("aahyo", 2), ("aahiyan", 2), ("mehrbani", 1.5)),
    "brx": (("khulumbai", 2), ("mwjang", 2), ("gwjwn", 2)),
    "sat": (("johar", 2), ("sarhaw", 2), ("menama", 2)),
    "doi": (("kiyan", 2), ("tunda", 2), ("gall", 1.5)),
    "sa": (("bhavati", 2), ("asti", 2), ("karoti", 2)),
}

_PHRASES: dict[str, tuple[str, ...]] = {
    "te": ("ela unnaru", "ela unnavu", "bagunnara", "ardham ayyinda",
           "cheppandi", "konchem cheppu"),
    "hi": ("kaise ho", "kaise hain", "kya hai", "samajh aaya",
           "bata dijiye", "theek hai"),
    "ta": ("eppadi irukkinga", "epdi irukka", "puriyala",
           "sollunga", "enna aachu"),
    "kn": ("hegiddira", "hege iddira", "gottilla", "swalpa heli"),
    "ml": ("sukhamano", "sughamano", "manassilaayo", "ariyilla"),
    "mr": ("kasa aahat", "kashi aahat", "samjat nahi", "mala sanga"),
    "bn": ("kemon achen", "bujhte parchi", "bolun", "bhalo achi"),
    "gu": ("kem cho", "majama", "samjatu nathi"),
    "pa": ("ki haal", "kive ho", "sat sri akaal", "samajh aaya"),
    "or": ("kemiti achha", "bujhiparuni", "kuhantu"),
    "as": ("kenekua ase", "buji powa nai", "bhal ne"),
    "ur": ("kaise hain", "shukriya", "meharbani"),
    "ne": ("kasto hunuhunchha", "sanchai hunuhunchha", "bhannuhos"),
    "kok": ("kaso asa", "kashi asa", "dev borem korum"),
    "mai": ("ahan kehan chhi", "hamar naam"),
    "mni": ("kamdouri", "khurumjari", "thagatchari"),
    "ks": ("vaaray chhiva", "tohi kith", "aadab"),
    "sd": ("tawhan keeyan aahyo", "mehrbani", "bhali kare aaya"),
    "brx": ("khulumbai", "nwng mwjang", "sabaikhar"),
    "sat": ("johar", "chet leka menama"),
    "doi": ("tus kiyan", "tunda ki haal", "tunda", "migi"),
    "sa": ("katham bhavati", "namaskarah", "suprabhatam"),
}

_RULES = (
    (r"zh", "l"), (r"ph", "f"), (r"bh", "b"), (r"dh", "d"),
    (r"th", "t"), (r"kh", "k"), (r"gh", "g"), (r"jh", "j"),
    (r"chh", "c"), (r"ch", "c"), (r"sh", "s"), (r"aa+", "a"),
    (r"ee+", "i"), (r"ii+", "i"), (r"oo+", "u"), (r"uu+", "u"),
    (r"ai", "e"), (r"ay", "e"), (r"au", "o"), (r"aw", "o"),
    (r"w", "v"), (r"z", "j"), (r"q", "k"), (r"x", "ks"),
    (r"(.)\1+", r"\1"),  # double letters: bagunnara->bagunara
)


def canonical(token: str) -> str:
    """Spelling-variant canonical form of one romanised token."""
    t = token.lower().strip("'")
    for pat, rep in _RULES:
        t = re.sub(pat, rep, t)
    return t


def tokens(text: str) -> list[str]:
    return _WORD.findall((text or "").lower())


@dataclass
class RomanisedResult:
    code: str | None
    confidence: float
    script: str | None = "Latn"
    runner_up: str | None = None
    margin: float = 0.0
    code_mix_ratio: float = 0.0  # English function words / tokens
    matched: list[str] = field(default_factory=list)


def detect_romanised(text: str,
                     base_lexicons: dict | None = None
                     ) -> RomanisedResult:
    """Detect romanised Indic language; code None = not confident."""
    raw = tokens(text)
    if not raw:
        return RomanisedResult(None, 0.0, None)
    canon = [canonical(t) for t in raw]
    english = sum(t in _ENGLISH for t in raw)
    mix = english / len(raw)
    content = [c for c, t in zip(canon, raw) if t not in _ENGLISH]
    if not content:
        return RomanisedResult(None, 0.0, None, code_mix_ratio=mix)

    lexicons: dict[str, set[str]] = {}
    for code, words in EXTRA.items():
        lexicons.setdefault(code, set()).update(
            canonical(w) for w in words)
    for code, words in (base_lexicons or {}).items():
        if code in ("en", "de"):
            continue
        lexicons.setdefault(code, set()).update(
            canonical(w) for w in words)
    # Document frequency: shared words vote less.
    df: dict[str, int] = {}
    for words in lexicons.values():
        for w in words:
            df[w] = df.get(w, 0) + 1

    scores: dict[str, float] = {}
    matched: dict[str, list[str]] = {}
    joined = " " + " ".join(canon) + " "
    for code, words in lexicons.items():
        score = 0.0
        hits = []
        for tok in content:
            if tok in words:
                score += 2.0 / df.get(tok, 1) ** 0.5
                hits.append(tok)
        for suffix, weight in _ENDINGS.get(code, ()):
            cs = canonical(suffix)
            if any(t.endswith(cs) and len(t) > len(cs)
                   for t in content):
                score += weight * 0.6
        for phrase in _PHRASES.get(code, ()):
            cp = " ".join(canonical(w) for w in phrase.split())
            if f" {cp} " in joined:
                score += 3.0
                hits.append(phrase)
        if score:
            scores[code] = score
            matched[code] = hits
    if not scores:
        return RomanisedResult(None, 0.0, None, code_mix_ratio=mix)
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    best, best_score = ranked[0]
    second, second_score = (ranked[1] if len(ranked) > 1
                            else (None, 0.0))
    margin = best_score - second_score
    # Hindi/Urdu romanised overlap: Urdu only on distinctive hits.
    if best == "ur" and margin < 2.0:
        best, second = "hi", "ur"
        best_score = scores.get("hi", best_score)
        margin = abs(best_score - second_score)
    ur_distinctive = {"janab", "sahab", "meharbani", "shukriya",
                      "urdu"}
    if best == "hi" and ur_distinctive & set(canon):
        best, second = "ur", "hi"
        best_score = scores.get("ur", best_score)
        margin = abs(best_score - scores.get("hi", 0.0))
    confidence = min(0.97, best_score / (best_score + second_score
                                         + 1.5))
    # Thresholds: one strong distinctive word in short text is
    # enough; long code-mixed text needs two hits or a phrase.
    hits = len(matched.get(best, []))
    strong = best_score >= 3.0 or (best_score >= 1.8
                                   and len(raw) <= 6)
    if not strong or (len(raw) > 8 and hits < 2
                      and best_score < 4.0):
        return RomanisedResult(None, confidence, None,
                               runner_up=best, margin=margin,
                               code_mix_ratio=mix)
    return RomanisedResult(best, confidence, "Latn",
                           runner_up=second, margin=margin,
                           code_mix_ratio=mix,
                           matched=matched.get(best, []))


def style_profile(text: str) -> dict:
    """User romanisation style to mirror in the reply."""
    raw = text or ""
    toks = tokens(raw)
    return {
        "elongated": bool(re.search(r"(.)\1\1", raw.lower())),
        "short": len(toks) <= 6,
        "code_mix": (sum(t in _ENGLISH for t in toks)
                     / max(len(toks), 1)),
        "has_numbers": bool(re.search(r"\d", raw)),
        "names": re.findall(r"\b[A-Z][a-z]{2,}\b", raw),
    }


def reply_instruction(code: str, name: str, user_text: str) -> str:
    """Instruction: answer in the user's romanised style/script."""
    style = style_profile(user_text)
    parts = [
        f"Write in romanized {name} using the Latin alphabet, "
        f"in the same chat spelling style as the user. "
        f"Do not switch to native script.",
        "Keep proper names, numbers, dates, amounts, code and "
        "URLs exactly as written.",
    ]
    if style["code_mix"] >= 0.25:
        parts.append("The user mixes English words; natural "
                     "code-mixing with English terms is fine.")
    if style["short"]:
        parts.append("Keep the reply short and direct, like "
                     "the user's message.")
    return " ".join(parts)
