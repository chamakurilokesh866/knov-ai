"""Server-side task orchestration for chat (v15.4).

The client only sends a prompt.  The server decides the task,
asks for the files/info it needs in a friendly way, waits for the
user's confirmation ("Can I start?"), executes the backend tool
pipeline, and returns the result file in chat with a download.

State machine per session (in server memory, TTL-bound, files are
never written to disk):

    prompt ──► awaiting_files ──(files/text)──► awaiting_confirmation
      │                                              │ yes/start
      └─(files already attached)─────────────────────┤
                                                     ▼
                                              done / cancelled

Instant answer tools (calculator, percentage, EMI, ...) still
answer immediately — confirmation is for file/output tasks, which
is where the user asked for the friendly ask-confirm-do flow.

Multilanguage: replies follow the detected prompt language
(English, all 22 scheduled Indian languages, German).
Confirmation words are recognised in the main languages.  OCR
runs in the browser with Tesseract.js language data; the
extracted text is then processed on the server (cleaning, field
extraction, Unicode PDF).  If a server ``tesseract`` binary with
language data is present it is used instead — checked honestly,
never assumed.  Tesseract has native models for only some
scheduled languages (see TESSERACT_NATIVE below): Nepali (nep)
and Sindhi (snd) among the newest nine; Bodo/Dogri/Konkani/
Maithili fall back to a Devanagari model, Kashmiri to Urdu,
Manipuri to Bengali (Bengali-script Manipuri only — Meitei Mayek
has no model), and Santali/Ol Chiki has no Tesseract model at
all, so OCR for it is not claimed.
"""

from __future__ import annotations

import base64
import functools
import re
import secrets
import shutil
import subprocess
import threading
import time

from .languages import detect_language
from .tools import TOOLS, ToolError, route_prompt, run_tool

TASK_TTL_SECONDS = 30 * 60
MAX_TASKS = 200

# Tesseract language codes (browser OCR + optional server
# tesseract).  Honest split: TESSERACT_NATIVE codes are real
# traineddata models for that language; TESSERACT_SCRIPT_FALLBACK
# codes are a same-script model borrowed for a language Tesseract
# does not train (glyphs read, language model wrong — accuracy
# will be lower and must not be marketed as native OCR).
# Santali (Ol Chiki) has neither: it is absent on purpose.
TESSERACT_NATIVE = {
    "en": "eng", "de": "deu", "hi": "hin", "mr": "mar", "sa": "san",
    "te": "tel", "ta": "tam", "kn": "kan", "ml": "mal", "bn": "ben",
    "as": "asm", "gu": "guj", "pa": "pan", "or": "ori", "ur": "urd",
    "ne": "nep", "sd": "snd",
}
TESSERACT_SCRIPT_FALLBACK = {
    # Devanagari languages with no own model -> Hindi model.
    "brx": "hin", "doi": "hin", "kok": "hin", "mai": "hin",
    # Perso-Arabic Kashmiri -> Urdu model (closest script/vocab).
    "ks": "urd",
    # Bengali-script Manipuri -> Bengali model.  Meitei Mayek
    # script has no Tesseract model; this does not read it.
    "mni": "ben",
    # "sat": no Ol Chiki model exists — deliberately unmapped.
}
TESSERACT_LANGS = {**TESSERACT_NATIVE, **TESSERACT_SCRIPT_FALLBACK}
OCR_LANG_STRING = "+".join(
    ["eng", "deu", "hin", "tel", "tam", "kan", "mal", "mar", "ben",
     "guj", "pan", "ori", "urd", "asm", "san", "nep", "snd"])

# Calculator-family tools answer instantly (no file, no output
# file); everything needing input/output goes through confirm.
_INSTANT_PREFIXES = ("calc_",)

_YES = {
    "yes", "y", "ok", "okay", "start", "go", "go ahead", "confirm",
    "do it", "please start", "yes start", "start now", "proceed",
    "ja", "ja bitte", "starten", "los", "machen",
    "haan", "ha", "theek hai", "shuru karo", "kar do",
    "avunu", "sare", "start cheyyi", "cheyyi",
    "aama", "aamam", "start pannunga", "seiyunga",
    "howdu", "sari", "start maadi",
    "athe", "sheri", "thudanguka",
    "ho", "chalel", "suru kara", "सुरू करा",
    "hya", "thik ache", "shuru korun",
    "haa", "barabar", "sharu karo",
    "hanji", "theek hai ji",
    "han", "thik achi",
    "ji haan", "shuru karein",
    "हो", "हाँ", "हां", "ठीक है", "शुरू करो", "कर दो",
    "అవును", "సరే", "ప్రారంభించు", "చేయి",
    "ஆமாம்", "சரி", "தொடங்கு",
    "ಹೌದು", "ಸರಿ", "ಪ್ರಾರಂಭಿಸು",
    "അതെ", "ശരി", "തുടങ്ങുക",
    "হ্যাঁ", "ঠিক আছে", "শুরু করুন",
    "હા", "બરાબર", "શરૂ કરો",
    "ਹਾਂ", "ਠੀਕ ਹੈ", "ਸ਼ੁਰੂ ਕਰੋ",
    "ହଁ", "ଠିକ୍ ଅଛି", "ଆରମ୍ଭ କରନ୍ତୁ",
    "جی ہاں", "ٹھیک ہے", "شروع کریں",
}
_NO = {
    "no", "n", "cancel", "stop", "don't", "dont", "not now",
    "nein", "abbrechen", "stopp",
    "nahi", "nahin", "band karo", "ruko",
    "kadu", "vaddu", "aapu",
    "illa", "vendam", "niruthu",
    "beda", "nillisi",
    "venda", "niruthuka",
    "nako", "thamb",
    "na", "bondho korun",
    "naa", "bandh karo",
    "nahin ji", "rok do",
    "नहीं", "रुको", "बंद करो",
    "కాదు", "వద్దు", "ఆపు",
    "இல்லை", "வேண்டாம்",
    "ಇಲ್ಲ", "ಬೇಡ",
    "ഇല്ല", "വേണ്ട",
    "না", "বন্ধ করুন",
    "ના", "બંધ કરો",
    "ਨਹੀਂ", "ਰੋਕੋ",
    "ନା", "ବନ୍ଦ କରନ୍ତୁ",
    "نہیں", "روکیں",
}

# Friendly templates.  {tool} = tool name, {files} = file list,
# {need} = what to send.  Keep them short and warm.
_T = {
    "en": {
        "ask_files": "Sure, I can do that for you. Please send {need} here — tap the + button or drag & drop. Once I receive it, I will confirm with you before starting.",
        "ask_text": "Sure, I can do that. Please paste the text here, and I will confirm before starting.",
        "confirm": "Got it: {files}. I will {tool} on the server. Can I start?",
        "confirm_text": "Got your text ({chars} characters). I will {tool} on the server. Can I start?",
        "done": "Done. Your file is ready below — tap Download. Tell me if you want any change.",
        "done_text": "Done. Here is the result below. Tell me if you want any change.",
        "cancelled": "Okay, cancelled. Nothing was processed. Tell me whenever you want to try again.",
        "need_images": "the images (you can send many at once, in order)",
        "need_pdf": "the PDF file",
        "need_file": "the file",
        "need_ocr": "the image or scanned page (any language — Telugu, Hindi, German, English and more)",
        "expired": "That task expired, so I cleared the files for privacy. Please ask again and send the files once more.",
        "working": "Working on it on the server…",
    },
    "de": {
        "ask_files": "Gerne, das mache ich für Sie. Bitte senden Sie {need} hier — über die +-Taste oder per Drag & Drop. Danach frage ich kurz nach, bevor ich starte.",
        "ask_text": "Gerne. Bitte fügen Sie den Text hier ein, danach bestätige ich kurz mit Ihnen.",
        "confirm": "Erhalten: {files}. Ich führe „{tool}“ auf dem Server aus. Kann ich starten?",
        "confirm_text": "Text erhalten ({chars} Zeichen). Ich führe „{tool}“ auf dem Server aus. Kann ich starten?",
        "done": "Fertig. Ihre Datei ist unten bereit — tippen Sie auf Herunterladen.",
        "done_text": "Fertig. Das Ergebnis steht unten.",
        "cancelled": "Okay, abgebrochen. Es wurde nichts verarbeitet.",
        "need_images": "die Bilder (gern mehrere auf einmal, in Reihenfolge)",
        "need_pdf": "die PDF-Datei",
        "need_file": "die Datei",
        "need_ocr": "das Bild oder die gescannte Seite (jede Sprache)",
        "expired": "Diese Aufgabe ist abgelaufen; die Dateien wurden gelöscht. Bitte erneut fragen und senden.",
        "working": "Ich arbeite auf dem Server daran…",
    },
    "hi": {
        "ask_files": "ज़रूर, मैं यह कर दूँगा। कृपया {need} यहाँ भेजिए — + बटन दबाइए या ड्रैग करके डालिए। मिलते ही शुरू करने से पहले मैं आपसे पूछूँगा।",
        "ask_text": "ज़रूर। कृपया टेक्स्ट यहाँ पेस्ट कीजिए, फिर शुरू करने से पहले मैं पूछूँगा।",
        "confirm": "मिल गया: {files}। मैं सर्वर पर {tool} करूँगा। क्या मैं शुरू करूँ?",
        "confirm_text": "आपका टेक्स्ट मिल गया ({chars} अक्षर)। मैं सर्वर पर {tool} करूँगा। क्या मैं शुरू करूँ?",
        "done": "हो गया। आपकी फ़ाइल नीचे तैयार है — Download दबाइए। कोई बदलाव चाहिए तो बताइए।",
        "done_text": "हो गया। परिणाम नीचे है।",
        "cancelled": "ठीक है, रद्द कर दिया। कुछ भी प्रोसेस नहीं हुआ।",
        "need_images": "तस्वीरें (एक साथ कई भेज सकते हैं, क्रम में)",
        "need_pdf": "PDF फ़ाइल",
        "need_file": "फ़ाइल",
        "need_ocr": "तस्वीर या स्कैन किया पेज (किसी भी भाषा में)",
        "expired": "यह काम समय सीमा से बाहर हो गया, फ़ाइलें हटा दीं। कृपया फिर से पूछकर भेजिए।",
        "working": "सर्वर पर काम चल रहा है…",
    },
    "te": {
        "ask_files": "తప్పకుండా, నేను చేస్తాను. దయచేసి {need} ఇక్కడ పంపండి — + బటన్ నొక్కండి లేదా డ్రాగ్ చేసి వేయండి. అందిన తర్వాత ప్రారంభించే ముందు మిమ్మల్ని అడుగుతాను.",
        "ask_text": "తప్పకుండా. దయచేసి టెక్స్ట్ ఇక్కడ పేస్ట్ చేయండి, తర్వాత ప్రారంభించే ముందు అడుగుతాను.",
        "confirm": "అందింది: {files}. సర్వర్‌లో {tool} చేస్తాను. ప్రారంభించనా?",
        "confirm_text": "మీ టెక్స్ట్ అందింది ({chars} అక్షరాలు). సర్వర్‌లో {tool} చేస్తాను. ప్రారంభించనా?",
        "done": "అయిపోయింది. మీ ఫైల్ కింద సిద్ధంగా ఉంది — Download నొక్కండి. మార్పు కావాలంటే చెప్పండి.",
        "done_text": "అయిపోయింది. ఫలితం కింద ఉంది.",
        "cancelled": "సరే, రద్దు చేశాను. ఏదీ ప్రాసెస్ కాలేదు.",
        "need_images": "చిత్రాలు (ఒకేసారి చాలా పంపవచ్చు, వరుసలో)",
        "need_pdf": "PDF ఫైల్",
        "need_file": "ఫైల్",
        "need_ocr": "చిత్రం లేదా స్కాన్ చేసిన పేజీ (ఏ భాష అయినా)",
        "expired": "ఈ పని గడువు ముగిసింది, ఫైళ్లు తొలగించాను. దయచేసి మళ్లీ అడిగి పంపండి.",
        "working": "సర్వర్‌లో పని జరుగుతోంది…",
    },
    "ta": {
        "ask_files": "நிச்சயமாக, நான் செய்கிறேன். தயவுசெய்து {need} இங்கே அனுப்புங்கள் — + பொத்தானை அழுத்தவும் அல்லது இழுத்து விடவும். கிடைத்ததும் தொடங்கும் முன் கேட்பேன்.",
        "ask_text": "நிச்சயமாக. உரையை இங்கே ஒட்டுங்கள், தொடங்கும் முன் கேட்பேன்.",
        "confirm": "கிடைத்தது: {files}. சர்வரில் {tool} செய்வேன். தொடங்கலாமா?",
        "confirm_text": "உங்கள் உரை கிடைத்தது ({chars} எழுத்துகள்). சர்வரில் {tool} செய்வேன். தொடங்கலாமா?",
        "done": "முடிந்தது. உங்கள் கோப்பு கீழே தயார் — Download அழுத்துங்கள்.",
        "done_text": "முடிந்தது. முடிவு கீழே உள்ளது.",
        "cancelled": "சரி, ரத்து செய்தேன். எதுவும் செயலாக்கப்படவில்லை.",
        "need_images": "படங்கள் (பலவற்றை ஒரே நேரத்தில், வரிசையில்)",
        "need_pdf": "PDF கோப்பு",
        "need_file": "கோப்பு",
        "need_ocr": "படம் அல்லது ஸ்கேன் செய்த பக்கம் (எந்த மொழியும்)",
        "expired": "இந்த வேலை காலாவதியானது, கோப்புகளை நீக்கினேன். மீண்டும் கேட்டு அனுப்புங்கள்.",
        "working": "சர்வரில் வேலை நடக்கிறது…",
    },
    "kn": {
        "ask_files": "ಖಂಡಿತ, ನಾನು ಮಾಡುತ್ತೇನೆ. ದಯವಿಟ್ಟು {need} ಇಲ್ಲಿ ಕಳುಹಿಸಿ — + ಬಟನ್ ಒತ್ತಿ ಅಥವಾ ಎಳೆದು ಹಾಕಿ. ಸಿಕ್ಕ ನಂತರ ಪ್ರಾರಂಭಿಸುವ ಮೊದಲು ಕೇಳುತ್ತೇನೆ.",
        "ask_text": "ಖಂಡಿತ. ಪಠ್ಯವನ್ನು ಇಲ್ಲಿ ಅಂಟಿಸಿ, ಪ್ರಾರಂಭಿಸುವ ಮೊದಲು ಕೇಳುತ್ತೇನೆ.",
        "confirm": "ಸಿಕ್ಕಿದೆ: {files}. ಸರ್ವರ್‌ನಲ್ಲಿ {tool} ಮಾಡುತ್ತೇನೆ. ಪ್ರಾರಂಭಿಸಲೇ?",
        "confirm_text": "ನಿಮ್ಮ ಪಠ್ಯ ಸಿಕ್ಕಿದೆ ({chars} ಅಕ್ಷರಗಳು). ಸರ್ವರ್‌ನಲ್ಲಿ {tool} ಮಾಡುತ್ತೇನೆ. ಪ್ರಾರಂಭಿಸಲೇ?",
        "done": "ಆಯಿತು. ನಿಮ್ಮ ಫೈಲ್ ಕೆಳಗೆ ಸಿದ್ಧ — Download ಒತ್ತಿ.",
        "done_text": "ಆಯಿತು. ಫಲಿತಾಂಶ ಕೆಳಗೆ ಇದೆ.",
        "cancelled": "ಸರಿ, ರದ್ದು ಮಾಡಿದೆ. ಏನೂ ಪ್ರಕ್ರಿಯೆ ಆಗಲಿಲ್ಲ.",
        "need_images": "ಚಿತ್ರಗಳು (ಒಂದೇ ಬಾರಿ ಹಲವು, ಕ್ರಮದಲ್ಲಿ)",
        "need_pdf": "PDF ಫೈಲ್",
        "need_file": "ಫೈಲ್",
        "need_ocr": "ಚಿತ್ರ ಅಥವಾ ಸ್ಕ್ಯಾನ್ ಮಾಡಿದ ಪುಟ (ಯಾವ ಭಾಷೆಯಾದರೂ)",
        "expired": "ಈ ಕೆಲಸದ ಅವಧಿ ಮುಗಿಯಿತು, ಫೈಲ್‌ಗಳನ್ನು ತೆಗೆದೆ. ಮತ್ತೆ ಕೇಳಿ ಕಳುಹಿಸಿ.",
        "working": "ಸರ್ವರ್‌ನಲ್ಲಿ ಕೆಲಸ ನಡೆಯುತ್ತಿದೆ…",
    },
    "ml": {
        "ask_files": "തീർച്ചയായും, ഞാൻ ചെയ്യാം. ദയവായി {need} ഇവിടെ അയയ്ക്കുക — + ബട്ടൺ അമർത്തുക അല്ലെങ്കിൽ വലിച്ചിടുക. കിട്ടിയാൽ തുടങ്ങുന്നതിന് മുമ്പ് ചോദിക്കും.",
        "ask_text": "തീർച്ചയായും. വാചകം ഇവിടെ ഒട്ടിക്കുക, തുടങ്ങുന്നതിന് മുമ്പ് ചോദിക്കും.",
        "confirm": "കിട്ടി: {files}. സെർവറിൽ {tool} ചെയ്യും. തുടങ്ങാമോ?",
        "confirm_text": "നിങ്ങളുടെ വാചകം കിട്ടി ({chars} അക്ഷരങ്ങൾ). സെർവറിൽ {tool} ചെയ്യും. തുടങ്ങാമോ?",
        "done": "കഴിഞ്ഞു. നിങ്ങളുടെ ഫയൽ താഴെ തയ്യാർ — Download അമർത്തുക.",
        "done_text": "കഴിഞ്ഞു. ഫലം താഴെയുണ്ട്.",
        "cancelled": "ശരി, റദ്ദാക്കി. ഒന്നും പ്രോസസ്സ് ചെയ്തില്ല.",
        "need_images": "ചിത്രങ്ങൾ (ഒരുമിച്ച് പലതും, ക്രമത്തിൽ)",
        "need_pdf": "PDF ഫയൽ",
        "need_file": "ഫയൽ",
        "need_ocr": "ചിത്രം അല്ലെങ്കിൽ സ്കാൻ ചെയ്ത പേജ് (ഏത് ഭാഷയും)",
        "expired": "ഈ ജോലി കാലഹരണപ്പെട്ടു, ഫയലുകൾ നീക്കി. വീണ്ടും ചോദിച്ച് അയയ്ക്കുക.",
        "working": "സെർവറിൽ ജോലി നടക്കുന്നു…",
    },
    "mr": {
        "ask_files": "नक्की, मी करतो. कृपया {need} इथे पाठवा — + बटण दाबा किंवा ड्रॅग करून टाका. मिळाल्यावर सुरू करण्यापूर्वी मी विचारेन.",
        "ask_text": "नक्की. मजकूर इथे पेस्ट करा, सुरू करण्यापूर्वी मी विचारेन.",
        "confirm": "मिळाले: {files}. सर्व्हरवर {tool} करेन. सुरू करू का?",
        "confirm_text": "तुमचा मजकूर मिळाला ({chars} अक्षरे). सर्व्हरवर {tool} करेन. सुरू करू का?",
        "done": "झाले. तुमची फाइल खाली तयार आहे — Download दाबा.",
        "done_text": "झाले. निकाल खाली आहे.",
        "cancelled": "ठीक आहे, रद्द केले. काहीही प्रोसेस झाले नाही.",
        "need_images": "प्रतिमा (एकाच वेळी अनेक, क्रमाने)",
        "need_pdf": "PDF फाइल",
        "need_file": "फाइल",
        "need_ocr": "प्रतिमा किंवा स्कॅन केलेले पान (कोणतीही भाषा)",
        "expired": "हे काम मुदत संपले, फाइल्स काढल्या. पुन्हा विचारून पाठवा.",
        "working": "सर्व्हरवर काम चालू आहे…",
    },
    "bn": {
        "ask_files": "অবশ্যই, আমি করে দিচ্ছি। অনুগ্রহ করে {need} এখানে পাঠান — + বোতাম চাপুন বা টেনে ছাড়ুন। পেলে শুরু করার আগে জিজ্ঞেস করব।",
        "ask_text": "অবশ্যই। লেখাটি এখানে পেস্ট করুন, শুরু করার আগে জিজ্ঞেস করব।",
        "confirm": "পেয়েছি: {files}। সার্ভারে {tool} করব। শুরু করব?",
        "confirm_text": "আপনার লেখা পেয়েছি ({chars} অক্ষর)। সার্ভারে {tool} করব। শুরু করব?",
        "done": "হয়ে গেছে। আপনার ফাইল নিচে তৈরি — Download চাপুন।",
        "done_text": "হয়ে গেছে। ফলাফল নিচে আছে।",
        "cancelled": "ঠিক আছে, বাতিল করলাম। কিছুই প্রসেস হয়নি।",
        "need_images": "ছবিগুলো (একসাথে অনেক, ক্রমে)",
        "need_pdf": "PDF ফাইল",
        "need_file": "ফাইল",
        "need_ocr": "ছবি বা স্ক্যান করা পৃষ্ঠা (যেকোনো ভাষা)",
        "expired": "এই কাজের মেয়াদ শেষ, ফাইল মুছে দিয়েছি। আবার জিজ্ঞেস করে পাঠান।",
        "working": "সার্ভারে কাজ চলছে…",
    },
    "gu": {
        "ask_files": "ચોક્કસ, હું કરી આપું. કૃપા કરીને {need} અહીં મોકલો — + બટન દબાવો અથવા ખેંચીને મૂકો. મળ્યા પછી શરૂ કરતાં પહેલાં પૂછીશ.",
        "ask_text": "ચોક્કસ. લખાણ અહીં પેસ્ટ કરો, શરૂ કરતાં પહેલાં પૂછીશ.",
        "confirm": "મળ્યું: {files}. સર્વર પર {tool} કરીશ. શરૂ કરું?",
        "confirm_text": "તમારું લખાણ મળ્યું ({chars} અક્ષરો). સર્વર પર {tool} કરીશ. શરૂ કરું?",
        "done": "થઈ ગયું. તમારી ફાઇલ નીચે તૈયાર છે — Download દબાવો.",
        "done_text": "થઈ ગયું. પરિણામ નીચે છે.",
        "cancelled": "બરાબર, રદ કર્યું. કંઈ પ્રોસેસ થયું નથી.",
        "need_images": "છબીઓ (એકસાથે ઘણી, ક્રમમાં)",
        "need_pdf": "PDF ફાઇલ",
        "need_file": "ફાઇલ",
        "need_ocr": "છબી અથવા સ્કેન કરેલું પાનું (કોઈપણ ભાષા)",
        "expired": "આ કામની મુદત પૂરી થઈ, ફાઇલો કાઢી નાખી. ફરી પૂછીને મોકલો.",
        "working": "સર્વર પર કામ ચાલે છે…",
    },
    "pa": {
        "ask_files": "ਜ਼ਰੂਰ, ਮੈਂ ਕਰ ਦਿੰਦਾ ਹਾਂ। ਕਿਰਪਾ ਕਰਕੇ {need} ਇੱਥੇ ਭੇਜੋ — + ਬਟਨ ਦਬਾਓ ਜਾਂ ਖਿੱਚ ਕੇ ਸੁੱਟੋ। ਮਿਲਣ ਤੇ ਸ਼ੁਰੂ ਕਰਨ ਤੋਂ ਪਹਿਲਾਂ ਪੁੱਛਾਂਗਾ।",
        "ask_text": "ਜ਼ਰੂਰ। ਲਿਖਤ ਇੱਥੇ ਪੇਸਟ ਕਰੋ, ਸ਼ੁਰੂ ਕਰਨ ਤੋਂ ਪਹਿਲਾਂ ਪੁੱਛਾਂਗਾ।",
        "confirm": "ਮਿਲ ਗਿਆ: {files}। ਸਰਵਰ ਤੇ {tool} ਕਰਾਂਗਾ। ਸ਼ੁਰੂ ਕਰਾਂ?",
        "confirm_text": "ਤੁਹਾਡੀ ਲਿਖਤ ਮਿਲ ਗਈ ({chars} ਅੱਖਰ)। ਸਰਵਰ ਤੇ {tool} ਕਰਾਂਗਾ। ਸ਼ੁਰੂ ਕਰਾਂ?",
        "done": "ਹੋ ਗਿਆ। ਤੁਹਾਡੀ ਫਾਈਲ ਹੇਠਾਂ ਤਿਆਰ ਹੈ — Download ਦਬਾਓ।",
        "done_text": "ਹੋ ਗਿਆ। ਨਤੀਜਾ ਹੇਠਾਂ ਹੈ।",
        "cancelled": "ਠੀਕ ਹੈ, ਰੱਦ ਕਰ ਦਿੱਤਾ। ਕੁਝ ਵੀ ਪ੍ਰੋਸੈਸ ਨਹੀਂ ਹੋਇਆ।",
        "need_images": "ਤਸਵੀਰਾਂ (ਇਕੱਠੀਆਂ ਕਈ, ਕ੍ਰਮ ਵਿੱਚ)",
        "need_pdf": "PDF ਫਾਈਲ",
        "need_file": "ਫਾਈਲ",
        "need_ocr": "ਤਸਵੀਰ ਜਾਂ ਸਕੈਨ ਕੀਤਾ ਪੰਨਾ (ਕੋਈ ਵੀ ਭਾਸ਼ਾ)",
        "expired": "ਇਹ ਕੰਮ ਮਿਆਦ ਖਤਮ ਹੋ ਗਿਆ, ਫਾਈਲਾਂ ਹਟਾ ਦਿੱਤੀਆਂ। ਫਿਰ ਪੁੱਛ ਕੇ ਭੇਜੋ।",
        "working": "ਸਰਵਰ ਤੇ ਕੰਮ ਚੱਲ ਰਿਹਾ ਹੈ…",
    },
    "or": {
        "ask_files": "ନିଶ୍ଚୟ, ମୁଁ କରିଦେବି। ଦୟାକରି {need} ଏଠାରେ ପଠାନ୍ତୁ — + ବଟନ୍ ଦବାନ୍ତୁ କିମ୍ବା ଟାଣି ଛାଡ଼ନ୍ତୁ। ମିଳିଲେ ଆରମ୍ଭ ପୂର୍ବରୁ ପଚାରିବି।",
        "ask_text": "ନିଶ୍ଚୟ। ଲେଖା ଏଠାରେ ପେଷ୍ଟ କରନ୍ତୁ, ଆରମ୍ଭ ପୂର୍ବରୁ ପଚାରିବି।",
        "confirm": "ମିଳିଲା: {files}। ସର୍ଭରରେ {tool} କରିବି। ଆରମ୍ଭ କରିବି?",
        "confirm_text": "ଆପଣଙ୍କ ଲେଖା ମିଳିଲା ({chars} ଅକ୍ଷର)। ସର୍ଭରରେ {tool} କରିବି। ଆରମ୍ଭ କରିବି?",
        "done": "ହୋଇଗଲା। ଆପଣଙ୍କ ଫାଇଲ୍ ତଳେ ପ୍ରସ୍ତୁତ — Download ଦବାନ୍ତୁ।",
        "done_text": "ହୋଇଗଲା। ଫଳାଫଳ ତଳେ ଅଛି।",
        "cancelled": "ଠିକ୍ ଅଛି, ବାତିଲ କଲି। କିଛି ପ୍ରୋସେସ୍ ହେଲା ନାହିଁ।",
        "need_images": "ଛବିଗୁଡ଼ିକ (ଏକାସାଙ୍ଗରେ ଅନେକ, କ୍ରମରେ)",
        "need_pdf": "PDF ଫାଇଲ୍",
        "need_file": "ଫାଇଲ୍",
        "need_ocr": "ଛବି କିମ୍ବା ସ୍କାନ୍ ପୃଷ୍ଠା (ଯେକୌଣସି ଭାଷା)",
        "expired": "ଏହି କାମ ମିଆଦ ସରିଲା, ଫାଇଲ୍ ହଟାଇଲି। ପୁଣି ପଚାରି ପଠାନ୍ତୁ।",
        "working": "ସର୍ଭରରେ କାମ ଚାଲିଛି…",
    },
    "ur": {
        "ask_files": "ضرور، میں کر دیتا ہوں۔ براہ کرم {need} یہاں بھیجیں — + بٹن دبائیں یا گھسیٹ کر چھوڑیں۔ ملنے پر شروع کرنے سے پہلے پوچھوں گا۔",
        "ask_text": "ضرور۔ متن یہاں پیسٹ کریں، شروع کرنے سے پہلے پوچھوں گا۔",
        "confirm": "مل گیا: {files}۔ سرور پر {tool} کروں گا۔ کیا شروع کروں؟",
        "confirm_text": "آپ کا متن مل گیا ({chars} حروف)۔ سرور پر {tool} کروں گا۔ کیا شروع کروں؟",
        "done": "ہو گیا۔ آپ کی فائل نیچے تیار ہے — Download دبائیں۔",
        "done_text": "ہو گیا۔ نتیجہ نیچے ہے۔",
        "cancelled": "ٹھیک ہے، منسوخ کر دیا۔ کچھ بھی پروسیس نہیں ہوا۔",
        "need_images": "تصاویر (ایک ساتھ کئی، ترتیب میں)",
        "need_pdf": "PDF فائل",
        "need_file": "فائل",
        "need_ocr": "تصویر یا اسکین شدہ صفحہ (کوئی بھی زبان)",
        "expired": "یہ کام میعاد ختم ہو گیا، فائلیں ہٹا دیں۔ دوبارہ پوچھ کر بھیجیں۔",
        "working": "سرور پر کام جاری ہے…",
    },
}
_T["as"] = _T["bn"]
_T["sa"] = _T["hi"]

# Romanized task templates: a Latin-script prompt ("naa images tho
# pdf cheyyi") must not be answered in native script.
_T_LATN = {
    "te": {"ask_files": "Tappakunda, nenu chestaanu. Dayachesi {need} ikkada pampandi — + button nokkandi leda drag chesi veyyandi. Andina tarvata praarambhinche mundu mimmalni adugutaanu.",
           "ask_text": "Tappakunda. Dayachesi text ikkada paste cheyyandi, tarvata praarambhinche mundu adugutaanu.",
           "confirm": "Andindi: {files}. Server lo {tool} chestaanu. Praarambhinchanaa?",
           "confirm_text": "Mee text andindi ({chars} aksharaalu). Server lo {tool} chestaanu. Praarambhinchanaa?",
           "done": "Ayipoyindi. Mee file kinda siddham — Download nokkandi. Maarpu kaavaalante cheppandi.",
           "done_text": "Ayipoyindi. Phalitam kinda undi.",
           "cancelled": "Sare, raddhu chesaanu. Edi process kaaledu.",
           "need_images": "chitraalu (okesari chaala pampavachu, varusalo)",
           "need_pdf": "PDF file", "need_file": "file",
           "need_ocr": "chitram leda scan chesina peji (e bhaasha ayina)",
           "expired": "Ee pani gaduvu mugisindi, files tholaginchaanu. Dayachesi malli adigi pampandi.",
           "working": "Server lo pani jarugutondi…"},
    "hi": {"ask_files": "Zaroor, main yeh kar dunga. Kripya {need} yahan bhejiye — + button dabaiye ya drag karke daaliye. Milte hi shuru karne se pehle main aapse poochhunga.",
           "ask_text": "Zaroor. Kripya text yahan paste keejiye, phir shuru karne se pehle main poochhunga.",
           "confirm": "Mil gaya: {files}. Main server par {tool} karunga. Kya main shuru karun?",
           "confirm_text": "Aapka text mil gaya ({chars} akshar). Main server par {tool} karunga. Kya main shuru karun?",
           "done": "Ho gaya. Aapki file neeche taiyaar hai — Download dabaiye. Koi badlaav chahiye to bataiye.",
           "done_text": "Ho gaya. Parinaam neeche hai.",
           "cancelled": "Theek hai, radd kar diya. Kuchh bhi process nahi hua.",
           "need_images": "tasveeren (ek saath kai bhej sakte hain, kram mein)",
           "need_pdf": "PDF file", "need_file": "file",
           "need_ocr": "tasveer ya scan kiya page (kisi bhi bhasha mein)",
           "expired": "Yeh kaam samay seema se baahar ho gaya, files hata deen. Kripya phir se poochh kar bhejiye.",
           "working": "Server par kaam chal raha hai…"},
}
# Other romanized Indic languages share the English task wording
# rather than native script the user did not type in.
for _code in ("ta", "kn", "ml", "mr", "bn", "gu", "pa", "ur"):
    _T_LATN.setdefault(_code, _T["en"])


def _t(lang: str, key: str, script: str | None = None, **kw) -> str:
    table = _T_LATN if script == "Latn" else _T
    tpl = table.get(lang, _T["en"]).get(key) or _T["en"][key]
    return tpl.format(**kw) if kw else tpl


def is_yes(text: str) -> bool:
    cleaned = re.sub(r"[.!।\s]+$", "", (text or "").strip().lower())
    return cleaned in _YES or cleaned.startswith(
        ("yes ", "ok ", "start ", "go ahead", "haan ", "avunu ",
         "ja ", "theek hai", "sare ", "sari "))


def is_no(text: str) -> bool:
    cleaned = re.sub(r"[.!।\s]+$", "", (text or "").strip().lower())
    return cleaned in _NO


_OCR_RE = re.compile(
    r"\b(ocr|extract (the )?text from|read (the |this )?(text|image|"
    r"photo|scan)|scan (this|the)|text from (this|the) (image|photo|"
    r"scan|picture)|image to text|photo to text)\b", re.I)
_PDF_IMAGES_RE = re.compile(
    r"(pdf.{0,40}(image|photo|picture|scan)s?|"
    r"(image|photo|picture|scan)s?.{0,40}pdf|"
    r"make (a |the )?pdf|create (a |the )?pdf|pdf (bana|banado|"
    r"cheyyi|kavali|chahiye))", re.I)


def detect_task(prompt: str, filenames: list[str] | None = None):
    """Return route dict for a file/output task, or None.

    Instant calculator-style tools return None here (they answer
    immediately in chat, no confirmation round-trip).
    """
    text = (prompt or "").strip()
    if not text:
        return None
    if _OCR_RE.search(text):
        return {"tool_id": "ocr_extract", "tool_name": "OCR text "
                "extraction", "category": "PDF & Documents",
                "confidence": 0.95, "params": {}, "requires": ["files"],
                "accepts": ["files"], "reason": "OCR request",
                "special": "ocr"}
    route = route_prompt(text, filenames or [])
    if route is None and _PDF_IMAGES_RE.search(text) and re.search(
            r"image|photo|picture|scan|meri|naa|my", text, re.I):
        route = {"tool_id": "images_to_pdf", "tool_name": "Images to "
                 "PDF", "category": "PDF & Documents",
                 "confidence": 0.9, "params": {}, "requires": ["files"],
                 "accepts": ["files"], "reason": "PDF from images"}
    if route is None:
        return None
    if route["tool_id"].startswith(_INSTANT_PREFIXES):
        return None
    tool = TOOLS.get(route["tool_id"])
    if tool is None:
        return None
    # Only orchestrate tasks needing input or producing a file;
    # pure text answers keep the instant path.
    if "files" not in tool.requires and "text" not in tool.requires:
        return None
    route = dict(route)
    route["requires"] = list(tool.requires)
    route["accepts"] = list(tool.accepts)
    return route


class Task:
    __slots__ = ("id", "session_key", "route", "prompt", "language",
                 "script",
                 "state", "files", "text", "secondary_text", "params",
                 "ocr_text", "created", "result")

    def __init__(self, session_key, route, prompt, language,
                 script=None):
        self.id = "task-" + secrets.token_hex(8)
        self.session_key = session_key
        self.route = route
        self.prompt = prompt
        self.language = language
        self.script = script
        self.state = "awaiting_files"
        self.files: list[dict] = []
        self.text = ""
        self.secondary_text = ""
        self.params = dict(route.get("params") or {})
        self.ocr_text = ""
        self.created = time.time()
        self.result = None

    @property
    def tool_id(self):
        return self.route["tool_id"]

    @property
    def tool_name(self):
        return self.route.get("tool_name") or self.tool_id

    def needs_files(self) -> bool:
        return "files" in (self.route.get("requires") or [])

    def needs_text(self) -> bool:
        return ("text" in (self.route.get("requires") or [])
                and not self.needs_files())

    def ready(self) -> bool:
        if self.needs_files():
            return bool(self.files) or bool(self.ocr_text.strip())
        if self.needs_text():
            return bool(self.text.strip()) or bool(self.files)
        return True

    def need_label(self) -> str:
        lang = self.language
        if self.tool_id == "ocr_extract":
            return _t(lang, "need_ocr", self.script)
        if self.tool_id == "images_to_pdf":
            return _t(lang, "need_images", self.script)
        tool = TOOLS.get(self.tool_id)
        if tool and tool.category == "PDF & Documents":
            return _t(lang, "need_pdf", self.script)
        return _t(lang, "need_file", self.script)

    def public(self) -> dict:
        return {
            "id": self.id, "state": self.state,
            "tool_id": self.tool_id, "tool_name": self.tool_name,
            "language": self.language,
            "needs": ("files" if self.needs_files()
                      else "text" if self.needs_text() else "none"),
            "files": [{"filename": f.get("filename") or "file",
                       "size": _b64_size(f.get("content_base64") or "")}
                      for f in self.files],
            "ocr_languages": OCR_LANG_STRING,
            "actions": (["add_files", "cancel"]
                        if self.state == "awaiting_files"
                        else ["start", "add_files", "cancel"]
                        if self.state == "awaiting_confirmation"
                        else []),
        }

    def ask_message(self) -> str:
        if self.needs_text():
            return _t(self.language, "ask_text", self.script)
        return _t(self.language, "ask_files", self.script,
                      need=self.need_label())

    def confirm_message(self) -> str:
        if self.files:
            names = ", ".join(
                f"{f.get('filename') or 'file'} "
                f"({_b64_size(f.get('content_base64') or '') // 1024} KB)"
                for f in self.files)
            return _t(self.language, "confirm", self.script,
                      files=names, tool=self.tool_name)
        if self.ocr_text.strip():
            return _t(self.language, "confirm_text", self.script,
                      chars=len(self.ocr_text), tool=self.tool_name)
        return _t(self.language, "confirm_text", self.script,
                  chars=len(self.text), tool=self.tool_name)


def _b64_size(value: str) -> int:
    try:
        return len(base64.b64decode(value, validate=False))
    except Exception:
        return 0


class TaskStore:
    """In-memory tasks keyed by session; one active task/session."""

    def __init__(self):
        self._lock = threading.Lock()
        self._by_session: dict[str, Task] = {}
        self._by_id: dict[str, Task] = {}

    def _prune(self):
        now = time.time()
        for task in list(self._by_id.values()):
            if now - task.created > TASK_TTL_SECONDS:
                self._drop(task)
        while len(self._by_id) > MAX_TASKS:
            oldest = min(self._by_id.values(), key=lambda t: t.created)
            self._drop(oldest)

    def _drop(self, task: Task):
        self._by_id.pop(task.id, None)
        if self._by_session.get(task.session_key) is task:
            self._by_session.pop(task.session_key, None)
        task.files = []
        task.ocr_text = ""

    def create(self, session_key: str, route: dict, prompt: str,
               language: str | None = None,
               script: str | None = None) -> Task:
        with self._lock:
            self._prune()
            old = self._by_session.get(session_key)
            if old is not None:
                self._drop(old)
            lang = language or detect_language(prompt)
            if script is None and lang not in ("en", "de") and \
                    not any(ord(c) > 0x250 for c in prompt):
                script = "Latn"
            task = Task(session_key, route, prompt, lang, script)
            self._by_session[session_key] = task
            self._by_id[task.id] = task
            return task

    def active(self, session_key: str) -> Task | None:
        with self._lock:
            self._prune()
            task = self._by_session.get(session_key)
            if task is not None and task.state in (
                    "awaiting_files", "awaiting_confirmation"):
                return task
            return None

    def get(self, task_id: str, session_key: str) -> Task | None:
        with self._lock:
            self._prune()
            task = self._by_id.get(task_id or "")
            if task is None or task.session_key != session_key:
                return None
            return task

    def finish(self, task: Task, state: str):
        with self._lock:
            task.state = state
            if self._by_session.get(task.session_key) is task:
                self._by_session.pop(task.session_key, None)
            # Keep the record briefly for status checks, drop bytes.
            task.files = []
            task.ocr_text = ""


@functools.lru_cache(maxsize=1)
def server_tesseract_langs() -> list[str]:
    """Installed server tesseract languages, [] when unavailable."""
    exe = shutil.which("tesseract")
    if not exe:
        return []
    try:
        out = subprocess.run([exe, "--list-langs"], capture_output=True,
                             text=True, timeout=10)
        lines = [ln.strip() for ln in out.stdout.splitlines()[1:]
                 if ln.strip()]
        return lines
    except Exception:
        return []


def ocr_lang_choice(language: str, installed: list[str]) -> str:
    """Tesseract -l value for a WiseNtry language.

    Indic scripts run single-language: adding eng measurably hurts
    (Telugu letters 90.3% tel-only vs 80.5% tel+eng on 29 scanned
    pages, brasspage.com Telugu OCR test, 2026-11). Latin-script
    German/English documents commonly mix both, so deu+eng.
    """
    if language not in TESSERACT_LANGS:
        # No native or same-script model (e.g. Santali/Ol Chiki):
        # English-only is an explicit fallback, never a claim
        # that the script was read.
        return "eng" if "eng" in installed else ""
    primary = TESSERACT_LANGS[language]
    if primary in ("eng", "deu"):
        wanted = ["deu", "eng"] if primary == "deu" else ["eng", "deu"]
    else:
        wanted = [primary]
    use = [lang for lang in wanted if lang in installed]
    if not use and "eng" in installed:
        use = ["eng"]
    return "+".join(use)


def _preprocess_for_ocr(raw: bytes) -> bytes:
    """Grayscale + upscale small images to ~300 DPI equivalent."""
    try:
        import io

        from PIL import Image

        img = Image.open(io.BytesIO(raw))
        img = img.convert("L")
        if max(img.size) < 2000:
            scale = min(3.0, 2000 / max(1, max(img.size)))
            img = img.resize(
                (int(img.size[0] * scale), int(img.size[1] * scale)),
                Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        return raw


def _server_ocr(files: list[dict], language: str) -> str:
    """OCR image bytes with server tesseract when really present."""
    langs = server_tesseract_langs()
    if not langs:
        return ""
    use = ocr_lang_choice(language, langs)
    if not use:
        return ""
    exe = shutil.which("tesseract")
    texts = []
    for item in files[:10]:
        try:
            raw = base64.b64decode(item.get("content_base64") or "")
        except Exception:
            continue
        try:
            proc = subprocess.run(
                [exe, "stdin", "stdout", "-l", use,
                 "--oem", "1", "--psm", "3", "--dpi", "300",
                 "-c", "preserve_interword_spaces=1"],
                input=_preprocess_for_ocr(raw),
                capture_output=True, timeout=120)
            if proc.returncode == 0:
                texts.append(proc.stdout.decode("utf-8", "replace"))
        except Exception:
            continue
    return "\n\n".join(t.strip() for t in texts if t.strip())


def execute_task(task: Task) -> dict:
    """Run the confirmed backend pipeline. Returns tool-result dict."""
    if task.tool_id == "ocr_extract":
        return _execute_ocr(task)
    payload = {
        "tool_id": task.tool_id, "prompt": task.prompt,
        "text": task.text, "secondary_text": task.secondary_text,
        "files": task.files, "params": task.params,
    }
    result = run_tool(payload)
    if task.tool_id == "images_to_pdf" and (
            task.text.strip() or task.params.get("title")):
        result = _prepend_caption_page(task, result)
    return result


def _prepend_caption_page(task: Task, result: dict) -> dict:
    """Add a Unicode title/caption page before the image pages."""
    file_info = result.get("file") or {}
    if not file_info.get("content_base64"):
        return result
    try:
        import io

        from pypdf import PdfReader, PdfWriter

        from .unicode_pdf import make_unicode_pdf
        title = str(task.params.get("title") or "WiseNtry PDF")[:200]
        caption = make_unicode_pdf(title, task.text.strip())
        writer = PdfWriter()
        for page in PdfReader(io.BytesIO(caption)).pages:
            writer.add_page(page)
        raw = base64.b64decode(file_info["content_base64"])
        for page in PdfReader(io.BytesIO(raw)).pages:
            writer.add_page(page)
        buf = io.BytesIO()
        writer.write(buf)
        data = buf.getvalue()
        result = dict(result)
        result["file"] = {
            **file_info, "size": len(data),
            "content_base64": base64.b64encode(data).decode("ascii"),
        }
        result["text"] = (result.get("text") or "") + (
            " Added a multilingual title/caption page.")
    except Exception:
        pass  # image PDF itself is still valid; never fake the page
    return result


def _execute_ocr(task: Task) -> dict:
    from .doc_tools import extract_fields
    from .uploads import clean_ocr_text

    text = task.ocr_text.strip()
    method = "browser Tesseract.js OCR (" + OCR_LANG_STRING + \
             ") + server cleaning/field extraction"
    if not text and task.files:
        text = _server_ocr(task.files, task.language)
        method = "server tesseract OCR + cleaning/field extraction"
    if not text:
        raise ToolError(
            "OCR text was not received. Please send the image again "
            "so it can be read in your browser (OCR models: "
            + OCR_LANG_STRING + "), or paste the text.",
            code="ocr_text_missing")
    cleaned = clean_ocr_text(text)
    fields = extract_fields(cleaned)
    from .features import export_pdf
    pdf = export_pdf("OCR text", cleaned)
    return {
        "ok": True,
        "text": cleaned[:8000],
        "data": {"fields": fields, "characters": len(cleaned),
                 "language": detect_language(cleaned),
                 "ocr_languages": OCR_LANG_STRING},
        "method": method,
        "warnings": [],
        "file": {
            "filename": "wisentry-ocr-text.pdf",
            "mime": "application/pdf", "size": len(pdf),
            "content_base64": base64.b64encode(pdf).decode("ascii"),
        },
    }


def done_message(task: Task, result: dict) -> str:
    key = "done" if result.get("file") else "done_text"
    return _t(task.language, key, task.script)


def cancelled_message(task: Task) -> str:
    return _t(task.language, "cancelled", task.script)


__all__ = ["Task", "TaskStore", "detect_task", "execute_task",
           "is_yes", "is_no", "done_message", "cancelled_message",
           "TESSERACT_LANGS", "TESSERACT_NATIVE",
           "TESSERACT_SCRIPT_FALLBACK", "OCR_LANG_STRING",
           "server_tesseract_langs", "ocr_lang_choice",
           "TASK_TTL_SECONDS"]
