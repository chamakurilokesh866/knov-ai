"""22 scheduled Indian languages + English + German upgrade.

Covers the nine added languages (brx/doi/ks/kok/mai/mni/ne/sat/sd):
picker metadata, deterministic + shared-script + romanized
detection, explicit mentions, templates/abstain/apology in native
and romanized form, reply-language/script instruction wiring,
LID honesty (only sd has a model label), OCR honesty (only nep/snd
are native Tesseract models among the nine), PDF font gaps
(Meitei Mayek / Ol Chiki have no bundled font) and the held-out
smoke eval set shape.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from rag.languages import (
    INDIAN_LANGUAGE_CODES, LANGUAGE_CODES, LANGUAGES, abstain_message,
    apology_text, detect_language, has_apology, mentioned_language,
    public_languages, resolve_reply_language,
    resolve_reply_language_detail, script_instruction, script_ok,
    suggestions_for, template, tts_locale)
from rag.router import classify

NEW = ("brx", "doi", "ks", "kok", "mai", "mni", "ne", "sat", "sd")
SCHEDULED_22 = {
    "hi", "te", "ta", "kn", "ml", "mr", "bn", "gu", "pa", "or",
    "as", "ur", "mai", "ks", "sat", "ne", "doi", "kok", "mni",
    "sd", "brx", "sa"}


class PickerTests(unittest.TestCase):
    def test_22_indian_plus_en_de(self):
        self.assertEqual(set(INDIAN_LANGUAGE_CODES), SCHEDULED_22)
        self.assertEqual(len(INDIAN_LANGUAGE_CODES), 22)
        self.assertEqual(len(LANGUAGE_CODES), 24)
        self.assertEqual(len(public_languages()), 24)
        self.assertEqual(LANGUAGE_CODES[0], "en")
        self.assertEqual(LANGUAGE_CODES[-1], "de")

    def test_new_metadata(self):
        expected_tts = {
            "brx": "brx-IN", "doi": "doi-IN", "ks": "ks-IN",
            "kok": "kok-IN", "mai": "mai-IN", "mni": "mni-IN",
            "ne": "ne-IN", "sat": "sat-IN", "sd": "sd-IN"}
        for code, tts in expected_tts.items():
            self.assertEqual(tts_locale(code), tts, code)
            self.assertTrue(LANGUAGES[code]["native"], code)
            self.assertTrue(LANGUAGES[code]["script"], code)
        self.assertEqual(LANGUAGES["mni"]["script"], "Meitei Mayek")
        self.assertEqual(LANGUAGES["sat"]["script"], "Ol Chiki")


class DetectionTests(unittest.TestCase):
    def test_deterministic_scripts(self):
        self.assertEqual(detect_language("ꯈꯨꯔꯨꯝꯖꯔꯤ"), "mni")
        self.assertEqual(
            detect_language("ᱡᱚᱦᱟᱨ ᱪᱮᱫ ᱞᱮᱠᱟ ᱢᱮᱱᱟᱢᱟ"), "sat")

    def test_devanagari_disambiguation(self):
        cases = {
            "खुलुमबाय नोंथां माबोरै दं": "brx",
            "तुस कियां ओ": "doi",
            "हांव कशें आसा": "kok",
            "अहाँ केहन छी": "mai",
            "तपाईं कस्तो हुनुहुन्छ": "ne",
            "कॉशुर छिवा वारय": "ks",
            "तव्हां कियां आहियो": "sd",
            # Pre-existing languages must not regress.
            "नमस्ते आप कैसे हैं": "hi",
            "नमस्कार तुम्ही कसे आहात": "mr",
            "संस्कृतम् भवति कथम्": "sa",
        }
        for text, expected in cases.items():
            self.assertEqual(detect_language(text), expected, text)

    def test_arabic_disambiguation(self):
        cases = {
            "کٲشُر وارٕ چھوٕ": "ks",
            "توهان ڪيئن آهيو": "sd",
            "سنڌي ٻولي": "sd",
            "اردو میں جواب دیں": "ur",
        }
        for text, expected in cases.items():
            self.assertEqual(detect_language(text), expected, text)

    def test_bengali_script_manipuri(self):
        self.assertEqual(detect_language("মৈতৈলোন্ খুরুমজরি"), "mni")
        self.assertEqual(detect_language("আমি কেমন আছি"), "bn")
        self.assertEqual(detect_language("মই কেনে আছোঁ"), "as")

    def test_romanized_detection(self):
        cases = {
            "khulumbai nwng maborai": "brx",
            "tus kiyan o": "doi",
            "tohi chhiva vaaray": "ks",
            "kaso asa hanv": "kok",
            "ahan kehan chhi": "mai",
            "khurumjari thagatchari": "mni",
            "tapai kasto hunuhunchha": "ne",
            "johar chet leka menama": "sat",
            "tawhan keeyan aahyo": "sd",
            "kaise ho aap": "hi",
            "ela unnaru meeru": "te",
        }
        for text, expected in cases.items():
            self.assertEqual(detect_language(text), expected, text)

    def test_explicit_mentions(self):
        cases = {
            "answer in Bodo please": "brx",
            "explain in Dogri": "doi",
            "reply in Kashmiri": "ks",
            "answer in Konkani": "kok",
            "answer in Maithili": "mai",
            "answer in Manipuri": "mni",
            "nepali ma bhannuhos": "ne",
            "answer in Santali please": "sat",
            "answer in Sindhi": "sd",
            "answer in Meiteilon": "mni",
        }
        for text, expected in cases.items():
            self.assertEqual(mentioned_language(text), expected, text)
            self.assertEqual(
                resolve_reply_language(text), expected, text)
        # Bare topic mention is not a reply-language request.
        self.assertIsNone(mentioned_language("Tell me about Bodo music"))

    def test_picker_and_romanized_script_detail(self):
        self.assertEqual(
            resolve_reply_language("What is UPI?", "sat"), "sat")
        code, script = resolve_reply_language_detail(
            "khurumjari thagatchari")
        self.assertEqual((code, script), ("mni", "Latn"))
        code, script = resolve_reply_language_detail("ꯈꯨꯔꯨꯝꯖꯔꯤ")
        self.assertEqual(code, "mni")
        self.assertNotEqual(script, "Latn")


class TemplateTests(unittest.TestCase):
    def test_native_and_romanized_templates(self):
        for code in NEW:
            for kind in ("greeting", "thanks", "help"):
                self.assertTrue(template(code, kind), (code, kind))
                self.assertTrue(
                    template(code, kind, "Latn"), (code, kind))
                self.assertNotEqual(
                    template(code, kind),
                    template(code, kind, "Latn"), (code, kind))
            self.assertEqual(len(suggestions_for(code)), 4, code)
            self.assertEqual(
                len(suggestions_for(code, "Latn")), 4, code)
            self.assertIn("WiseNtry-1B", template(code, "greeting"))

    def test_abstain_and_apology(self):
        for code in NEW:
            self.assertIn("ResearchMind-1B", abstain_message(code))
            self.assertIn(
                "ResearchMind-1B", abstain_message(code, "Latn"))
            self.assertNotEqual(
                abstain_message(code), abstain_message(code, "Latn"))
            for reason in (None, "script", "source"):
                self.assertTrue(apology_text(code, reason), code)
                self.assertTrue(
                    apology_text(code, reason, "Latn"), code)
            self.assertTrue(has_apology(apology_text(code)), code)

    def test_script_instruction_and_ok(self):
        self.assertIn("Meitei Mayek", script_instruction("mni"))
        self.assertIn("Ol Chiki", script_instruction("sat"))
        self.assertIn("romanized Santali",
                      script_instruction("sat", "Latn"))
        self.assertTrue(script_ok("ꯈꯨꯔꯨꯝꯖꯔꯤ", "mni"))
        self.assertTrue(script_ok("ᱡᱚᱦᱟᱨ", "sat"))
        self.assertTrue(script_ok("तपाईं कस्तो हुनुहुन्छ", "ne"))
        self.assertTrue(script_ok("توهان ڪيئن آهيو", "sd"))
        self.assertFalse(script_ok("hello there friend", "sat"))

    def test_greeting_thanks_routing(self):
        for text, lang in [("खुलुमबाय", "brx"), ("ꯈꯨꯔꯨꯝꯖꯔꯤ", "mni"),
                           ("ᱡᱚᱦᱟᱨ", "sat"), ("johar", "sat"),
                           ("khurumjari", "mni")]:
            route = classify(text)
            self.assertEqual(route.intent, "greeting", text)
            self.assertEqual(route.language, lang, text)
        route = classify("ᱥᱟᱨᱦᱟᱣ")
        self.assertEqual(route.intent, "thanks")
        self.assertEqual(route.language, "sat")


class HonestyTests(unittest.TestCase):
    def test_lid_labels_only_sd_among_new(self):
        from rag.lid import LABELS, SUPPORTED, route_language
        label_codes = {label.split("-")[0] for label in LABELS}
        for code in NEW:
            if code == "sd":
                self.assertIn("sd", label_codes)
                self.assertIn("sd", SUPPORTED)
            else:
                self.assertNotIn(code, label_codes, code)
                self.assertNotIn(code, SUPPORTED, code)
        # sd-Latn model result is accepted now that templates exist.
        result = route_language(
            "tawhan keeyan aahyo dost", detect_language,
            scores_fn=lambda text: {"sd-Latn": 0.9, "hi-Latn": 0.1})
        self.assertEqual((result.code, result.script), ("sd", "Latn"))
        # A new language the model cannot name falls back to the
        # deterministic romanized detector, script preserved.
        result = route_language(
            "khurumjari thagatchari", detect_language,
            scores_fn=lambda text: {"other": 0.9})
        self.assertEqual((result.code, result.script), ("mni", "Latn"))

    def test_ocr_honesty_split(self):
        from rag.taskflow import (
            OCR_LANG_STRING, TESSERACT_LANGS, TESSERACT_NATIVE,
            TESSERACT_SCRIPT_FALLBACK, ocr_lang_choice)
        self.assertEqual(TESSERACT_NATIVE["ne"], "nep")
        self.assertEqual(TESSERACT_NATIVE["sd"], "snd")
        for code in ("brx", "doi", "ks", "kok", "mai", "mni", "sat"):
            self.assertNotIn(code, TESSERACT_NATIVE, code)
        self.assertEqual(
            set(TESSERACT_SCRIPT_FALLBACK),
            {"brx", "doi", "ks", "kok", "mai", "mni"})
        # Santali/Ol Chiki: no Tesseract model, deliberately absent.
        self.assertNotIn("sat", TESSERACT_LANGS)
        self.assertIn("nep", OCR_LANG_STRING.split("+"))
        self.assertIn("snd", OCR_LANG_STRING.split("+"))
        installed = OCR_LANG_STRING.split("+")
        self.assertEqual(ocr_lang_choice("ne", installed), "nep")
        self.assertEqual(ocr_lang_choice("sd", installed), "snd")
        self.assertEqual(ocr_lang_choice("brx", installed), "hin")
        self.assertEqual(ocr_lang_choice("sat", installed), "eng")

    def test_pdf_font_gaps_named_not_faked(self):
        from rag.unicode_pdf import (
            UnicodePdfUnavailable, make_unicode_pdf, script_of,
            unsupported_scripts_in)
        self.assertEqual(script_of("ꯀ"), "meetei-mayek")
        self.assertEqual(script_of("ᱚ"), "ol-chiki")
        self.assertEqual(
            unsupported_scripts_in("ꯈꯨꯔꯨꯝꯖꯔꯤ"), {"meetei-mayek"})
        self.assertEqual(
            unsupported_scripts_in("ᱡᱚᱦᱟᱨ"), {"ol-chiki"})
        self.assertEqual(
            unsupported_scripts_in("तपाईं سنڌي"), set())
        with self.assertRaises(UnicodePdfUnavailable):
            make_unicode_pdf("ᱡᱚᱦᱟᱨ", "ᱥᱟᱱᱛᱟᱲᱤ")

    def test_ui_picker_and_tts(self):
        from rag.ui import INDEX_HTML
        for code in NEW:
            self.assertIn(f'value="{code}"', INDEX_HTML, code)
            self.assertIn(f'{code}:"{code}-IN"', INDEX_HTML, code)


class SmokeEvalTests(unittest.TestCase):
    def test_smoke_eval_shape(self):
        path = (Path(__file__).resolve().parent.parent
                / "benchmark" / "wisentry_22lang_smoke.jsonl")
        rows = [json.loads(line) for line in
                path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
        self.assertEqual(len(rows), 36)
        seen = {(row["language"], row["kind"]) for row in rows}
        self.assertEqual(
            seen,
            {(code, kind) for code in NEW for kind in
             ("greeting", "help", "math", "document")})
        for row in rows:
            self.assertTrue(row["prompt"].strip(), row)
            self.assertTrue(row["expected"].strip(), row)
            # Held-out: prompts are eval inputs, not templates.
            self.assertNotEqual(
                row["prompt"], template(row["language"], "greeting"))


if __name__ == "__main__":
    unittest.main()
