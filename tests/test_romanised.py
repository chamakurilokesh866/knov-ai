import unittest
from rag.languages import detect_language, resolve_reply_language_detail, script_instruction
from rag.romanised import canonical, detect_romanised

class RomanisedTest(unittest.TestCase):
    def test_canonical_variants(self):
        self.assertEqual(canonical("meeru"), canonical("miru"))
        self.assertEqual(canonical("kaise"), canonical("kese"))
        self.assertEqual(canonical("dhanyavaad"), canonical("danyavad"))
    def test_detection(self):
        cases = {"meeru ela unnaru":"te","miru ela unaru":"te",
                 "kese ho bhai":"hi","epdi irukka":"ta",
                 "hegiddira":"kn","sughamano":"ml",
                 "kasa aahat":"mr","kemon acho":"bn",
                 "kem cho":"gu","ki haal hai":"pa",
                 "kemiti achha":"or","kenekua ase":"as",
                 "kasto hunuhunchha":"ne","kaso asa":"kok",
                 "ahan kehan chhi":"mai","kamdouri":"mni",
                 "vaaray chhiva":"ks","tawhan keeyan aahyo":"sd",
                 "khulumbai":"brx","johar chet leka menama":"sat",
                 "tus kiyan":"doi","katham bhavati":"sa",
                 "aap kaise hain janab":"ur",
                 "what is the capital of India":"en"}
        for text, code in cases.items():
            self.assertEqual(detect_language(text), code, text)
    def test_code_mix_and_script(self):
        self.assertEqual(
            resolve_reply_language_detail(
                "please naaku UPI simple ga cheppandi"),
            ("te", "Latn"))
        self.assertEqual(
            resolve_reply_language_detail("telugulo cheppu"),
            ("te", "Latn"))
    def test_instruction_preserves(self):
        ins = script_instruction("te", "Latn",
                                 "Lokesh ki 500 rupees gurinchi cheppu")
        self.assertIn("romanized Telugu", ins)
        self.assertIn("exactly", ins)
        self.assertIn("Do not switch to native script", ins)
    def test_ambiguous_urdu_hindi(self):
        # No distinctive Urdu marker: Hindi wins honestly.
        self.assertEqual(detect_language("kese hain aap"), "hi")

if __name__ == "__main__":
    unittest.main()
