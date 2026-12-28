import unittest

from rag.taskflow import ocr_lang_choice, _preprocess_for_ocr


class ServerOcrTests(unittest.TestCase):
    def test_indic_single_language(self):
        installed = ["eng", "deu", "tel", "hin", "tam"]
        self.assertEqual(ocr_lang_choice("te", installed), "tel")
        self.assertEqual(ocr_lang_choice("hi", installed), "hin")
        self.assertEqual(ocr_lang_choice("ta", installed), "tam")

    def test_german_english_mix(self):
        installed = ["eng", "deu", "tel"]
        self.assertEqual(ocr_lang_choice("de", installed), "deu+eng")
        self.assertEqual(ocr_lang_choice("en", installed), "eng+deu")

    def test_missing_language_falls_back_english(self):
        self.assertEqual(ocr_lang_choice("kn", ["eng", "deu"]), "eng")
        self.assertEqual(ocr_lang_choice("kn", []), "")

    def test_preprocess_upscales_and_grayscales(self):
        import io
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (400, 200), "white").save(buf, format="PNG")
        out = _preprocess_for_ocr(buf.getvalue())
        img = Image.open(io.BytesIO(out))
        self.assertEqual(img.mode, "L")
        self.assertGreaterEqual(max(img.size), 1000)

    def test_preprocess_bad_bytes_passthrough(self):
        self.assertEqual(_preprocess_for_ocr(b"not an image"),
                         b"not an image")


if __name__ == "__main__":
    unittest.main()
