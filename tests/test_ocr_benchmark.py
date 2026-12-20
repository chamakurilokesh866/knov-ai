"""Per-language OCR benchmark: labelled docs, field scoring, regressions."""
import json
import pathlib
import tempfile
import unittest

from rag.ocr_benchmark import (
    LANGUAGES, compare_reports, extract_amounts, extract_dates,
    load_cases, main, normalize_digits, normalize_ocr_text,
    parse_amount_token, render_markdown, run_benchmark,
)
from rag.uploads import SessionStore, clean_ocr_text


class TestDataset(unittest.TestCase):
    def test_labelled_docs_per_language(self):
        cases = load_cases()
        for language in LANGUAGES:
            subset = [c for c in cases if c["language"] == language]
            self.assertGreaterEqual(len(subset), 3, language)
            for case in subset:
                self.assertTrue(case["text"].strip())
                self.assertRegex(case["fields"]["date"],
                                 r"^\d{4}-\d{2}-\d{2}$")
                self.assertGreater(case["fields"]["amount"], 0)
                self.assertIn(case["fields"]["currency"],
                              {"INR", "EUR", "USD", "GBP"})
        ids = [c["id"] for c in cases]
        self.assertEqual(len(ids), len(set(ids)))

    def test_reference_text_scores_perfect_per_language(self):
        report = run_benchmark(load_cases())
        self.assertEqual(set(report["per_language"]), set(LANGUAGES))
        for language, metrics in report["per_language"].items():
            self.assertEqual(metrics["date_accuracy"], 1.0, language)
            self.assertEqual(metrics["amount_accuracy"], 1.0, language)
            self.assertEqual(metrics["exact_rate"], 1.0, language)
        self.assertEqual(report["failures"], [])


class TestExtraction(unittest.TestCase):
    def test_dates_all_languages_and_formats(self):
        self.assertEqual(extract_dates("15 జనవరి 2026"), ["2026-01-15"])
        self.assertEqual(extract_dates("१५ जनवरी २०२६"), ["2026-01-15"])
        self.assertEqual(extract_dates("3. März 2026"), ["2026-03-03"])
        self.assertEqual(extract_dates("January 15, 2026"),
                         ["2026-01-15"])
        self.assertEqual(extract_dates("15.01.2026"), ["2026-01-15"])
        self.assertEqual(extract_dates("౦౩-౦౨-౨౦౨౬"), ["2026-02-03"])
        self.assertEqual(extract_dates("2026-02-03"), ["2026-02-03"])

    def test_invalid_dates_ignored_not_guessed(self):
        self.assertEqual(extract_dates("32.13.2026"), [])
        self.assertEqual(extract_dates("31.02.2026"), [])

    def test_amount_formats(self):
        self.assertEqual(parse_amount_token("1.234,56", "de"), 1234.56)
        self.assertEqual(parse_amount_token("1,23,456.78", "en"),
                         123456.78)
        self.assertEqual(parse_amount_token("12,500", "te"), 12500.0)
        self.assertEqual(parse_amount_token("890,00", "de"), 890.0)
        self.assertEqual(
            extract_amounts("Gesamtbetrag: 1.234,56 €", "de"),
            [{"amount": 1234.56, "currency": "EUR"}])
        self.assertEqual(
            extract_amounts("మొత్తం: రూ. ౪,౭౫౦.౫౦", "te"),
            [{"amount": 4750.5, "currency": "INR"}])
        self.assertEqual(
            extract_amounts("कुल राशि: ₹१२,५००", "hi"),
            [{"amount": 12500.0, "currency": "INR"}])

    def test_bare_numbers_are_not_amounts(self):
        # Invoice numbers / quantities must not count as money.
        self.assertEqual(
            extract_amounts("Invoice 1042, quantity 3, year 2026", "en"),
            [])


class TestNoisyOcrDataset(unittest.TestCase):
    def test_balanced_expanded_set_with_noisy_variants(self):
        cases = load_cases()
        self.assertEqual(len(cases), 48)
        for language in LANGUAGES:
            self.assertEqual(
                len([c for c in cases if c["language"] == language]),
                12, language)
        doc_types = " ".join(c["doc_type"] for c in cases)
        for marker in ("ocr-confusion", "broken-spacing",
                       "rupee-misread", "two-digit-year", "lakh",
                       "crore", "thousand", "amount-words",
                       "bengali-digits", "tamil-digits",
                       "kannada-digits", "malayalam-digits",
                       "gujarati-digits", "punjabi-digits",
                       "odia-digits"):
            self.assertIn(marker, doc_types)

    def test_each_case_extracts_exactly_its_labelled_fields(self):
        # Stronger than the benchmark score: no extra dates/amounts
        # may be hallucinated from invoice numbers or noise either.
        for case in load_cases():
            self.assertEqual(extract_dates(case["text"]),
                             [case["fields"]["date"]], case["id"])
            self.assertEqual(
                extract_amounts(case["text"], case["language"]),
                [{"amount": float(case["fields"]["amount"]),
                  "currency": case["fields"]["currency"]}],
                case["id"])


class TestOcrNormalization(unittest.TestCase):
    def test_all_indian_digit_scripts(self):
        zeros = {  # script -> zero codepoint
            "devanagari": 0x0966, "bengali": 0x09E6,
            "gurmukhi": 0x0A66, "gujarati": 0x0AE6, "odia": 0x0B66,
            "tamil": 0x0BE6, "telugu": 0x0C66, "kannada": 0x0CE6,
            "malayalam": 0x0D66, "arabic-indic": 0x0660,
            "extended-arabic-indic": 0x06F0,
        }
        for script, zero in zeros.items():
            digits = "".join(chr(zero + int(c)) for c in "15012026")
            amount = "".join(chr(zero + int(c)) for c in "12500")
            text = f"{digits[:2]}-{digits[2:4]}-{digits[4:]} " \
                   f"₹{amount[:2]},{amount[2:]}"
            self.assertEqual(normalize_digits(digits), "15012026",
                             script)
            self.assertEqual(extract_dates(text), ["2026-01-15"],
                             script)
            self.assertEqual(
                extract_amounts(text),
                [{"amount": 12500.0, "currency": "INR"}], script)

    def test_confusion_repair_numeric_contexts_only(self):
        self.assertEqual(extract_dates("l5/O1/2O26"), ["2026-01-15"])
        self.assertEqual(extract_dates("January l5, 2O26"),
                         ["2026-01-15"])
        self.assertEqual(extract_dates("lO/Ol/26"), ["2026-01-10"])
        self.assertEqual(
            extract_amounts("₹l2,5OO"),
            [{"amount": 12500.0, "currency": "INR"}])
        self.assertEqual(
            extract_amounts("₹lOO"),
            [{"amount": 100.0, "currency": "INR"}])
        self.assertEqual(
            extract_amounts("89O,OO €", "de"),
            [{"amount": 890.0, "currency": "EUR"}])
        # Words and short codes are never rewritten.
        self.assertEqual(normalize_ocr_text("loss B2B S3 O2 CO2"),
                         "loss B2B S3 O2 CO2")
        self.assertEqual(normalize_ocr_text("₹ Only"), "₹ Only")

    def test_broken_spacing(self):
        self.assertEqual(extract_dates("15 . 01 . 2026"),
                         ["2026-01-15"])
        self.assertEqual(
            extract_amounts("₹ 12 , 500 . 00"),
            [{"amount": 12500.0, "currency": "INR"}])
        self.assertEqual(
            extract_amounts("1.234 , 56 €", "de"),
            [{"amount": 1234.56, "currency": "EUR"}])
        self.assertEqual(
            extract_amounts("₹12 500"),
            [{"amount": 12500.0, "currency": "INR"}])
        self.assertEqual(
            extract_amounts("₹1 23 456"),
            [{"amount": 123456.0, "currency": "INR"}])
        self.assertEqual(
            extract_amounts("₹ 1 2 5 0 0"),
            [{"amount": 12500.0, "currency": "INR"}])
        # The comma in a month-name date is not an amount group.
        self.assertEqual(extract_dates("January 15, 2026"),
                         ["2026-01-15"])

    def test_rupee_misreads(self):
        for text in ("₨4,750/-", "Rs.4,750/-", "R5. 4,750",
                     "रु. 4,750", "रू 4,750", "रुपये 4,750",
                     "రూపాయలు 4,750", "4,750 rupees"):
            self.assertEqual(
                extract_amounts(text),
                [{"amount": 4750.0, "currency": "INR"}], text)

    def test_two_digit_years_and_pivot(self):
        self.assertEqual(extract_dates("15/01/26"), ["2026-01-15"])
        self.assertEqual(extract_dates("15 Jan '26"), ["2026-01-15"])
        self.assertEqual(extract_dates("15 जनवरी 26"),
                         ["2026-01-15"])
        self.assertEqual(extract_dates("22 మార్చి 26"),
                         ["2026-03-22"])
        self.assertEqual(extract_dates("03.02.99"), ["1999-02-03"])
        self.assertEqual(extract_dates("03.02.50"), ["1950-02-03"])
        self.assertEqual(extract_dates("03.02.49"), ["2049-02-03"])
        self.assertEqual(extract_dates("32.13.26"), [])
        self.assertEqual(extract_dates("31.02.26"), [])
        self.assertEqual(extract_dates("15th January 2026"),
                         ["2026-01-15"])
        self.assertEqual(extract_dates("3. Marz 2026"),
                         ["2026-03-03"])

    def test_lakh_crore_thousand_and_word_amounts(self):
        cases = [
            ("₹2.5 lakh", "en", 250000.0, "INR"),
            ("₹1.2 crore", "en", 12000000.0, "INR"),
            ("50 thousand rupees", "en", 50000.0, "INR"),
            ("रुपये 2.5 लाख", "hi", 250000.0, "INR"),
            ("₹1.2 करोड़", "hi", 12000000.0, "INR"),
            ("₹50 हज़ार", "hi", 50000.0, "INR"),
            ("రూ. 2.5 లక్షలు", "te", 250000.0, "INR"),
            ("₹50 వేల", "te", 50000.0, "INR"),
            ("1,5 Tausend Euro", "de", 1500.0, "EUR"),
            ("Rupees two lakh fifty thousand only", "en",
             250000.0, "INR"),
            ("Rupees twelve thousand five hundred only", "en",
             12500.0, "INR"),
            ("fifty thousand rupees", "en", 50000.0, "INR"),
        ]
        for text, language, amount, currency in cases:
            self.assertEqual(
                extract_amounts(text, language),
                [{"amount": amount, "currency": currency}], text)
        self.assertEqual(parse_amount_token("2.5 lakh"), 250000.0)
        self.assertEqual(parse_amount_token("l2,5OO"), 12500.0)
        # No currency anchor -> not counted as money.
        self.assertEqual(extract_amounts("salary 2.5 lakh"), [])
        self.assertEqual(extract_amounts("fifty thousand"), [])

    def test_upload_ocr_cleanup_only_for_ocr_kind(self):
        noisy = "Date: l5/O1/2O26\nTotal: ₹l2,5OO\nloss B2B"
        self.assertEqual(
            clean_ocr_text(noisy),
            "Date: 15/01/2026\nTotal: ₹12,500\nloss B2B")
        store = SessionStore([])
        store.add_document("session-ocr1", "scan.txt", noisy,
                           kind="ocr")
        chunks = store._sessions["session-ocr1"].chunks
        self.assertIn("₹12,500", " ".join(c.text for c in chunks))
        # Pasted/uploaded text is indexed verbatim, never rewritten.
        store.add_document("session-raw1", "notes.txt", noisy)
        chunks = store._sessions["session-raw1"].chunks
        self.assertIn("₹l2,5OO", " ".join(c.text for c in chunks))


class TestRegressionReport(unittest.TestCase):
    def _degraded_hindi(self):
        cases = load_cases()
        predictions = {}
        for case in cases:
            if case["language"] == "hi":
                # Simulate OCR mangling Hindi dates and amounts.
                predictions[case["id"]] = "दस्तावेज़ अस्पष्ट है"
        return cases, predictions

    def test_single_language_drop_visible_separately(self):
        cases, predictions = self._degraded_hindi()
        report = run_benchmark(cases, predictions)
        self.assertEqual(report["per_language"]["hi"]
                         ["field_accuracy"], 0.0)
        for language in ("te", "de", "en"):
            self.assertEqual(report["per_language"][language]
                             ["field_accuracy"], 1.0, language)
        # Overall still looks passable -- exactly why per-language
        # reporting exists.
        self.assertGreater(report["overall"]["field_accuracy"], 0.7)

    def test_compare_flags_only_regressed_language(self):
        cases, predictions = self._degraded_hindi()
        baseline = run_benchmark(cases)
        current = run_benchmark(cases, predictions)
        regressions = compare_reports(baseline, current)
        self.assertTrue(regressions)
        self.assertEqual({r["language"] for r in regressions}, {"hi"})
        self.assertIn("hi date_accuracy",
                      " ".join(r["detail"] for r in regressions))
        self.assertEqual(compare_reports(baseline, baseline), [])

    def test_missing_language_is_a_regression(self):
        baseline = run_benchmark(load_cases())
        current = run_benchmark(
            [c for c in load_cases() if c["language"] != "te"])
        regressions = compare_reports(baseline, current)
        self.assertEqual([r["language"] for r in regressions], ["te"])

    def test_markdown_report_has_per_language_rows(self):
        report = run_benchmark(load_cases())
        markdown = render_markdown(report, [])
        for name in ("Telugu (te)", "Hindi (hi)", "German (de)",
                     "English (en)", "Overall", "Regressions"):
            self.assertIn(name, markdown)

    def test_cli_writes_reports_and_fails_on_regression(self):
        cases, predictions = self._degraded_hindi()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            baseline = tmp / "baseline.json"
            baseline.write_text(json.dumps(run_benchmark(cases)),
                                encoding="utf-8")
            pred = tmp / "pred.jsonl"
            pred.write_text("\n".join(json.dumps(
                {"id": k, "ocr_text": v}, ensure_ascii=False)
                for k, v in predictions.items()), encoding="utf-8")
            out, md = tmp / "report.json", tmp / "report.md"
            code = main(["--predictions", str(pred),
                         "--baseline", str(baseline),
                         "--out", str(out), "--markdown", str(md),
                         "--fail-on-regression"])
            self.assertEqual(code, 1)
            saved = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(saved["regressions"])
            self.assertIn("Hindi (hi)",
                          md.read_text(encoding="utf-8"))
            # Same predictions without the flag: report, exit 0.
            self.assertEqual(main(["--predictions", str(pred),
                                   "--baseline", str(baseline)]), 0)


if __name__ == "__main__":
    unittest.main()
