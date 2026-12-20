"""Deterministic doc tools: compare, field extraction, table stats."""
import json
import unittest

from rag.doc_tools import analyze_table, compare_documents, extract_fields

INVOICE = """Tax Invoice
Invoice No: INV-2026-001
Invoice Date: 15/01/2026
Seller GSTIN: 27ABCDE1234F1Z5
PAN: ABCDE1234F
Email: billing@example.com, support@example.com
Phone: +91 98765 43210
Alt phone: 9876543211
Subtotal: ₹1,250.00
GST (18%): ₹225.00
Grand Total: ₹1,475.00
Total items: 3
"""


class TestCompareDocuments(unittest.TestCase):
    def test_identical_documents(self):
        result = compare_documents("line one\nline two",
                                   "line one\nline two")
        self.assertTrue(result["identical"])
        self.assertEqual(result["similarity"], 1.0)
        self.assertEqual(result["word_jaccard"], 1.0)
        self.assertEqual(result["counts"],
                         {"added": 0, "removed": 0, "changed": 0,
                          "unchanged": 2})
        self.assertEqual(result["unified_diff"], "")
        self.assertIn("difflib", result["method"])
        self.assertIn("no AI/LLM", result["method"])

    def test_added_removed_changed_lines(self):
        a = "alpha\nbeta\ngamma\ndelta"
        b = "alpha\nbeta changed\ngamma\nepsilon\nzeta"
        result = compare_documents(a, b)
        self.assertFalse(result["identical"])
        self.assertEqual(result["changed_lines"],
                         [{"a_line": 2, "b_line": 2,
                           "a": "beta", "b": "beta changed"}])
        self.assertEqual([x["text"] for x in result["removed_lines"]],
                         ["delta"])
        self.assertEqual([x["text"] for x in result["added_lines"]],
                         ["epsilon", "zeta"])
        self.assertEqual(result["unchanged_lines"], 2)
        self.assertLess(result["similarity"], 1.0)
        self.assertGreater(result["similarity"], 0.0)
        self.assertIn("-delta", result["unified_diff"])
        self.assertIn("+epsilon", result["unified_diff"])

    def test_number_and_date_changes(self):
        a = "Total ₹1,250 due 15/01/2026, qty 3"
        b = "Total ₹1,475 due 20/01/2026, qty 3"
        result = compare_documents(a, b)
        self.assertEqual(result["numbers"]["added"], [1475])
        self.assertEqual(result["numbers"]["removed"], [1250])
        self.assertEqual(result["dates"]["a"], ["2026-01-15"])
        self.assertEqual(result["dates"]["added"], ["2026-01-20"])
        self.assertEqual(result["dates"]["removed"], ["2026-01-15"])
        # Date parts are not double-reported as numbers.
        self.assertNotIn(2026, result["numbers"]["a"])

    def test_empty_documents(self):
        result = compare_documents("", "")
        self.assertTrue(result["identical"])
        self.assertEqual(result["similarity"], 1.0)
        self.assertEqual(result["a"]["lines"], 0)
        result = compare_documents("", "new line")
        self.assertEqual(result["counts"]["added"], 1)
        json.dumps(result)  # JSON-serialisable


class TestExtractFields(unittest.TestCase):
    def test_invoice_fields(self):
        result = extract_fields(INVOICE)
        self.assertEqual(result["document_type"], "invoice")
        self.assertEqual(result["invoice_number"], "INV-2026-001")
        self.assertEqual(result["dates"], ["2026-01-15"])
        self.assertEqual(result["date"], "2026-01-15")
        self.assertEqual(result["emails"],
                         ["billing@example.com", "support@example.com"])
        self.assertIn("+91 98765 43210", result["phones"])
        self.assertIn("9876543211", result["phones"])
        self.assertIn({"amount": 1475.0, "currency": "INR"},
                      result["amounts"])
        self.assertEqual(result["total"],
                         {"amount": 1475.0, "currency": "INR",
                          "label": "grand total"})
        labels = {t["label"]: t["amount"] for t in result["totals"]}
        self.assertEqual(labels["subtotal"], 1250.0)
        self.assertEqual(labels["gst"], 225.0)
        # "Total items: 3" is a count, not a money total.
        self.assertNotIn(3.0, labels.values())
        self.assertIn("no AI/LLM", result["method"])
        json.dumps(result)

    def test_gstin_and_pan_are_masked_only(self):
        result = extract_fields(INVOICE)
        self.assertEqual(result["gstins_masked"], ["27***********Z5"])
        # The PAN inside the GSTIN is not double-counted; the
        # standalone PAN line is reported, masked.
        self.assertEqual(result["pans_masked"], ["AB*******F"])
        dumped = json.dumps(result)
        self.assertNotIn("27ABCDE1234F1Z5", dumped)
        self.assertNotIn("ABCDE1234F", dumped)

    def test_receipt_bare_total_and_german_amount(self):
        result = extract_fields(
            "Receipt No: R-991\nDate: 2026-02-03\nTotal: 42.50")
        self.assertEqual(result["document_type"], "receipt")
        self.assertEqual(result["invoice_number"], "R-991")
        self.assertEqual(result["total"]["amount"], 42.5)
        self.assertIsNone(result["total"]["currency"])

        german = extract_fields(
            "Rechnung\nRechnungsnummer: RE-2026-55\n"
            "Datum: 03.02.2026\nGesamtbetrag: 1.234,56 €\n"
            "Telefon: +49 30 12345678")
        self.assertEqual(german["document_type"], "invoice")
        self.assertEqual(german["invoice_number"], "RE-2026-55")
        self.assertEqual(german["dates"], ["2026-02-03"])
        self.assertEqual(german["total"],
                         {"amount": 1234.56, "currency": "EUR",
                          "label": "gesamtbetrag"})
        self.assertIn("+49 30 12345678", german["phones"])

    def test_total_falls_back_to_largest_amount(self):
        result = extract_fields("Paid ₹500 and later ₹750.")
        self.assertEqual(result["total"],
                         {"amount": 750.0, "currency": "INR",
                          "label": "largest_amount"})

    def test_empty_and_plain_text(self):
        result = extract_fields("")
        self.assertEqual(result["document_type"], "unknown")
        self.assertIsNone(result["total"])
        self.assertIsNone(result["invoice_number"])
        self.assertEqual(result["dates"], [])
        self.assertEqual(result["amounts"], [])
        result = extract_fields("Invoice Date: 15/01/2026 only")
        # A date after "Invoice" is not an invoice number.
        self.assertIsNone(result["invoice_number"])


class TestAnalyzeTable(unittest.TestCase):
    CSV = ("city,amount,qty\n"
           "Berlin,100,2\n"
           "Berlin,300,4\n"
           "Munich,,1\n"
           "Berlin,200,NA\n")

    def test_rows_columns_and_stats(self):
        result = analyze_table(self.CSV)
        self.assertEqual(result["rows"], 4)
        self.assertEqual(result["columns"], 3)
        self.assertEqual(result["column_names"],
                         ["city", "amount", "qty"])
        self.assertEqual(result["missing_cells"], 2)
        self.assertIn("no AI/LLM", result["method"])
        by_name = {c["name"]: c for c in result["column_stats"]}

        city = by_name["city"]
        self.assertEqual(city["type"], "text")
        self.assertEqual(city["unique"], 2)
        self.assertEqual(city["top_values"][0],
                         {"value": "Berlin", "count": 3})
        self.assertIsNone(city["numeric"])

        amount = by_name["amount"]
        self.assertEqual(amount["type"], "numeric")
        self.assertEqual(amount["missing"], 1)
        self.assertEqual(amount["missing_pct"], 25.0)
        self.assertEqual(amount["numeric"]["count"], 3)
        self.assertEqual(amount["numeric"]["sum"], 600.0)
        self.assertEqual(amount["numeric"]["min"], 100)
        self.assertEqual(amount["numeric"]["max"], 300)
        self.assertEqual(amount["numeric"]["mean"], 200.0)
        self.assertEqual(amount["numeric"]["median"], 200)
        json.dumps(result)

    def test_semicolon_currency_percent_and_duplicates(self):
        result = analyze_table(
            "item;price;discount\n"
            "A;₹1,200;10%\n"
            "A;₹1,200;10%\n"
            "B;(300);5%\n")
        self.assertEqual(result["delimiter"], ";")
        self.assertEqual(result["duplicate_rows"], 1)
        by_name = {c["name"]: c for c in result["column_stats"]}
        self.assertEqual(by_name["price"]["numeric"]["min"], -300)
        self.assertEqual(by_name["price"]["numeric"]["max"], 1200)
        self.assertEqual(by_name["discount"]["numeric"]["mean"],
                         round(25 / 3, 6))

    def test_headerless_ragged_and_empty(self):
        result = analyze_table("1,2\n3\n")
        self.assertEqual(result["column_names"], ["col_1", "col_2"])
        self.assertEqual(result["rows"], 2)
        self.assertEqual(result["ragged_rows"], 1)
        self.assertEqual(result["missing_cells"], 1)

        empty = analyze_table("")
        self.assertEqual(empty["rows"], 0)
        self.assertEqual(empty["columns"], 0)
        self.assertEqual(empty["column_stats"], [])


if __name__ == "__main__":
    unittest.main()
