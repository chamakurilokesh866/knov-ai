"""170 backend tools: registry, router, handlers, security, API, UI."""
import base64
import io
import json
import unittest
import zipfile

from rag.tools import (
    TOOLS, ToolError, route_prompt, run_tool, tool_catalog,
)
from rag.ui import INDEX_HTML


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def payload_file(name, data, mime="application/octet-stream"):
    return {"filename": name, "mime": mime, "content_base64": b64(data)}


def make_pdf(pages=2, text="Hello WiseNtry"):
    try:
        from pypdf import PdfWriter
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
    except ImportError:
        raise unittest.SkipTest("pypdf not installed")
    writer = PdfWriter()
    for i in range(pages):
        page = writer.add_blank_page(width=300, height=400)
        stream = DecodedStreamObject()
        stream.set_data(
            f"BT /F1 14 Tf 40 350 Td ({text} {i + 1}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
        font = DictionaryObject()
        font.update({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })
        resources = DictionaryObject()
        fonts = DictionaryObject()
        fonts[NameObject("/F1")] = writer._add_object(font)
        resources[NameObject("/Font")] = fonts
        page[NameObject("/Resources")] = resources
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def make_image(width=40, height=20):
    try:
        from PIL import Image
    except ImportError:
        raise unittest.SkipTest("Pillow not installed")
    out = io.BytesIO()
    Image.new("RGB", (width, height), (30, 90, 160)).save(out, "PNG")
    return out.getvalue()


class TestRegistryAndRouter(unittest.TestCase):
    def test_exact_count_categories_and_handlers(self):
        catalog = tool_catalog()
        self.assertEqual(catalog["count"], 170)
        self.assertEqual(catalog["categories"], {
            "PDF & Documents": 42,
            "Image": 27,
            "Text": 27,
            "Data": 22,
            "Code & Developer": 20,
            "Web": 10,
            "Productivity & Finance": 22,
        })
        self.assertEqual(len(catalog["tools"]), 170)
        self.assertEqual(len({t["id"] for t in catalog["tools"]}), 170)
        for tool in TOOLS.values():
            self.assertTrue(callable(tool.handler), tool.id)
            self.assertTrue(tool.name and tool.description, tool.id)
        self.assertEqual(catalog["limits"]["max_files"], 10)
        self.assertEqual(catalog["limits"]["max_file_bytes"], 10 * 1024 * 1024)

    def test_router_selects_tools_and_params(self):
        cases = {
            "merge pdf": "pdf_merge",
            "rotate pdf 90 degrees pages 1-3": "pdf_rotate",
            "convert image to jpg": "image_convert",
            "summarize text: hello world": "text_summarize",
            "convert csv to json": "data_csv_to_json",
            "generate qr code": "code_qr",
            "calculate EMI for 100000 at 10% for 12 months": "calc_emi",
        }
        for prompt, expected in cases.items():
            route = route_prompt(prompt, ["a.pdf", "b.pdf"])
            self.assertIsNotNone(route, prompt)
            self.assertEqual(route["tool_id"], expected, prompt)
        route = route_prompt("rotate pdf 90 degrees pages 1-3", ["a.pdf"])
        self.assertEqual(route["params"]["angle"], 90)
        self.assertEqual(route["params"]["pages"], "1-3")
        route = route_prompt("calculate 15% of 200")
        self.assertEqual(route["tool_id"], "calc_percentage")
        self.assertEqual(route["params"]["percent"], 15.0)
        self.assertEqual(route["params"]["value"], 200.0)

    def test_router_does_not_hijack_questions(self):
        for prompt in ("how to merge pdf", "what is a PDF?",
                       "why is the sky blue", "explain EMI"):
            self.assertIsNone(route_prompt(prompt), prompt)


class TestToolFamilies(unittest.TestCase):
    def test_pdf_merge_split_rotate_extract(self):
        one, two = make_pdf(2, "Alpha"), make_pdf(1, "Beta")
        merged = run_tool({
            "tool_id": "pdf_merge",
            "files": [payload_file("a.pdf", one, "application/pdf"),
                      payload_file("b.pdf", two, "application/pdf")],
        })
        self.assertTrue(merged["file"]["filename"].endswith(".pdf"))
        merged_bytes = base64.b64decode(merged["file"]["content_base64"])
        from pypdf import PdfReader
        self.assertEqual(len(PdfReader(io.BytesIO(merged_bytes)).pages), 3)

        split = run_tool({
            "tool_id": "pdf_split",
            "files": [payload_file("a.pdf", one, "application/pdf")],
            "params": {"ranges": "1;2"},
        })
        self.assertTrue(split["file"]["filename"].endswith(".zip"))

        rotated = run_tool({
            "tool_id": "pdf_rotate",
            "files": [payload_file("a.pdf", one, "application/pdf")],
            "params": {"angle": 90, "pages": "1"},
        })
        rotated_bytes = base64.b64decode(rotated["file"]["content_base64"])
        self.assertEqual(
            PdfReader(io.BytesIO(rotated_bytes)).pages[0].rotation, 90)

        extracted = run_tool({
            "tool_id": "pdf_extract_text",
            "files": [payload_file("a.pdf", one, "application/pdf")],
        })
        self.assertIn("Alpha 1", extracted["text"])

    def test_image_resize_and_convert(self):
        image = make_image(40, 20)
        resized = run_tool({
            "tool_id": "image_resize",
            "files": [payload_file("a.png", image, "image/png")],
            "params": {"width": 20, "height": 10},
        })
        from PIL import Image
        out = Image.open(io.BytesIO(
            base64.b64decode(resized["file"]["content_base64"])))
        self.assertEqual(out.size, (20, 10))
        converted = run_tool({
            "tool_id": "image_convert",
            "files": [payload_file("a.png", image, "image/png")],
            "params": {"format": "jpg"},
        })
        self.assertTrue(converted["file"]["filename"].endswith(".jpg"))
        self.assertEqual(converted["file"]["mime"], "image/jpeg")

    def test_text_tools(self):
        counted = run_tool({"tool_id": "text_word_count",
                            "text": "One two three. Four!"})
        self.assertEqual(counted["data"]["words"], 4)
        emails = run_tool({
            "tool_id": "text_extract_emails",
            "text": "Mail lokesh@example.com and a@b.in"})
        self.assertIn("lokesh@example.com", emails["text"])
        summary = run_tool({
            "tool_id": "text_summarize",
            "text": ("WiseNtry helps students. WiseNtry merges PDFs. "
                     "Students use WiseNtry daily. Weather is sunny."),
            "params": {"sentences": 2}})
        self.assertTrue(summary["text"])

    def test_data_tools(self):
        converted = run_tool({
            "tool_id": "data_csv_to_json",
            "text": "name,marks\nAsha,90\nRavi,80\n"})
        rows = json.loads(converted["text"])
        self.assertEqual(rows[0]["name"], "Asha")
        formatted = run_tool({"tool_id": "data_json_format",
                              "text": '{"b":1,"a":2}'})
        self.assertIn('"a": 2', formatted["text"])
        analyzed = run_tool({
            "tool_id": "data_csv_analyze",
            "text": "name,marks\nAsha,90\nRavi,80\n"})
        self.assertTrue(analyzed["text"] or analyzed["data"])

    def test_code_tools_and_qr(self):
        encoded = run_tool({"tool_id": "code_base64_encode",
                            "text": "WiseNtry"})
        self.assertIn("V2lzZU50cnk=", encoded["text"])  # base64 WiseNtry
        hashed = run_tool({"tool_id": "code_hash", "text": "WiseNtry",
                           "params": {"algorithm": "sha256"}})
        self.assertEqual(len(hashed["text"].split()[-1]), 64)
        try:
            import segno  # noqa: F401
        except ImportError:
            self.skipTest("segno not installed")
        qr = run_tool({"tool_id": "code_qr",
                       "text": "https://example.com"})
        self.assertTrue(qr["file"]["filename"].endswith((".png", ".svg")))

    def test_web_tools_and_ssrf_block(self):
        parsed = run_tool({
            "tool_id": "web_url_parse",
            "text": "https://example.com/path?q=knov#top"})
        self.assertIn("example.com", parsed["text"])
        meta = run_tool({
            "tool_id": "web_meta_tags",
            "params": {"title": "WiseNtry", "description": "Tools",
                       "url": "https://example.com"}})
        self.assertIn("og:title", meta["text"])
        links = run_tool({
            "tool_id": "web_extract_links",
            "text": '<a href="https://example.com">x</a>'})
        self.assertIn("example.com", links["text"])
        with self.assertRaises(ToolError):
            run_tool({"tool_id": "web_fetch",
                      "params": {"url": "http://127.0.0.1/admin"}})
        with self.assertRaises(ToolError):
            run_tool({"tool_id": "web_fetch",
                      "params": {"url": "file:///etc/passwd"}})

    def test_finance_tools_step_by_step(self):
        pct = run_tool({"tool_id": "calc_percentage",
                        "params": {"mode": "percent_of",
                                   "percent": 15, "value": 200}})
        self.assertEqual(pct["data"]["result"], 30.0)
        self.assertIn("Formula", pct["text"])
        emi = run_tool({"tool_id": "calc_emi",
                        "params": {"principal": 100000,
                                   "annual_rate": 10, "months": 12}})
        self.assertEqual(emi["data"]["emi"], 8791.59)
        self.assertIn("Formula", emi["text"])
        gst = run_tool({"tool_id": "calc_gst",
                        "params": {"amount": 1000, "rate": 18}})
        self.assertIn("1180", gst["text"])


class TestSecurityLimits(unittest.TestCase):
    def test_unknown_tool_and_bad_payload(self):
        with self.assertRaises(ToolError):
            run_tool({"tool_id": "does_not_exist"})
        with self.assertRaises(ToolError):
            run_tool({"tool_id": "text_word_count", "files": "nope"})
        with self.assertRaises(ToolError):
            run_tool({"tool_id": "text_word_count",
                      "files": [{"filename": "a.txt",
                                 "content_base64": "!!!"}]})

    def test_file_count_and_text_limits(self):
        files = [payload_file(f"{i}.txt", b"x") for i in range(11)]
        with self.assertRaises(ToolError):
            run_tool({"tool_id": "zip_create", "files": files})
        with self.assertRaises(ToolError):
            run_tool({"tool_id": "text_word_count",
                      "text": "x" * 500_001})

    def test_zip_path_traversal_rejected(self):
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w") as archive:
            archive.writestr("../evil.txt", "no")
        with self.assertRaises(ToolError):
            run_tool({"tool_id": "zip_list",
                      "files": [payload_file("a.zip", out.getvalue(),
                                             "application/zip")]})

    def test_calculator_rejects_code(self):
        with self.assertRaises(ToolError):
            run_tool({"tool_id": "calc_calculator",
                      "text": "__import__('os').system('id')"})


class TestApiAndUi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rag.web import RagWebApp
        cls.app = RagWebApp.from_directories("data/corpus", "data/datasets")

    def test_catalog_route_run_and_health(self):
        status, body = self.app.tools_catalog()
        self.assertEqual(status, 200)
        self.assertEqual(body["count"], 170)
        status, body = self.app.tools_route(
            None, {"prompt": "merge pdf", "filenames": ["a.pdf"]})
        self.assertEqual(status, 200)
        self.assertEqual(body["route"]["tool_id"], "pdf_merge")
        status, body = self.app.tools_run(None, {
            "tool_id": "calc_percentage",
            "params": {"mode": "percent_of", "percent": 15, "value": 200}})
        self.assertEqual(status, 200)
        self.assertEqual(body["result"]["data"]["result"], 30.0)
        health = self.app.health()
        self.assertEqual(
            health["features"]["backend_tools_count"], 170)
        self.assertEqual(
            health["features"]["backend_tools_categories"]["Image"], 27)

    def test_chat_prompt_routing_and_missing_file_guidance(self):
        status, body = self.app.ask(
            {"question": "calculate 15% of 200"}, None)
        self.assertEqual(status, 200)
        self.assertEqual(body["mode"], "tool")
        self.assertEqual(body["tool_route"]["tool_id"], "calc_percentage")
        self.assertIn("30", body["answer"])
        status, body = self.app.ask({"question": "merge pdf"}, None)
        self.assertEqual(status, 200)
        self.assertEqual(body["tool_route"]["tool_id"], "pdf_merge")
        self.assertIn("needs more input", body["answer"])
        self.assertIsNone(body["download"])

    def test_tools_ui_patterns_svg_only(self):
        for marker in (
                "tools-composer", "tools-plus-btn", "tools-cap-menu",
                "tools-mode-pill", "tools-rail", "tools-search",
                "Ctrl K", "tools-workspace", "tools-result",
                "loadBackendTools", "/api/tools/route", "/api/tools/run",
                "renderToolsCatalog", "base64Download",
                "Structured result", "Wrap"):
            self.assertIn(marker, INDEX_HTML)
        emoji = [c for c in INDEX_HTML if ord(c) >= 0x1F000]
        self.assertEqual(emoji, [])


if __name__ == "__main__":
    unittest.main()
