"""Wikipedia source finder (rag.webresearch) -- fake opener only.

No test touches the network: every call injects a fake opener that
records the request and returns a canned MediaWiki payload (or
raises), so the suite stays offline and deterministic.
"""
import json
import unittest
import urllib.error
import urllib.parse

from rag.webresearch import USER_AGENT, search_sources


class FakeResponse:
    def __init__(self, payload, status=200):
        if isinstance(payload, (bytes, str)):
            self._raw = payload if isinstance(payload, bytes) \
                else payload.encode("utf-8")
        else:
            self._raw = json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self, _n=-1):
        return self._raw if _n is None or _n < 0 else self._raw[:_n]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeOpener:
    """Records (request, timeout) and replays a response/exception."""

    def __init__(self, result):
        self.result = result
        self.calls = []

    def __call__(self, request, timeout=None):
        self.calls.append((request, timeout))
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result

    @property
    def url(self):
        return self.calls[0][0].full_url

    @property
    def params(self):
        parsed = urllib.parse.urlparse(self.url)
        return dict(urllib.parse.parse_qsl(parsed.query))


def pages_payload(pages):
    return {"batchcomplete": True, "query": {"pages": pages}}


def page(title, index, extract="Some extract.", lang="en", **extra):
    slug = title.replace(" ", "_")
    return {
        "pageid": index,
        "ns": 0,
        "title": title,
        "index": index,
        "extract": extract,
        "fullurl": f"https://{lang}.wikipedia.org/wiki/{slug}",
        **extra,
    }


class TestSearchSources(unittest.TestCase):
    def test_returns_citations_in_relevance_order(self):
        opener = FakeOpener(FakeResponse(pages_payload([
            page("Photosynthesis", 2, "  Plants convert\n light.  "),
            page("Chlorophyll", 1, "The green pigment."),
        ])))
        result = search_sources("how do plants make food", opener=opener)
        self.assertEqual(result, [
            {"title": "Chlorophyll",
             "url": "https://en.wikipedia.org/wiki/Chlorophyll",
             "snippet": "The green pigment.",
             "source": "en.wikipedia.org"},
            {"title": "Photosynthesis",
             "url": "https://en.wikipedia.org/wiki/Photosynthesis",
             "snippet": "Plants convert light.",
             "source": "en.wikipedia.org"},
        ])

    def test_request_shape_and_user_agent(self):
        opener = FakeOpener(FakeResponse(pages_payload([])))
        search_sources("black holes & gravity", limit=3, timeout=4.5,
                       opener=opener)
        request, timeout = opener.calls[0]
        self.assertEqual(timeout, 4.5)
        parsed = urllib.parse.urlparse(opener.url)
        self.assertEqual(parsed.scheme, "https")
        self.assertEqual(parsed.hostname, "en.wikipedia.org")
        self.assertEqual(parsed.path, "/w/api.php")
        self.assertEqual(opener.params["action"], "query")
        self.assertEqual(opener.params["generator"], "search")
        self.assertEqual(opener.params["gsrsearch"],
                         "black holes & gravity")
        self.assertEqual(opener.params["gsrlimit"], "3")
        self.assertEqual(opener.params["gsrnamespace"], "0")
        self.assertIn("extracts", opener.params["prop"])
        self.assertEqual(request.get_header("User-agent"), USER_AGENT)
        self.assertIn("WiseNtryAI", USER_AGENT)
        self.assertIn("github.com", USER_AGENT)
        self.assertEqual(request.get_header("Accept"),
                         "application/json")

    def test_supported_languages_hit_their_wikipedia(self):
        for lang in ("en", "hi", "te", "de"):
            opener = FakeOpener(FakeResponse(pages_payload([
                page("Berlin", 1, lang=lang)])))
            result = search_sources("Berlin", opener=opener,
                                    language=lang)
            self.assertEqual(
                urllib.parse.urlparse(opener.url).hostname,
                f"{lang}.wikipedia.org")
            self.assertEqual(result[0]["source"],
                             f"{lang}.wikipedia.org")
            self.assertTrue(result[0]["url"].startswith(
                f"https://{lang}.wikipedia.org/wiki/"))

    def test_locale_forms_and_none_default_to_supported_code(self):
        for language, host in (("en-US", "en.wikipedia.org"),
                               ("TE_in", "te.wikipedia.org"),
                               (None, "en.wikipedia.org")):
            opener = FakeOpener(FakeResponse(pages_payload([])))
            search_sources("x", opener=opener, language=language)
            self.assertEqual(
                urllib.parse.urlparse(opener.url).hostname, host)

    def test_unsupported_language_rejected_before_any_request(self):
        for language in ("fr", "", "en.evil.example", "../../etc",
                         "english", 42):
            opener = FakeOpener(FakeResponse(pages_payload([])))
            with self.assertRaises(ValueError, msg=repr(language)):
                search_sources("Berlin", opener=opener,
                               language=language)
            self.assertEqual(opener.calls, [])

    def test_empty_query_returns_empty_without_request(self):
        opener = FakeOpener(FakeResponse(pages_payload([
            page("Berlin", 1)])))
        self.assertEqual(search_sources("   ", opener=opener), [])
        self.assertEqual(search_sources("", opener=opener), [])
        self.assertEqual(opener.calls, [])
        with self.assertRaises(TypeError):
            search_sources(None, opener=opener)

    def test_limit_and_timeout_validation_and_clamping(self):
        opener = FakeOpener(FakeResponse(pages_payload([])))
        for bad in (0, -1, True, "5", 2.5):
            with self.assertRaises(ValueError, msg=repr(bad)):
                search_sources("x", limit=bad, opener=opener)
        for bad in (0, -1, float("nan"), float("inf"), "8", True):
            with self.assertRaises(ValueError, msg=repr(bad)):
                search_sources("x", timeout=bad, opener=opener)
        self.assertEqual(opener.calls, [])

        search_sources("x", limit=100, timeout=999, opener=opener)
        self.assertEqual(opener.params["gsrlimit"], "20")
        self.assertEqual(opener.calls[0][1], 30.0)

    def test_limit_caps_returned_citations(self):
        opener = FakeOpener(FakeResponse(pages_payload([
            page(f"Topic {i}", i) for i in range(1, 8)])))
        result = search_sources("topic", limit=2, opener=opener)
        self.assertEqual([c["title"] for c in result],
                         ["Topic 1", "Topic 2"])

    def test_failures_return_empty_not_invented_sources(self):
        failures = [
            urllib.error.URLError("dns failed"),
            urllib.error.HTTPError(
                "https://en.wikipedia.org", 503, "down", None, None),
            TimeoutError("timed out"),
            RuntimeError("boom"),
        ]
        for failure in failures:
            opener = FakeOpener(failure)
            self.assertEqual(
                search_sources("Berlin", opener=opener), [],
                msg=repr(failure))

    def test_bad_payloads_return_empty(self):
        payloads = [
            FakeResponse(b"not json at all"),
            FakeResponse(b""),
            FakeResponse({"error": {"code": "badsearch"}}),
            FakeResponse({"query": {}}),
            FakeResponse({"query": {"pages": []}}),
            FakeResponse(["a", "list"]),
            FakeResponse(pages_payload([page("Berlin", 1)]),
                         status=503),
        ]
        for payload in payloads:
            self.assertEqual(
                search_sources("Berlin", opener=FakeOpener(payload)),
                [])

    def test_malformed_pages_skipped_and_duplicates_removed(self):
        opener = FakeOpener(FakeResponse(pages_payload([
            page("Berlin", 1),
            page("Berlin", 2),  # duplicate URL
            {"ns": 0, "index": 3, "extract": "no title"},
            page("Gone", 4, missing=""),
            page("Talk:Berlin", 5, ns=1),
            {"ns": 0, "title": "Evil", "index": 6,
             "fullurl": "https://evil.example/wiki/Evil",
             "extract": "foreign host must not be cited"},
            "not-a-dict",
        ])))
        result = search_sources("Berlin", opener=opener)
        self.assertEqual([c["title"] for c in result], ["Berlin"])

    def test_missing_fullurl_derives_canonical_url_from_title(self):
        opener = FakeOpener(FakeResponse(pages_payload([
            {"ns": 0, "title": "Sri Kamala Hospital", "index": 1,
             "extract": "A hospital."}])))
        result = search_sources("hospital", opener=opener)
        self.assertEqual(
            result[0]["url"],
            "https://en.wikipedia.org/wiki/Sri_Kamala_Hospital")

    def test_search_list_shape_strips_html_snippet(self):
        payload = {"query": {"search": [
            {"ns": 0, "title": "Ocean tide",
             "snippet": "Tides &amp; the <span class=\"searchmatch\">"
                        "Moon</span>."}]}}
        result = search_sources(
            "tides", opener=FakeOpener(FakeResponse(payload)))
        self.assertEqual(result, [{
            "title": "Ocean tide",
            "url": "https://en.wikipedia.org/wiki/Ocean_tide",
            "snippet": "Tides & the Moon.",
            "source": "en.wikipedia.org",
        }])

    def test_long_snippet_truncated(self):
        opener = FakeOpener(FakeResponse(pages_payload([
            page("Long", 1, extract="word " * 300)])))
        snippet = search_sources("long", opener=opener)[0]["snippet"]
        self.assertLessEqual(len(snippet), 501)
        self.assertTrue(snippet.endswith("…"))

    def test_opener_without_timeout_parameter(self):
        seen = []

        def opener(request):  # no timeout kwarg
            seen.append(request)
            return FakeResponse(pages_payload([page("Berlin", 1)]))

        result = search_sources("Berlin", opener=opener)
        self.assertEqual(len(seen), 1)
        self.assertEqual(result[0]["title"], "Berlin")

    def test_opener_may_return_payload_directly(self):
        payload = pages_payload([page("Berlin", 1)])
        result = search_sources(
            "Berlin", opener=lambda request, timeout=None: payload)
        self.assertEqual(result[0]["title"], "Berlin")

    def test_unicode_query_is_encoded(self):
        opener = FakeOpener(FakeResponse(pages_payload([])))
        search_sources("హైదరాబాద్ చరిత్ర", opener=opener, language="te")
        self.assertEqual(opener.params["gsrsearch"],
                         "హైదరాబాద్ చరిత్ర")
        self.assertNotIn("హైదరాబాద్", opener.url)  # percent-encoded


if __name__ == "__main__":
    unittest.main()
