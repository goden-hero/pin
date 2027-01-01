"""No live providers or local model servers are needed for these tests."""
from html import escape
import json
from unittest import TestCase
from unittest.mock import patch
from urllib.parse import parse_qs, quote

import httpx

from src.embeddings import Cancelled, ModelError
from src.websearch import DUCKDUCKGO_URL, FIRECRAWL_URL, MAX_RESULTS, web_search


class WebSearchTests(TestCase):
    def request(self, handler, question="What is a network?", **kwargs):
        client = httpx.Client

        def factory(**options):
            self.assertFalse(options["trust_env"])
            self.assertFalse(options["follow_redirects"])
            return client(transport=httpx.MockTransport(handler), **options)

        with patch("src.websearch.httpx.Client", side_effect=factory):
            return web_search(question, **kwargs)

    def test_duckduckgo_posts_only_question_fresh_and_decodes_organic_result(self):
        calls = []
        target = "https://example.org/page?a=1&b=2"
        wrapper = "//duckduckgo.com/l/?uddg=" + quote(target, safe="") + "&rut=ignored"
        html = f'''<div class="result results_links web-result"><div>
            <h2><a class="result__a" href="{escape(wrapper)}">A <b>network</b> &amp; more</a></h2>
            <a class="result__snippet">A <b>nested</b> snippet &amp; caf&eacute;.</a>
            </div></div>'''

        def handler(request):
            calls.append(request)
            self.assertEqual(str(request.url), "https://html.duckduckgo.com/html/")
            self.assertEqual(request.method, "POST")
            self.assertEqual(request.headers["content-type"], "application/x-www-form-urlencoded")
            self.assertEqual(parse_qs(request.content.decode()), {"q": ["network & routing?"]})
            self.assertEqual(request.headers["cache-control"], "no-store")
            self.assertNotIn("authorization", request.headers)
            self.assertNotIn("x-api-key", request.headers)
            return httpx.Response(200, text=html)

        first = self.request(handler, "network & routing?")
        second = self.request(handler, "network & routing?")
        self.assertEqual(len(calls), 2)  # No fetching destinations or cached second search.
        self.assertEqual(first["provider"], "duckduckgo")
        self.assertEqual(first["hits"], second["hits"])
        self.assertEqual(len(first["hits"]), 1)
        self.assertEqual(first["hits"][0]["url"], target)
        self.assertEqual(first["hits"][0]["title"], "A network & more")
        self.assertEqual(first["hits"][0]["text"], "A nested snippet & café.")
        self.assertEqual(first["hits"][0]["location"], "example.org")

    def test_duckduckgo_skips_ads_incomplete_rows_and_unsafe_links(self):
        def row(url, title="Title", snippet="Body", extra=""):
            return (f'<div class="result results_links web-result {extra}">'
                    f'<h2><a class="result__a" href="{escape(url)}">{title}</a></h2>'
                    + (f'<a class="result__snippet">{snippet}</a>' if snippet is not None else "")
                    + '</div>')

        unsafe = ["javascript:alert(1)", "file:///tmp/note", "https://user:pass@example.org",
                  "https://example.org:bad", "https://example.org\\bad",
                  "//duckduckgo.com/l/?uddg=javascript%3Aalert%281%29",
                  "//duckduckgo.com/l/?rut=missing", "//evil.example/l/?uddg=https%3A%2F%2Fexample.org"]
        html = (row("https://ads.example", extra="result--ad")
                + row("https://missing.example", snippet=None)
                + '<div class="result results_links web-result"><a class="result__snippet">Orphan snippet</a></div>'
                + row("https://empty.example", snippet=" ")
                + row("https://untitled.example", title="")
                + ''.join(row(url) for url in unsafe)
                + row("https://valid.example/page", title="Valid", snippet="Correct row"))
        calls = []
        def handler(request):
            calls.append(request)
            return httpx.Response(200, text=html)
        result = self.request(handler)
        self.assertEqual(len(calls), 1)
        self.assertEqual([(hit["url"], hit["text"]) for hit in result["hits"]],
                         [("https://valid.example/page", "Correct row")])

    def test_empty_results_challenges_limits_errors_and_unusable_pages_fall_back_once(self):
        snippet = "  A useful description.\n" + "Long content. " * 1000 + "最後  "
        result = dict(url="https://example.org/page", title="Title", description=snippet)
        attempts = [(202, "private challenge details"),
                    (200, '<form id="challenge-form">private challenge details</form>'),
                    (429, "private rate limit details"), (302, "private redirect details"),
                    (200, '<div class="no-results">No results found.</div>'),
                    (200, '<div class="web-result"><a class="result__snippet">Orphan</a></div>'),
                    (200, "<html>private unexpected response</html>"),
                    (None, "private connection details")]
        for status, body in attempts:
            calls = []

            def handler(request):
                url = str(request.url)
                calls.append(url)
                self.assertEqual(request.method, "POST")
                self.assertEqual(request.headers["cache-control"], "no-store")
                for header in ("authorization", "x-api-key", "cookie"):
                    self.assertNotIn(header, request.headers)
                if url == DUCKDUCKGO_URL:
                    if status is None:
                        raise httpx.ReadTimeout(body)
                    return httpx.Response(status, text=body, headers={"Location": "https://other.example",
                                                                     "Set-Cookie": "private=data"})
                self.assertEqual(url, "https://api.firecrawl.dev/v2/search")
                self.assertEqual(json.loads(request.content), {"query": "explain NAK", "limit": MAX_RESULTS})
                return httpx.Response(200, json={"success": True, "data": {"web": [
                    dict(result, url="javascript:alert(1)"), None, result, result]}})

            with self.subTest(status=status, body=body):
                found = self.request(handler, "explain NAK")
                self.assertEqual(calls, [DUCKDUCKGO_URL, FIRECRAWL_URL])
                self.assertEqual(found["provider"], "firecrawl")
                self.assertEqual(len(found["hits"]), 1)
                self.assertEqual(found["hits"][0]["text"], snippet)
                self.assertNotIn("private", json.dumps(found))

    def test_two_failures_report_safe_diagnostics_without_a_paid_or_local_retry(self):
        for status, detail in [(429, "rate limit"), (503, "503"), (200, "invalid")]:
            calls = []

            def handler(request):
                calls.append(str(request.url))
                if str(request.url) == DUCKDUCKGO_URL:
                    return httpx.Response(202, text="private challenge")
                return httpx.Response(status, text="private details")

            with self.subTest(status=status), self.assertRaisesRegex(ModelError, "DuckDuckGo.*Firecrawl.*" + detail) as error:
                self.request(handler)
            self.assertNotIn("private", str(error.exception))
            self.assertEqual(calls, [DUCKDUCKGO_URL, FIRECRAWL_URL])

    def test_empty_fallback_is_an_empty_search(self):
        def handler(request):
            if str(request.url) == DUCKDUCKGO_URL:
                return httpx.Response(200, text='<div class="no-results">No results</div>')
            return httpx.Response(200, json={"success": True, "data": {"web": []}})
        self.assertEqual(self.request(handler)["hits"], [])

    def test_invalid_and_cancelled_questions_do_not_contact_more_providers(self):
        with patch("src.websearch.httpx.Client") as client:
            for question in (None, "", "   ", "x" * 1201):
                with self.assertRaises(ValueError):
                    web_search(question)
            with self.assertRaises(Cancelled):
                web_search("Example", cancelled=lambda: True)
            client.assert_not_called()
        calls = []

        def handler(request):
            calls.append(str(request.url))
            return httpx.Response(202)

        with self.assertRaises(Cancelled):
            self.request(handler, cancelled=lambda: bool(calls))
        self.assertEqual(calls, [DUCKDUCKGO_URL])
