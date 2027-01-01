"""Web search tests use only an in-memory local HTTP transport."""
import json
from unittest import TestCase
from unittest.mock import patch

import httpx

from src.embeddings import ModelError
from src.websearch import MAX_RESULTS, SEARCH_URL, web_search


class WebSearchTests(TestCase):
    def request(self, handler, question="What is a network?", provider="ollama"):
        client = httpx.Client
        def factory(**kwargs):
            self.assertFalse(kwargs["trust_env"])
            self.assertFalse(kwargs["follow_redirects"])
            self.assertEqual(kwargs["timeout"].connect, 2)
            self.assertEqual(kwargs["timeout"].read, 30)
            return client(transport=httpx.MockTransport(handler), **kwargs)
        with patch("src.websearch.httpx.Client", side_effect=factory):
            if provider == "ollama":
                return web_search(question)
            return web_search(question, provider=provider)

    def test_only_question_sent_fresh_and_snippet_preserved(self):
        calls = []
        snippet = "  Complete snippet.\n" + "Long content. " * 1000 + "最後  "
        def handler(request):
            calls.append(request)
            self.assertEqual(str(request.url), SEARCH_URL)
            self.assertEqual(request.method, "POST")
            self.assertEqual(request.headers["Cache-Control"], "no-store")
            self.assertEqual(json.loads(request.content), {"query": "A clean question", "max_results": MAX_RESULTS})
            self.assertNotIn("authorization", request.headers)
            return httpx.Response(200, json={"results": [dict(url="https://example.org/page", title="Title", content=snippet)]})
        first = self.request(handler, "A clean question")
        second = self.request(handler, "A clean question")
        self.assertEqual(len(calls), 2)
        self.assertEqual(first["hits"], second["hits"])
        self.assertEqual(first["mode"], "Web search")
        self.assertEqual(first["warning"], "")
        self.assertIsInstance(first["ms"], int)
        hit = first["hits"][0]
        self.assertEqual(hit["text"], snippet)
        self.assertEqual(hit["id"], "web:https://example.org/page")
        self.assertEqual(hit["location"], "example.org")
        self.assertEqual(hit["collection"], "Web")
        for key in ("subject", "unit", "heading"):
            self.assertEqual(hit[key], "")

    def test_filters_unsafe_links_and_malformed_results(self):
        invalid = [None, {}, {"url": "https://example.org", "title": 2, "content": "body"}]
        urls = ["javascript:alert(1)", "file:///tmp/note", "//example.org", "https://user:pass@example.org",
                "https://example.org:bad", "https://example.org\\bad", "https://example.org/\npath"]
        for value in invalid + [dict(url=url, title="Title", content="Body") for url in urls]:
            with self.subTest(value=value):
                result = self.request(lambda request: httpx.Response(200, json={"results": [value]}))
                self.assertEqual(result["hits"], [])

    def test_duplicate_and_empty_results(self):
        valid = dict(url="http://example.org", title="Title", content="Body")
        result = self.request(lambda request: httpx.Response(200, json={"results": [valid, valid]}))
        self.assertEqual(len(result["hits"]), 1)
        self.assertEqual(self.request(lambda request: httpx.Response(200, json={"results": []}))["hits"], [])
        self.assertEqual(self.request(lambda request: httpx.Response(200, json={"results": None}))["hits"], [])

    def test_user_friendly_errors_do_not_expose_server_response(self):
        for status, message in [(401, "Sign in"), (403, "Sign in"), (429, "rate limit"),
                                (404, "Update Ollama"), (500, "unavailable"), (302, "unavailable")]:
            with self.subTest(status=status):
                with self.assertRaisesRegex(ModelError, message) as caught:
                    self.request(lambda request: httpx.Response(status, text="private server details", headers={"Location": "https://example.org"}))
                self.assertNotIn("private server details", str(caught.exception))

    def test_invalid_payload_and_connection_errors(self):
        for payload in (None, [], {}, {"results": "wrong"}):
            with self.subTest(payload=payload), self.assertRaisesRegex(ModelError, "invalid web search response"):
                self.request(lambda request: httpx.Response(200, json=payload))
        with self.assertRaisesRegex(ModelError, "invalid web search response"):
            self.request(lambda request: httpx.Response(200, text="not JSON"))
        for error, message in [(httpx.ConnectError("private details"), "Cannot reach local Ollama"),
                               (httpx.ReadTimeout("private details"), "timed out")]:
            def fail(request):
                raise error
            with self.assertRaisesRegex(ModelError, message):
                self.request(fail)

    def test_invalid_question_never_contacts_ollama(self):
        with patch("src.websearch.httpx.Client") as client:
            for question in (None, "", "   ", "x" * 1201):
                with self.assertRaises(ValueError):
                    web_search(question)
            client.assert_not_called()

    def test_ollama_402_is_a_friendly_error_without_retry_or_response_body(self):
        calls = []
        def handler(request):
            calls.append(request)
            return httpx.Response(402, text="private billing response")

        with self.assertRaises(ModelError) as caught:
            self.request(handler)
        message = str(caught.exception)
        self.assertIn("402", message)
        self.assertIn("Ollama", message)
        self.assertNotIn("private billing response", message)
        self.assertEqual(len(calls), 1)

    def test_firecrawl_is_explicit_keyless_and_preserves_snippets(self):
        calls = []
        snippet = "  Firecrawl description\nwith spacing.  "
        def handler(request):
            calls.append(request)
            self.assertEqual(str(request.url), "https://api.firecrawl.dev/v2/search")
            self.assertEqual(request.method, "POST")
            self.assertEqual(request.headers["Cache-Control"], "no-store")
            self.assertEqual(json.loads(request.content), {"query": "A clean question", "limit": MAX_RESULTS})
            self.assertNotIn("authorization", request.headers)
            return httpx.Response(200, json={"success": True, "data": {"web": [
                {"title": "Title", "url": "https://example.org/page", "description": snippet}
            ]}})

        result = self.request(handler, "A clean question", provider="firecrawl")
        self.request(handler, "A clean question", provider="firecrawl")
        self.assertEqual(len(calls), 2)
        self.assertEqual(result["provider"], "firecrawl")
        self.assertEqual(result["mode"], "Web search")
        self.assertEqual(result["warning"], "")
        self.assertEqual(result["hits"][0]["text"], snippet)
        self.assertEqual(result["hits"][0]["url"], "https://example.org/page")
        self.assertEqual(result["hits"][0]["location"], "example.org")

    def test_firecrawl_applies_url_safety_and_rejects_invalid_payloads_and_429(self):
        unsafe = ["javascript:alert(1)", "file:///tmp/note", "//example.org",
                  "https://user:pass@example.org", "https://example.org:bad",
                  "https://example.org\\bad", "https://example.org/\npath"]
        for url in unsafe:
            with self.subTest(url=url):
                result = self.request(
                    lambda request: httpx.Response(200, json={"success": True, "data": {"web": [
                        {"title": "Title", "url": url, "description": "Body"}
                    ]}}), provider="firecrawl")
                self.assertEqual(result["hits"], [])

        for payload in (None, [], {}, {"success": False}, {"success": True, "data": {}},
                        {"success": True, "data": {"web": "wrong"}}):
            with self.subTest(payload=payload), self.assertRaisesRegex(ModelError, "invalid web search response"):
                self.request(lambda request: httpx.Response(200, json=payload), provider="firecrawl")
        with self.assertRaisesRegex(ModelError, "rate limit"):
            self.request(lambda request: httpx.Response(429, text="private server details"), provider="firecrawl")

    def test_unknown_provider_fails_before_io(self):
        with patch("src.websearch.httpx.Client") as client:
            with self.assertRaises(ValueError):
                web_search("A clean question", provider="unknown")
            client.assert_not_called()
