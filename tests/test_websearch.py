"""Web search tests use only an in-memory local HTTP transport."""
import json
from unittest import TestCase
from unittest.mock import patch

import httpx

from src.embeddings import ModelError
from src.websearch import MAX_RESULTS, SEARCH_URL, web_search


class WebSearchTests(TestCase):
    def request(self, handler, question="What is a network?"):
        client = httpx.Client
        def factory(**kwargs):
            self.assertFalse(kwargs["trust_env"])
            self.assertFalse(kwargs["follow_redirects"])
            self.assertEqual(kwargs["timeout"].connect, 2)
            self.assertEqual(kwargs["timeout"].read, 30)
            return client(transport=httpx.MockTransport(handler), **kwargs)
        with patch("src.websearch.httpx.Client", side_effect=factory):
            return web_search(question)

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
