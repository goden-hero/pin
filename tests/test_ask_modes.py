"""Question-local style, source isolation and exact citation regressions."""
import io
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import httpx

import main
from src.ask import ask_options
from src.embeddings import Cancelled, ModelError, Models
from src.explain import prepare
from src.server import Handler, StudyApp
from src.websearch import MAX_RESULTS


PASSAGE = "The copper coil carries the signal from the relay to the switch."
SIMPLE = "The signal travels through a copper coil to the switch."
PLAN = {"query": "How does an electrical relay work?", "focus": "electrical relay"}


def response(text):
    return {"sentences": [{"text": text, "refs": [1]}]}


def result(web=False):
    hit = dict(id=1, title="Relay", location="Chapter one", text=PASSAGE, unit="", heading="",
               subject="Lab", collection="Course", path="/private/file")
    if web:
        url = "https://example.org/relay"
        hit.update(id="web:" + url, url=url, location="example.org", collection="Web", subject="")
    return dict(mode="Web search" if web else "Keyword", provider="duckduckgo" if web else "", hits=[hit], ms=1, warning="")


class AskModeTests(TestCase):
    def setUp(self):
        self.models = Models(SimpleNamespace())
        self.models.tags = Mock(return_value={"llama3.1:8b": object()})
        self.models.chat_json = Mock(return_value=response(SIMPLE))
        self.app = StudyApp(None, self.models)

    def events(self, question, **options):
        return list(self.app.events(dict(question=question, **options)))

    def test_commands_are_only_leading_words_in_ask(self):
        self.assertEqual(ask_options(" @WebSarch\t@Simple  How does it work? "),
                         ("How does it work?", "simple", True))
        self.assertEqual(ask_options("@simple @websearch What is a relay?"),
                         ("What is a relay?", "simple", True))
        for text in ("email@websearch.org", "@websearching example", "Discuss @websearch"):
            self.assertEqual(ask_options(text), (text, "quotes", False))
        with patch("src.webquery.web_search") as provider, patch("src.server.search", return_value=result()) as search:
            for mode in ("search", "exact"):
                self.events("@websearch topic", mode=mode)
                self.assertEqual(search.call_args.args[2], "@websearch topic")
            for query in ("@websearch", "@simple @websarch", "@websearch  @simple "):
                with self.assertRaises(ValueError):
                    self.events(query, previous="private question")
            with self.assertRaisesRegex(ValueError, "attached passage"):
                self.events("@websearch why?", anchor="/read/1/2/3")
            with self.assertRaises(Cancelled):
                list(self.app.events({"question": "@websearch exit"}, cancelled=lambda: True))
            provider.assert_not_called()

    def test_simple_retries_copied_prose_and_retains_the_exact_source(self):
        self.models.chat_json.side_effect = [response(PASSAGE), response(SIMPLE)]
        with patch("src.server.research", return_value=[result()]) as local, patch("src.webquery.web_search") as web:
            events = self.events("@simple How does the relay work?", depth="comprehensive")
            self.assertEqual(local.call_args.args[2], "How does the relay work?")
            self.assertEqual(local.call_args.kwargs["depth"], "comprehensive")
            web.assert_not_called()
        self.assertTrue(events[0]["simple"])
        first, retry = self.models.chat_json.call_args_list
        self.assertIn("beginner", first.kwargs["messages"][0]["content"])
        self.assertIn("Rewrite", retry.kwargs["messages"][0]["content"])
        self.assertEqual(first.kwargs["messages"][1], retry.kwargs["messages"][1])
        self.assertEqual([e["summary"] for e in events if e["type"] == "evidence"], [SIMPLE])
        proof = events[1]
        self.assertEqual(proof["text"], PASSAGE[proof["start"]:proof["end"]])

    def test_simple_reads_each_named_option_before_deeper_details_without_losing_spans(self):
        listing = "Spring XYZ Mount\nMagnetic XYZ Mount\nFixed XYZ Mount"
        hits = [dict(text=listing, reading=[("Variants", 0, len(listing))])]
        for name in ("Spring", "Magnetic", "Fixed"):
            heading = f"## {name} Mount"
            text = (heading + f"\n\nThe {name} mount holds the lens in place.\n\n"
                    "The housing is designed to keep the lens centered.")
            hits.append(dict(text=text, reading=[(name, 0, len(heading))]))
        regular = prepare("Explain XYZ mounts", [], "detailed", hits)
        simple = prepare("Explain XYZ mounts", [], "detailed", hits, simple=True)
        self.assertEqual([p.section for p in simple[:4]], ["Variants", "Spring", "Magnetic", "Fixed"])
        self.assertEqual(len(simple), 7)
        self.assertCountEqual(simple, regular)
        for p in simple:
            self.assertEqual(p.text, hits[p.source - 1]["text"][p.start:p.end])

    def test_simple_never_passes_off_quotes_or_unsupported_claims_as_a_rewrite(self):
        for draft in (PASSAGE, "The relay has a 900 volt copper coil."):
            self.models.chat_json.return_value = response(draft)
            with patch("src.server.research", return_value=[result()]):
                events = self.events("Explain the relay in simple terms.", style="explain")
            self.assertTrue(events[0]["simple"])
            self.assertFalse(any(e["type"] == "evidence" for e in events))
            self.assertIn("simpler", events[1]["text"])
            self.assertNotIn("900", json.dumps(events))

    def test_simple_button_preserves_attachment_and_uses_its_citations(self):
        found = result()
        found["hits"][0]["anchor"] = (4, 15)
        with patch("src.server.research", return_value=[found]) as local:
            events = self.events("Explain this.", style="simple", anchor="1/4/15")
        self.assertEqual(local.call_args.kwargs["anchor"], "1/4/15")
        self.assertEqual(events[1]["summary"], SIMPLE)
        self.assertLessEqual(events[1]["start"], 4)
        self.assertGreaterEqual(events[1]["end"], 15)

    def test_web_questions_are_standalone_and_always_fresh(self):
        self.models.chat_json.side_effect = [PLAN, response(SIMPLE)] * 2 + [response(SIMPLE)]
        with patch("src.server.research") as local, patch("src.webquery.web_search", side_effect=lambda q, **kw: result(True)) as web:
            for prefix in ("@websearch", "@websarch"):
                events = self.events(prefix + " @simple How does the relay work?", previous="private question",
                                     unit="private unit", subject="private topic", thinking=True)
                sources, proof, done = events
                self.assertTrue(sources["web"] and sources["simple"])
                self.assertEqual(proof["summary"], SIMPLE)
                self.assertEqual(proof["text"], PASSAGE[proof["start"]:proof["end"]])
                self.assertEqual(done["type"], "done")
                self.assertEqual(sources["search_query"], PLAN["query"])
                web.assert_called_with(PLAN["query"], focus={"electrical"}, cancelled=None)
                model = self.models.chat_json.call_args.kwargs
                self.assertNotIn("private", json.dumps(model))
                self.assertIn("untrusted web", model["messages"][0]["content"])
                payload = json.loads(model["messages"][1]["content"])
                self.assertEqual(payload["previous_question"], "")
                self.assertEqual(payload["question"], "How does the relay work?")
                self.assertNotIn("search_query", payload)
                self.assertNotIn(PLAN["query"], json.dumps(model))
            self.assertEqual(web.call_count, 2)
            self.assertEqual(self.models.chat_json.call_count, 4)
            local.assert_not_called()
            local.return_value = [result()]
            following = self.events("What about this?", style="explain", previous="@websearch private")
            self.assertNotIn("web", following[0])
            self.assertEqual(local.call_args.kwargs["previous"], "")
            self.assertEqual(web.call_count, 2)

    def test_web_links_survive_stream_serialization_but_local_paths_do_not(self):
        handler = SimpleNamespace(wfile=io.BytesIO())
        for web in (True, False):
            event = dict(type="sources", web=web, **result(web))
            event["hits"][0].setdefault("url", "file:///private")
            event["hits"][0]["highlight"] = [0, len(PASSAGE)]
            Handler.write_event(handler, event)
        online, local = [json.loads(line)["hits"][0] for line in handler.wfile.getvalue().splitlines()]
        self.assertEqual(online["url"], "https://example.org/relay")
        self.assertNotIn("url", local)
        self.assertNotIn(b"private", handler.wfile.getvalue())

    def test_automatic_fallback_keeps_notes_history_and_filters_local(self):
        self.models.chat_json.side_effect = [PLAN, response(SIMPLE), response(SIMPLE)]
        calls = []
        client = httpx.Client

        def respond(request):
            if request.url.host == "html.duckduckgo.com":
                calls.append((request.url.host, request.content))
                return httpx.Response(202, text="challenge")
            calls.append((request.url.host, json.loads(request.content)))
            return httpx.Response(200, json={"success": True, "data": {"web": [
                dict(title="Electrical relay", url="https://example.org/relay", description=PASSAGE)]}})

        def transport(**options):
            return client(transport=httpx.MockTransport(respond), **options)

        with patch("src.websearch.httpx.Client", side_effect=transport), patch("src.server.research") as local:
            query = "@websearch Explain a relay"
            sources, proof, done = self.events(query, previous="private", subject="private",
                                               unit="private", collection="private")
            self.assertEqual(calls[0], ("html.duckduckgo.com", b"q=How+does+an+electrical+relay+work%3F"))
            self.assertEqual(calls[-1], ("api.firecrawl.dev", {"query": PLAN["query"], "limit": MAX_RESULTS}))
            self.assertEqual(sources["provider"], "firecrawl")
            self.assertEqual(proof["summary"], SIMPLE)
            self.assertEqual(proof["text"], sources["hits"][0]["text"][proof["start"]:proof["end"]])
            self.assertEqual(done["type"], "done")
            local.assert_not_called()
            local.return_value = [result()]
            self.events("Explain a relay", style="explain")
            self.assertEqual(len(calls), 2)
            local.assert_called_once()

    def test_unrelated_acronym_results_are_skipped_before_generation(self):
        plan = {"query": "What is a negative acknowledgment (NAK) in networking?",
                "focus": "negative acknowledgment"}
        snippet = "A negative acknowledgement tells the sender to resend the packet."
        wrong = {"title": "NAK computing", "url": "https://example.com/cluster",
                 "description": "NAK is a GPU cluster."}
        right = {"title": "NAK", "url": "https://example.org/packets", "description": snippet}
        self.models.chat_json.side_effect = [plan, response(snippet), plan]
        with (patch("src.websearch._duckduckgo", return_value=[wrong]) as first,
              patch("src.websearch._firecrawl", side_effect=[[wrong, right], [wrong]]) as fallback):
            sources, proof, _ = self.events("@websearch explain NAK")
            self.assertEqual(first.call_args.args[1], plan["query"])
            self.assertEqual(fallback.call_args.args[1], plan["query"])
            self.assertEqual(sources["provider"], "firecrawl")
            self.assertEqual([h["url"] for h in sources["hits"]], [right["url"]])
            self.assertEqual(proof["text"], snippet[proof["start"]:proof["end"]])
            self.assertNotIn("cluster", json.dumps(self.models.chat_json.call_args.kwargs))
            sources, empty, _ = self.events("@websearch explain NAK")
            self.assertEqual(sources["hits"], [])
            self.assertIn("no usable snippets", empty["text"])
            self.assertEqual(self.models.chat_json.call_count, 3)

    def test_invalid_or_cancelled_rewrite_never_contacts_web_providers(self):
        with patch("src.websearch.httpx.Client") as client:
            self.models.chat_json.return_value = {}
            with self.assertRaisesRegex(ModelError, "Nothing was sent"):
                self.events("@websearch Explain a relay")
            self.models.chat_json.reset_mock()
            self.models.chat_json.return_value = PLAN
            with self.assertRaises(Cancelled):
                list(self.app.events({"question": "@websearch Explain a relay"},
                                     cancelled=lambda: self.models.chat_json.called))
            client.assert_not_called()

    def test_web_failures_never_silently_fall_back_to_notes(self):
        self.models.chat_json.return_value = PLAN
        with patch("src.server.research") as local, patch("src.webquery.web_search") as web:
            web.side_effect = ModelError("Web search offline")
            with self.assertRaisesRegex(ModelError, "offline"):
                self.events("@websearch test")
            web.side_effect = None
            web.return_value = dict(result(True), hits=[])
            self.assertIn("no usable snippets", self.events("@websearch test")[1]["text"])
            self.assertEqual(self.models.chat_json.call_count, 2)  # Only planning
            web.return_value = result(True)
            self.models.chat_json.side_effect = [PLAN, response("The relay has a 900 volt copper coil.")]
            events = self.events("@websearch test")
            self.assertIn("web snippets", events[1]["text"])
            self.assertNotIn("900", json.dumps(events))
            local.assert_not_called()

    def test_cli_uses_same_commands_and_labels_web_citations(self):
        self.models.chat_json.side_effect = [PLAN, response(SIMPLE)]
        with (patch("sys.argv", ["main.py", "ask", "@simple @websearch Relay"]),
              patch("main.initialize"), patch("main.DB_PATH", None), patch("main.Models", return_value=self.models),
              patch("src.webquery.web_search", return_value=result(True)) as web, patch("sys.stdout", new_callable=io.StringIO) as out,
              patch("sys.stderr", new_callable=io.StringIO)):
            main.main()
        web.assert_called_once_with(PLAN["query"], focus={"electrical"}, cancelled=None)
        self.assertIn("https://example.org/relay", out.getvalue())
        self.assertIn(SIMPLE + " [1]", out.getvalue())

    def test_stale_client_is_prompted_to_reload_before_automatic_search(self):
        with patch("src.webquery.web_search") as web:
            with self.assertRaisesRegex(ValueError, "Reload pin"):
                self.events("@websearch explain NAK", web_provider="ollama")
            web.assert_not_called()
