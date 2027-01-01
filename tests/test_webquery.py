"""Offline web query planning with synthetic, scoped note vocabulary."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import httpx

from src.database import initialize
from src.embeddings import Cancelled, ModelError
from src.explain import stems
from src.ingest import Subject, sync
from src.webquery import SCHEMA, planned_web_search, topic_words, write_query


class WebQueryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.db = self.root / "index.sqlite3"
        initialize(self.db)
        self.subjects = []
        for name in ("secretcurriculum", "hiddenprogramme"):
            folder = self.root / name
            folder.mkdir()
            self.subjects.append(Subject(name, folder))
        self.network = self.note(0, "privatefilename.md", "MAC controls ethernet frames and medium access.", "4")
        self.note(1, "confidentialfilename.md", "MAC authenticates messages using cryptographic keys.", "5")
        self.note(0, "unrelated.md", "Photosynthesis needs sunlight and chlorophyll.", "4")
        sync(self.db, self.subjects)
        self.models = Mock()
        self.models.tags.return_value = ["test-model"]
        self.models.chat_tag.return_value = "test-model"
        self.models.chat_json.return_value = {
            "query": "MAC medium access control ethernet frames",
            "focus": "medium access control",
        }

    def note(self, subject, name, body, unit):
        path = self.subjects[subject].root / name
        path.write_text(f"---\ntitle: privatetitle\nunit: {unit}\n"
                        f"collection: privatecollection\n---\n{body}\n", encoding="utf-8")
        return path

    def test_matching_subjects_keep_distinct_context_without_metadata(self):
        groups = [set(group) for group in topic_words(self.db, "What is MAC?")]
        self.assertEqual(len(groups), 2)
        self.assertTrue(any({"ethernet", "frames", "medium"} <= group for group in groups))
        self.assertTrue(any({"authenticates", "cryptographic", "keys"} <= group for group in groups))
        words = set.union(*groups)
        self.assertTrue(words.isdisjoint({"mac", "photosynthesis", "sunlight", "chlorophyll",
                                          "secretcurriculum", "hiddenprogramme", "privatetitle",
                                          "privatecollection", "privatefilename", "confidentialfilename"}))

    def test_current_question_and_scope_select_context(self):
        groups = topic_words(self.db, "What is MAC?", subject="secretcurriculum",
                             unit="4", collection="privatecollection")
        self.assertEqual(len(groups), 1)
        self.assertIn("ethernet", groups[0])
        self.assertNotIn("cryptographic", groups[0])
        self.assertEqual(topic_words(self.db, "photosynthesis", subject="hiddenprogramme"), [])
        changed = topic_words(self.db, "photosynthesis", subject="secretcurriculum")
        self.assertEqual(len(changed), 1)
        self.assertIn("chlorophyll", changed[0])
        self.assertNotIn("ethernet", changed[0])

    def test_resync_updates_context_and_removes_deleted_notes(self):
        self.assertIn("ethernet", topic_words(self.db, "MAC", subject="secretcurriculum")[0])
        self.network.write_text("MAC schedules wireless transmissions.\n", encoding="utf-8")
        sync(self.db, self.subjects)
        words = topic_words(self.db, "MAC", subject="secretcurriculum")[0]
        self.assertIn("wireless", words)
        self.assertNotIn("ethernet", words)
        self.network.unlink()
        sync(self.db, self.subjects)
        self.assertEqual(topic_words(self.db, "MAC", subject="secretcurriculum"), [])

    def test_empty_or_absent_context_still_plans_question(self):
        empty = self.root / "empty.sqlite3"
        initialize(empty)
        for path in (None, empty):
            with self.subTest(path=path):
                self.assertEqual(topic_words(path, "What is MAC?"), [])
                query, _ = write_query(path, self.models, "What is MAC?")
                self.assertEqual(query, self.models.chat_json.return_value["query"])
                payload = json.loads(self.models.chat_json.call_args.kwargs["messages"][1]["content"])
                self.assertEqual(payload, {"question": "What is MAC?", "topic_words": []})
        self.assertEqual(topic_words(self.db, "the and of"), [])

    def test_rewrite_uses_current_scoped_vocabulary_and_local_focus_stems(self):
        self.models.chat_json.return_value = {
            "query": "  MAC medium access controls ethernet frames  ",
            "focus": "MAC medium access control imaginary",
        }
        query, focus = write_query(self.db, self.models, "What is MAC?", model="chosen",
                                   subject="secretcurriculum", unit="4")
        self.assertEqual(query, "MAC medium access controls ethernet frames")
        self.assertEqual(focus, stems("medium access control"))
        self.models.chat_tag.assert_called_once_with(["test-model"], "chosen")
        call = self.models.chat_json.call_args.kwargs
        self.assertEqual(call["model"], "test-model")
        self.assertEqual(call["format"], SCHEMA)
        self.assertEqual(call["keep_alive"], 0)
        payload = json.loads(call["messages"][1]["content"])
        self.assertEqual(set(payload), {"question", "topic_words"})
        self.assertEqual(payload["question"], "What is MAC?")
        self.assertEqual(payload["topic_words"], topic_words(self.db, "What is MAC?",
                                                          subject="secretcurriculum", unit="4"))

    def test_empty_focus_is_allowed(self):
        self.models.chat_json.return_value = {"query": "ethernet frame limits", "focus": ""}
        self.assertEqual(write_query(None, self.models, "ethernet frame limits"),
                         ("ethernet frame limits", set()))

    def test_rare_expansion_is_kept_when_only_in_model_focus(self):
        self.network.write_text("An optical relay (ORL) switches light signals. "
                                "ORL examples are at https://private.example/prototype and /tmp/secrets.",
                                encoding="utf-8")
        sync(self.db, self.subjects)
        self.models.chat_json.return_value = {"query": "How does an ORL work?", "focus": "optical relay"}
        query, focus = write_query(self.db, self.models, "Explain ORL")
        self.assertIn("optical relay", query)
        self.assertEqual(focus, stems("optical relay"))
        prompt = self.models.chat_json.call_args.kwargs["messages"][1]["content"]
        for term in ("private", "prototype", "secrets"):
            self.assertNotIn(term, prompt)

    def test_shared_acronym_alone_is_not_a_distinguishing_term(self):
        self.models.chat_json.return_value = {"query": "How does MAC handle ethernet frames?", "focus": "MAC"}
        _, focus = write_query(self.db, self.models, "Explain MAC", subject="secretcurriculum")
        self.assertEqual(focus, stems("ethernet frames"))

    def test_provider_only_receives_generated_query_and_response_keeps_it_separate(self):
        plan = self.models.chat_json.return_value
        row = dict(title="MAC", url="https://example.org/frames",
                   description="Medium access control governs frame transmission.")
        with (patch("src.websearch._duckduckgo", return_value=[]) as first,
              patch("src.websearch._firecrawl", return_value=[row]) as fallback):
            result = planned_web_search(self.db, self.models, "What is MAC?", subject="secretcurriculum")
        for provider in (first, fallback):
            self.assertEqual(provider.call_args.args[1:], (plan["query"],))
            self.assertEqual(provider.call_args.kwargs, {})
        self.assertEqual(result["search_query"], plan["query"])
        self.assertEqual(result["hits"][0]["text"], row["description"])
        self.assertNotIn("search_query", result["hits"][0])
        self.assertNotIn("secretcurriculum", json.dumps(result))

    def test_invalid_plans_fail_without_falling_back_to_raw_question(self):
        invalid = [None, [], "invalid json", {}, {"query": "MAC"},
                   {"query": 12, "focus": ""}, {"query": "MAC", "focus": None}]
        invalid += [{"query": value, "focus": ""} for value in
                    ("", "   ", "x" * 1201, "MAC\nsecret", "user@example.org",
                     "https://example.org", "/home/example/notes", "C:\\home\\example")]
        for plan in invalid:
            with self.subTest(plan=plan):
                self.models.chat_json.return_value = plan
                with self.assertRaisesRegex(ModelError, "Nothing was sent"):
                    write_query(None, self.models, "What is MAC?")

    def test_planner_errors_are_wrapped_but_cancellation_propagates(self):
        for error in (ValueError("bad JSON"), OSError("offline"), httpx.ConnectError("offline")):
            with self.subTest(error=type(error).__name__):
                self.models.chat_json.side_effect = error
                with self.assertRaisesRegex(ModelError, "Nothing was sent") as caught:
                    write_query(None, self.models, "What is MAC?")
                self.assertIs(caught.exception.__cause__, error)
        self.models.chat_json.side_effect = Cancelled()
        with self.assertRaises(Cancelled):
            write_query(None, self.models, "What is MAC?")
