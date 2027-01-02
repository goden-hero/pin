"""Offline regressions for the default Ask search planner."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import httpx
import ollama

import main
from src.database import connect, initialize
from src.embeddings import Models
from src.ingest import Subject, sync
from src.server import StudyApp


INSTRUCT_TAG = "qwen3:4b-instruct"
LEGACY_TAG = "qwen3:4b"
WRITER_TAG = "llama3.1:8b"


class ThinkingDefaultTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        notes = root / "notes"
        notes.mkdir()
        (notes / "relay.md").write_text(
            "A relay uses an electromagnet to open or close electrical contacts.", encoding="utf-8"
        )
        self.db = root / "index.db"
        initialize(self.db)
        sync(self.db, [Subject("Circuits", notes)])
        self.tags = [INSTRUCT_TAG, LEGACY_TAG, WRITER_TAG]
        self.planner_calls = []

        def respond(request):
            if request.url.path == "/api/tags":
                return httpx.Response(200, json={"models": [{"model": tag} for tag in self.tags]})
            if request.url.path == "/api/chat":
                payload = json.loads(request.content)
                self.planner_calls.append(payload)
                return httpx.Response(200, json={
                    "message": {"role": "assistant", "content": '{"topics":[]}'}, "done": True
                })
            raise AssertionError(f"Unexpected offline request: {request.url.path}")

        client = ollama.Client(transport=httpx.MockTransport(respond))
        self.addCleanup(client.close)
        self.models = Models(client)
        self.app = StudyApp(self.db, self.models)

    def ask(self, **options):
        # Keep answer generation separate: the model selection below is the writer's,
        # while the real research path chooses and calls the search planner.
        with patch("src.server.evidence_stream", return_value=iter(())) as writer:
            events = list(self.app.events({
                "question": "How does a relay work?", "model": WRITER_TAG, **options
            }))
        self.assertEqual(writer.call_args.args[4], WRITER_TAG)
        self.assertTrue(any(event.get("hits") for event in events))
        return events

    def test_ask_without_flag_plans_with_instruct_and_disables_model_thinking(self):
        events = self.ask()
        self.assertEqual(events[0]["planning"], INSTRUCT_TAG)
        self.assertEqual(events[1]["thinking"], INSTRUCT_TAG)
        self.assertEqual(len(self.planner_calls), 1)
        self.assertEqual(self.planner_calls[0]["model"], INSTRUCT_TAG)
        self.assertIs(self.planner_calls[0]["think"], False)

    def test_explicit_off_skips_planner_and_retains_sources(self):
        events = self.ask(thinking=False)
        self.assertEqual(self.planner_calls, [])
        self.assertFalse(any("planning" in event or "thinking" in event for event in events))

    def test_missing_instruct_falls_back_to_original_qwen_planner(self):
        self.tags.remove(INSTRUCT_TAG)
        events = self.ask()
        self.assertEqual(events[0]["planning"], LEGACY_TAG)
        self.assertEqual(events[1]["thinking"], LEGACY_TAG)
        self.assertEqual(len(self.planner_calls), 1)
        self.assertEqual(self.planner_calls[0]["model"], LEGACY_TAG)
        self.assertIs(self.planner_calls[0]["think"], True)

    def test_cli_default_and_no_thinking_forward_independent_writer_choice(self):
        for flags, expected in (([], True), (["--no-thinking"], False), (["--thinking"], True)):
            with self.subTest(flags=flags):
                argv = ["main.py", "ask", "How does a relay work?", "--model", WRITER_TAG, *flags]
                found = {"hits": [], "mode": "Keyword", "ms": 0, "warning": ""}
                with (patch("sys.argv", argv), patch("main.initialize"),
                      patch("main.Models", return_value=self.models),
                      patch("main.connect", side_effect=lambda: connect(self.db)),
                      patch("main.research", return_value=iter([found])) as research,
                      patch("main.answer", return_value=iter(())) as answer,
                      patch("sys.stdout", new_callable=io.StringIO),
                      patch("sys.stderr", new_callable=io.StringIO)):
                    main.main()
                self.assertIs(research.call_args.kwargs["thinking"], expected)
                self.assertEqual(answer.call_args.kwargs["model"], WRITER_TAG)
