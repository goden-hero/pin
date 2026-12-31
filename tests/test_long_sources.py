"""Regression coverage for long Markdown sections and batched evidence."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import httpx
import ollama

from src.database import initialize
from src.embeddings import Models
from src.explain import prepare
from src.generate import evidence_stream
from src.ingest import Subject, sync
from src.passages import candidates
from src.research import research


class LongSourceTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.notes = root / "notes"
        self.notes.mkdir()
        self.db = root / "db"
        initialize(self.db)
        self.source = self.notes / "relay.md"
        self.source.write_text(
            "---\ntitle: Amber relay\nunit: 1\n---\n"
            "## Amber relay\n\nThe amber relay routes a signal through a copper coil.\n\n"
            + "This section describes routine relay behavior and signal timing.\n\n" * 28
            + "The reserve latch remains engaged for 17 seconds after the pulse ends.\n",
            encoding="utf-8",
        )
        (self.notes / "oscillator.md").write_text(
            "---\ntitle: Unrelated oscillator\n---\nThe oscillator uses a ceramic disc.\n",
            encoding="utf-8",
        )
        sync(self.db, [Subject("Lab", self.notes)])
        self.models = Models(ollama.Client(transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"models": [{"model": "llama3.1:8b", "digest": ""}]})
        )))
        self.addCleanup(self.models.client.close)

    def test_research_expands_a_seed_to_late_section_detail_with_exact_offsets(self):
        question = "Explain the amber relay"
        result, = research(self.db, None, question, thinking=False, use_vectors=False)
        hits = result["hits"]
        selected = prepare(question, candidates(hits), "detailed", hits)

        late = "The reserve latch remains engaged for 17 seconds after the pulse ends."
        matched = [(part, hits[part.source - 1]) for part in selected if late in part.text]
        self.assertTrue(matched, "late detail in the retrieved Markdown section should reach preparation")
        for part, hit in matched:
            self.assertEqual(part.text, hit["text"][part.start:part.end])
            self.assertEqual(hit.get("heading"), "Amber relay")

    def test_explain_and_quote_can_select_late_evidence_repeatedly_across_batches(self):
        # Supply many distinct, relevant source statements so the normal context budget
        # requires more than one model request. The mock chooses only IDs in each request.
        padding = " ".join(
            f"Relay stage {number} stores a distinct calibration value for the amber signal."
            for number in range(1, 181)
        )
        primary = {"id": 1, "title": "Relay procedure", "heading": "Amber relay",
                   "location": "Section 1", "text": padding +
                   " The reserve latch remains engaged for 17 seconds after the pulse ends."}
        secondary = {"id": 2, "title": "Relay notes", "heading": "Coil", "location": "Section 2",
                     "text": "The copper coil routes the amber relay signal."}
        hits = [primary, secondary]
        target = "The reserve latch remains engaged for 17 seconds after the pulse ends."
        calls = []

        def local_model(**kwargs):
            payload = json.loads(kwargs["messages"][1]["content"])
            calls.append(payload)
            if "evidence" in payload:
                rows = payload["evidence"]
                selected = []
                target_row = next((row for row in rows if target in row["text"]), None)
                coil_row = next((row for row in rows
                                 if "The copper coil routes the amber relay signal." in row["text"]), None)
                if target_row:
                    selected.append({"text": target, "refs": [target_row["id"]]})
                if coil_row:
                    selected.append({"text": "The copper coil routes the amber relay signal.",
                                     "refs": [coil_row["id"]]})
                return {"sentences": selected}
            # Quote selector IDs are local to this request. Choose the target when present;
            # otherwise choose a valid local passage without making a global-ID assumption.
            records = [passage for note in payload["notes"] for passage in note["passages"]]
            selected_rows = [row for row in records
                             if target in row["text"] or
                             "The copper coil routes the amber relay signal." in row["text"]]
            return {"passages": [row["id"] for row in selected_rows] or [records[0]["id"]]}

        with patch.object(self.models, "chat_json", side_effect=local_model) as chat:
            for style in ("explain", "quotes"):
                for _ in range(2):
                    before = chat.call_count
                    parts = list(evidence_stream(self.models, "Explain the amber relay", hits,
                                                  depth="comprehensive", style=style))
                    self.assertGreater(chat.call_count - before, 1,
                                       f"{style} should inspect more than one context batch")
                    self.assertTrue(any(target in part.text for part in parts))
                    for part in parts:
                        hit = hits[part.source - 1]
                        self.assertEqual(part.text, hit["text"][part.start:part.end])
                    self.assertEqual({hits[part.source - 1]["title"] for part in parts},
                                     {"Relay procedure", "Relay notes"})
            self.assertGreater(chat.call_count, 2)
            self.assertEqual(len(calls), chat.call_count)
