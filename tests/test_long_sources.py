"""Regression coverage for long Markdown sections and batched evidence."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import httpx
import ollama

from src.anchor import resolve
from src.database import initialize
from src.embeddings import Models
from src.explain import precise_citation, prepare, verified_sentences
from src.generate import evidence_stream
from src.ingest import Subject, sync
from src.passages import Evidence, candidates
from src.reader import read_lecture, render
from src.research import research
from src.retrieve import search
from src.sources import expand_sources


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

    def test_multi_window_reader_selection_cites_its_final_sentence(self):
        body = "😀 Start of the lecture.\n\n" + "The motor slowly turns. " * 800
        late = "The safety latch opens when the amber relay is energized."
        self.source.write_text("<!-- page: 1 -->" + body + "<!-- page: 2 -->" + late)
        sync(self.db, [Subject("Lab", self.notes)])
        opener = search(self.db, None, "motor", use_vectors=False)["hits"][0]
        full = read_lecture(self.db, opener["id"]).text
        address = f"{opener['id']}/2/{len(full)}"
        selected = resolve(self.db, address, ("Lab", "", ""))
        calls = []

        def reply(**kwargs):
            prompt = json.loads(kwargs["messages"][1]["content"])
            self.assertNotIn("selection", prompt)
            calls.append(prompt)
            for row in prompt["evidence"]:
                if late in row["text"]:
                    self.assertIn(row["id"], prompt["selected_ids"])
                    return {"sentences": [{"text": late, "refs": [row["id"]]}]}
            return {"sentences": []}

        with patch.object(self.models, "chat_json", side_effect=reply):
            proof, = evidence_stream(self.models, "Explain this.", [selected], style="explain")
        self.assertGreater(len(calls), 1)
        self.assertEqual(proof.summary, late)
        self.assertEqual(proof.text.strip(), late)
        doc = read_lecture(self.db, selected["id"], proof.start, proof.end)
        self.assertEqual(doc.text[doc.start:doc.end], proof.text)
        self.assertIn('<mark id="evidence">' + late, render(doc, selected["id"]))
        quote, = evidence_stream(self.models, "Quote this.", [selected], style="quotes")
        self.assertEqual(quote.text, full[2:])

    def test_single_oversize_passage_is_split_without_losing_the_tail(self):
        target = "The amber relay keeps its final contact closed."
        text = "A continuous description of the amber relay " * 1100 + target
        hit = {"id": 12, "title": "Lab", "location": "", "text": text}
        seen = []

        def reply(**kwargs):
            rows = json.loads(kwargs["messages"][1]["content"])["evidence"]
            seen.extend(row["text"] for row in rows)
            return {"sentences": [{"text": target, "refs": [row["id"]]}
                                  for row in rows if target in row["text"]]}

        with patch.object(self.models, "chat_json", side_effect=reply):
            proof, = evidence_stream(self.models, "Explain the relay.", [hit], style="explain")
        self.assertGreater(len(seen), 1)
        self.assertEqual(" ".join(seen), text)
        self.assertEqual(proof.text, text[proof.start:proof.end])
        self.assertEqual(proof.end, len(text))
        self.assertEqual(proof.summary, target)

    def test_guided_sentence_retains_its_label_when_a_step_number_is_restored(self):
        text = "4. The relay releases the latch when power is removed."
        hit = {"text": text, "guide": [(0, "Release", 3, len(text))]}
        part, = candidates([hit])
        self.assertEqual(part.section, "Release")
        self.assertEqual(part.text, text)

    def test_narrowing_a_citation_keeps_all_the_terms_that_supported_the_claim(self):
        text = ("The relay has three main components to handle the signal: a sensor. "
                "The other two are a coil and latch.")
        claim = "The relay has three main components to handle the signal: a sensor, coil and latch."
        proof = Evidence(1, 20, 20 + len(text), text, summary=claim)
        self.assertEqual(precise_citation(proof).text, text)

    def test_more_precise_paragraph_must_be_in_the_same_prompt_and_section(self):
        partial = "The pressure sensor transmits a warning signal to the control panel."
        claim = "The pressure sensor sends a warning signal to the control panel."
        first = Evidence(1, 0, len(partial), partial, section="Pressure sensor")
        second = Evidence(1, 104, 104 + len(claim), claim, section=first.section)
        draft = {"sentences": [{"text": claim, "refs": [1]}]}
        item, = verified_sentences(draft, [first, second], "detailed")
        self.assertEqual(item.start, second.start)
        item, = verified_sentences(draft, [first, second], "detailed", excluded={2})
        self.assertEqual(item.start, first.start)

    def test_parent_section_follows_nested_headings_and_stops_at_sibling(self):
        body = ("## Amber relay\n\nThe amber relay routes a signal.\n\n" +
                "The rotating coil holds the contact closed.\n\n" * 100 +
                "### Indication\n\n" + "A lamp indicates the current state.\n\n" * 100 +
                "Only the green light indicates a completed cycle.\n\n"
                "## Other equipment\n\nA detached sentence about unrelated equipment.")
        self.source.write_text(body)
        sync(self.db, [Subject("Lab", self.notes)])
        hit = search(self.db, None, "amber relay", use_vectors=False, limit=1)["hits"][0]
        source, = expand_sources(self.db, [hit], "Explain the amber relay")
        self.assertEqual(source["text"], body.split("## Other equipment")[0].rstrip())
        self.assertIn("completed cycle", source["text"])
