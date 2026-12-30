"""The optional evaluation runner must never feed saved answers into later questions."""
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock

from qa.collect import collect
from src.embeddings import ModelError


class CollectionTests(TestCase):
    question = {"id": 1, "question": "Explain the example."}

    def test_every_submission_is_independent(self):
        app = Mock()
        support = {"source": 1, "start": 0, "end": 3, "text": "abc"}
        app.events.return_value = [
            {"type": "sources", "hits": [{"title": "A", "text": "abc def", "id": 10}]},
            {"type": "evidence", "summary": "One sentence.", **support,
             "also": [{**support, "text": "def", "start": 4, "end": 7}]},
            {"type": "done"}]
        for planning in (False, True):
            row = collect(app, self.question, planning)
            self.assertEqual([c["text"] for c in row["answer"][0]["citations"]], ["abc", "def"])
            self.assertIs(app.events.call_args.args[0]["thinking"], planning)
            self.assertNotIn("previous", app.events.call_args.args[0])
        self.assertEqual(app.events.call_count, 2)

    def test_records_errors_and_invalid_offsets(self):
        app = Mock()
        app.events.return_value = [
            {"type": "sources", "hits": [{"id": 1, "title": "A", "text": "abc"}]},
            {"type": "evidence", "source": 1, "start": 0, "end": 4, "text": "abc"}]
        self.assertIn("offsets", collect(app, self.question)["messages"][0])
        app.events.side_effect = ModelError("offline")
        self.assertEqual(collect(app, self.question)["messages"], ["offline"])

    def test_question_ids_and_wording_are_unique(self):
        path = Path(__file__).resolve().parents[1] / "qa/questions.json"
        items = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual([q["id"] for q in items], list(range(1, 51)))
        self.assertEqual(len({q["question"] for q in items}), 50)
