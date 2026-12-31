"""Offline prompt budgeting and planner coverage checks."""
from dataclasses import asdict
import json
from types import SimpleNamespace
from unittest import TestCase

from src.context import ContextOverflow, batches, estimate, run_batches
from src.passages import Evidence
from src.research import plan


def messages(parts):
    return [{"role": "system", "content": "Select evidence."},
            {"role": "user", "content": json.dumps([asdict(p) for p in parts], ensure_ascii=False)}]


class ContextTests(TestCase):
    def check_batches(self, parts, num_ctx=1300, num_predict=200):
        groups = list(batches(parts, messages, num_ctx, num_predict))
        self.assertTrue(all(estimate(messages(g)) + num_predict <= num_ctx for g in groups))
        for part in parts:
            pieces = [p for group in groups for p in group if p.source == part.source]
            self.assertEqual("".join(p.text for p in pieces), part.text)
            end = part.start
            for p in pieces:
                self.assertEqual(p.start, end)
                self.assertEqual(p.text, part.text[p.start - part.start:p.end - part.start])
                end = p.end
            self.assertEqual(end, part.end)
        return groups

    def test_full_messages_and_escaping_are_budgeted(self):
        text = ('A quoted "word" and \\path.\n' * 130) + "最後😀"
        part = Evidence(1, 50, 50 + len(text), text, "column heading", "section", "summary")
        groups = self.check_batches([part])
        self.assertGreater(len(groups), 1)
        self.assertTrue(all(p.header == part.header for g in groups for p in g))

    def test_dense_unicode_and_punctuation_keep_exact_offsets(self):
        for text in ("漢字😀e\u0301" * 700, "{}[]\\\"?/:;" * 900, "0123456789" * 800,
                     "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz" * 200):
            with self.subTest(kind=text[:10]):
                self.check_batches([Evidence(1, 17, 17 + len(text), text)])

    def test_natural_boundary_and_no_whitespace_omissions(self):
        text = "The first explanation ends here.\n\n" * 120
        groups = self.check_batches([Evidence(1, 0, len(text), text)])
        pieces = [p for group in groups for p in group]
        self.assertTrue(all(p.text.endswith(" ") or p.text.endswith("\n") for p in pieces[:-1]))

    def test_no_arbitrary_evidence_count_limit(self):
        parts = [Evidence(i, 0, 1, "x") for i in range(1, 201)]
        groups = self.check_batches(parts)
        self.assertEqual(sum(map(len, groups)), len(parts))

    def test_fixed_prompt_or_metadata_too_large_fails(self):
        with self.assertRaisesRegex(ValueError, "Fixed prompt"):
            list(batches([], lambda _: [{"role": "system", "content": "x" * 10000}], 400, 100))
        with self.assertRaisesRegex(ValueError, "metadata"):
            list(batches([Evidence(1, 0, 1, "x", section="x" * 10000)], messages, 500, 100))

    def test_oversized_table_header_has_its_own_verified_source_range(self):
        header = "|" + "heading " * 2000 + "|"
        row = "| a value | another |"
        text = header + "\n|---|---|\n" + row
        part = Evidence(1, len(text) - len(row), len(text), row, header)
        groups = batches([part], messages, 1300, 200, sources=[{"text": text}])
        pieces = [p for group in groups for p in group]
        self.assertEqual("".join(p.text for p in pieces), header + row)
        for p in pieces:
            self.assertEqual(p.text, text[p.start:p.end])
            self.assertEqual(p.header, "")

    def test_long_input_probes_are_bounded(self):
        text = "unknownDenseCharacters" * 10000
        sizes = []

        def build(parts):
            sizes.append(sum(len(p.text) for p in parts))
            return messages(parts)

        groups = list(batches([Evidence(1, 0, len(text), text)], build, 1000, 200))
        self.assertEqual("".join(p.text for g in groups for p in g), text)
        self.assertLessEqual(max(sizes), 2 * (1000 - 200) * 3)

    def test_tokenizer_overflow_retries_all_parts_with_smaller_prompts(self):
        text = "An example with many unfamiliar technical words. " * 100
        part = Evidence(1, 0, len(text), text)

        def invoke(group):
            if sum(len(p.text) for p in group) > len(text) // 2:
                raise ContextOverflow()
            return "".join(p.text for p in group)

        calls = list(run_batches([part], messages, invoke, 8192, 800))
        self.assertGreater(len(calls), 1)
        self.assertEqual("".join(result for _, result in calls), text)

    def test_empty_input_has_one_budgeted_prompt(self):
        self.assertEqual(list(batches([], messages, 1300, 200)), [[]])

    def test_estimator_charges_metadata_non_ascii_and_generation_wrapper(self):
        self.assertGreater(estimate(messages([])), 64)
        self.assertGreater(estimate([{"role": "user", "content": "漢" * 100}]),
                           estimate([{"role": "user", "content": "a" * 100}]))
        self.assertGreater(estimate(messages([Evidence(1, 0, 1, "x", summary="detail " * 100)])),
                           estimate(messages([Evidence(1, 0, 1, "x")])))

    def test_ordinary_prose_estimate_does_not_force_tiny_batches(self):
        prose = ("The network layer carries packets between connected devices and chooses "
                 "a route through the network. ") * 100
        tokens = estimate([{"role": "user", "content": prose}]) - 80
        self.assertGreater(len(prose) / tokens, 2.5)
        self.assertLess(len(prose) / tokens, 3)

    def test_planner_covers_late_hits_and_late_text_and_combines_all_topics(self):
        calls = []

        def chat_json(**kwargs):
            calls.append(kwargs)
            return {"topics": [f"topic {len(calls)}", "shared topic"]}

        hits = [{"title": f"Lecture {i}", "text": "earlier note. " * 400 + f"tail-{i}"}
                for i in range(12)]
        topics = plan(SimpleNamespace(chat_json=chat_json), "qwen3:4b", "What happens?", "", hits)
        self.assertGreater(len(calls), 8)
        self.assertEqual(len(topics), len(calls) + 1)
        notes = [n for call in calls for n in json.loads(call["messages"][1]["content"])["notes"]]
        for hit in hits:
            self.assertEqual("".join(n["excerpt"] for n in notes if n["lecture"] == hit["title"]),
                             hit["text"])
        self.assertTrue(all(estimate(c["messages"]) + 1536 <= 6144 for c in calls))

    def test_invalid_late_plan_is_rejected(self):
        replies = iter([{"topics": ["valid topic"]}, {"topics": [123]}])
        with self.assertRaisesRegex(ValueError, "search phrase"):
            plan(SimpleNamespace(chat_json=lambda **_: next(replies)), "qwen3:4b", "Question", "",
                 [{"title": "lecture", "text": "some text " * 2000}])
