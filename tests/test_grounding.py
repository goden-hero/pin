"""Regression checks for citation mistakes found during manual answer review."""
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest import TestCase

from src.embeddings import Models
from src.explain import (adjacent_span, condition_and_result, contextual, direct_excerpts,
                         facts, other_subject, paragraphs, request, supported, verified_sentences)
from src.passages import Evidence, candidates
from src.research import numbered_parts
from src.coverage import overview_key


def proof(text, source=1):
    return Evidence(source, 0, len(text), text)


class GroundingTests(TestCase):
    def test_blank_generation_is_stopped_and_stream_closed(self):
        closed = []
        def stream(**kwargs):
            try:
                for part in ('{"sentences":[', " " * 70, "\n" * 60):
                    yield SimpleNamespace(message=SimpleNamespace(content=part))
                self.fail("The model continued after a whitespace loop.")
            finally:
                closed.append(True)
        model = Models(SimpleNamespace(chat=stream))
        with self.assertRaisesRegex(ValueError, "JSON content"):
            model.chat_json(model="test")
        self.assertEqual(closed, [True])

    def test_missing_final_period_is_not_a_citation_failure(self):
        ref = proof("A compass points towards magnetic north")
        def answer(text):
            return verified_sentences({"sentences": [{"text": text, "refs": [1]}]}, [ref], "detailed")
        self.assertEqual(answer(ref.text)[0].summary, ref.text + ".")
        self.assertEqual(answer(ref.text + "?"), [])
        self.assertEqual(answer(ref.text + " at 80 mph"), [])

    def test_same_prompt_for_different_topics_with_no_built_in_walkthrough(self):
        systems = []
        for topic in ("Ethernet", "Photosynthesis"):
            records = [proof(f"{topic} is described in paragraph {i}.") for i in range(4)]
            messages, _ = request(f"What is {topic}?", "", records, "detailed")
            systems.append(messages[0]["content"])
            self.assertNotIn(topic, systems[-1])
            self.assertIn("compact JSON", systems[-1])
            body = json.loads(messages[1]["content"])
            self.assertEqual([p["text"] for p in body["evidence"]], [p.text for p in records])
        self.assertEqual(systems[0], systems[1])

    def test_simple_explanation_maps_listed_names_to_current_window_ids(self):
        listing = replace(proof("Spring XYZ Mount\nMagnetic XYZ Mount\nFixed XYZ Mount"), section="Variants")
        spring = replace(proof("A spring holds the lens in place.", 2), section="Spring")
        magnet = replace(proof("A ring holds the lens in place.", 3), section="Magnetic")
        notes = [listing, spring, replace(spring, text="The spring opens under pressure."), magnet]
        for parts, expected in [(notes, {"Spring": [2, 3], "Magnetic": [4]}),
                                ([magnet, listing], {"Magnetic": [1]})]:
            messages, _ = request("Explain XYZ mounts.", "", parts, "detailed", simple=True)
            self.assertEqual(json.loads(messages[1]["content"])["variants_to_explain"], expected)
            self.assertNotIn("Magnetic", messages[0]["content"])
        messages, _ = request("Explain XYZ mounts.", "", [spring], "detailed", simple=True)
        self.assertNotIn("variants_to_explain", json.loads(messages[1]["content"]))

    def test_overview_can_be_followed_by_an_example_request(self):
        self.assertEqual(overview_key("What is Ethernet? Explain it through a single frame."), "ethernet")
        self.assertEqual(overview_key("Why does a frame need a minimum length?"), "")

    def test_each_component_request_and_cross_model_comparison_differ(self):
        text = "The garden model contains two ordered layers: soil (layer 1), and canopy (layer 2)."
        self.assertEqual(numbered_parts(text, "Explain each garden layer starting with soil."),
                         ["soil layer", "canopy layer"])
        self.assertFalse(numbered_parts(text, "How do garden layers map to the ecosystem model?"))

    def test_keep_list_subject_in_the_source_range(self):
        body = "An earlier fact. The new engine does the following:\n\nUses a motor with three gears."
        start = body.index("Uses")
        ref = contextual(Evidence(1, start, len(body), body[start:]), {"text": body})
        self.assertTrue(ref.text.startswith("The new engine"))
        self.assertEqual(body[ref.start:ref.end], ref.text)

    def test_actor_and_role_must_agree(self):
        refs = [proof("The transmitter generates a check sequence for the data."),
                proof("The receiver checks the sequence and detects errors.", 2)]
        self.assertFalse(supported("The receiver generates a check sequence for the data.", refs))
        self.assertTrue(supported("The transmitter generates a check sequence for the data.", refs[:1]))
        self.assertFalse(supported("The server receives the request and responds with an offer.",
                                   [proof("A server receiving a discovery message responds with an offer.")]))

    def test_field_listing_is_not_evidence_of_function(self):
        refs = [proof("The header contains a position field and a flag field."),
                proof("The sender sets the flag field to mark the last fragment.", 2)]
        self.assertFalse(supported("The position field indicates the last fragment.", refs))
        self.assertTrue(supported("The flag field indicates the last fragment.", refs))

    def test_qualifications_and_comparison_direction_matter(self):
        self.assertFalse(supported("A terminal does not communicate directly with the server.",
                                   [proof("Typically a terminal does not communicate directly with the server.")]))
        self.assertFalse(supported("The B2 standard is backward compatible with the B2 standard.",
                                   [proof("The A1 standard is backward compatible with the B2 standard.")]))
        self.assertFalse(supported("To measure the length of an error burst, we need the exact location of each error.",
                                   [proof("For error correction we need the exact location of each error.")]))
        self.assertFalse(supported("Packet delivery can lead to congestion.",
                                   [proof("Packet delivery and congestion are separate topics.")]))

    def test_units_and_negative_qualifiers(self):
        self.assertEqual(facts("A 40-byte header"), facts("40 bytes"))
        self.assertNotEqual(facts("A 40-bit header"), facts("40 bytes"))
        self.assertNotEqual(facts("A 10-Mbps link"), facts("A 10-MBps link"))
        refs = [proof("Travel time depends on speed and distance and has nothing to do with packet size.")]
        self.assertTrue(supported("Travel time depends on speed and distance but not packet size.", refs))
        self.assertFalse(supported("Travel time depends on speed, distance and packet size.", refs))

    def test_restore_a_standalone_claim_but_never_a_dangling_pronoun(self):
        parts = [proof("A byte contains eight bits."), proof("This means a byte contains eight bits.", 2)]
        payload = {"sentences": [{"text": "A byte contains 42 bits.", "refs": [1]},
                                 {"text": parts[1].text, "refs": [2]},
                                 {"text": parts[0].text, "refs": [1]}]}
        answer = paragraphs(verified_sentences(payload, parts, "detailed", "How many bits are in a byte?"))
        self.assertEqual([p.summary for p in answer], [parts[0].text])
        self.assertEqual(verified_sentences(payload, parts, "detailed", "How do plants absorb light?"), [])

    def test_a_rejected_opening_does_not_erase_the_working_explanation(self):
        lines = ["The pump uses a piston to move water.",
                 "The piston draws water into a chamber.",
                 "A spring closes the inlet valve.",
                 "The piston forces the water through the outlet."]
        parts = [proof(line, i) for i, line in enumerate(lines, 1)]
        bad = {"text": "The pump delivers 999 liters.", "refs": [1]}
        rows = [{"text": p.text, "refs": [p.source]} for p in parts]
        payload = {"sentences": [bad, *rows[:3], bad, rows[3]]}
        result = verified_sentences(payload, parts, "detailed", "Explain the pump.")
        self.assertEqual([p.summary for p in result], lines)

    def test_a_repaired_preamble_does_not_hide_the_following_explanation(self):
        lines = ["The circuit uses a wire.",
                 "A bell rings when a hammer strikes the metal bowl.",
                 "The impact makes the bowl vibrate.",
                 "The vibrations produce sound."]
        parts = [proof(line, i) for i, line in enumerate(lines, 1)]
        rows = [{"text": p.text, "refs": [p.source]} for p in parts]
        # Removing an unsupported guarantee leaves a true statement about
        # the circuit. The answer to the question begins one sentence later.
        rows[0]["text"] = "The circuit uses a wire to ensure perfect operation."
        result = verified_sentences({"sentences": rows}, parts, "detailed", "Explain the bell.")
        self.assertEqual([p.summary for p in result], lines[1:])
        self.assertEqual([p.source for p in result], [2, 3, 4])

    def test_a_list_cites_missing_items_only_within_its_own_section(self):
        parts = [replace(proof(line, i), section="Assembly") for i, line in enumerate([
            "Assembly requires three different materials including wood for the base.",
            "Steel supports hold the structure upright.", "The panels are made of glass."], 1)]
        claim = "Assembly requires three different materials including wood, steel, and glass."
        payload = {"sentences": [{"text": claim, "refs": [1]}]}
        result = verified_sentences(payload, parts, "comprehensive")
        self.assertEqual([p.source for p in result[0].also], [2, 3])
        result = verified_sentences(payload, parts, "comprehensive", excluded={3})
        self.assertEqual([p.source for p in result[0].also], [2])

    def test_aliased_variant_needs_its_own_evidence(self):
        parts = [replace(proof("Spring LFX Mount\n\nMagnetic LFX Mount"), section="Variants"),
                 replace(proof("The spring mount uses a lever to hold the lens.", 2), section="Spring"),
                 replace(proof("The lever releases the lens when lifted.", 3), section="Spring")]
        def check(text):
            payload = {"sentences": [{"text": text, "refs": [2]}]}
            return verified_sentences(payload, parts, "comprehensive", "Explain spring mounts.")
        self.assertTrue(check("The Spring LFX Mount uses a lever to hold the lens."))
        self.assertFalse(check("The Magnetic LFX Mount uses a lever to hold the lens."))
        self.assertFalse(check("The Spring LFX Mount uses 42 levers to hold the lens."))

    def test_context_and_halved_quantity_cannot_change(self):
        refs = [proof("During cooling, the temperature of the sample doubles.")]
        self.assertFalse(supported("During rapid heating, the temperature of the sample doubles.", refs))
        refs = [proof("The threshold is set to half the current sample size."),
                proof("The sample size is reduced.", 2)]
        self.assertFalse(supported("The sample size is reduced to half.", refs))

    def test_fallback_does_not_need_a_predefined_outline(self):
        text = "A light microscope uses lenses to magnify a specimen."
        hits = [{"text": "A different topic concerns water and plants.\n\n" + text}]
        result = direct_excerpts("How does a microscope magnify a specimen?", candidates(hits), "detailed")
        self.assertEqual([p.text for p in result], [text])
        self.assertEqual(result[0].text, hits[0]["text"][result[0].start:result[0].end])
        self.assertEqual(direct_excerpts("How do jets work?", candidates(hits), "brief"), [])

    def test_inclusion_does_not_reverse_an_exclusion(self):
        refs = [proof("The total mass is 50 kg, excluding the container.")]
        self.assertTrue(supported("The total mass is 50 kg, excluding the container.", refs))
        self.assertFalse(supported("The total mass is 50 kg, including the container.", refs))
        self.assertFalse(supported("The total mass is 50 kg, which includes the container.", refs))

    def test_measurements_require_evidence_for_the_quantity(self):
        refs = [proof("The number of gears affected by the load can change.")]
        self.assertFalse(supported("The length of the load is measured by the number of gears affected.", refs))

    def test_distinguish_two_claims_in_one_sentence(self):
        refs = [proof("Travel time depends on distance, but has nothing to do with the color of the vehicle.")]
        self.assertTrue(supported("Travel time depends on distance.", refs))
        self.assertFalse(supported("Travel time depends on the color of the vehicle.", refs))

    def test_consecutive_citations_can_span_only_whitespace(self):
        first = "If a clock loses power, its oscillator stops."
        next_line = "It therefore stops keeping time."
        text = first + "\n\n" + next_line
        hits = [{"text": text}]
        parts = candidates(hits)
        pair = condition_and_result("What happens when a clock loses power?", parts, hits)
        self.assertEqual(pair.text, text)
        self.assertEqual((pair.start, pair.end), (0, len(text)))
        self.assertIsNone(adjacent_span(parts[0], parts[1], [{"text": text.replace("\n\n", "xx")}]))
        self.assertIsNone(adjacent_span(parts[0], proof(next_line, 2), hits))

    def test_do_not_cross_to_a_sibling_section(self):
        question = "Explain the first arrival problem."
        hit = {"text": "First Arrival Problem\n\nA clock starts.\n\nSecond Arrival Problem\n\nIt stops."}
        part = Evidence(1, hit["text"].index("It stops"), len(hit["text"]), "It stops.")
        self.assertTrue(other_subject(question, hit, part))
        self.assertFalse(other_subject("Compare the first and second arrival problem.", hit, part))
        self.assertFalse(other_subject("Explain the second arrival problem.", hit, part))

    def test_an_invalid_opening_can_leave_a_supported_comparison(self):
        facts = [proof("The outer shell uses copper."), proof("The inner shell uses aluminum.", 2)]
        response = {"sentences": [{"text": "All shells are made of gold.", "refs": [2]},
                                  {"text": facts[0].text, "refs": [1]},
                                  {"text": facts[1].text, "refs": [2]}]}
        kept = verified_sentences(response, facts, "detailed", "Compare the inner and outer shell.")
        self.assertEqual([p.summary for p in kept], [p.text for p in facts])
