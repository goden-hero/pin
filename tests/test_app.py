import errno
import gzip
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx
import numpy as np
import ollama

from main import parser
from src import notebook
from src.chunker import MAX_CHARS, chunks
from src.database import connect, initialize, summary
from src.embeddings import Cancelled, ModelError, Models, normalized
from src.explain import checked_sentence, compose, prepare, supported
from src.generate import NO_EVIDENCE, answer, candidates, messages, search_highlight
from src.passages import Evidence
from src.research import research
from src.glossary import glossary, pairs
from src.ingest import Subject, embed_pending, sources, sync
from src.loader import discover, load
from src.retrieve import dense, matrix, search, suggest
from src.reader import read_lecture, render, scan, StaleNote
from src.server import Handler, StudyApp, serve


class Transport:
    """Exercise the real Ollama client, using deterministic, in-memory HTTP responses."""
    def __init__(self):
        self.calls = []
        self.offline = False
        self.digest = "test"
        self.answer_digest = ""
        self.plan_digest = ""
        self.selection = '{"passages":[1]}'
        self.plan = None

    def __call__(self, request):
        path = request.url.path
        body = json.loads(request.content or b"{}")
        self.calls.append((path, body))
        if self.offline:
            raise httpx.ConnectError("offline")
        if path == "/api/tags":
            return httpx.Response(200, json={"models": [
                {"model": "nomic-embed-text:latest", "digest": self.digest},
                {"model": "mistral:7b", "digest": self.answer_digest},
                {"model": "llama3.1:8b", "digest": self.answer_digest},
                *([{"model": "qwen3:4b", "digest": self.plan_digest}] if self.plan is not None else [])
            ]})
        if path == "/api/embed":
            vectors = [[3, 0] if "routing" in text.lower() or "path" in text.lower()
                       else [0, 2] for text in body["input"]]
            return httpx.Response(200, json={"embeddings": vectors})
        if path == "/api/chat":
            output = self.selection
            if body.get("think"):
                output = self.plan
            lines = [{"message": {"role": "assistant", "content": part}, "done": False}
                     for part in (output[:7], output[7:])]
            if body.get("think"):
                lines.insert(0, {"message": {"role": "assistant", "thinking": "private trace"}, "done": False})
            return httpx.Response(200, content="\n".join(map(json.dumps, lines)) + "\n")
        raise AssertionError(path)

    def requests(self, name):
        return [body for path, body in self.calls if path == "/api/" + name]


class StudyTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.notes = self.root / "notes"
        self.notes.mkdir()
        self.db = self.root / "db"
        initialize(self.db)
        self.subjects = [Subject("Networks", self.notes)]
        self.a = self.notes / "a.md"
        self.a.write_text("---\nunit: 3\ntitle: Routing\n---\n<!-- page: 9 -->\n"
                          "## Protocols\nOSPF is a link-state routing protocol.\n"
                          "![Original page 9](../assets/page_ab12.png)")
        self.b = self.notes / "b.txt"
        self.b.write_text("TCP has a congestion window.")
        self.transport = Transport()
        self.models = Models(ollama.Client(transport=httpx.MockTransport(self.transport)))
        self.addCleanup(self.models.client.close)
        self.app = StudyApp(self.db, self.models)
        self.assertEqual(sync(self.db, self.subjects), (2, 0))

    def find(self, question, **options):
        return search(self.db, self.models, question, **options)

    def ethernet_notes(self):
        self.a.write_text("---\nunit: 1\ntitle: LANs\n---\n"
                          "Ethernet is a wired technology for local area networks.\n\n"
                          "An Ethernet MAC address contains six bytes.\n\n"
                          "Each Ethernet frame contains several fields including a preamble.\n\n"
                          "Ethernet uses CSMA/CD for shared access on a bus.")
        self.b.write_text("---\nunit: 2\ntitle: Cabling\n---\n"
                          "Ethernet runs over coaxial cable, copper wire and optical fiber.\n\n"
                          "Fast Ethernet operates at a speed of 100 Mbps.\n\n"
                          "Full-duplex Ethernet switches can send and receive at the same time.\n\n"
                          "An Ethernet frame uses the CRC to detect errors.")
        sync(self.db, self.subjects)
        self.transport.answer_digest = "test"
        embed_pending(self.db, self.models)

    def test_overview_recovers_unselected_sections_with_exact_offsets(self):
        self.ethernet_notes()
        query = {"question": "What is Ethernet?", "thinking": False, "depth": "comprehensive"}
        self.transport.selection = '{"passages":[2],"support":[],"sentences":[{"id":1,"text":"Invented facts!"}]}'
        events = list(self.app.events(query))
        hits = events[0]["hits"]
        evidence = [e for e in events if e["type"] == "evidence"]
        self.assertEqual({p["section"] for p in evidence},
                         {"Overview", "Frame format", "Physical media", "Shared access", "Addressing",
                          "Switching and duplex", "Speeds and generations", "Error detection"})
        self.assertEqual(evidence[0]["section"], "Overview")
        self.assertEqual(len({p["source"] for p in evidence}), 2)
        for part in evidence:
            self.assertFalse(part["summary"])
            hit = hits[part["source"] - 1]
            self.assertEqual(part["text"], hit["text"][part["start"]:part["end"]])
            lecture = read_lecture(self.db, hit["id"], part["start"], part["end"])
            self.assertIn('id="evidence"', render(lecture, hit["id"]))
        self.assertNotIn("cached", list(self.app.events(query))[0])
        short = list(self.app.events(dict(query, depth="brief")))
        self.assertNotIn("cached", short[0])
        self.assertLessEqual(len(short) - 2, 3)
        self.assertNotIn("sentences", self.transport.requests("chat")[-1]["format"]["properties"])

    def test_topic_scope_and_requested_aspects(self):
        self.ethernet_notes()
        def headings(question, **options):
            result, = research(self.db, None, question, use_vectors=False, thinking=False, **options)
            return {title for h in result["hits"] for _, title, _, _ in h.get("guide", [])}
        self.assertEqual(headings("Explain Ethernet frame format and physical media"),
                         {"Frame format", "Physical media"})
        self.assertEqual(headings("Ethernet", unit="1"), {"Overview", "Frame format", "Shared access", "Addressing"})
        for q in ("Why does Ethernet use CSMA/CD?", "Explain the Ethernet frame format",
                  "Briefly explain Ethernet", "Compare Ethernet and WiFi", "Ethernet MAC address only"):
            self.assertFalse(headings(q), q)
        self.assertEqual(parser().parse_args(["ask", "Ethernet", "--depth", "brief"]).depth, "brief")
        with self.assertRaises(ValueError):
            list(self.app.events({"question": "Ethernet", "depth": "unknown"}))

    def test_frame_limits_keep_payload_and_special_cases_out(self):
        self.a.write_text("---\nunit: 1\n---\n"
                          "An Ethernet frame needs to have a minimum length of 512 bits or 64 bytes.\n\n"
                          "The maximum length of a frame is 1518 bytes.")
        self.b.write_text("---\nunit: 2\n---\n"
                          "The maximum payload size in an Ethernet frame is 1500 bytes.\n\n"
                          "An Ethernet carrier extension sets the minimum frame length to 512 bytes.")
        sync(self.db, self.subjects)
        for depth in ("brief", "detailed", "comprehensive"):
            for word, expected in [("minimum", ["64 bytes"]), ("maximum", ["1518 bytes"]),
                                   ("minimum and maximum", ["64 bytes", "1518 bytes"])]:
                question = f"What is the {word} Ethernet frame length?"
                result, = research(self.db, None, question, use_vectors=False, thinking=False, depth=depth)
                hits = result["hits"]
                selected = prepare(question, candidates(hits), depth, hits)
                self.assertEqual(len(selected), len(expected))
                for item, value in zip(selected, expected):
                    self.assertIn(value, item.text)
                    self.assertEqual(hits[item.source-1]["unit"], "1")
        result, = research(self.db, None, "What is the minimum Ethernet frame length?",
                           use_vectors=False, thinking=False, unit="2")
        self.assertFalse(any(hit.get("guide") for hit in result["hits"]))

    def test_other_subjects_can_discover_sections_from_notes_and_plan(self):
        self.a.write_text("## Photosynthesis\n\nPhotosynthesis is a process that uses energy from light.\n\n"
                          "## Photosynthesis stages\n\nPhotosynthesis stages include the light reactions.")
        self.b.write_text("## Pigments\n\nPhotosynthesis uses the pigment chlorophyll to absorb light.")
        subjects = [Subject("Biology", self.notes)]
        sync(self.db, subjects)
        self.transport.plan = '{"topics":["chlorophyll", "unsupported suggestion"]}'
        first, result = research(self.db, self.models, "Explain photosynthesis", use_vectors=False,
                                 subject="Biology")
        self.assertIn("planning", first)
        labels = {title for h in result["hits"] for _, title, _, _ in h.get("guide", [])}
        self.assertEqual(labels, {"Overview", "Photosynthesis stages", "chlorophyll"})

    def test_failed_selection_only_falls_back_to_verified_outline_and_retries(self):
        self.ethernet_notes()
        for bad in ('{"passages":[900]}', 'not json'):
            self.transport.selection = bad
            events = list(self.app.events({"question": "Explain Ethernet"}))
            self.assertEqual(events[-2]["type"], "warning")
            self.assertGreater(len([e for e in events if e["type"] == "evidence"]), 2)

    def test_checked_sentence_preserves_units_quantities_negation_and_order(self):
        original = "In fact, the host does not send 10 Mb to the switch."
        part = Evidence(1, 0, len(original), original)
        short = "The host does not send 10 Mb to the switch."
        self.assertEqual(checked_sentence(part, short), short)
        for bad in ("The switch does not send 10 Mb to the host.", short.replace("not ", ""),
                    short.replace("Mb", "MB"), short.replace("10", "1.0"), short.replace("10", "-10"),
                    short.replace("10", "100"), short.replace("host", "wireless host")):
            self.assertFalse(checked_sentence(part, bad))

    def test_explanation_rechecks_several_exact_sources_on_every_request(self):
        self.ethernet_notes()
        self.transport.plan = '{"topics":["frame","copper wire"]}'
        self.transport.plan_digest = "plan"
        def explain(**kwargs):
            if kwargs.get("think"):
                return json.loads(self.transport.plan)
            claims = json.loads(kwargs["messages"][1]["content"])["evidence"]
            def ref(text):
                return next(claim["id"] for claim in claims if text in claim["text"])
            return {"sentences": [
                {"text": "Ethernet is a wired local area network technology that runs over copper wire.",
                 "refs": [ref("local area networks"), ref("copper wire")]},
                {"text": "An Ethernet frame includes fields such as a preamble.",
                 "refs": [ref("preamble")]},
                {"text": "The CRC detects errors in an Ethernet frame.", "refs": [ref("CRC")]},
                {"text": "Fast Ethernet operates at 100 Mbps.", "refs": [ref("100 Mbps")]}]}

        query = {"question": "What is Ethernet?", "style": "explain"}
        with patch.object(self.models, "chat_json", side_effect=explain) as chat:
            for thinking in (True, False):
                events = list(self.app.events(query | {"thinking": thinking}))
                self.assertEqual("planning" in events[0], thinking)
                hits = [e for e in events if e["type"] == "sources"][-1]["hits"]
                parts = [e for e in events if e["type"] == "evidence"]
                self.assertEqual([p["paragraph"] for p in parts], [1, 1, 2, 2])
                self.assertEqual(len(parts[0]["also"]), 1)
                self.assertNotEqual(parts[0]["source"], parts[0]["also"][0]["source"])
                for part in parts:
                    for item in (part, *part["also"]):
                        hit = hits[item["source"] - 1]
                        self.assertEqual(item["text"], hit["text"][item["start"]:item["end"]])
                        note = read_lecture(self.db, hit["id"], item["start"], item["end"])
                        self.assertIn('id="evidence"', render(note, hit["id"]))
                calls = chat.call_count
                again = list(self.app.events(query | {"thinking": thinking}))
                self.assertNotIn("cached", again[0])
                self.assertEqual(chat.call_count - calls, 2 if thinking else 1)
                self.assertEqual([e for e in again if e["type"] == "evidence"], parts)
        self.assertNotIn("cached", list(self.app.events(query | {"style": "quotes"}))[0])

    def test_explanation_rejects_bad_references_and_claims(self):
        text = "Fast Ethernet sends data at a speed of 100 Mbps."
        proof = Evidence(1, 0, len(text), text)
        good = {"text": "Fast Ethernet transmits data at 100 Mbps.", "refs": [1]}
        def verify(row):
            return compose({"sentences": [row]}, [proof], "detailed")
        self.assertTrue(verify(good))
        for row in (None, {}, "bad", good | {"refs": [0]}, good | {"refs": [True]},
                    good | {"refs": [2]}, good | {"refs": [1, 1, 1, 1]}):
            self.assertFalse(verify(row))
        for claim in ("Fast Ethernet always sends data at 100 Mbps.",
                      "Fast Ethernet transfers data at 100 MBps.",
                      "Fast Ethernet transfers data at -100 Mbps.",
                      "Fast Ethernet sends data at 1000 Mbps.",
                      "Fast Ethernet cannot send data at 100 Mbps.",
                      "Fast Ethernet sends data with OSPF at 100 Mbps.",
                      "Fast Ethernet sends data at 100 Mbps [99].",
                      "Fast Ethernet sends <script>data</script> at 100 Mbps.",
                      "The transport layer manages congestion."):
            self.assertFalse(verify(good | {"text": claim}), claim)
        self.assertFalse(supported("Ethernet provides an acknowledgment mechanism.",
                                   [Evidence(2, 0, 12, "Ethernet does not provide an acknowledgment mechanism.")]))
        self.assertFalse(supported("UDP provides a reliable datagram service.",
                                   [Evidence(1, 0, 12, "UDP provides an unreliable datagram service.")]))
        self.assertFalse(supported("The client sends the response to the server.",
                                   [Evidence(1, 0, 12, "The server sends the response to the client.")]))

    def test_properties_and_measurements_stay_with_their_cited_subjects(self):
        table = [Evidence(1, 0, 50, "| Reliable service | Connectionless service |", header="| TCP | UDP |")]
        self.assertFalse(supported("UDP provides reliable service.", table))
        self.assertFalse(supported("TCP provides connectionless service.", table))
        self.assertTrue(supported("TCP provides reliable service.", table))
        facts = [Evidence(1, 0, 60, "TCP provides a reliable transport service."),
                 Evidence(2, 0, 60, "UDP provides a connectionless transport service.")]
        self.assertFalse(supported("UDP provides a reliable transport service.", facts))
        self.assertFalse(supported("TCP provides a connectionless transport service.", facts))
        self.assertTrue(supported("TCP provides reliable transport, while UDP provides connectionless transport.", facts))
        limits = [Evidence(1, 0, 60, "The minimum Ethernet frame size is 64 bytes."),
                  Evidence(2, 0, 60, "The maximum Ethernet frame size is 1518 bytes.")]
        self.assertFalse(supported("The minimum Ethernet frame size is 1518 bytes.", limits))
        self.assertTrue(supported("The minimum Ethernet frame size is 64 bytes.", limits))

    def test_unverified_prose_is_not_displayed(self):
        self.ethernet_notes()
        self.transport.selection = '{"sentences":[{"text":"Ethernet operates at 777 Mbps.","refs":[1]}]}'
        events = list(self.app.events({"question": "Ethernet", "style": "explain"}))
        self.assertNotIn("777 Mbps", json.dumps(events))
        self.assertEqual(events[-2]["type"], "warning")
        self.assertTrue(any(e["type"] == "evidence" and not e["summary"] for e in events))

    def test_repeated_outcome_is_removed_without_a_verification_warning(self):
        self.a.write_text("Once the three-way handshake is complete, the client and server can exchange "
                          "application data in segments. The last segment can carry client data in its payload.")
        sync(self.db, self.subjects)
        outcome = "Once the three-way handshake is complete, the client and server can exchange application data in segments."
        detail = "The last segment can carry client data in its payload."
        repeat = "After the three-way handshake, the client and server can send segments containing data to each other."
        def respond(**kwargs):
            pool = json.loads(kwargs["messages"][1]["content"])["evidence"]
            ref = next(p["id"] for p in pool if "application data" in p["text"])
            last = next(p["id"] for p in pool if "its payload" in p["text"])
            return {"sentences": [{"text": outcome, "refs": [ref]}, {"text": detail, "refs": [last]},
                                  {"text": repeat, "refs": [ref]}]}
        with patch.object(self.models, "chat_json", side_effect=respond):
            events = list(self.app.events({"question": "What happens after the three-way handshake?",
                                           "style": "explain", "thinking": False}))
        self.assertFalse([e for e in events if e["type"] == "warning"])
        self.assertEqual([e["summary"] for e in events if e["type"] == "evidence"], [outcome, detail])

    def test_stated_purpose_does_not_imply_a_guarantee(self):
        text = "A minimum frame length of 64 bytes is required for the correct operation of CSMA/CD."
        ref = Evidence(1, 0, len(text), text)
        purpose = "The minimum frame length is 64 bytes to ensure correct operation of CSMA/CD."
        self.assertTrue(supported(purpose, [ref]))
        self.assertFalse(supported(purpose.replace("correct", "reliable"), [ref]))
        self.assertFalse(supported("The minimum frame length of 64 bytes ensures correct operation of CSMA/CD.", [ref]))

    def test_reference_to_prior_subject_must_still_support_the_predicate(self):
        facts = [Evidence(1, 0, 105, "Ethernet has a minimum frame size of 64 bytes."),
                 Evidence(2, 0, 82, "An Ethernet adapter can detect collisions during transmission.")]
        first = {"text": facts[0].text, "refs": [1]}
        claim = "This minimum size allows adapters to detect collisions during transmission."
        def check(text):
            return compose({"sentences": [first, {"text": text, "refs": [2]}]}, facts, "detailed")
        self.assertEqual(check(claim)[-1].also, (facts[0],))
        for bad in (claim.replace("detect", "prevent"), claim.replace("minimum", "maximum"),
                    claim.replace("collisions", "collisions within 2 ms")):
            self.assertEqual(len(check(bad)), 1)

    def test_managed_book_survives_refresh_after_removing_original(self):
        folder = self.root / "data/books/managed/notes"
        folder.mkdir(parents=True)
        fixed = folder / self.a.name
        fixed.write_text("Ethernet frames contain a preamble.")
        spec = {"path": "notes", "replacements": {self.a.name: str(fixed.relative_to(self.root))}}
        (self.root / "subjects.json").write_text(json.dumps({"Networks": spec}))
        subjects = sources(self.root)
        self.assertEqual(sync(self.db, subjects), (1, 1))
        self.assertFalse(self.find("OSPF", use_vectors=False)["hits"])
        self.a.unlink()
        self.assertEqual(sync(self.db, subjects), (0, 0))
        fixed.unlink()
        with self.assertRaisesRegex(ValueError, "Missing corrected edition"):
            sync(self.db, subjects)
        self.assertEqual(self.find("preamble", use_vectors=False)["hits"][0]["path"], str(fixed))

    def test_manifest_and_standalone(self):
        kb = self.notes / "KnowledgeBase"
        for name in ("metadata", "notes"):
            (kb / name).mkdir(parents=True)
        (kb / "INDEX.md").write_text("ignore")
        for name in ("lab", "cpp", "trace", "copy"):
            (kb / "notes" / (name + ".md")).write_text(name)
        entries = [{"output": "notes/lab.md", "collection": "Lab programs"},
                   {"output": "notes/cpp.md", "collection": "ns-3 · Examples"},
                   {"output": "notes/trace.md", "collection": "ns-3 · Simulation data"},
                   {"output": "notes/copy.md", "original_path": "a.md"},
                   {"output": "../b.txt"}]
        (kb / "metadata/manifest.json").write_text(json.dumps({"documents": entries}))
        self.assertEqual(sync(self.db, self.subjects), (1, 0))
        self.assertEqual({path.name for path, _ in discover(self.notes, True)},
                         {"a.md", "b.txt", "lab.md", "copy.md", "cpp.md"})
        self.assertEqual(self.find("lab", collection="Lab programs")["hits"][0]["text"], "lab")

    def test_subject_discovery_and_isolation(self):
        other = self.root / "data/notes/Physics"
        other.mkdir(parents=True)
        (other / "x.md").write_text("Routing in circuits")
        (self.root / "subjects.json").write_text('{"Networks":"notes"}')
        sync(self.db, sources(self.root))
        embed_pending(self.db, self.models)
        self.assertEqual(len(self.find("routing")["hits"]), 2)
        self.assertEqual(self.find("routing", subject="Physics")["hits"][0]["subject"], "Physics")
        self.assertFalse(self.find("routing", subject="Physics", unit="3")["hits"])
        self.assertEqual(self.find("routing", unit="3")["hits"][0]["subject"], "Networks")

    def test_metadata_images_and_cleaning(self):
        hit = self.find("OSPF")["hits"][0]
        self.assertEqual((hit["unit"], hit["title"], hit["heading"], hit["location"]),
                         ("3", "Routing", "Protocols", "Page 9"))
        self.assertNotIn("assets", hit["text"])
        image = self.root / "assets/page_ab12.png"
        image.parent.mkdir()
        image.write_bytes(b"test")
        self.assertEqual(self.app.image(hit["id"], 0), b"test")
        self.assertIsNone(self.app.image(hit["id"], 1))
        self.assertIsNone(self.app.image(hit["id"], -1))
        image.unlink()
        image.symlink_to(self.a)
        self.assertIsNone(self.app.image(hit["id"], 0))

    def test_boundaries_and_ocr(self):
        self.a.write_text("<!-- slide: 3 -->\n## Intro\n**OCR · a**\n```text\noptical fiber\n```\n"
                          "<!-- slide: 4 -->\nDetails\n<!-- slide: 5 -->\n" + "x" * 2600)
        parts = list(chunks(load(self.a, {})))
        self.assertTrue(all(len(p.text) <= MAX_CHARS for p in parts))
        self.assertEqual(parts[0].location, "Slide 3–4")
        self.assertIn("optical fiber", parts[0].text)
        self.assertEqual("".join(p.text for p in parts).count("x"), 2600)

    def test_incremental_update_delete_and_restart(self):
        self.assertEqual(embed_pending(self.db, self.models), 2)
        self.assertEqual(sync(self.db, self.subjects), (0, 0))
        self.assertEqual(embed_pending(self.db, self.models), 0)
        self.a.write_text("BGP and routing")
        self.b.unlink()
        self.assertEqual(sync(self.db, self.subjects), (1, 1))
        self.assertEqual(self.find("OSPF")["hits"], [])
        self.assertEqual(embed_pending(self.db, self.models), 1)
        self.assertEqual(len(self.transport.requests("embed")), 2)
        with connect(self.db) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM vectors").fetchone()[0], 1)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM terms").fetchone()[0], 1)
        self.transport.digest = "new-model"
        self.assertEqual(self.find("BGP")["mode"], "Keyword")
        self.assertEqual(embed_pending(self.db, self.models), 1)

    def test_rollback_missing_folder(self):
        with self.assertRaises(ValueError):
            sync(self.db, [Subject("Networks", self.notes / "missing")])
        self.assertEqual(len(self.find("OSPF")["hits"]), 1)
        self.a.write_text("new")
        self.b.write_bytes(b"\xff")
        with self.assertRaises(UnicodeDecodeError):
            sync(self.db, self.subjects)
        self.assertEqual(len(self.find("OSPF")["hits"]), 1)

    def test_failed_embedding_resumes_and_keeps_text_index(self):
        calls = 0
        def fail(texts):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise ModelError("interrupted")
            return np.array([[1, 0]], dtype=np.float32)
        with patch.object(self.models, "embed", side_effect=fail), self.assertRaises(ModelError):
            embed_pending(self.db, self.models, batch_size=1)
        with connect(self.db) as db:
            self.assertEqual(summary(db)[0]["embedded"], 1)
        self.assertEqual(embed_pending(self.db, self.models), 1)

    def test_dense_search_embeds_each_query(self):
        embed_pending(self.db, self.models)
        self.assertEqual(self.find("path")["mode"], "Semantic")
        self.assertEqual(self.find("path")["hits"][0]["title"], "Routing")
        self.assertEqual(self.find("OSPF routing")["mode"], "Hybrid")
        calls = self.transport.requests("embed")
        self.assertTrue(all(t.startswith("search_document: ") for t in calls[0]["input"]))
        self.assertEqual([c["input"][0] for c in calls[1:]],
                         ["search_query: path", "search_query: path", "search_query: OSPF routing"])
        self.assertTrue(all(call["keep_alive"] == 0 for call in calls))

    def test_large_filtered_vector_search_and_revision_guard(self):
        for i in range(85):
            (self.notes / f"routing{i}.md").write_text(f"---\nunit: 3\n---\nRouting example {i}.")
        sync(self.db, self.subjects)
        embed_pending(self.db, self.models, batch_size=16)
        with connect(self.db) as db:
            revision, model = db.execute("SELECT revision, model FROM state").fetchone()
        scope = ("Networks", "3", "")
        ids, vectors = matrix(self.db, revision, *scope)
        self.assertEqual(vectors.shape, (86, 2))
        self.assertFalse(vectors.flags.writeable)
        again_ids, again = matrix(self.db, revision, *scope)
        self.assertEqual(ids, again_ids)
        self.assertFalse(np.shares_memory(vectors, again))
        np.testing.assert_array_equal(vectors, again)
        scores = dense(self.db, revision, scope, self.models, model, "path")
        self.assertEqual(list(scores), ids[:60])
        self.assertEqual(set(scores.values()), {1.0})
        with self.assertRaises(ModelError):
            matrix(self.db, revision - 1, *scope)
        self.b.write_text("A new packet transport.")
        sync(self.db, self.subjects)
        self.assertEqual(self.app.status()["subjects"][0]["embedded"], 86)
        embed_pending(self.db, self.models)
        self.assertEqual(self.app.status()["subjects"][0]["embedded"], 87)

    def test_offline_catalog_does_not_prevent_retry(self):
        embed_pending(self.db, self.models)
        self.transport.calls.clear()
        self.transport.offline = True
        events = self.app.events({"question": "OSPF"})
        self.assertEqual(next(events)["mode"], "Keyword")
        with self.assertRaises(ModelError):
            next(events)
        attempts = len(self.transport.requests("tags"))
        self.assertGreater(attempts, 0)
        self.transport.offline = False
        self.assertEqual(list(self.app.events({"question": "OSPF"}))[-1]["type"], "done")
        self.assertGreater(len(self.transport.requests("tags")), attempts)

    def test_dedup_and_follow_up(self):
        (self.notes / "repeat.txt").write_text(self.b.read_text())
        sync(self.db, self.subjects)
        self.assertEqual(len(self.find("TCP")["hits"]), 1)
        self.assertIn("TCP", self.find("How does it work?", previous="What is TCP?")["hits"][0]["text"])
        self.assertFalse(self.find('": OR AND #@()*')["hits"])
        with self.assertRaises(ValueError):
            self.find(" ")

    def test_generation_and_sources_first(self):
        events = list(self.app.events({"question": "what is OSPF?"}))
        self.assertEqual([e["type"] for e in events], ["sources", "evidence", "done"])
        hit, evidence = events[0]["hits"][0], events[1]
        self.assertEqual(evidence["source"], 1)
        self.assertEqual(evidence["text"], "OSPF is a link-state routing protocol.")
        self.assertEqual(hit["text"][evidence["start"]:evidence["end"]], evidence["text"])
        chat = self.transport.requests("chat")[0]
        self.assertEqual(chat["model"], "llama3.1:8b")
        self.assertTrue(chat["stream"])
        record = json.loads(chat["messages"][1]["content"])["notes"][0]
        self.assertEqual((record["lecture"], record["location"]), ("Routing", "Page 9"))
        self.assertEqual(chat["format"]["properties"]["passages"]["items"]["enum"], [1])
        self.assertIn("OSPF is a", chat["messages"][1]["content"])
        self.assertEqual("".join(answer(self.models, "unknown", [])), NO_EVIDENCE)
        self.assertEqual(len(self.transport.requests("chat")), 1)
        self.assertTrue(self.app.index_ready.is_set())

    def test_glossary_matches_and_ambiguity(self):
        text = "😀 Quality of Service (QS) and OSPF(Open Shortest Path First) or Token Bus (XYZ)."
        self.assertEqual([(s, n, text[a:b]) for s, n, (a, b) in pairs(text)], [
            ("QS", "Quality of Service", "Quality of Service (QS)"),
            ("OSPF", "Open Shortest Path First", "OSPF(Open Shortest Path First)")])
        self.a.write_text("---\nunit: 3\n---\n😀 File Transfer Protocol (FTP) is used for files.")
        self.b.write_text("---\nunit: 4\n---\nFTP (Foiled twisted pair) is a type of cable.")
        sync(self.db, self.subjects)
        found = self.find("F.T.P.")
        self.assertEqual(len(found["glossary"]), 2)
        self.assertEqual(found["aliases"], [])
        self.assertEqual(len(found["hits"]), 2)
        scoped = self.find("FTP", subject="Networks", unit="3")
        self.assertEqual(scoped["aliases"], ["file transfer protocol"])
        self.assertEqual(self.find("File transfer protocol", unit="3")["aliases"], ["ftp"])
        entry, = scoped["glossary"]
        lecture = read_lecture(self.db, entry["id"], *entry["highlight"])
        self.assertIn('<mark id="evidence">File Transfer Protocol (FTP)</mark>', render(lecture, entry["id"]))
        self.assertFalse(glossary(self.db, subject="Physics"))
        self.a.unlink()
        sync(self.db, self.subjects)
        self.assertFalse(glossary(self.db, unit="3"))
        self.assertEqual(self.find("FTP")["aliases"], ["foiled twisted pair"])

    def test_note_alias_finds_other_lecture_without_planner(self):
        self.a.write_text("The Open Shortest Path First (OSPF) protocol is used for routing.")
        self.b.write_text("Open Shortest Path First uses Dijkstra to compute the shortest path.")
        sync(self.db, self.subjects)
        self.transport.selection = '{"passages":[1],"support":[2]}'
        events = list(self.app.events({"question": "O.S.P.F.", "thinking": False}))
        self.assertEqual(len(self.transport.requests("chat")), 1)
        self.assertEqual(len(events[0]["hits"]), 2)
        self.assertIn("Dijkstra", events[-2]["text"])
        self.assertNotIn("aliases", events[0])
        self.transport.plan = '{"topics":[]}'
        self.transport.calls.clear()
        events = list(self.app.events({"question": "OSPF"}))
        self.assertEqual(len(self.transport.requests("chat")), 2)
        self.assertEqual([e["source"] for e in events if e["type"] == "evidence"], [1, 2])

    def test_direct_abbreviation_lookup_returns_only_verified_pairs_offline(self):
        self.a.write_text("---\nunit: 3\n---\n# File Transfer Protocol (FTP)\nLocal note about file transfer.")
        self.b.write_text("FTP (Foiled twisted pair) is a type of cable.")
        sync(self.db, self.subjects)
        self.transport.offline = True
        for question in ["What does F.T.P. stand for?", "FTP full form", "Expand ftp",
                         "What is the full form of FTP?"]:
            events = list(self.app.events({"question": question}))
            self.assertEqual(events[0]["mode"], "Glossary")
            self.assertEqual([item["text"] for item in events[1:-1]],
                             ["File Transfer Protocol (FTP)", "FTP (Foiled twisted pair)"])
            for part in events[1:-1]:
                hit = events[0]["hits"][part["source"] - 1]
                self.assertEqual(hit["text"][part["start"]:part["end"]], part["text"])
                render(read_lecture(self.db, hit["id"], part["start"], part["end"]), hit["id"])
        single = list(self.app.events({"question": "FTP full form", "unit": "3"}))
        self.assertEqual(len(single[0]["hits"]), 1)
        self.assertFalse(self.transport.calls)
        self.transport.offline = False
        self.assertNotEqual(next(self.app.events({"question": "How does FTP work?"}))["mode"], "Glossary")

    def test_direct_definitions_outrank_repeated_mentions(self):
        self.a.write_text("We discuss paths through a network in class. The topology of a network is "
                          "the arrangement of its links and nodes.")
        self.b.write_text("Network topology examples. " * 14)
        sync(self.db, self.subjects)
        question = "Define a network topology"
        hit = self.find(question)["hits"][0]
        self.assertIn("topology of a network", hit["text"])
        self.assertIn("arrangement", hit["text"][slice(*search_highlight(question, hit))])

    def test_exact_search_verifies_literals_and_skips_ollama(self):
        self.a.write_text("---\nunit: 3\n---\n😀 The data link layer transports frames. TCP/IP works.")
        self.b.write_text("Data link layers are different. TCP IP might not have a slash.")
        sync(self.db, self.subjects)
        embed_pending(self.db, self.models)
        self.transport.calls.clear()
        for mode, question in [("search", '"Data link layer"'), ("exact", "TCP/IP")]:
            event, done = self.app.events({"mode": mode, "question": question, "previous": "What is TCP?"})
            self.assertEqual((event["mode"], done["type"]), ("Exact phrase", "done"))
            hit, = event["hits"]
            start, end = hit["highlight"]
            self.assertEqual(hit["text"][start:end].lower(), question.strip('"').lower())
            self.assertIn('id="evidence"', render(read_lecture(self.db, hit["id"], start, end), hit["id"]))
        self.assertFalse(self.find('"data link layer"', unit="4")["hits"])
        self.assertFalse(self.find('"AND OR * NEAR"')["hits"])
        self.assertFalse(self.transport.calls)

    def test_live_lookup_handles_stemming_and_filters(self):
        self.a.write_text("---\nunit: 3\n---\n😀 TCP uses slow start. The data link layer handles routing.")
        sync(self.db, self.subjects)
        for query, text in [("data link lay", "data link layer"), ("routi", "routing"),
                            ("TCP slow sta", "slow start")]:
            hit, = suggest(self.db, query, subject="Networks", unit="3")
            self.assertEqual(hit["match"], text)
            self.assertNotIn("path", hit)
            self.assertNotIn("text", hit)
            lecture = read_lecture(self.db, hit["id"], *hit["highlight"])
            self.assertIn('<mark id="evidence">' + text + '</mark>', render(lecture, hit["id"]))
        self.assertFalse(suggest(self.db, "TCP", unit="4"))
        for query in ["*", "x"*121, '") OR MATCH (*']:
            self.assertFalse(suggest(self.db, query))
        self.assertFalse(self.transport.calls)

    def test_cancellation_releases_model(self):
        stream = self.app.events({"question": "OSPF"})
        next(stream)
        self.assertFalse(self.app.index_ready.is_set())
        stream.close()
        self.assertTrue(self.app.index_ready.is_set())
        self.assertFalse(self.app.generation.locked())

    def test_cancel_during_model_stream(self):
        for plan in (None, '{"topics":[]}'):
            self.transport.plan = plan
            calls = iter([False, True])
            with self.assertRaises(Cancelled):
                list(self.app.events({"question": "OSPF"}, lambda: next(calls)))
            self.assertTrue(self.app.index_ready.is_set())
            self.assertFalse(self.app.generation.locked())
        self.assertEqual(len(self.transport.requests("chat")), 2)
        self.assertEqual(list(self.app.events({"question": "OSPF"}))[-1]["type"], "done")

    def test_identical_question_reruns_retrieval_planning_and_generation(self):
        self.transport.plan = '{"topics":[]}'
        self.transport.plan_digest = "planner"
        self.transport.answer_digest = "answer"
        embed_pending(self.db, self.models)
        self.transport.calls.clear()
        ask = {"question": "OSPF"}
        with patch("src.server.research", wraps=research) as retrieve:
            first = list(self.app.events(ask))
            again = list(self.app.events(ask))
        self.assertEqual(retrieve.call_count, 2)
        self.assertNotIn("cached", again[0])
        self.assertEqual(first[-2], again[-2])
        self.assertEqual(len(self.transport.requests("embed")), 2)
        chats = self.transport.requests("chat")
        self.assertEqual([bool(c.get("think")) for c in chats], [True, False, True, False])
        self.assertTrue(all(c["keep_alive"] == 0 for c in chats))
        self.transport.selection = '{"passages":[999]}'
        with self.assertRaisesRegex(ModelError, "invalid passage ID"):
            list(self.app.events(ask))
        self.transport.selection = '{"passages":[1]}'
        self.a.write_text("OSPF is also used in this updated routing note.")
        sync(self.db, self.subjects)
        after = list(self.app.events(ask))
        self.assertIn("updated", after[-2]["text"])

    def test_failed_plan_is_retried(self):
        self.transport.plan = "bad"
        first = list(self.app.events({"question": "OSPF"}))
        self.assertTrue(any("Thinking was unavailable" in e.get("warning", "") for e in first))
        self.transport.plan = '{"topics":[]}'
        events = list(self.app.events({"question": "OSPF"}))
        self.assertIn("planning", events[0])
        self.assertTrue(any(e.get("thinking") == "qwen3:4b" for e in events))

    def test_followup_uses_current_context(self):
        question = "How does it work?"
        first = list(self.app.events({"question": question, "previous": "OSPF"}))
        second = list(self.app.events({"question": question, "previous": "TCP"}))
        self.assertIn("OSPF", first[-2]["text"])
        self.assertIn("TCP", second[-2]["text"])
        self.assertNotIn("cached", second[0])

    def test_invalid_support_can_be_retried(self):
        self.b.write_text("OSPF routers exchange link-state advertisements.")
        sync(self.db, self.subjects)
        self.transport.answer_digest = "model"
        self.transport.selection = '{"passages":[1],"support":"invalid"}'
        first = list(self.app.events({"question": "OSPF"}))
        self.assertEqual(first[-2]["type"], "evidence")
        self.transport.selection = '{"passages":[1],"support":[2]}'
        second = list(self.app.events({"question": "OSPF"}))
        self.assertEqual(len([e for e in second if e["type"] == "evidence"]), 2)
        self.assertEqual(len(self.transport.requests("chat")), 2)

    def test_automatic_thinking_searches_more_notes_and_respects_filters(self):
        self.b.write_text("---\nunit: 4\n---\nDijkstra computes shortest paths.")
        sync(self.db, self.subjects)
        self.transport.plan = '{"topics":["Dijkstra", "a made up phrase"]}'
        self.transport.selection = '{"passages":[1,2]}'
        self.assertEqual(self.app.status()["planner"], "qwen3:4b")
        events = list(self.app.events({"question": "OSPF"}))
        first, final = events[:2]
        self.assertEqual(first["planning"], "qwen3:4b")
        self.assertEqual(len(first["hits"]), 1)
        self.assertEqual(final["thinking"], "qwen3:4b")
        self.assertEqual([hit["title"] for hit in final["hits"]], ["Routing", "b"])
        self.assertEqual([e["source"] for e in events if e["type"] == "evidence"], [1, 2])
        planner, selector = self.transport.requests("chat")
        self.assertTrue(planner["think"])
        self.assertEqual(planner["model"], "qwen3:4b")
        self.assertEqual(selector["model"], "llama3.1:8b")
        self.assertNotIn("think", selector)
        for location in [events, selector]:
            self.assertNotIn("private trace", json.dumps(location))
            self.assertNotIn("made up phrase", json.dumps(location))
        self.transport.selection = '{"passages":[1]}'
        scoped = list(self.app.events({"question": "OSPF", "unit": "3"}))
        self.assertEqual(len(scoped[1]["hits"]), 1)
        self.assertNotIn("Dijkstra", json.dumps(scoped))
        calls = len(self.transport.requests("chat"))
        list(self.app.events({"question": "OSPF", "mode": "search"}))
        self.assertEqual(len(self.transport.requests("chat")), calls)

    def test_thinking_toggle_is_per_question_and_preserves_citations(self):
        self.transport.plan = '{"topics":[]}'
        self.b.write_text("OSPF routers exchange link-state advertisements.")
        sync(self.db, self.subjects)
        self.transport.selection = '{"passages":[1,2]}'
        with patch.object(self.models, "thinking_tag", side_effect=AssertionError("planner lookup")):
            events = list(self.app.events({"question": "OSPF", "thinking": False}))
        self.assertEqual([e["type"] for e in events], ["sources", "evidence", "evidence", "done"])
        self.assertNotIn("thinking", events[0])
        self.assertNotIn("planning", events[0])
        self.assertEqual([call["model"] for call in self.transport.requests("chat")], ["llama3.1:8b"])
        for part in events[1:3]:
            hit = events[0]["hits"][part["source"] - 1]
            self.assertEqual(hit["text"][part["start"]:part["end"]], part["text"])
        for options in ({"thinking": True}, {}):
            events = list(self.app.events({"question": "OSPF", **options}))
            self.assertEqual(events[0]["planning"], "qwen3:4b")
            self.assertTrue(self.transport.requests("chat")[-2]["think"])
        for invalid in ("false", 0, None, []):
            with self.assertRaises(ValueError):
                list(self.app.events({"question": "OSPF", "thinking": invalid}))

    def test_cli_thinking_flags(self):
        cli = parser()
        self.assertTrue(cli.parse_args(["ask", "OSPF"]).thinking)
        self.assertFalse(cli.parse_args(["ask", "OSPF", "--no-thinking"]).thinking)
        self.assertTrue(cli.parse_args(["ask", "OSPF", "--thinking"]).thinking)

    def test_failed_thinking_keeps_sources_and_default_model(self):
        for bad in ["", "invalid", '{"topics": [123]}', '{"topics":["' + "x" * 81 + '"]}']:
            self.transport.plan = bad
            events = list(self.app.events({"question": "OSPF"}))
            self.assertEqual(events[0]["hits"], events[1]["hits"])
            self.assertIn("Thinking was unavailable", events[1]["warning"])
            self.assertNotIn("thinking", events[1])
            self.assertEqual(events[2]["text"], "OSPF is a link-state routing protocol.")
            self.assertEqual(self.transport.requests("chat")[-1]["model"], "llama3.1:8b")

    def test_other_lectures_only_when_they_add_evidence(self):
        self.b.write_text("OSPF routers exchange link-state advertisements.")
        sync(self.db, self.subjects)
        self.transport.selection = '{"passages":[1],"support":[2]}'
        stream = self.app.events({"question": "OSPF"})
        events = [next(stream), next(stream)]
        self.assertEqual(events[-1]["type"], "evidence")
        self.assertEqual(len(self.transport.requests("chat")), 1)
        events.extend(stream)
        citations = [e["source"] for e in events if e["type"] == "evidence"]
        self.assertEqual(citations, [1, 2])
        self.assertEqual(len(self.transport.requests("chat")), 1)
        schema = self.transport.requests("chat")[0]["format"]
        self.assertEqual(schema["required"], ["passages", "support"])
        for extra in ([], [19], [1], [True], [1, 1, 2]):
            self.transport.selection = json.dumps({"passages": [1], "support": extra})
            events = list(self.app.events({"question": "OSPF"}))
            self.assertEqual(len([e for e in events if e["type"] == "evidence"]), 1)

    def test_coverage_of_ordered_parts_and_reader_offsets(self):
        parts = ["red", "orange", "yellow", "green", "blue", "indigo", "violet"]
        overview = "The rainbow process has these stages: " + ", ".join(
            f"{name} (stage {i})" for i, name in enumerate(parts, 1)) + "."
        self.a.write_text(overview)
        for i, name in enumerate(parts):
            (self.notes / f"stage{i}.md").write_text(
                f"## Stage {i+1}\n\n{name.title()} Stage\n\nThe {name} stage is responsible for task {i+1}.")
        sync(self.db, self.subjects)
        events = list(self.app.events({"question": "Explain the rainbow process"}))
        evidence = [e for e in events if e["type"] == "evidence"]
        self.assertEqual([e["text"] for e in evidence],
                         [overview] + [f"The {name} stage is responsible for task {i+1}."
                                       for i, name in enumerate(parts)])
        pack = prepare("Explain the rainbow process", candidates(events[0]["hits"]), "detailed")
        self.assertEqual([p.text for p in pack], [e["text"] for e in evidence])
        for event in evidence:
            hit = events[0]["hits"][event["source"] - 1]
            doc = read_lecture(self.db, hit["id"], event["start"], event["end"])
            self.assertIn('<mark id="evidence">' + event["text"] + "</mark>", render(doc, hit["id"]))
        for query in ["Only list the rainbow stages", "Explain the red stage of the rainbow process"]:
            events = list(self.app.events({"question": query}))
            self.assertEqual(len([e for e in events if e["type"] == "evidence"]), 1)

    def test_candidate_quality_and_wrapped_sentences(self):
        sentence = "The physical layer carries individual bits across\n\nthe physical medium."
        text = "Physical Layer\n\nFigure 1.3 Physical Layer\n\n" + sentence + "\n\nData link Layer"
        parts = candidates([{"text": text}])
        self.assertEqual([p.text for p in parts], [sentence])
        self.assertEqual(text[parts[0].start:parts[0].end], sentence)

    def test_paragraphs_mislabelled_as_headings_and_list_context(self):
        sentence = "A service accepts a request and sends its response back to the client."
        body = "The following fields are included:\n\n- Address\n- Port\n- Sequence number"
        self.a.write_text("## Communication\n\n# " + sentence + "\n\n" + body)
        sync(self.db, self.subjects)
        hit = self.find("service")["hits"][0]
        parts = candidates([hit])
        self.assertEqual([p.text for p in parts], [sentence, body])
        doc = read_lecture(self.db, hit["id"], parts[0].start, parts[0].end)
        self.assertIn('<mark id="evidence">' + sentence + '</mark>', render(doc, hit["id"]))

    def test_a_long_wrapped_bullet_keeps_its_introduction_and_exact_offsets(self):
        intro = "Three capabilities are required in the observation system to sample distant stars:"
        item = "* Sampling. First, the sensor captures a short exposure to measure\n\nthe background light."
        body = intro + "\n\n" + item + " Longer exposures record progressively fainter sources." * 14
        parts = candidates([{"text": body}])
        self.assertIn(intro, parts[0].text)
        self.assertIn("Sampling", parts[0].text)
        self.assertTrue(all(len(p.text) < 720 and p.text == body[p.start:p.end] for p in parts))
        self.assertTrue(any("background light" in p.text for p in parts))

    def test_variant_names_lead_to_scoped_explanations_with_reader_links(self):
        self.a.write_text("---\nunit: 3\n---\nA fixture for holding a lens is called an LFX mount.\n\n"
                          "Spring LFX Mount\n\nMagnetic LFX Mount")
        self.b.write_text("---\nunit: 3\n---\n## Spring Mount\n\n"
                          "The spring mount uses a lever to hold the lens in place. "
                          "When the lever is lifted, the lens is released.\n\n"
                          "## Magnetic Mount\n\nThe magnetic mount uses a ring to hold the lens in place.")
        (self.notes / "outside.md").write_text("---\nunit: 4\n---\n## Spring Mount\n\n"
                                                "The spring mount uses an unrelated outside mechanism.")
        sync(self.db, self.subjects)
        for question in ("explain LFX", "Explain the working of lfx mounts"):
            result, = research(self.db, None, question, unit="3", use_vectors=False, thinking=False)
            hits = result["hits"]
            parts = prepare(question, candidates(hits), "comprehensive", hits)
            self.assertEqual([p.section for p in parts], ["LFX", "Variants", "Spring", "Magnetic"])
            self.assertIn("lever", parts[2].text)
            self.assertIn("ring", parts[3].text)
            for p in parts:
                hit = hits[p.source-1]
                self.assertEqual(hit["unit"], "3")
                self.assertEqual(hit["text"][p.start:p.end], p.text)
                self.assertIn('id="evidence"', render(read_lecture(self.db, hit["id"], p.start, p.end), hit["id"]))

        self.transport.selection = json.dumps({"sentences": [
            {"text": "A fixture for holding a lens is called an LFX mount.", "refs": [1]},
            {"text": "The mount holds 999 lenses.", "refs": [1]}]})
        req = {"question": "Explain LFX", "style": "explain", "depth": "comprehensive",
               "unit": "3", "thinking": False}
        events = list(self.app.events(req))
        items = [e for e in events if e["type"] == "evidence"]
        self.assertEqual([e["section"] for e in items], ["", "Spring", "Magnetic"])
        self.assertTrue(items[0]["summary"])
        self.assertTrue(all(not item["summary"] and item["paragraph"] for item in items[1:]))
        self.assertNotIn("999", json.dumps(items))
        self.assertIn("quoted directly", events[-2]["text"])
        self.transport.selection = "{}"
        events = list(self.app.events(req))
        items = [e for e in events if e["type"] == "evidence"]
        self.assertEqual([e["section"] for e in items], ["LFX", "Spring", "Magnetic"])

    def test_thin_answer_can_show_an_adjacent_explanation_without_crossing_headings(self):
        intro = "The sensor monitors the pressure inside a chamber."
        mechanism = "When the pressure increases, the sensor sends a warning to the operator."
        self.transport.selection = json.dumps({"sentences": [{"text": intro, "refs": [1]}]})
        for separator in (" ", "\n\n## Unrelated topic\n\n"):
            self.a.write_text(intro + separator + mechanism)
            sync(self.db, self.subjects)
            q = {"question": "Explain the sensor.", "thinking": False, "style": "explain"}
            items = [e for e in self.app.events(q) if e["type"] == "evidence"]
            self.assertEqual([e["summary"] or e["text"] for e in items],
                             [intro, mechanism] if separator == " " else [intro])
            brief = [e for e in self.app.events(q | {"depth": "brief"}) if e["type"] == "evidence"]
            self.assertEqual([e["summary"] or e["text"] for e in brief], [intro])

    def test_rank_distinctive_words_and_comparison_tables(self):
        self.a.write_text("---\ntitle: Class Assignment\n---\n"
                          "Telemetry uses a star-topology network to relay measurements from sensors.")
        self.b.write_text("The network has a server. The network and the server use network addresses. " * 4)
        (self.notes / "c.md").write_text("| Oak | Pine |\n|---|---|\n"
                                         "| Oak loses its leaves. | Pine has needles. |\n" * 3)
        (self.notes / "d.md").write_text("Oak and pine are species. Pine and oak are examples. " * 4)
        sync(self.db, self.subjects)
        self.assertEqual(self.find("What is a star topology?")["hits"][0]["title"], "Class Assignment")
        self.assertEqual(self.find("Compare oak and pine")["hits"][0]["title"], "c")

    def test_long_selection_prompt_keeps_evidence_across_sources(self):
        hits = []
        for i in range(12):
            rows = [f"| {i} | Details for row {j} |" for j in range(40)]
            rows.append(f"| {i} | Routing uses a forwarding table. |")
            hits.append(dict(title=f"Lecture {i}", location="", text="\n".join(rows)))
        prompt = messages("How does routing work?", hits)[1]["content"]
        records = json.loads(prompt)["notes"]
        self.assertEqual(len(records), 12)
        self.assertTrue(all(len(record["passages"]) == 41 for record in records))
        self.assertEqual(prompt.count("Routing uses a forwarding table"), 12)

    def test_offline_search_and_model_fallback(self):
        embed_pending(self.db, self.models)
        self.transport.offline = True
        response = list(self.app.events({"mode": "search", "question": "TCP"}))
        self.assertEqual(response[0]["mode"], "Keyword")
        self.assertIn("ollama serve", response[0]["warning"])
        self.assertEqual(response[0]["hits"][0]["title"], "b")
        self.assertFalse(self.app.status()["model"])
        self.assertFalse(self.transport.requests("chat"))
        with self.assertRaisesRegex(ModelError, r"ollama pull llama3\.1:8b"):
            self.models.chat_tag({})
        for size, valid in [("7.2B", True), ("12B", False)]:
            tags = {"mistral:latest": SimpleNamespace(details=SimpleNamespace(parameter_size=size))}
            if valid:
                self.assertEqual(self.models.chat_tag(tags), "mistral:latest")
            else:
                with self.assertRaises(ModelError):
                    self.models.chat_tag(tags)

    def test_vectors_and_highlight(self):
        for bad in ([[0, 0]], [[float("nan")]], [], [[1], [2]]):
            with self.assertRaises(ModelError):
                normalized(bad, 1)
        prefix, section = "wrong " * 100, "## Selected section\n" + "selected " * 100
        text = prefix + "\n\n" + section
        start, end = search_highlight("selected", {"text": text})
        self.assertTrue(text[start:end].startswith("selected"))

    def test_overlapping_notes_keep_new_evidence(self):
        shared = "This sentence repeats across both versions of the course notes. " * 10
        example = "The next paragraph contains a worked example."
        base = dict(title="Unit 1", location="Page 1")
        hits = [dict(**base, text=shared), dict(**base, text=shared + "\n\n" + example)]
        prompt = messages("What is in the course?", hits)[1]["content"]
        self.assertEqual(prompt.count("This sentence"), 2)
        self.assertIn(example, prompt)

    def test_reject_fabricated_output(self):
        for bad in ("fake fact [1]", "{}", '{"passages":[2]}', '{"passages":[0]}',
                    '{"passages":[true]}', '{"passages":["1"]}'):
            self.transport.selection = bad
            with self.assertRaises(ModelError):
                list(self.app.events({"question": "OSPF"}))
        self.transport.selection = '{"passages":[1,1],"answer":"invented fact"}'
        result = "".join(answer(self.models, "OSPF", self.find("OSPF")["hits"]))
        self.assertEqual(result.strip(), "OSPF is a link-state routing protocol. [1]")

    def test_model_choice(self):
        status = self.app.status()
        self.assertEqual(status["model"], "llama3.1:8b")
        self.assertEqual(status["models"], ["llama3.1:8b", "mistral:7b"])
        list(self.app.events({"question": "OSPF", "model": "mistral:7b"}))
        self.assertEqual(self.transport.requests("chat")[0]["model"], "mistral:7b")
        with self.assertRaises(ModelError):
            list(self.app.events({"question": "OSPF", "model": "something-else"}))

    def test_precise_reader_and_stale_links(self):
        line = "Packets arrive in sequence."
        self.a.write_text("<!-- page: 1 -->\nIntro 😀\n\n" + line + "\n<!-- page: 2 -->\n"
                          + line + "\n\n<script>unsafe()</script>\n<!-- page: 3 -->\nConclusion")
        sync(self.db, self.subjects)
        hit = self.find("sequence")["hits"][0]
        start = hit["text"].rindex(line)
        end = start + len(line)
        book = read_lecture(self.db, hit["id"], start, end)
        html = render(book, hit["id"])
        self.assertIn('<mark id="evidence">' + line + '</mark>', html)
        self.assertLess(html.index('id="page-1"'), html.index('id="evidence"'))
        self.assertLess(html.index('id="evidence"'), html.index('id="page-2"'))
        self.assertIn("Conclusion", html)
        self.assertIn("Intro 😀", html)
        self.assertNotIn("<script>unsafe", html)
        with self.assertRaises(ValueError):
            read_lecture(self.db, hit["id"], start, 9999)
        self.a.write_text("Completely different lecture")
        with self.assertRaises(StaleNote):
            read_lecture(self.db, hit["id"])
        sync(self.db, self.subjects)
        with self.assertRaises(StaleNote):
            read_lecture(self.db, hit["id"])

    def test_overlapping_chunk_location(self):
        self.a.write_text("First paragraph. " * 230 + "\n\nUnique closing statement.")
        sync(self.db, self.subjects)
        hit = self.find("unique closing statement")["hits"][0]
        page = read_lecture(self.db, hit["id"])
        self.assertGreater(page.start, 2000)
        self.assertEqual(page.pages[0].text[page.start:page.end], hit["text"])
        self.assertEqual(page.pages[0].text, self.a.read_text().replace(" \n", "\n"))

    def test_reader_images(self):
        hit = self.find("OSPF")["hits"][0]
        image = self.root / "assets/page_ab12.png"
        image.parent.mkdir()
        image.write_bytes(b"scan")
        self.assertEqual(scan(self.db, hit["id"], 0), b"scan")
        self.assertIsNone(scan(self.db, hit["id"], 2))
        image.unlink()
        image.symlink_to(self.b)
        self.assertIsNone(scan(self.db, hit["id"], 0))

    def test_table_evidence(self):
        row = "| TCP checks for errors. It can retransmit lost packets. | UDP discards erroneous packets. |"
        self.a.write_text("| TCP | UDP |\n| --- | --- |\n" + row)
        sync(self.db, self.subjects)
        hit = self.find("UDP")["hits"][0]
        selected = candidates([hit])[-1]
        self.assertEqual(selected.text, row)
        self.assertEqual(selected.header, "| TCP | UDP |")
        self.assertEqual(len(candidates([hit])), 1)
        self.assertIn('"columns":"| TCP | UDP |"', messages("Compare TCP and UDP", [hit])[1]["content"])
        doc = read_lecture(self.db, hit["id"], selected.start, selected.end)
        output = render(doc, hit["id"])
        self.assertIn("<table>", output)
        self.assertIn('<mark id="evidence"> TCP checks', output)
        self.assertIn("<mark> UDP discards", output)

    def test_reader_route(self):
        events = list(self.app.events({"question":"OSPF"}))
        hit, part = events[0]["hits"][0], events[1]
        url = f'/read/{hit["id"]}/{part["start"]}/{part["end"]}'
        request = f"GET {url} HTTP/1.1\r\nHost: localhost:8765\r\n\r\n".encode()
        headers, body = self.http(request)
        self.assertIn(b"200 OK", headers)
        self.assertIn(b'<mark id="evidence">OSPF is a link-state routing protocol.</mark>', body)
        self.assertIn(b"Open original", body)
        self.assertIn(b"Content-Security-Policy", headers)
        headers, _ = self.http(request.replace(url.encode(), b"/read/../main.py"))
        self.assertIn(b"404", headers)
        self.assertIn(b"Cache-Control: no-store", headers)

    def test_reader_parses_each_request_and_negotiates_compression(self):
        self.a.write_text("OSPF is a routing protocol.\n\n" + "Another paragraph.\n\n" * 120)
        sync(self.db, self.subjects)
        hit = self.find("OSPF")["hits"][0]
        request = f'GET /read/{hit["id"]} HTTP/1.1\r\nHost: localhost:8765\r\n'.encode()
        with patch("src.reader.load", wraps=load) as load_note:
            headers, original = self.http(request + b"Accept-Encoding: gzip;q=0\r\n\r\n")
            self.assertNotIn(b"Content-Encoding", headers)
            self.assertIn(b"Cache-Control: no-store", headers)
            headers, compressed = self.http(request + b"Accept-Encoding: br, gzip;q=0.9\r\n\r\n")
            self.assertEqual(load_note.call_count, 2)
        self.assertIn(b"Cache-Control: no-store", headers)
        self.assertIn(b"Content-Encoding: gzip", headers)
        self.assertEqual(gzip.decompress(compressed), original)
        self.assertLess(len(compressed), len(original))
        self.a.write_text("Edited after the citation was created.")
        self.assertIn(b"410", self.http(request + b"\r\n")[0])

    def test_reader_question_resolves_exact_selection_and_keeps_other_notes(self):
        self.b.write_text("OSPF routing uses a shortest path calculation.")
        sync(self.db, self.subjects)
        embed_pending(self.db, self.models)
        hit = self.find("OSPF", unit="3")["hits"][0]
        doc = read_lecture(self.db, hit["id"])
        start = doc.start + hit["text"].index("OSPF")
        self.assertIn(f'data-start="{doc.start}" data-end="{doc.end}"', render(doc, hit["id"]))
        req = {"question": "What does this mean?", "previous": "Unrelated question",
               "anchor": f"{hit['id']}/{start}/{start + 4}"}
        self.transport.plan = '{"topics":["routing"]}'
        self.transport.selection = json.dumps({"sentences": [
            {"text": "OSPF is a link-state routing protocol.", "refs": [1]}]})
        for thinking in (True, False):
            events = list(self.app.events(req | {"thinking": thinking}))
            batches = [e for e in events if e["type"] == "sources"]
            self.assertEqual(len(batches), 2 if thinking else 1)
            for batch in batches:
                self.assertEqual(batch["hits"][0]["id"], hit["id"])
                self.assertEqual(batch["hits"][0]["highlight"], [start-doc.start, start-doc.start+4])
            answer = events[-2]
            self.assertEqual(answer["summary"], answer["text"])
            self.assertEqual(answer["source"], 1)
            body = json.loads(self.transport.requests("chat")[-1]["messages"][1]["content"])
            self.assertEqual(body["selection"], "OSPF")
            self.assertEqual(body["previous_question"], "")
            self.assertIn("link-state", body["evidence"][0]["text"])
            self.assertTrue(any("shortest path" in e["text"] for e in body["evidence"]))
        self.assertIn("ospf", self.transport.requests("embed")[-1]["input"][0].lower())
        self.assertEqual(list(self.app.events(req | {"style": "quotes"}))[-2]["text"], "OSPF")

    def test_reader_answer_cannot_ignore_the_selection(self):
        self.b.write_text("OSPF routing uses a shortest path calculation.")
        sync(self.db, self.subjects)
        hit = self.find("OSPF", unit="3")["hits"][0]
        doc = read_lecture(self.db, hit["id"])
        start = doc.start + hit["text"].index("OSPF")
        req = {"question": "Explain this.", "anchor": f"{hit['id']}/{start}/{start+4}"}
        self.transport.selection = '{"sentences":[{"text":"OSPF routing uses a shortest path calculation.","refs":[2]}]}'
        events = list(self.app.events(req))
        self.assertEqual(events[-2]["type"], "warning")
        self.assertIn("selected passage", events[-2]["text"])
        self.assertEqual(events[-3]["text"], "OSPF is a link-state routing protocol.")
        self.assertFalse(events[-3]["summary"])

    def test_reader_selection_validates_document_offsets_and_scope(self):
        hit = self.find("OSPF", unit="3")["hits"][0]
        doc = read_lecture(self.db, hit["id"])
        self.transport.calls.clear()
        req = {"question": "Explain this.", "anchor": f"{hit['id']}/{doc.start}/{doc.end}"}
        for invalid in ("1/0/-5", "1/0/1251", "1/8/8", "1/88888/88890", "../../notes", "fake quote"):
            with self.assertRaises(ValueError):
                list(self.app.events(req | {"anchor": invalid}))
        for bad in ({"mode": "search"}, {"unit": "9"}, {"subject": "History"}, {"collection": "My notes"}):
            with self.assertRaises(ValueError):
                list(self.app.events(req | bad))
        self.a.write_text("OSPF now appears in a modified file.")
        with self.assertRaisesRegex(ValueError, "changed"):
            list(self.app.events(req))
        self.assertEqual(self.transport.calls, [])

    def test_selection_can_move_to_a_different_chunk_of_the_same_lecture(self):
        self.a.write_text("<!-- page: 1 -->\nProtocol overview.\n\n" + "The sender transmits a message.\n\n" * 55 +
                          "<!-- page: 2 -->\n## Message format\n\n😀 The payload contains the original message.")
        sync(self.db, self.subjects)
        first = self.find("overview", use_vectors=False)["hits"][0]
        last = self.find("payload", use_vectors=False)["hits"][0]
        self.assertNotEqual(first["id"], last["id"])
        lecture = read_lecture(self.db, first["id"])
        text = "\n\n".join(page.text for page in lecture.pages if page.text)
        start = text.index("payload")
        self.assertIn(f'data-pos="{start - len("😀 The ")}"', render(lecture, first["id"]))
        events = list(self.app.events({"question": "Quote directly", "style": "quotes",
                                       "anchor": f"{first['id']}/{start}/{start+7}"}))
        target = events[0]["hits"][0]
        self.assertEqual(target["id"], last["id"])
        self.assertEqual(events[-2]["text"], "payload")
        doc = read_lecture(self.db, target["id"], *target["highlight"])
        self.assertEqual(doc.start, start)

    def test_procedure_preserves_scrambled_steps_and_their_offsets(self):
        steps = ["1.The sender prepares the original message.",
                 "2.The service routes the message to the receiver.",
                 "3.The receiver processes the delivered message."]
        self.a.write_text("## Message delivery\n\n" + "\n".join([steps[0], steps[2], steps[1]]))
        sync(self.db, self.subjects)
        question = "How does message delivery work?"
        result, = research(self.db, None, question, use_vectors=False, thinking=False)
        hits = result["hits"]
        pack = prepare(question, candidates(hits), "detailed", hits)
        self.assertEqual([p.text for p in pack[:3]], steps)
        for part in pack[:3]:
            key = hits[part.source-1]["id"]
            page = render(read_lecture(self.db, key, part.start, part.end), key)
            self.assertIn('<mark id="evidence">' + part.text + '</mark>', page)

    def test_partial_explanation_falls_back_to_the_complete_procedure(self):
        self.a.write_text("## Message delivery\n\n1. The sender first prepares a message.\n"
                          "2. A relay routes the message to the destination.\n"
                          "3. The receiver opens the delivered message.")
        sync(self.db, self.subjects)
        self.transport.selection = '{"sentences":[{"text":"The sender first prepares a message.","refs":[1]}]}'
        events = list(self.app.events({"question": "How does message delivery work?", "style": "explain"}))
        self.assertIn("original steps", events[-2]["text"])
        self.assertEqual([e["text"][0] for e in events if e["type"] == "evidence"], ["1", "2", "3"])

    def test_procedure_reads_the_next_chunk_without_crossing_a_document(self):
        self.a.write_text("## Delivery protocol\n\n" + "Protocol context. " * 42 +
                          "The delivery protocol has the following three steps.\n\n"
                          "1. A sender first prepares the original message.\n"
                          "2. The service forwards the message securely.\n"
                          "3. The receiver processes the original message.")
        self.b.write_text("1. This other document is about something else.\n2. It should stay separate.")
        sync(self.db, self.subjects)
        question = "How does the delivery protocol work?"
        result, = research(self.db, None, question, use_vectors=False, thinking=False)
        hits = result["hits"]
        pack = prepare(question, candidates(hits), "detailed", hits)
        self.assertTrue(any("receiver processes" in p.text for p in pack))
        self.assertFalse(any("other document" in p.text for p in pack))

    def test_step_with_outcome_needs_a_second_supporting_passage(self):
        steps = [Evidence(1, 0, 70, "Step 1. A client sends its opening message to the server."),
                 Evidence(1, 71, 152, "Step 2. The server responds with a confirmation message."),
                 Evidence(1, 153, 225, "Step 3. The client sends its final reply to the server.")]
        extra = Evidence(2, 0, 75, "The final reply completes the three-way handshake.")
        claim = "The client sends its final reply to the server, completing the three-way handshake."
        payload = {"sentences": [{"text": claim, "refs": [3]}]}
        self.assertEqual(compose(payload, steps, "detailed"), [])
        sentence, = compose(payload, [*steps, extra], "detailed")
        self.assertEqual(sentence.text, steps[2].text)
        self.assertEqual(sentence.also, (extra,))
        for wrong in (claim.replace("final", "only"), claim.replace("reply", "64 byte reply")):
            unsupported = {"sentences": [{"text": wrong, "refs": [3]}]}
            self.assertEqual(compose(unsupported, [*steps, extra], "detailed"), [])

    def test_why_retains_the_actual_reason_and_rejects_unsupported_prevention(self):
        self.a.write_text("The minimum length restriction is required for the correct operation of CSMA/CD. "
                          "An Ethernet frame needs to have a minimum length of 512 bits or 64 bytes.")
        self.b.write_text("An Ethernet adapter can detect a collision while it is transmitting. "
                          "An Ethernet adapter stops transmission as soon as it detects a collision.")
        sync(self.db, self.subjects)
        q = "Why does Ethernet have a minimum frame size?"
        self.transport.selection = '{"sentences":[{"text":"An Ethernet adapter can prevent a collision while it is transmitting.","refs":[2]}]}'
        events = list(self.app.events({"question": q, "style": "explain", "thinking": False}))
        self.assertEqual(events[-2]["type"], "warning")
        evidence = [e for e in events if e["type"] == "evidence"]
        self.assertIn("CSMA/CD", evidence[0]["text"])
        self.assertIn("64 bytes", evidence[0]["text"])
        self.assertIn("stops transmission", evidence[-1]["text"])
        self.assertNotIn("prevent", json.dumps(events))
        for part in evidence:
            key = events[0]["hits"][part["source"] - 1]["id"]
            lecture = read_lecture(self.db, key, part["start"], part["end"])
            self.assertIn('<mark id="evidence">' + part["text"] + '</mark>', render(lecture, key))

    def test_weak_single_word_matches(self):
        embed_pending(self.db, self.models)
        with patch.object(self.models, "query", return_value=np.array([-1., 0.])):
            self.assertFalse(self.find("Is routing used by penguins in Antarctica?")["hits"])
            self.assertTrue(self.find("OSPF")["hits"])

    def http(self, message, address="127.0.0.1", port=8765):
        output = io.BytesIO()
        request = SimpleNamespace(makefile=lambda mode, *_: io.BytesIO(message),
                                  sendall=output.write)
        server = SimpleNamespace(app=self.app, server_address=(address, port))
        with patch.object(Handler, "log_message"):
            Handler(request, ("127.0.0.1", 1), server)
        return output.getvalue().split(b"\r\n\r\n", 1)

    def test_reader_http_accepts_deep_unicode_ranges_in_the_same_document(self):
        prefix = "😀 First light. " + "An observation. " * 6300
        last = "The final measurement is stable."
        self.a.write_text(prefix + last)
        sync(self.db, self.subjects)
        opener = self.find("First light", use_vectors=False)["hits"][0]
        start = len(prefix)
        self.assertGreater(start, 99999)
        path = f"/read/{opener['id']}/{start}/{start + len(last)}"
        headers, body = self.http(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:8765\r\n\r\n".encode())
        self.assertIn(b"200 OK", headers)
        self.assertIn(f'<mark id="evidence">{last}</mark>', body.decode())

    def test_study_endpoints_validate_and_limit_response_fields(self):
        self.a.write_text("---\nunit: 3\n---\nOpen Shortest Path First (OSPF) is used for routing.")
        sync(self.db, self.subjects)
        def post(path, data):
            payload = json.dumps(data).encode()
            request = (f"POST /api/{path} HTTP/1.1\r\nHost: 127.0.0.1:8765\r\n"
                       f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n\r\n")
            return self.http(request.encode() + payload)

        for path in ("glossary", "suggest"):
            status, body = post(path, {"question": "OSPF", "unit": "3"})
            self.assertIn(b"200 OK", status)
            entry, = json.loads(body)
            self.assertFalse({"path", "images", "text", "original"} & entry.keys())
            self.assertEqual(entry.get("match") or entry["short"], "OSPF")
            self.assertEqual(json.loads(post(path, {"question": "OSPF", "unit": "4"})[1]), [])
            self.assertIn(b"400", post(path, {"subject": []})[0])
        self.assertFalse(self.transport.calls)
        self.assertIn(b"200 OK", self.http(b"GET /study.js HTTP/1.1\r\nHost: 127.0.0.1:8765\r\n\r\n")[0])

    def notes_request(self, payload=None, suffix="", origin="http://127.0.0.1:8765"):
        method = "POST" if payload is not None else "GET"
        body = json.dumps(payload).encode() if payload is not None else b""
        request = (f"{method} /api/notes{suffix} HTTP/1.1\r\nHost: 127.0.0.1:8765\r\n"
                   f"Origin: {origin}\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n")
        with patch("src.server.sources", return_value=self.subjects), patch.object(self.app, "refresh") as refresh:
            headers, response = self.http(request.encode() + body)
            status = int(headers.split()[1])
            if payload is not None and status == 200:
                refresh.assert_called_once_with(rescan=False)
        return status, json.loads(response) if b"application/json" in headers else None

    def test_notebook_save_search_cite_edit_and_rescan(self):
        kb = self.notes / "KnowledgeBase"
        (kb / "metadata").mkdir(parents=True)
        manifest = kb / "metadata/manifest.json"
        manifest.write_text('{"documents":[]}')
        self.transport.answer_digest = "selector"
        payload = {"title": "My notes: 🖋 / OSPF", "body": "The bluestar protocol chooses a short path.",
                   "subject": "Networks", "unit": "4"}
        status, saved = self.notes_request(payload)
        self.assertEqual(status, 200)
        path = kb / "notes/pin" / (saved["id"] + ".md")
        self.assertEqual(load(path, {}).body, payload["body"])
        self.assertEqual(manifest.read_text(), '{"documents":[]}')
        self.assertEqual(sync(self.db, self.subjects), (0, 0))
        self.assertEqual(self.notes_request(suffix="/" + saved["id"]), (200, saved))
        status, listing = self.notes_request()
        self.assertEqual(status, 200)
        self.assertEqual(listing["subjects"], ["Networks"])
        self.assertEqual(listing["notes"][0]["title"], payload["title"])
        self.assertNotIn("path", listing["notes"][0])
        query = {"question": "bluestar", "subject": "Networks", "unit": "4", "collection": "My notes"}
        first, evidence, done = self.app.events(query)
        self.assertEqual(evidence["text"], saved["body"])
        hit, = first["hits"]
        page = render(read_lecture(self.db, hit["id"], evidence["start"], evidence["end"]), hit["id"])
        self.assertIn('<mark id="evidence">' + saved["body"] + '</mark>', page)
        self.assertEqual(list(self.app.events(query))[1]["text"], saved["body"])
        status, changed = self.notes_request({**saved, "body": "The redstar protocol takes a different path."})
        self.assertEqual(status, 200)
        self.assertEqual(changed["id"], saved["id"])
        self.assertNotEqual(changed["version"], saved["version"])
        self.assertFalse(list(self.app.events(query))[0]["hits"])
        self.assertFalse(self.find("bluestar")["hits"])
        self.assertTrue(self.find("redstar")["hits"])
        self.assertEqual(self.notes_request(saved)[0], 409)
        self.assertEqual(load(path, {}).body, changed["body"])
        with self.assertRaises(StaleNote):
            read_lecture(self.db, hit["id"])
        self.assertEqual(sync(self.db, self.subjects), (0, 0))
        embed_pending(self.db, self.models)
        self.assertEqual(self.find("redstar")["mode"], "Hybrid")

    def test_notebook_validation_and_rollback(self):
        payload = {"title": "My note", "subject": "Networks", "body": "A bluebird carries data."}
        for bad in ({"title": " "}, {"title": "title\n---"}, {"subject": "../Networks"},
                    {"body": ""}, {"body": "a"*50001}, {"body": "<!-- page: 6 -->"},
                    {"unit": 2}, {"id": "../../a.md"}, {"id": "a"}):
            self.assertEqual(self.notes_request(payload | bad)[0], 400)
        self.assertEqual(self.notes_request(payload, origin="http://other.site")[0], 403)
        with patch("src.notebook._insert", side_effect=OSError("simulated failure")):
            self.assertEqual(self.notes_request(payload)[0], 503)
        self.assertFalse(list(self.notes.rglob("pin-*.md")))
        saved = notebook.save(self.db, self.subjects, payload)
        with patch("src.notebook._insert", side_effect=OSError("simulated failure")):
            self.assertEqual(self.notes_request(saved | {"body": "should not persist"})[0], 503)
        self.assertEqual(notebook.read(self.subjects, saved["id"]), saved)
        self.assertTrue(self.find("bluebird")["hits"])
        self.assertIn("OSPF", self.a.read_text())

    def test_notebook_rejects_links_and_preserves_original_lectures(self):
        (self.notes / "KnowledgeBase").symlink_to(self.root, target_is_directory=True)
        data = {"title": "Lecture", "body": "Important TCP notes.", "subject": "Networks"}
        self.assertEqual(self.notes_request(data)[0], 400)
        self.assertFalse((self.root / "notes/pin").exists())
        self.assertIn("TCP", self.b.read_text())

    def test_notebook_queues_another_embedding_pass_for_concurrent_saves(self):
        pending, release, done = Event(), Event(), Event()
        calls = []

        def delayed(*args, **kwargs):
            count = embed_pending(*args, **kwargs)
            calls.append(count)
            if len(calls) == 1:
                pending.set()
                release.wait(5)
            else:
                done.set()

        payload = {"subject": "Networks", "title": "TCP", "body": "The first protocol is reliable."}
        with patch("src.server.sources", return_value=self.subjects), patch("src.server.embed_pending", delayed):
            self.app.save_note(payload)
            self.assertTrue(pending.wait(5))
            try:
                self.app.save_note(payload | {"title": "UDP", "body": "A distinctive datagram."})
                self.assertTrue(self.find("distinctive", use_vectors=False)["hits"])
            finally:
                release.set()
            self.assertTrue(done.wait(5))
        self.assertEqual(calls, [3, 1])
        with connect(self.db) as db:
            self.assertEqual(summary(db)[0]["embedded"], 4)

    def test_tailscale_requests(self):
        ip = "192.0.2.42"
        host = b"Host: 192.0.2.42:8765\r\n"
        request = b"GET / HTTP/1.1\r\n" + host
        self.assertIn(b"200 OK", self.http(request + b"\r\n", ip)[0])
        self.assertIn(b"403", self.http(request + b"\r\n")[0])
        for extra in (b"Origin: http://elsewhere\r\n", b"Origin: http://127.0.0.1:8765\r\n",
                      b"Host: localhost:8765\r\n"):
            self.assertIn(b"403", self.http(request + extra + b"\r\n", ip)[0])
        data = b'{"question":"OSPF","mode":"search"}'
        headers, body = self.http(
            b"POST /api/query HTTP/1.1\r\n" + host + b"Origin: http://192.0.2.42:8765\r\n"
            b"Content-Type: application/json\r\nContent-Length: " + str(len(data)).encode() +
            b"\r\n\r\n" + data, ip)
        self.assertIn(b"200 OK", headers)
        hit = json.loads(body.splitlines()[0])["hits"][0]
        url = "/read/{}/{}/{}".format(hit["id"], *hit["highlight"])
        headers, body = self.http(b"GET " + url.encode() + b" HTTP/1.1\r\n" + host + b"\r\n", ip)
        self.assertIn(b"200 OK", headers)
        self.assertIn(b'<mark id="evidence">OSPF', body)

    def test_listener_address(self):
        with patch("src.server.ThreadingHTTPServer") as listener, patch.object(StudyApp, "refresh"), \
                patch("builtins.print"):
            serve(self.db, self.models, 8765)
            listener.assert_called_once_with(("127.0.0.1", 8765), Handler)
            serve(self.db, self.models, 8765, "192.0.2.42")
            listener.assert_called_with(("192.0.2.42", 8765), Handler)
            for invalid in ("0.0.0.0", "", "192.0.2.42:8765", "224.0.0.1"):
                with self.assertRaises(ValueError):
                    serve(self.db, self.models, 8765, invalid)
            listener.side_effect = OSError(errno.EADDRNOTAVAIL, "not local")
            with self.assertRaisesRegex(ValueError, "tailscale ip"):
                serve(self.db, self.models, 8765, "192.0.2.42")

    def test_http_protocol(self):
        host = b"Host: localhost:8765\r\n"
        for file in (b"/", b"/app.js", b"/style.css", b"/book.svg", b"/api/status", b"/reader.js", b"/reader.css"):
            headers, body = self.http(b"GET " + file + b" HTTP/1.1\r\n" + host + b"\r\n")
            self.assertIn(b"200 OK", headers)
            self.assertIn(b"Cache-Control: no-store", headers)
            self.assertTrue(body)
        for bad in (b"Host: remote\r\n", host + b"Origin: https://elsewhere\r\n"):
            headers, _ = self.http(b"GET /api/status HTTP/1.1\r\n" + bad + b"\r\n")
            self.assertIn(b"403", headers)
        headers, _ = self.http(b"GET /../main.py HTTP/1.1\r\n" + host + b"\r\n")
        self.assertIn(b"404", headers)
        data = b'{"question":"OSPF"}'
        headers, body = self.http(b"POST /api/query HTTP/1.1\r\n" + host +
                                  b"Content-Type: application/json\r\nContent-Length: " +
                                  str(len(data)).encode() + b"\r\n\r\n" + data)
        self.assertIn(b"application/x-ndjson", headers)
        self.assertIn(b"Cache-Control: no-store", headers)
        self.assertNotIn(str(self.notes).encode(), body)
        self.assertEqual([json.loads(line)["type"] for line in body.splitlines()],
                         ["sources", "evidence", "done"])

    def test_gzip_events_include_complete_answers_and_errors(self):
        self.transport.plan = '{"topics":[]}'
        for selection, expected in [('{"passages":[1]}', "done"), ('{"passages":[87]}', "error")]:
            self.transport.selection = selection
            data = b'{"question":"OSPF","thinking":true}'
            headers, body = self.http(
                b"POST /api/query HTTP/1.1\r\nHost: localhost:8765\r\nAccept-Encoding: gzip\r\n"
                b"Content-Type: application/json\r\nContent-Length: " + str(len(data)).encode() +
                b"\r\n\r\n" + data)
            self.assertIn(b"Content-Encoding: gzip", headers)
            content = gzip.decompress(body)
            events = [json.loads(row) for row in content.splitlines()]
            self.assertEqual(events[0]["planning"], "qwen3:4b")
            self.assertEqual(events[-1]["type"], expected)
            self.assertNotIn(b"private trace", content)
            self.assertNotIn(b'"path":', content)


if __name__ == "__main__":
    unittest.main()
