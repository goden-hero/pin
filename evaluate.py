"""Check retrieval, evidence coverage and exact reader offsets on the local index."""
import argparse
from dataclasses import replace
from html import unescape
import json
from itertools import groupby
import re
from statistics import median

from src.anchor import resolve
from src.chunker import MAX_CHARS, chunk_sections
from src.context import estimate
from src.database import DB_PATH, connect, summary
from src.embeddings import Models
from src.explain import prepare as explanation_evidence
from src.generate import candidates, complete_list, evidence_stream, organized, selection_candidates
from src.glossary import glossary
from src.reader import read_lecture, render
from src.research import research
from src.retrieve import search, suggest

# Expected evidence must occur in a retrieved passage, not just its document title.
CASES = [
    ("How does TCP slow start work?", r"doubles for each round.trip time"),
    ("Compare TCP and UDP.", r"acknowledgment segments|TCP is reliable|UDP is connectionless"),
    ("What is the Shannon capacity of a noisy channel?", r"log\s*2.{0,20}SNR"),
    ("Which layer handles syntax and semantics?", r"presentation layer"),
    ("What is line coding?", r"digital data (?:to|into) digital signals"),
    ("How does DNS resolve a host name?", r"IP address"),
    ("What is the difference between guided and unguided media?", r"guided.{0,120}unguided"),
    ("What is the purpose of a loopback plug?", r"tests ports"),
    ("Why use Cat5e instead of Cat5?", r"crosstalk"),
    ("How does OSPF find the shortest path?", r"dijkstra|link.state"),
    ("How does a TCP connection get established?", r"three.way handshak"),
    ("What is SCTP used for?", r"multimedia|multistreaming|multihoming"),
]

# These checks run after evidence filtering and prompt budgeting but before generation.
MORE_CASES = [
    ("What is fragmentation?", r"called fragmentation|fragmentation divides"),
    ("What are the types of errors?", r"single.bit error"),
    ("How does a DHCP server assign IP addresses?", r"DHCP automatically provides"),
    ("How many sockets does a TCP server use?", r"two different sockets"),
    ("How does a client initiate communication with a server?", r"initializes the communication"),
    ("What does ARP do?", r"ARP is used to find the physical address"),
    ("What is O.S.P.F.?", r"OSPF is a link.state protocol"),
    ("Define a network topology", r"topology of a network is"),
]


def audit():
    """Exercise local retrieval and reader links without contacting Ollama."""
    if not DB_PATH.is_file():
        raise SystemExit("Run main.py index first.")
    documents = chunks = spans = 0
    cross_page = None
    with connect(DB_PATH) as db:
        rows = db.execute("SELECT id,doc,body AS text FROM chunks ORDER BY doc,id")
        for _, group in groupby(rows, key=lambda row: row["doc"]):
            indexed = list(group)
            key = indexed[0]["id"]
            doc = read_lecture(DB_PATH, key)
            documents += 1
            text = "\n\n".join(page.text for page in doc.pages if page.text)
            render(doc, key)
            if cross_page is None:
                pages = [p for p in doc.pages if p.text and p.number]
                if len(pages) >= 2 and len(text) > MAX_CHARS:
                    end = next((p.start + len(p.text) for p in pages[1:] if
                                p.start + len(p.text) - pages[0].start > MAX_CHARS), None)
                    if end:
                        cross_page = key, pages[0].start, end, text[pages[0].start:end]
            if text[doc.start:doc.end] != indexed[0]["text"]:
                raise SystemExit(f"Reader offset mismatch for chunk {key}")
            # Walk the source and its index together, checking every chunk in order.
            for row, chunk in zip(indexed, chunk_sections(doc.pages), strict=True):
                start = chunk.start
                if chunk.text != row["text"] or text[start:start + len(chunk.text)] != row["text"]:
                    raise SystemExit(f"Reader offset mismatch for chunk {row['id']}")
                chunks += 1
                for part in candidates([row]):
                    if text[start + part.start:start + part.end] != part.text:
                        raise SystemExit(f"Evidence offset mismatch for chunk {row['id']}")
                    spans += 1
    print(f"Checked {documents} notes · {chunks} chunks · {spans} candidate excerpts")

    if cross_page:
        key, start, end, expected = cross_page
        anchored = resolve(DB_PATH, f"{key}/{start}/{end}", ("", "", ""))
        linked = read_lecture(DB_PATH, anchored["id"], *anchored["anchor"])
        if (linked.text[linked.start:linked.end] != expected or
                anchored["text"][slice(*anchored["anchor"])] != expected):
            raise SystemExit("Cross-page selection offset mismatch")
        render(linked, anchored["id"])
        print(f"Checked a {end-start:,}-character cross-page reader selection")

    def check_link(hit, expected):
        key = hit["id"]
        html = render(read_lecture(DB_PATH, key, *hit["highlight"]), key)
        marked = unescape("".join(re.findall(r'<mark(?: id="evidence")?>(.*?)</mark>', html)))
        if not all(term in marked for term in expected):
            raise SystemExit(f"Reader link mismatch for {key} / {expected}")

    terms = glossary(DB_PATH)
    for entry in terms:
        check_link(entry, (entry["short"], entry["name"]))
    previews = 0
    for query in ("routi", "TCP slow sta", "O.S.I.", "data link lay", "three-way hand"):
        results = suggest(DB_PATH, query, subject="Computer Networks")
        if not results:
            raise SystemExit(f"No quick match for {query}")
        for hit in results:
            check_link(hit, (hit["match"],))
            previews += 1
    print(f"Checked {len(terms)} glossary links · {previews} quick matches")

    def prepare(question):
        result, = research(DB_PATH, None, question, subject="Computer Networks",
                           use_vectors=False, thinking=False)
        return result["hits"], selection_candidates(question, result["hits"])

    class PromptAudit:
        """Inspect the actual input windows offline, including batch-local IDs."""
        def __init__(self):
            self.calls = 0
            self.inputs = []

        def tags(self):
            return {}

        def chat_tag(self, tags, model):
            return "audit"

        def chat_json(self, *, messages, options, **kwargs):
            self.calls += 1
            if estimate(messages) + options["num_predict"] > options["num_ctx"]:
                raise SystemExit("Prompt exceeds context budget")
            body = json.loads(messages[-1]["content"])
            if "evidence" in body:
                rows = body["evidence"]
            else:
                rows = [r for note in body["notes"] for r in note["passages"]]
            if [row["id"] for row in rows] != list(range(1, len(rows) + 1)):
                raise SystemExit("Evidence IDs do not match their model window")
            for name, ids in body.get("variants_to_explain", {}).items():
                if not ids or any(not 1 <= n <= len(rows) or rows[n-1].get("section") != name for n in ids):
                    raise SystemExit("Variant references do not match the current source window")
            self.inputs.extend(row["text"] for row in rows)
            return {"sentences": [], "passages": []}

    missed, sizes, prose_missed, simple_missed = [], [], [], []
    windows = 0
    for question, pattern in CASES + MORE_CASES:
        sources_, choices = prepare(question)
        sizes.append(len(choices))
        for style, failures in (("quotes", missed), ("explain", prose_missed), ("simple", simple_missed)):
            audit_model = PromptAudit()
            list(evidence_stream(audit_model, question, sources_, style=style))
            windows += audit_model.calls
            if not any(re.search(pattern, text, re.I | re.S) for text in audit_model.inputs):
                failures.append(question)
    print(f"Checked {windows} model input windows · Median {median(sizes):g} candidate excerpts")
    print(f"Expected evidence for {len(sizes)-len(missed)}/{len(sizes)} quote selections")
    print(f"Expected evidence for {len(sizes)-len(prose_missed)}/{len(sizes)} explanations")
    print(f"Expected evidence for {len(sizes)-len(simple_missed)}/{len(sizes)} simple explanations")
    missed.extend(prose_missed)
    missed.extend(simple_missed)
    question = "What are the seven layers of the OSI model?"
    hits, choices = prepare(question)
    overview = next((part for part in choices if "physical (layer 1)" in part.text.lower()), None)
    selected = complete_list([overview], choices, question) if overview else []
    if len(selected) != 8:
        missed.append(question)
    if len(explanation_evidence(question, candidates(hits), "detailed", hits)) != 8:
        missed.append("OSI explanation")
    for part in selected:
        key = hits[part.source - 1]["id"]
        render(read_lecture(DB_PATH, key, part.start, part.end), key)
    print(f"OSI outline and definitions · {len(selected)} reader links")
    question = "What is Ethernet?"
    hits, choices = prepare(question)
    # A selector can latch onto addressing alone. The final answer should still
    # cover independently supported aspects, each with its own verifiable span.
    selected = organized([p for p in choices if p.section == "Addressing"], choices, hits, "detailed")
    expected = {"Frame format", "Physical media", "Shared access", "Switching and duplex",
                "Speeds and generations", "Addressing"}
    documents_used = set()
    for part in selected:
        hit = hits[part.source - 1]
        documents_used.add(hit["path"])
        render(read_lecture(DB_PATH, hit["id"], part.start, part.end), hit["id"])
    if len(documents_used) < 2 or expected.difference(p.section for p in selected):
        missed.append(question)
    print(f"Ethernet overview · {len(selected)} reader links from {len(documents_used)} documents")
    flow = explanation_evidence(question, candidates(hits), "detailed", hits)
    frame_text = " ".join(p.text.casefold() for p in flow)
    if (not all(term in frame_text for term in ("sending adapter", "destination mac", "receiving adapter"))
            or len({hits[p.source-1]["path"] for p in flow}) < 2):
        missed.append("Ethernet sender, switch and receiver")
    # Check every expanded offset against its note. Render endpoints of
    # each group, avoiding hundreds of redundant full-book HTML documents.
    for source, group in groupby(flow, key=lambda p: p.source):
        parts = list(group)
        key = hits[source - 1]["id"]
        doc = read_lecture(DB_PATH, key)
        text = doc.text
        for part in parts:
            if text[doc.start + part.start:doc.start + part.end] != part.text:
                raise SystemExit("Expanded passage offset mismatch")
        for part in {parts[0], parts[-1]}:
            render(replace(doc, start=doc.start + part.start, end=doc.start + part.end), key)
    print(f"Ethernet walkthrough · {len(flow)} linked excerpts")
    for word, value in (("minimum", "64 bytes"), ("maximum", "1518 bytes")):
        question = f"What is the {word} Ethernet frame length?"
        hits, _ = prepare(question)
        pack = explanation_evidence(question, candidates(hits), "detailed", hits)
        if not pack or value not in pack[0].text:
            missed.append(question)
    procedures = {
        "How does the TCP three way handshake work?": [
            r"Step 1 . SYN:", r"Step 2 . SYN-ACK:", r"Step 3 . ACK:"],
        "How does DNS resolve a host name?": [
            r"1\.\s*The user", r"2\.\s*The file transfer client", r"3\.\s*Each computer",
            r"4\.\s*The DNS server", r"5\.\s*The DNS server", r"6\.\s*The file transfer client"],
        "What happens when a switch receives a frame for an unknown destination?": [
            "destination MAC address is not present", "floods the frame through eligible ports",
            "unknown unicast flooding", "destination device replies"],
        "Why does Ethernet have a minimum frame size?": [
            "correct operation of CSMA/CD", "64 bytes", "detect a collision while it is transmitting"],
    }
    verified = 0
    for question, patterns in procedures.items():
        hits, _ = prepare(question)
        pack = explanation_evidence(question, candidates(hits), "detailed", hits)
        text = " ".join(" ".join(p.text.split()) for p in pack)
        if not re.search(".*?".join(patterns), text, re.I):
            missed.append(question + " (ordered evidence)")
            continue
        for part in pack:
            if any(re.search(pattern, part.text, re.I) for pattern in patterns):
                key = hits[part.source-1]["id"]
                render(read_lecture(DB_PATH, key, part.start, part.end), key)
                verified += 1
    print(f"Procedure and cause checks · {verified} reader links across {len(procedures)} questions")
    if missed:
        raise SystemExit("Missing expected evidence for " + " / ".join(missed))


def evaluate(models, hybrid):
    if not DB_PATH.is_file():
        raise SystemExit("Run main.py index first.")
    with connect(DB_PATH) as db:
        notes = next((s for s in summary(db) if s["subject"] == "Computer Networks"), None)
    if not notes or (hybrid and notes["embedded"] != notes["chunks"]):
        raise SystemExit("Finish indexing Computer Networks first.")
    times, success, first = [], 0, 0
    for question, evidence in CASES:
        result = search(DB_PATH, models, question, subject="Computer Networks", use_vectors=hybrid)
        if hybrid and result["warning"]:
            raise SystemExit(result["warning"])
        rank = next((n for n, hit in enumerate(result["hits"], 1)
                     if re.search(evidence, hit["text"], re.I | re.S)), None)
        times.append(result["ms"])
        success += rank is not None
        first += rank == 1
        print(f"{rank or '-'}  {question}")
    print(f"First result {first}/{len(times)} · Top four {success}/{len(times)} · "
          f"Median retrieval {median(times):g} ms")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--lexical", action="store_true", help="Measure keyword search alone")
    group.add_argument("--audit", action="store_true", help="Verify note offsets and evidence offline")
    args = cli.parse_args()
    if args.audit:
        audit()
    else:
        evaluate(Models(), not args.lexical)
