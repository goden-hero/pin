"""Recover procedures in the notes without changing the cited text or offsets."""
from collections import defaultdict
import json
import re

from .database import connect, filters
from .retrieve import COMPARE, HIT_FIELDS, QUIZ, query_terms

STEP = re.compile(r"^(?:[-*•]\s*)?(?:step\s+([1-9]\d*)\b|([1-9]\d*)[.)](?!\d))", re.I)
HEADING = re.compile(r"^#{1,6}\s+(.+)", re.M)
PROCESS = re.compile(r"\b(?:how|steps?|stages?|process|procedure|handshake|handshaking|"
                     r"sequence|walk me through|what happens|explain)\b", re.I)
LEAD = re.compile(r"\b(?:steps?|stages?|phases?|processes|messages?|as follows|procedure)\b", re.I)
GENERIC = {"happens", "process", "step", "steps", "stage", "stages", "procedure", "works", "sequence"}


def procedural(question):
    return bool(PROCESS.search(question) and not COMPARE.search(question))


def continuations(path, question, hits, depth, scope):
    """Follow an explicit lead-in into the next chunks of the very same lecture."""
    if not procedural(question):
        return hits
    additions = {}
    words = [w for w in query_terms(question) if w not in GENERIC]
    with connect(path) as db:
        # A buried heading and its steps can lose to articles that repeat the
        # question. Search for the whole phrase in the body as a separate pass.
        if 1 <= len(words) <= 7:
            where, args = filters(*scope)
            phrase = 'body:"' + " ".join(words) + '"'
            rows = db.execute(f"""SELECT {HIT_FIELDS} FROM terms JOIN chunks c ON c.id=terms.rowid
                 JOIN documents d ON d.id=c.doc WHERE terms MATCH ? {where}
                 ORDER BY bm25(terms), c.id LIMIT 40""", [phrase, *args])
            for row in rows:
                if (not QUIZ.search(row["title"]) and
                        sum(bool(STEP.match(line)) for line in row["text"].splitlines()) >= 3):
                    additions[row["id"]] = dict(row, images=json.loads(row["images"]))
                    break
        # A named sequence can run across several book pages. Look for
        # explicit list introductions mentioning the requested abbreviation.
        introductions = []
        for name in dict.fromkeys(re.findall(r"\b[A-Z]{2,8}\b", question)):
            where, args = filters(*scope)
            rows = db.execute(f"""SELECT {HIT_FIELDS} FROM terms JOIN chunks c ON c.id=terms.rowid
                JOIN documents d ON d.id=c.doc WHERE terms MATCH ? {where}
                ORDER BY bm25(terms), c.id LIMIT 8""", [f'body:"{name}" AND body:steps', *args])
            for row in rows:
                if re.search(r"\bsteps\b[^:]{0,25}:\s*[*•-] \w", row["text"], re.I):
                    introductions.append(dict(row, images=json.loads(row["images"])))
                    break
            if introductions:
                break
        for hit in [*introductions, *hits]:
            if hit.get("guide") or QUIZ.search(hit["title"]):
                continue
            body = hit["text"]
            lead = LEAD.search(body)
            bullets = re.search(r"\bsteps\b[^:]*:\s*[*•-] \w", body, re.I)
            if not lead:
                continue
            if bullets:
                additions[hit["id"]] = dict(hit, series=True)
            # The section reader handles ordinary chunk boundaries. Follow
            # numbered steps on the next pages even without a shared heading.
            rows = db.execute(f"""SELECT {HIT_FIELDS} FROM chunks c JOIN documents d ON d.id=c.doc
                WHERE c.doc=(SELECT doc FROM chunks WHERE id=?) AND c.id>? ORDER BY c.id""",
                              (hit["id"], hit["id"]))
            for row in rows:
                lines = row["text"].splitlines()
                if not any(STEP.match(line) or (bullets and re.match(r"[*•-] \w", line)) for line in lines):
                    break
                additions[row["id"]] = dict(row, images=json.loads(row["images"]),
                                             continuation=True, series=bool(bullets))
    if not additions:
        return hits
    combined = {}
    for hit in [*hits[:4], *additions.values(), *hits]:
        # Keep any existing guide spans, even when a later chunk ranked first.
        if hit.get("guide") or hit["id"] not in combined:
            combined[hit["id"]] = hit
    return list(combined.values())


def local_heading(hit, pos):
    heading, start = hit.get("heading", ""), 0
    for match in HEADING.finditer(hit["text"], 0, pos):
        heading, start = match[1], match.end()
    return heading, start


def ordered_steps(question, choices, hits):
    """Use a complete, relevant numbered sequence as the core of an explanation.

    Some converted slides store step 3 before step 2. Order the references by
    the printed numbers and leave each reference anchored at its real position.
    """
    if not hits or not procedural(question):
        return []
    if re.search(r"\b(?:when|if|why|unless|except|without)\b", question, re.I):
        return []

    def roots(value):
        return {re.sub(r"(?:ing|es?|ment)$", "", word) if len(word) >= 6 else word
                for word in query_terms(value) if word not in GENERIC}

    terms = roots(question)
    if not terms:
        return []
    groups = defaultdict(list)
    for part in choices:
        match = STEP.match(part.text)
        if not match or "?" in part.text or part.header:
            continue
        if not match[1] and (not part.text.endswith((".", "!", ";")) or
                             re.search(r"\b(?:or|and|following)\s*[.;]?$", part.text, re.I)):
            continue
        hit = hits[part.source - 1]
        if QUIZ.search(hit["title"]) or len(part.text.split()) < 4:
            continue
        heading, start = local_heading(hit, part.start)
        doc = hit.get("path") or hit["id"]
        # Duplicate numbers within this group make the sequence ambiguous.
        groups[doc, heading.casefold()].append((int(match[1] or match[2]), part, start))
    best, result = 0, []
    for (_, heading), items in groups.items():
        numbers = sorted(n for n, _, _ in items)
        if len(items) < 3 or numbers != list(range(1, len(items) + 1)):
            continue
        items.sort(key=lambda item: item[0])
        _, first, start = items[0]
        hit = hits[first.source - 1]
        intro = [p for p in choices if p.source == first.source and start <= p.start < first.start
                 and LEAD.search(p.text) and not p.text.endswith("?")]
        steps = [p for _, p, _ in items]
        context = heading + " " + " ".join(p.text for p in intro[-1:])
        if intro:
            context += " " + hit["text"][start:intro[-1].start]
        heading_words = roots(context)
        body_words = roots(" ".join(p.text for p in steps))
        matched = terms & (heading_words | body_words)
        if len(matched) < .6 * len(terms) or not (terms & heading_words or len(terms & body_words) >= 2):
            continue
        if any(hits[p.source - 1]["id"] != hit["id"] for p in steps) and not heading:
            continue
        score = 3 * len(terms & heading_words) + len(matched) + 2 / first.source
        if score > best:
            best, result = score, intro[-1:] + steps
    return result
