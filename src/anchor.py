"""Resolve a reader selection to an indexed source before asking a question."""
import json
import re

from .database import connect, filters
from .passages import Evidence, passage_ranges, table_header
from .reader import StaleNote, indexed_offsets, read_lecture
from .retrieve import HIT_FIELDS, query_terms

STALE = "This passage changed. Refresh the library and open it again."


def resolve(path, address, scope):
    """Accept only a chunk ID and absolute Unicode offsets, never client-supplied facts."""
    match = re.fullmatch(r"([0-9]{1,15})/([0-9]{1,10})/([0-9]{1,10})", address)
    if not match:
        raise ValueError("Choose a passage in the reader.")
    key, start, end = map(int, match.groups())
    if end <= start:
        raise ValueError("Choose a passage in the reader.")
    where, args = filters(*scope)
    with connect(path) as db:
        db.execute("BEGIN")
        doc = db.execute("""SELECT d.id FROM chunks c JOIN documents d ON d.id=c.doc
                            WHERE c.id=?""" + where, [key, *args]).fetchone()
        if not doc:
            raise ValueError("This passage has expired or is outside the current filters.")
        try:
            lecture = read_lecture(path, key)
            text = lecture.text
            offsets = indexed_offsets(db, key, lecture.pages, text)
        except StaleNote as exc:
            raise ValueError(STALE) from exc
        if end > len(text) or not any(c.isalnum() for c in text[start:end]):
            raise ValueError("Select text within the current lecture.")
        # Preserve the chunk-relative convention for previous reader URLs.
        # The end can be in a different chunk or on another page.
        first = max(k for k, pos in offsets.items() if pos <= start)
        last = max(k for k, pos in offsets.items() if pos < end)
        row = db.execute(f"""SELECT {HIT_FIELDS} FROM chunks c JOIN documents d ON d.id=c.doc
                             WHERE c.id=?""", (first,)).fetchone()
        length = db.execute("SELECT length(body) FROM chunks WHERE id=?", (last,)).fetchone()[0]
        origin = offsets[first]
        anchor = [start - origin, end - origin]
        return dict(row, text=text[origin:max(end, offsets[last] + length)],
                    images=json.loads(row["images"]), anchor=anchor, highlight=anchor)


def excerpt(hit, expand=True):
    """Give short selections their sentence context, with a precise reader link."""
    a, b = hit["anchor"]
    text = hit["text"]
    if expand:
        for start, end, _ in passage_ranges(text):
            if start <= a < b <= end:
                a, b = start, end
                break
    return Evidence(1, a, b, text[a:b], header=table_header(text, a, text[a:b]))


def anchored_query(question, hit):
    # Short technical terms are easy to lose in a generic “why is this needed?”.
    a, b = hit["anchor"]
    terms = query_terms(hit["text"][a:b] + " " + excerpt(hit).text)
    return (" ".join(terms[:12]) + " " + question).strip()[:1200]


def prioritize(hits, anchor, count):
    if not anchor:
        return hits
    return [anchor, *[hit for hit in hits if hit["id"] != anchor["id"]][:count-1]]
