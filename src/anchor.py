"""Resolve a reader selection to an indexed source before asking a question."""
import json
import re

from .chunker import MAX_CHARS, chunk_sections
from .database import connect, filters
from .passages import Evidence, passage_ranges, table_header
from .reader import StaleNote, read_lecture
from .retrieve import HIT_FIELDS, query_terms

STALE = "This passage changed. Refresh the library and open it again."


def resolve(path, address, scope):
    """Accept only a chunk ID and absolute Unicode offsets, never client-supplied facts."""
    match = re.fullmatch(r"([0-9]{1,15})/([0-9]{1,10})/([0-9]{1,10})", address)
    if not match:
        raise ValueError("Choose a passage in the reader.")
    key, start, end = map(int, match.groups())
    if not 0 < end - start <= MAX_CHARS:
        raise ValueError("Choose a shorter passage in the reader.")
    where, args = filters(*scope)
    with connect(path) as db:
        db.execute("BEGIN")
        doc = db.execute("""SELECT d.id FROM chunks c JOIN documents d ON d.id=c.doc
                            WHERE c.id=?""" + where, [key, *args]).fetchone()
        if not doc:
            raise ValueError("This passage has expired or is outside the current filters.")
        try:
            lecture = read_lecture(path, key)
        except StaleNote as exc:
            raise ValueError(STALE) from exc
        for ordinal, chunk in enumerate(chunk_sections(lecture.pages)):
            if chunk.start > start:
                break
            if end > chunk.start + len(chunk.text):
                continue
            row = db.execute(f"""SELECT {HIT_FIELDS} FROM chunks c JOIN documents d ON d.id=c.doc
                        WHERE c.doc=? ORDER BY c.id LIMIT 1 OFFSET ?""", (doc[0], ordinal)).fetchone()
            if not row or row["text"] != chunk.text:
                raise ValueError(STALE)
            a, b = start - chunk.start, end - chunk.start
            if not any(c.isalnum() for c in chunk.text[a:b]):
                break
            return dict(row, images=json.loads(row["images"]), anchor=[a, b], highlight=[a, b])
    raise ValueError("Select text within one indexed passage. Try a single sentence.")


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
