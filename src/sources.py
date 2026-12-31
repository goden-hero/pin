"""Turn ranked embedding hits into continuous ranges of the reader's text."""
from bisect import bisect_right
from collections import defaultdict
import re

from .database import connect
from .reader import StaleNote, indexed_offsets, read_lecture
from .retrieve import query_terms

HEADING = re.compile(r"^(#{1,6})[ \t]+(.+)$", re.M)


def _bounds(text, pages, headings, start, end, terms):
    """Follow a matching heading through its children, or read the surrounding page.

    Converted books can have long stretches without usable headings. Page breaks
    there are useful boundaries, except when a sentence continues on the next page.
    """
    first = bisect_right(pages, start) - 1
    last = bisect_right(pages, end - 1)
    left = pages[first]
    right = pages[last] if last < len(pages) else len(text)
    if len(pages) == 1:
        left = max((h.start() for h in headings if h.start() <= start), default=0)
        right = next((h.start() for h in headings if h.start() >= end), len(text))
    else:
        # A page can open in the middle of a paragraph. Follow the join,
        # without swallowing adjacent slides that just lack punctuation.
        def continuation(pos):
            return text[pos].islower() and text[pos - 3] not in ".!?|"

        while first and continuation(left):
            first -= 1
            left = pages[first]
        while last < len(pages) and continuation(right):
            last += 1
            right = pages[last] if last < len(pages) else len(text)

    # Only ancestors of the match or headings actually inside the hit can
    # expand it. An unrelated chapter elsewhere in the book cannot qualify.
    ancestors, inside = [], []
    for i, heading in enumerate(headings):
        if heading.start() >= end:
            break
        if heading.start() <= start:
            level = len(heading[1])
            while ancestors and len(ancestors[-1][1][1]) >= level:
                ancestors.pop()
            ancestors.append((i, heading))
        else:
            inside.append((i, heading))
    for i, heading in ancestors + inside:
        if not terms.intersection(query_terms(heading[2])):
            continue
        left = min(left, heading.start())
        stop = next((h.start() for h in headings[i+1:] if len(h[1]) <= len(heading[1])), len(text))
        right = max(right, stop)
    return left, right


def _merge(group, text, base, end):
    """Rebase every server-owned local offset, including guides and original highlights."""
    _, primary, _ = min(group, key=lambda row: row[0])
    key, start = base
    hit = dict(primary, id=key, text=text[start:end].rstrip())
    for field in ("guide", "related_sections", "reading", "highlight", "focus"):
        hit.pop(field, None)
    for _, item, pos in sorted(group, key=lambda row: row[0]):
        shift = pos - start
        if "highlight" in item:
            hit.setdefault("highlight", [v + shift for v in item["highlight"]])
        for field in ("guide", "reading"):
            for *labels, a, b in item.get(field, ()):
                hit.setdefault(field, []).append((*labels, a + shift, b + shift))
        for a, b, *labels in item.get("related_sections", ()):
            hit.setdefault("related_sections", []).append((a + shift, b + shift, *labels))
        if item.get("focus"):
            hit["focus"] = list(dict.fromkeys(hit.get("focus", []) + item["focus"]))
        for field in ("series", "continuation"):
            if item.get(field):
                hit[field] = True
    return hit


def expand_sources(path, hits, question):
    """Read each matched document afresh, merging intersecting section ranges.

    Use the first contributing chunk as the link origin. Never concatenate
    overlapping chunk bodies, guess spacing, or assume consecutive database IDs.
    """
    terms = set(query_terms(question))
    groups, results = defaultdict(list), []
    for rank, hit in enumerate(hits):
        if hit.get("anchor"):
            results.append((rank, hit))
        else:
            groups[hit["subject"], hit["path"]].append((rank, hit))
    with connect(path) as db:
        db.execute("BEGIN")
        for group in groups.values():
            key = group[0][1]["id"]
            lecture = read_lecture(path, key)
            text = lecture.text
            offsets = indexed_offsets(db, key, lecture.pages, text)
            keys, starts = list(offsets), list(offsets.values())
            pages = [p.start for p in lecture.pages if p.text]
            headings = list(HEADING.finditer(text))
            ranges = []
            for rank, hit in group:
                pos = offsets.get(hit["id"])
                if pos is None or not text.startswith(hit["text"], pos):
                    raise StaleNote("Note changed. Refresh the library and ask again.")
                left, right = _bounds(text, pages, headings, pos, pos + len(hit["text"]),
                                      terms | {word for name, *_ in hit.get("reading", ()) for word in query_terms(name)})
                first = bisect_right(starts, left) - 1
                ranges.append((first, right, rank, hit, pos))

            merged = []
            for first, right, rank, hit, pos in sorted(ranges):
                if not merged or starts[first] > merged[-1][1]:
                    merged.append([first, right, []])
                merged[-1][1] = max(right, merged[-1][1])
                merged[-1][2].append((rank, hit, pos))
            for first, end, items in merged:
                base = keys[first], starts[first]
                results.append((min(row[0] for row in items), _merge(items, text, base, end)))
    return [hit for _, hit in sorted(results)]
