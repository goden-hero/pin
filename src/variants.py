"""Follow a lecture's list of named variants into their actual explanations."""
import re

from .coverage import BAD, FILLER, normalize_row, tokens
from .database import connect, filters
from .passages import Evidence, paragraphs, passage_ranges
from .retrieve import HIT_FIELDS, QUIZ, query_terms

# A short slide may list "Alpha XYZ Method" and "Beta XYZ Method". The
# corresponding chapters often say just "Alpha Method" or "Beta Method".
LABEL = re.compile(r"^(?:[-*•] )?([A-Z][\w-]*(?: (?:[A-Z][\w-]*|of|and)){0,3}) "
                   r"([A-Z]{2,8}) ([A-Z][a-z]+)(?: \(([A-Z]{2,8})\))?$", re.M)
CONDITION = re.compile(r"^(?:[a-z]\. )?(?:when|if|once|whenever|each time)\b", re.I)
SKIP = re.compile(r"https?://|[|_=<>?\[\]]|\b(?:exercise|quiz|homework|figure|applet)\b", re.I)


def outline(question, hits):
    words = set(query_terms(question))
    for hit in hits:
        groups = [[]]
        for label in LABEL.finditer(hit["text"]):
            if label[2].lower() not in words:
                continue
            group = groups[-1]
            if group and (label.group(2, 3) != group[-1].group(2, 3)
                          or hit["text"][group[-1].end():label.start()].strip()):
                groups.append([])
            groups[-1].append(label)
        for group in groups:
            if len({m[1] for m in group}) >= 2:
                return hit, group
    return None


def prose(hit):
    for a, b, text in passage_ranges(hit["text"]):
        if (len(text.split()) >= 7 and text.endswith((".", "!")) and not SKIP.search(text)
                and not BAD.search(text)):
            yield a, b, text


def introduction(hits, name):
    """Find the definition and a list introduction, including split PDF bullets."""
    word = re.compile(r"\b" + re.escape(name.lower()) + r"\b")
    refs = []
    for hit in hits:
        for a, b, text in prose(hit):
            if not word.search(text):
                continue
            if re.search(r"\b(?:known as|called|refers to|is a|are a)\b", text):
                refs.append((hit, a, b))
                break
        if refs:
            break
    for hit in hits:
        pieces = list(prose(hit))
        for i, (a, b, text) in enumerate(pieces):
            if not word.search(text) or not re.search(r":\s*[-*•] ", text):
                continue
            if i + 1 < len(pieces) and pieces[i + 1][0] == b + 1:
                b = pieces[i + 1][1]
            refs.append((hit, a, b))
            return refs
    return refs


def member(db, name, category, scope):
    """Prefer an explicit section or a self-contained explanation naming the variant."""
    where, args = filters(*scope)
    key = tokens(name)
    rows = db.execute(f"""SELECT {HIT_FIELDS} FROM terms JOIN chunks c ON c.id=terms.rowid
        JOIN documents d ON d.id=c.doc WHERE terms MATCH ? {where}
        ORDER BY bm25(terms),c.id LIMIT 60""", ['body:"' + key + '"', *args])
    heading = re.compile(r"^#{1,6} +" + re.escape(name) + r" +" + re.escape(category) + r" *$", re.I | re.M)
    openings, definitions, conditions = [], [], []
    for row in rows:
        if QUIZ.search(row["title"]):
            continue
        hit = normalize_row(row)
        if match := heading.search(hit["text"]):
            openings.append((tokens(hit["heading"]) == key + " " + category.lower(), hit, match.end()))
        pieces = list(prose(hit))
        for i, (a, b, text) in enumerate(pieces):
            if not re.search(r"\b" + re.escape(key) + r"\b", tokens(text)):
                continue
            if re.search(r"\b(?:versus|example|similarity|unlike|instead of|as in|we discuss)\b", text):
                continue
            score = (3 * (category.lower() in text) + 2 * bool(re.search(r"\b(?:is|uses|can|allows|by)\b", text))
                     + min(3, len(text) / 80) + 2 * bool(re.search(r"\b(?:allowed|by|enables|allows)\b", text))
                     - 3 * bool(re.search(r"\b(?:whereas|however)\b", text)))
            definitions.append((score, hit, a, b))
            for c, d, line in pieces[i + 1:]:
                if "\n\n" in hit["text"][b:c]:
                    break
                if CONDITION.match(line):
                    conditions.append((score + 2 * (c == b + 1), hit, a, d))
                    break
    if openings:
        # The heading can be the last line of an index chunk. The actual
        # paragraphs are resolved from the continuous source after retrieval.
        _, hit, end = max(openings, key=lambda r: r[0])
        return [(hit, heading.search(hit["text"]).start(), end)]
    result = []
    for pool in (definitions, conditions):
        if pool:
            _, hit, a, b = max(pool, key=lambda r: r[0])
            if result and result[0][0]["id"] == hit["id"]:
                if result[0][1] != a:
                    continue
                result.clear()
            result.append((hit, a, b))
    return result


def expand_variants(path, question, hits, scope, depth):
    if depth == "brief" or not (found := outline(question, hits)):
        return []
    listing, labels = found
    # A variant's short name may have an unrelated meaning in a different course.
    scope = (listing["subject"], *scope[1:])
    hits = [hit for hit in hits if hit["subject"] == listing["subject"]]
    acronym, category = labels[0].group(2, 3)
    names = list(dict.fromkeys(label[1] for label in labels))
    focused = [n for n in names if f" {tokens(n)} " in f" {tokens(question)} "]
    if not focused and set(query_terms(question)) - FILLER - {
            acronym.lower(), category.lower(), category.lower() + "s", "types", "variants", "operation", "mechanism"}:
        return []
    with connect(path) as db:
        db.execute("BEGIN")
        result = {}

        def add(title, items):
            for hit, a, b in items:
                item = result.setdefault(hit["id"], dict(hit, reading=[], highlight=[a, b]))
                item["reading"].append((title, a, b))

        if not focused:
            add(acronym, introduction(hits, acronym))
            add("Variants", [(listing, labels[0].start(), labels[-1].end())])
        for name in focused or names:
            add(name, member(db, name, category, scope))
    if len(result) < 2 or not any(label in names for hit in result.values() for label, *_ in hit["reading"]):
        return []
    return list(result.values())


def reading(hits, depth, *, overview_first=False):
    """Read whole named sections or the paragraphs explaining a matched term."""
    parts = []
    for source, hit in enumerate(hits, 1):
        body = hit["text"]
        blocks = list(paragraphs(body))
        for label, a, b in hit.get("reading", ()):
            if label == "Variants":
                parts.append(Evidence(source, a, b, body[a:b], section=label))
                continue
            if heading := re.match(r"^(#{1,6}) ", body[a:b]):
                # Include subsections, stopping at a sibling or parent heading.
                stop = re.search(r"(?m)^#{1," + str(len(heading[1])) + r"} ", body[b:])
                a, b = b, b + stop.start() if stop else len(body)
            else:
                # A definition near the end of an analogy should introduce
                # the topic. Keep the full explanation following it together.
                for pos, block in blocks:
                    if pos <= a < pos + len(block) and not label.isupper():
                        a = pos
                    if pos < b <= pos + len(block):
                        b = pos + len(block)
                        break
            for pos, block in paragraphs(body[a:b]):
                ranges = passage_ranges(block)
                if not ranges:
                    continue
                lo = a + pos + ranges[0][0]
                hi = a + pos + ranges[-1][1]
                parts.append(Evidence(source, lo, hi, body[lo:hi], section=label))
    # Merging ranges from one book can interleave definitions with
    # descriptions from a second source. Keep the material for each name together.
    grouped = {}
    for part in dict.fromkeys(parts):
        grouped.setdefault(part.section, []).append(part)
    if overview_first and "Variants" in grouped:
        # Give each named option a chance to appear before a long section's
        # secondary details. Keep each passage intact at its original offset.
        names = {label[1] for p in grouped["Variants"] for label in LABEL.finditer(p.text)}
        first, details = [], []
        for section, group in grouped.items():
            if section in names:
                first.append(group[0])
                details.extend(group[1:])
            else:
                first.extend(group)
        return first + details
    return [part for group in grouped.values() for part in group]
