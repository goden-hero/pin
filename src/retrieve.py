"""Filtered BM25 + exact cosine search with rank fusion and passage diversity."""
import json
import re
from time import perf_counter

import numpy as np

from .database import connect, filters
from .embeddings import ModelError
from .glossary import glossary_entries, related, undot
from .reader import StaleNote, indexed_offsets, read_lecture

HIT_FIELDS = """c.id, d.subject, d.title, d.unit, d.collection, d.original, d.path,
                c.heading, c.location, c.images, c.body AS text"""

STOP = set("""a an and are as at be between by can could did do does explain for from give
how i in into is it its list me my of on or our please tell that the their them these they this to
use using was what when where which who why will with would you your about compare vs versus
difference differences different differ describe work works notes lecture show define
consist consists mean means called examples example""".split())
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
QUESTION_WORDS = {"purpose", "instead", "used", "find", "handles", "handle", "detail", "details",
                  "role", "function", "functions", "explanation", "meaning"}
COMPARE = re.compile(r"\b(compare[ds]?|comparison|differences?|differ(?:s)?|differentiate|distinguish|"
                     r"contrast|vs|versus|map to)\b", re.I)
QUIZ = re.compile(r"\b(quiz|question bank)\b", re.I)
BOILERPLATE = re.compile(r"objective and outcome|course outcome|syllabus|recap of previous")
FOLLOW_UP = re.compile(r"\b(it|its|these|those|them|they|that|this|former|latter|above)\b|"
                       r"^(and |why\?|what about|how about|give (an |me )?example)", re.I)


def keywords(text):
    terms = [word.casefold() for word in TOKEN.findall(undot(text))
             if word.casefold() not in STOP or (word.isupper() and len(word) >= 2)]
    return list(dict.fromkeys(terms))[:24]


def query_terms(text):
    """Keep distinctive words for matching. Generic question words still count if used alone."""
    terms = keywords(re.sub(r"\bworking of\b", "", text, flags=re.I))
    return [term for term in terms if term not in QUESTION_WORDS] or terms


def relevant_previous(question, previous):
    if previous and previous != question[:300] and (FOLLOW_UP.search(question) or not keywords(question)):
        return previous[:300]
    return ""


def lexical(db, words, where, args):
    if not words:
        return {}
    match = " OR ".join(f'"{word}"' for word in words)
    joins = " JOIN chunks c ON terms.rowid=c.id JOIN documents d ON c.doc=d.id" if where else ""
    rows = db.execute("SELECT terms.rowid, bm25(terms,1.0,2.0,1.0) AS score FROM terms" +
                      joins + " WHERE terms MATCH ?" + where + " ORDER BY score LIMIT 60", [match, *args])
    return {r[0]: -r[1] for r in rows}


def phrase_hits(path, phrase, *, subject="", unit="", collection="", limit=5, prefix=False):
    """Use FTS to narrow candidates, then verify the actual spelling and offsets.

    The index stems words, so its hits alone cannot guarantee a literal match.
    """
    phrase = phrase.strip()
    if len(phrase) > 1200:
        raise ValueError("Choose a shorter phrase.")
    tokens = TOKEN.findall(phrase)
    if not tokens:
        return []
    secondary = None
    if prefix:
        # Porter stems "routing" to "rout" and "lay" to "lai". A short prefix
        # finds candidates even mid-word. Verify the entire input below.
        last = tokens[-1][:3].rstrip("ysYS") or tokens[-1][:1]
        terms = [f'"{word}"' for word in tokens[:-1]] + [f'"{last}"*']
        expression = 'body:(' + " AND ".join(terms) + ')'
        literal = r"[\W_]+".join(map(re.escape, tokens)) + r"[^\W_]*"
        if len(tokens) > 2:
            # "TCP slow sta" can match "slow start" in a passage about TCP.
            tail = r"[\W_]+".join(map(re.escape, tokens[-2:]))
            secondary = re.compile(r"(?<![^\W_])" + tail + r"[^\W_]*", re.I)
            required = {word.casefold() for word in tokens[:-2]}
    else:
        literal = r"\s+".join(map(re.escape, phrase.split()))
        expression = 'body:"' + " ".join(tokens) + '"'
    pattern = re.compile(r"(?<![^\W_])" + literal + r"(?![^\W_])", re.I)
    where, args = filters(subject, unit, collection)
    hits, more, fallback, seen, docs = [], [], [], set(), set()
    with connect(path) as db:
        rows = db.execute(f"""
            SELECT {HIT_FIELDS}, c.doc FROM terms JOIN chunks c ON terms.rowid=c.id
            JOIN documents d ON d.id=c.doc WHERE terms MATCH ? {where}
            ORDER BY rank""", [expression, *args])
        for row in rows:
            text = row["text"]
            match = pattern.search(text)
            partial = False
            if not match and secondary and len(fallback) < limit and required <= features(text)[0]:
                match = secondary.search(text)
                partial = True
            if not match or text in seen:
                continue
            seen.add(text)
            item = dict(row)
            doc = item.pop("doc")
            item["highlight"] = list(match.span())
            item["images"] = json.loads(item["images"])
            if partial:
                fallback.append(item)
            elif doc not in docs:
                hits.append(item)
                docs.add(doc)
                if len(hits) == limit:
                    break
            elif len(more) < limit:
                more.append(item)
        if not prefix and len(tokens) > 1 and len(hits) < limit:
            # FTS phrases cannot span rows. Intersect the endpoint terms by
            # document and verify the literal match on the reader's text.
            rows = db.execute(f"""
                SELECT c.doc, MIN(c.id) AS id FROM terms JOIN chunks c ON terms.rowid=c.id
                JOIN documents d ON d.id=c.doc WHERE terms MATCH ? {where}
                AND c.doc IN (SELECT c.doc FROM terms JOIN chunks c ON terms.rowid=c.id
                              WHERE terms MATCH ?) GROUP BY c.doc ORDER BY MIN(c.id)""",
                              [f'body:"{tokens[0]}"', *args, f'body:"{tokens[-1]}"'])
            for row in rows:
                if row["doc"] in docs:
                    continue
                try:
                    lecture = read_lecture(path, row["id"])
                    text = lecture.text
                    match = pattern.search(text)
                    if not match:
                        continue
                    offsets = indexed_offsets(db, row["id"], lecture.pages, text)
                except StaleNote:
                    continue
                key = max(k for k, pos in offsets.items() if pos <= match.start())
                origin = offsets[key]
                item = db.execute(f"""SELECT {HIT_FIELDS} FROM chunks c
                    JOIN documents d ON d.id=c.doc WHERE c.id=?""", (key,)).fetchone()
                hits.append(dict(item, images=json.loads(item["images"]), text=text[origin:match.end()],
                                 highlight=[match.start() - origin, match.end() - origin]))
                if len(hits) == limit:
                    break
    return (hits + more + fallback)[:limit]


def suggest(path, question, **scope):
    """Short, reader-ready previews for the search box. No inference or chat history."""
    if not 2 <= len(question.strip()) <= 120:
        return []
    fields = ("id", "title", "subject", "unit", "collection", "location", "highlight")
    previews = []
    for hit in phrase_hits(path, undot(question), prefix=True, limit=4, **scope):
        start, end = hit["highlight"]
        text = hit["text"]
        previews.append({**{k: hit[k] for k in fields},
                         "before": ("…" if start > 48 else "") + text[max(0, start-48):start],
                         "match": text[start:end],
                         "after": text[end:end+80] + ("…" if len(text) > end+80 else "")})
    return previews


def matrix(path, revision, subject, unit, collection):
    """Read aligned ids and float32 vectors from one consistent index revision."""
    where, args = filters(subject, unit, collection)
    ids, buffer = [], bytearray()
    width = None
    with connect(path) as db:
        db.execute("BEGIN")
        if db.execute("SELECT revision FROM state").fetchone()[0] != revision:
            raise ModelError("The index changed during search. Run the question again for semantic matches.")
        rows = db.execute("""
            SELECT c.id,v.value FROM chunks c JOIN documents d ON c.doc=d.id
            JOIN vectors v ON v.key=c.key WHERE 1""" + where, args)
        for key, blob in rows:
            if width is None:
                width = len(blob)
            if not width or width % 4 or len(blob) != width:
                raise ModelError("Inconsistent vector dimensions. Check the local embedding index.")
            ids.append(key)
            buffer.extend(blob)
    if not ids:
        return [], None
    vectors = np.frombuffer(buffer, dtype=np.float32).reshape(len(ids), -1)
    vectors.flags.writeable = False
    return ids, vectors


def dense(path, revision, scope, models, identity, question):
    ids, vectors = matrix(path, revision, *scope)
    if vectors is None:
        return None
    if models.embedding_id(models.tags()) != identity:
        raise ModelError("Embedding model changed. Refresh the index to resume semantic search.")
    query = models.query(question)
    if len(query) != vectors.shape[1]:
        raise ModelError("Embedding dimensions changed. Rebuild the index.")
    sims = np.einsum("ij,j->i", vectors, query)
    # Sort only the best candidates when the library grows beyond a few lectures.
    if len(sims) > 60:
        cutoff = max(.56, np.partition(sims, -60)[-60])
        top = np.flatnonzero(sims >= cutoff)
        top = top[np.argsort(-sims[top], kind="stable")[:60]]
    else:
        top = np.argsort(-sims, kind="stable")
    return {ids[i]: float(sims[i]) for i in top if sims[i] >= .56}


def shingles(text):
    words = TOKEN.findall(text.casefold())
    return frozenset(zip(words, words[1:], words[2:])) or frozenset(words)


def features(text):
    """Normalize the passage for token and phrase matching."""
    folded = text.casefold()
    tokens = TOKEN.findall(folded)
    return frozenset(tokens), " " + " ".join(tokens) + " ", bool(BOILERPLATE.search(folded))


def comparison_score(text, terms):
    """Reward separate columns or contrasting clauses, not a list inside one cell."""
    for line in text.splitlines():
        if line.count("|") >= 3:
            cells = line.strip("|").split("|")
            bonus = .75 + .25 * (text.count("\n|") >= 4 and text.index("|") < 100)
        elif ";" in line or "whereas" in line.lower():
            cells = re.split(r";|\bwhereas\b", line, flags=re.I)
            bonus = .65
        else:
            continue
        matches = [terms & features(cell)[0] for cell in cells]
        if sum(bool(group) for group in matches) >= 2 and len(set().union(*matches)) >= 2:
            return bonus
    return 0


def defining_sentence(query):
    """Recognize direct definitions in normal or reversed word order."""
    words = query_terms(query)
    if not 1 <= len(words) <= 5 or COMPARE.search(query):
        return None
    if not re.match(r"^(?:please |can you )?(?:define|explain|describe|what (?:is|are)|"
                    r"(?:the )?(?:meaning|definition) of)\b", query, re.I):
        return None
    if re.search(r"\b(?:used|needed|responsible) for\b|\bpurpose of\b", query, re.I):
        return None
    names = [r"[\W_]+".join(words)]
    if len(words) == 2:
        # e.g. "network topology" and "topology of a network".
        names.append(rf"{words[1]} of (?:(?:a|an|the) )?{words[0]}")
    return re.compile(r"(?:^|[.!?]\s+|\n)[ \t#>*•-]*(?:(?:the(?: term)?|an?) )?(?:"
                      + "|".join(names) + r")(?: \([^)\n]{2,60}\))? (?:is|are|refers to|means|"
                      r"describes|specifies|defines|consists of|balances)\b",
                      re.I)


def rank(db, words, sparse, semantic, limit, *, dense_checked=False, diverse=False, query=""):
    scores = {}
    for order in (sparse, semantic):
        for pos, key in enumerate(order):
            scores[key] = scores.get(key, 0) + 30 / (30 + pos)
    if not words or not scores or (not sparse and max(semantic.values()) < .64):
        return []
    # Keep the strength of rare term matches that rank fusion alone would discard.
    if sparse:
        peak = max(sparse.values())
        if peak > 0:
            for key, match in sparse.items():
                scores[key] += .4 * match / peak
    rows = db.execute(f"""
        SELECT {HIT_FIELDS}
        FROM chunks c JOIN documents d ON c.doc=d.id
        WHERE c.id IN (""" + ",".join("?" * len(scores)) + ")", list(scores))
    candidates = []
    best_coverage = 0
    alternatives = "|".join(map(re.escape, words))
    definition = re.compile(rf" (?:{alternatives}) (?:is|are|refers to|consists of|means|uses) ")
    pairs = [f" {a} {b} " for a, b in zip(words, words[1:])]
    linked = [f" {a} of {b} " for a, b in zip(words, words[1:])]
    phrase = " " + " ".join(words) + " "
    explicit = (" definition" + phrase, " called" + phrase, phrase + "is a ", phrase + "is an ")
    comparing = COMPARE.search(query) and len(words) >= 2
    terms = set(words)
    want_quiz = QUIZ.search(query)
    direct = defining_sentence(query)
    for row in rows:
        item = dict(row)
        text = item["text"]
        tokens, normalized, boilerplate = features(text)
        coverage = sum(w in tokens or w.removesuffix("s") in tokens or w + "s" in tokens
                       for w in words) / max(1, len(words))
        best_coverage = max(best_coverage, coverage)
        # A title alone often describes a whole slide deck. Reward actual evidence.
        score = scores[item["id"]] + .85 * coverage
        # Several URLs on a reading-list slide can outscore a textbook
        # definition simply because each slug repeats the search phrase.
        if "://" in text and not want_quiz:
            prose = re.sub(r"(?m)^.*https?://.*$", "", text)
            if not terms.intersection(features(prose)[0]):
                score *= .2
        if any(marker in normalized for marker in explicit):
            score += .34
        if pairs:
            if any(link in normalized for link in linked):
                score += .35
            # Reward multi-word concepts, including hyphenated names and section headings.
            if phrase in normalized:
                score += .35
                if any(phrase + verb in normalized for verb in ("is ", "are ", "refers to ")):
                    score += .52
            if any(pair in normalized for pair in pairs):
                score += .18
                if text.startswith("#") and any(pair in features(text.partition("\n")[0])[1] for pair in pairs):
                    score += .36
                elif any(pair in normalized[:100] for pair in pairs):
                    score += .14
            if any(b.isdigit() and pair in normalized for b, pair in zip(words[1:], pairs)):
                score += .55
        if comparing:
            comparison = comparison_score(text, terms)
            if comparison:
                score += comparison
            elif any(f" {a} and {b} " in normalized for a, b in zip(words, words[1:])):
                score += .35
        if definition.search(normalized):
            score += .16
        if direct and direct.search(text):
            score += 1.45
        elif len(text) < 120:
            score *= .7
        if item["location"]:
            score += .045
        if boilerplate:
            score *= .7
        if not want_quiz and (QUIZ.search(item["title"].replace("_", " ")) or "QUESTION:" in text):
            score *= .58
        if "assignment" in item["title"].casefold() and "?" in text:
            score *= .8
        candidates.append((score, item))
    # Avoid sending a weak, isolated word match to the chat model for unrelated questions.
    if dense_checked and best_coverage <= .5 and max(semantic.values(), default=0) < .60:
        return []
    results, seen, counts = [], [], {}
    cutoff = max((score for score, _ in candidates), default=0) * .42
    candidates = [(score, item) for score, item in candidates if score >= cutoff]

    def priority(pair):
        # Discount repeated lectures without suppressing other pages of the best one.
        score, item = pair
        return score / (1 + .22 * counts.get(item["title"], 0)) if diverse else score

    while candidates and len(results) < limit:
        best = max(range(len(candidates)), key=lambda i: priority(candidates[i]))
        _, item = candidates.pop(best)
        grams = shingles(item["text"])
        if any(len(grams & other) > .63 * min(len(grams), len(other)) for other in seen):
            continue
        seen.append(grams)
        item["images"] = json.loads(item["images"])
        results.append(item)
        counts[item["title"]] = counts.get(item["title"], 0) + 1
    return results


def search(path, models, question, *, subject="", unit="", collection="", previous="",
           limit=4, use_vectors=True, diverse=False, exact=False):
    started = perf_counter()
    question = question.strip()
    if not question or len(question) > 1200:
        raise ValueError("Ask a question between 1 and 1,200 characters.")
    if not 1 <= limit <= (18 if diverse else 12):
        raise ValueError("Choose between 1 and 12 sources.")
    quoted = re.fullmatch(r'"([^"]+)"|“([^”]+)”', question)
    if not diverse and (exact or quoted):
        phrase = (quoted[1] or quoted[2]) if quoted else question
        hits = phrase_hits(path, phrase, subject=subject, unit=unit, collection=collection, limit=limit)
        return dict(hits=hits, mode="Exact phrase", warning="",
                    ms=round((perf_counter() - started) * 1000))
    previous = relevant_previous(question, previous)
    query = previous + " " + question if previous else question
    words = query_terms(query)
    scope = subject, unit, collection
    warning = ""
    semantic = None
    mode = "Keyword"
    with connect(path) as db:
        db.execute("BEGIN")
        revision, identity = db.execute("SELECT revision,model FROM state").fetchone()
        links, topics = related(glossary_entries(db, *scope), query, words)
        sparse = lexical(db, words, *filters(*scope))
        if use_vectors and identity:
            try:
                semantic = dense(path, revision, scope, models, identity, query)
                if semantic:
                    mode = "Hybrid" if sparse else "Semantic"
            except ModelError as exc:
                warning = str(exc)
        hits = rank(db, words, sparse, semantic or {}, limit, dense_checked=semantic is not None, query=query,
                    diverse=diverse)
    return dict(hits=hits, mode=mode, warning=warning, glossary=links, aliases=topics,
                ms=round((perf_counter() - started) * 1000))
