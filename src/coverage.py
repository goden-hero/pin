"""Build a study outline by looking up sections, then complete statements within them."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import re

from .database import connect, filters
from .depth import DEPTHS
from .passages import passage_ranges
from .retrieve import COMPARE, HIT_FIELDS, QUIZ, TOKEN, features, query_terms, shingles

# Search vocabulary only. Neither headings nor planner suggestions are proof.
# Each entry needs an independently matched passage within the user's scope.
OUTLINES = {
    "ethernet": (
        ("Overview", "ethernet is|ethernet was|ethernet has", "local area|lan|technology|wired"),
        ("Standards and development", "ieee 802 3|802 3 standard|original ethernet|generations of ethernet|four generations", "standard|standardized|ieee|created|defined|evolved|working group"),
        ("Frame format", "frame format|frame contains|frame consists|frame structure|fields of the frame", "fields|preamble|data field|destination|crc"),
        ("Physical media", "twisted pair|copper wire|coaxial|optical fiber|fiber optic|cabling", "connect|cable|wire|distance|transmission|physical media|copper|fiber"),
        ("Shared access", "csma cd|collision detection", "shared|access|protocol|collision|channel"),
        ("Switching and duplex", "full duplex|switched ethernet|ethernet switch", "simultaneously|same time|collision|forward|dedicated|send|switch|switches|receive"),
        ("Speeds and generations", "mbps|gbps|gigabit ethernet|fast ethernet|megabit|10g", "standardized|faster|data rate|speed|bandwidth|evolved|standard|respectively"),
        ("Addressing", "ethernet address|mac address|physical address", "bytes|bits|unique|addressing"),
        ("Encoding", "manchester|encoding scheme|line coding", "signal|encoding|transmit|transition"),
        ("Error detection", "cyclic redundancy|crc|frame check sequence", "error|errors|detect|verify|discards"),
        ("Frame size", "minimum frame|maximum frame|frame length|frame size|minimum length", "bytes|bits|octets"),
    ),
    "physical layer": (
        ("Overview", "physical layer is|physical layer deals|physical layer provides|physical layer coordinates", "bits|transmission|signals|medium|responsible"),
        ("Signals", "signals|signal|encoding", "representation|transmit|bits|digital|analog"),
        ("Transmission media", "media|medium|cable", "physical|electrical|optical|wireless|interface"),
        ("Data rate", "data rate|bit rate|transmission rate", "bits|second|defined|transmission"),
        ("Synchronization", "synchronization|synchronized", "bits|sender|receiver|clock"),
        ("Topology", "topology", "devices|link|network|connected"),
        ("Transmission modes", "simplex|duplex", "direction|communication|data|transmission"),
    ),
    "data link layer": (
        ("Overview", "data link layer is|data link layer provides|data link layer transforms", "node|link|hop|communication|delivery|transmission"),
        ("Framing", "framing|frames", "divide|divides|packet|bits|units"),
        ("Addressing", "physical addressing|mac address|address", "source|destination|physical|header"),
        ("Flow control", "flow control", "rate|receiver|sender|data"),
        ("Error control", "error control|error detection", "lost|damaged|retransmit|errors|detect"),
        ("Access control", "access control|medium access", "shared|link|devices|channel"),
    ),
    "line coding": (
        ("Overview", "line coding is|line coding converts", "digital|signals|data"),
        ("Signal elements", "signal element|data element", "bits|ratio|signal|data"),
        ("Unipolar", "unipolar", "voltage|positive|zero|signal"),
        ("Polar NRZ", "nrz l|nrz i|polar nrz", "bit|level|transition|signal"),
        ("Manchester", "manchester", "transition|middle|clock|bit"),
        ("Bipolar", "bipolar|ami|pseudoternary", "voltage|alternating|zero|negative|positive"),
    ),
    "ospf": (
        ("Overview", "ospf is|open shortest path first", "link state|routing protocol|autonomous system"),
        ("Routing updates", "broadcasts|flooding|advertisement", "router|routers|link|information"),
        ("Path calculation", "dijkstra|shortest path algorithm|shortest path tree", "computes|router|cost|link"),
        ("Areas", "area|areas|backbone", "routers|boundary|network|networks|hierarchy|divided"),
        ("Link costs", "link cost|metric|costs|cost", "bandwidth|shortest path|links|weight|compute"),
    ),
    "tcp": (
        ("Overview", "tcp is|transmission control protocol", "reliable|transport|connection oriented"),
        ("Connection setup", "three way handshake|connection establishment|syn segment", "client|server|connection"),
        ("Segments", "tcp header|tcp segment|segment format", "header|field|bytes|port"),
        ("Reliable delivery", "retransmission|retransmits|sequence number", "acknowledgment|ack|lost|timer"),
        ("Flow control", "receive window|flow control|rwnd", "sender|receiver|buffer"),
        ("Congestion control", "congestion window|congestion control|slow start", "rate|network|sender|window"),
        ("Closing a connection", "connection termination|fin segment|close the connection", "fin|close|terminate"),
    ),
    "dns": (
        ("Overview", "dns is|domain name system|dns translates", "ip address|directory|domain names"),
        ("Name resolution", "resolver|name resolution|resolves|dns query", "host|address|server"),
        ("Hierarchy", "root server|root dns|hierarchy|top level domain", "server|domain|tree"),
        ("Authoritative servers", "authoritative", "server|record|name"),
        ("Caching", "cache|caching|cached", "record|time|entry|query"),
        ("Records", "resource record|resource records", "type|value|field|rrs|stores|store"),
        ("Queries", "iterative|recursive", "query|server|request"),
    ),
    "udp": (
        ("Overview", "udp is|user datagram protocol|udp provides|udp protocol", "connectionless|transport|service"),
        ("Delivery", "unreliable|reliable|best effort|guarantee", "delivery|data|application|connectionless"),
        ("Datagrams", "udp header|udp segment|user datagram", "port|bytes|header|length|fields"),
        ("Error detection", "checksum", "error|segment|detect|bits"),
        ("Applications", "dns|multimedia|streaming|real time", "application|uses|time|delay|voice|audio"),
    ),
}

# Restrict a multi-part request to the requested aspects, in the student's order.
ASPECTS = {
    "Standards and development": r"standards?|history|802\.3",
    "Frame format": r"frames?(?! (?:size|length))|format|fields?",
    "Physical media": r"media|cables?|cabling|physical layer",
    "Shared access": r"shared access|csma|collisions?",
    "Switching and duplex": r"switch(?:es|ing)?|duplex",
    "Speeds and generations": r"speeds?|generations?|data rates?",
    "Addressing": r"addresses|addressing|mac address",
    "Encoding": r"encoding|manchester",
    "Error detection": r"crc|error detection",
    "Frame size": r"frame size|frame length",
}

FILLER = set("overview everything detailed complete comprehensive deeply deep dive introduction introduce "
             "learn understand basics concept full depth discuss summarize summary know teach regarding "
             "thoroughly elaborate all cover detail start finish extensively".split())
FOCUSED = re.compile(r"\b(?:why|when|where|which|how many|calculate|derive|solve|troubleshoot)\b", re.I)
BAD = re.compile(r"^(?:fig(?:ure)?\b|table \d|see\b|example \d|exercise\b|question\b|suppose\b|"
                 r"in this (?:chapter|section)|the following|as (?:mentioned|discussed)|"
                 r"this (?:figure|table)|find the|what\b|why\b|explain\b|describe\b|https?:|<|"
                 r"as with\b|unlike\b|wireshark lab|in this analysis|in order to focus|«)", re.I)
VERB = re.compile(r"\b(?:is|are|was|were|has|have|had|be|can|must|does|will|may|"
                  r"[a-z]+(?:es|ed|ts|ds|ns|rs|ms|ks|ws|ls))\b", re.I)


def overview_key(question):
    """Only widen a topic overview. A question about one field keeps its focus."""
    # "What is X? Walk me through an example." is still an overview.
    first, _, follow = question.partition("?")
    if re.match(r"\s*(?:explain (?:it|this)|walk me through|give (?:me )?an example)\b", follow, re.I):
        question = first
    if COMPARE.search(question) or FOCUSED.search(question):
        return ""
    question = re.sub(r"\bwhat['’]s\b", "what is", question, flags=re.I)
    question = re.sub(r"\b(?:in computer networks|from scratch)\b", "", question, flags=re.I)
    words = [w for w in query_terms(question) if w not in FILLER]
    if not 1 <= len(words) <= 4 or any(w.isdigit() for w in words):
        return ""
    key = " ".join(words)
    if key in {"ethernet protocol", "ethernet technology", "ethernet lan"}:
        return "ethernet"
    if key not in OUTLINES and not re.match(r"^(?:what (?:is|are)|explain|describe|give|overview|tell|teach|discuss)\b", question, re.I) and len(question.split()) > 4:
        return ""
    return key


def requested_aspects(question):
    if (not re.search(r"\bethernet\b", question, re.I) or COMPARE.search(question)
            or FOCUSED.search(question) or not re.search(r",|\band\b", question, re.I)):
        return []
    # A size question needs quantities, not the history of a 'standard'.
    if re.search(r"\b(?:how (?:large|big|much|long)|size|length|minimum|maximum)\b", question, re.I):
        return []
    selected = []
    for item in OUTLINES["ethernet"][1:]:
        if match := re.search(r"\b(?:" + ASPECTS[item[0]] + r")\b", question, re.I):
            selected.append((match.start(), item))
    return [item for _, item in sorted(selected)] if len(selected) >= 2 else []


def tokens(text):
    return " ".join(TOKEN.findall(text.casefold()))


def contains(text, phrase):
    return f" {phrase} " in text


def normalize_row(row):
    hit = dict(row)
    hit["images"] = json.loads(hit["images"])
    return hit


def section_pool(db, key, hits, scope):
    """Rank documents and sections independently of the initial top passages.

    The score caps repeated mentions, so a whole book cannot crowd out a lecture.
    Adjacent paragraphs may explain a heading without repeating the topic.
    """
    where, args = filters(*scope)
    rows = db.execute(f"""SELECT {HIT_FIELDS}, c.doc FROM terms
        JOIN chunks c ON terms.rowid=c.id JOIN documents d ON c.doc=d.id
        WHERE terms MATCH ? {where} ORDER BY bm25(terms,2,3,1), c.id LIMIT 320""",
                      ['"' + key + '"', *args])
    sections = defaultdict(list)
    docs = Counter()
    initial = {h["id"] for h in hits}
    for row in rows:
        if QUIZ.search(row["title"].replace("_", " ")) or features(row["text"])[2]:
            continue
        title = contains(features(row["title"])[1], key)
        heading = contains(features(row["heading"])[1], key)
        body = contains(features(row["text"])[1], key)
        if not (title or heading or body):
            continue
        score = 2 * title + 2 * heading + 2 * body + 2 * (row["id"] in initial)
        docs[row["doc"]] += 1
        section = row["doc"], row["heading"] or row["location"] or row["id"]
        sections[section].append((score, row))

    ranked = []
    for (doc, _), group in sections.items():
        group.sort(key=lambda item: -item[0])
        bonus = .35 * min(4, docs[doc]) + .3 * min(3, len(group))
        for index, (score, row) in enumerate(group[:6]):
            ranked.append((score + bonus - index * .65, row))
    picked, counts = {}, Counter()
    for _, row in sorted(ranked, key=lambda x: -x[0]):
        if counts[row["doc"]] >= 16:
            continue
        counts[row["doc"]] += 1
        picked[row["id"]] = normalize_row(row)
        if len(picked) == 48:
            break
    neighbors = {(hit["id"] + delta, hit["doc"]) for hit in picked.values()
                 for delta in (-1, 1) if hit["id"] + delta not in picked}
    if neighbors:
        ids = [n for n, _ in neighbors]
        for row in db.execute(f"""SELECT {HIT_FIELDS},c.doc FROM chunks c JOIN documents d ON d.id=c.doc
                         WHERE c.id IN ({','.join('?' * len(ids))}) {where}""", [*ids, *args]):
            if (row["id"], row["doc"]) in neighbors:
                picked[row["id"]] = normalize_row(row)
    return picked


def discovered(key, pool, topics):
    """Use the actual heading hierarchy when there is no subject-specific outline."""
    seen = set()
    yield ("Overview", f"{key} is|{key} are|{key} provides|{key} uses|{key} refers to", key)
    headings = list(topics)
    for hit in pool.values():
        headings.append(hit["heading"])
        # A single chunk may contain multiple short sections from the same slide.
        headings.extend(re.findall(r"(?m)^#{1,6}[ \t]+(.+)$", hit["text"]))
    for heading in headings:
        heading = re.sub(r"^[#\s]*(?:\d+(?:\.\d+)*[ .]+)?", "", heading).strip()
        phrase = tokens(heading)
        words = phrase.split()
        if not 1 <= len(words) <= 6 or phrase == key or phrase in seen:
            continue
        if heading not in topics and not (phrase.startswith(key + " ") or phrase.endswith(" of " + key)):
            continue
        if (not query_terms(phrase) or BAD.match(phrase) or COMPARE.search(phrase)
                or re.search(r"\b(?:is|are|provides|refers|the following)\b", phrase)):
            continue
        seen.add(phrase)
        if len(seen) > 10:
            break
        yield (heading[:70], phrase, key)


def pattern(choices):
    return re.compile(r"(?<!\S)(?:%s)(?!\S)" % "|".join(map(re.escape, choices.split("|"))))


@dataclass(frozen=True)
class Match:
    score: float
    key: int
    start: int
    end: int
    text: str


def matches(key, pool, outline):
    rules = [(title, pattern(trigger), pattern(detail)) for title, trigger, detail in outline]
    found = defaultdict(list)
    for hit in pool.values():
        text = hit["text"]
        metadata = features(hit["heading"] + " " + hit["title"])[1]
        context = contains(metadata, key)
        body = features(text)[1]
        heading = features(hit["heading"])[1]
        if not context and not contains(body, key):
            continue
        for start, end, _ in passage_ranges(text):
            value = text[start:end]
            if not 36 <= len(value) <= 540 or BAD.search(value) or value.endswith("?") or "|" in value:
                continue
            if (not VERB.search(value) or not re.search(r"[.!?]$|:\n", value)
                    or re.search(r"[¢©<>_]|(?:\b\w{1,3} ){6}|\b(?:1o+g?base\w*|lot mbps|248 possible|jink)\b", value, re.I)):
                continue
            normalized = features(value)[1]
            anchored = contains(normalized, key)
            for order, (title, trigger, detail) in enumerate(rules):
                triggers = set(trigger.findall(normalized))
                if not triggers:
                    continue
                details = set(detail.findall(normalized))
                same_topic = context or (contains(body, key) and len(details) >= 3)
                if not details or (not anchored and not same_topic):
                    continue
                score = 2 * anchored + 4 + .5 * context + int(not anchored and same_topic)
                score += 1.5 * min(2, len(triggers) - 1) + min(5, len(details))
                if title == "Overview":
                    score += 2 * normalized.startswith((" " + key + " ", " the " + key + " "))
                    score += 1.5 * bool(re.match(rf" (?:the )?{re.escape(key)} (?:is|refers to|provides) ", normalized))
                    score -= 4 * ("the following" in normalized)
                if title == "Standards and development":
                    score += 3 * ("ieee 802 3" in triggers) + 2 * ("standardized" in details)
                if title == "Switching and duplex":
                    score += 3 * bool({"switch", "switches"} & details)
                if title == "Speeds and generations":
                    score += min(3, max(0, len(set(re.findall(r"\b\d+g?\b", normalized))) - 1))
                score += 1.5 * bool(trigger.search(heading))
                score -= 2 * bool(re.search(r"\b(?:figure|fig\.|shown in|as we|this chapter|above|below)\b", value, re.I))
                score -= 2 * bool(re.match(r"(?:it|they|this|that|these|also|however|therefore|for example)\b", value, re.I))
                score -= 2 * bool(re.match(r"(?:\d+\. |as an example|specifically|suppose|in this example)", value, re.I))
                score -= 3 * bool(re.search(r"\n\n(?![-*•] )", value))
                score -= len(value) / 400
                if score >= 5:
                    found[order].append(Match(score, hit["id"], start, end, value))
    return found


def frame_limits(path, question, hits, scope, budget):
    """Disambiguate frame length, payload limits and special Ethernet variants."""
    words = {term.removesuffix("s") if term in {"sizes", "lengths", "frames"} else term
             for term in query_terms(question)}
    causal = bool(re.search(r"\b(?:why|reason|purpose|needed|required)\b", question, re.I))
    if causal:
        words -= {"reason", "imposed", "need", "needs", "require", "requires", "restriction",
                  "required", "needed", "there", "have", "has", "must", "at", "least"}
    if (not {"ethernet", "frame"} <= words or not words & {"size", "length", "minimum", "maximum"}
            or words - {"ethernet", "frame", "size", "length", "minimum", "maximum", "standard",
                        "bytes", "bits", "many", "only", "both", "range", "limits", "limit"}):
        return None
    bounds = [word for word in ("minimum", "maximum") if word in words] or ["minimum", "maximum"]
    where, args = filters(*scope)
    best = {}
    with connect(path) as db:
        rows = db.execute(f"""SELECT {HIT_FIELDS} FROM terms JOIN chunks c ON c.id=terms.rowid
            JOIN documents d ON d.id=c.doc WHERE terms MATCH ? {where}
            ORDER BY bm25(terms), c.id LIMIT 80""",
                          ['"ethernet" AND body:("frame" AND ("minimum" OR "maximum") AND ("bytes" OR "bits"))', *args])
        for row in rows:
            if QUIZ.search(row["title"].replace("_", " ")):
                continue
            for a, b, text in passage_ranges(row["text"]):
                if (not re.search(r"\bframe\b", text) or not re.search(r"\d+ (?:bytes|bits)\b", text)
                        or not re.search(r"\b(?:length|size)\b", text) or not text.endswith(".")
                        or re.search(r"\b(?:extension|payload|tagged|jumbo|data field|network length)\b", text)):
                    continue
                for word in bounds:
                    if not re.search(rf"\b{word} (?:standard )?(?:frame )?(?:size|length)\b", text):
                        continue
                    score = 2 * ("ethernet" in text) + ("bytes" in text) + ("bits" in text) - len(text) / 400
                    if word not in best or score > best[word][0]:
                        best[word] = score, row, a, b
    if len(best) != len(bounds):
        return None
    selected = {}
    for index, word in enumerate(bounds):
        _, row, a, b = best[word]
        hit = selected.setdefault(row["id"], normalize_row(row))
        hit.setdefault("highlight", [a, b])
        hit.setdefault("guide", []).append((index, word.title() + " frame size", a, b))
    # The lecture gives the limit and names CSMA/CD. Look up the mechanism
    # only when the student asks why and the cited note makes that connection.
    if causal and "minimum" in bounds and any("csma/cd" in h["text"].lower() for h in selected.values()):
        with connect(path) as db:
            rows = db.execute(f"""SELECT {HIT_FIELDS} FROM terms JOIN chunks c ON c.id=terms.rowid
                JOIN documents d ON d.id=c.doc WHERE terms MATCH ? {where}
                ORDER BY bm25(terms), c.id LIMIT 40""", ['body:("collision" AND ("csma" OR "ethernet"))', *args])
            mechanisms = {}
            for row in rows:
                if QUIZ.search(row["title"]):
                    continue
                for a, b, text in passage_ranges(row["text"]):
                    if ("collision" not in text or "transmi" not in text or not text.endswith(".")
                            or re.search(r"802\.11|wireless|wi-fi|\?", text)):
                        continue
                    if re.search(r"while (?:it is )?transmitting|listens to the channel as it transmits", text):
                        kind = "Collision detection"
                    elif re.search(r"\b(?:aborts|stops|ceases) (?:its )?transmission\b", text):
                        kind = "Stopping transmission"
                    else:
                        continue
                    score = 3 * ("ethernet" in text) + 2 * ("adapter" in text)
                    score += 2 * ("detect a collision while" in text) - len(text) / 400
                    if kind not in mechanisms or score > mechanisms[kind][0]:
                        mechanisms[kind] = score, row, a, b
            for index, kind in enumerate(("Collision detection", "Stopping transmission"), 2):
                if kind in mechanisms:
                    _, row, a, b = mechanisms[kind]
                    hit = selected.setdefault(row["id"], normalize_row(row))
                    hit.setdefault("guide", []).append((index, kind, a, b))
    for hit in hits:
        selected.setdefault(hit["id"], hit)
    return list(selected.values())[:budget.sources]


def cover(path, question, hits, topics, scope, depth):
    """Reserve one quality span per distinct aspect, searching again for gaps."""
    budget = DEPTHS[depth]
    if not hits or COMPARE.search(question):
        return hits
    if result := frame_limits(path, question, hits, scope, budget):
        return result
    if not budget.sections:
        return hits
    requested = requested_aspects(question)
    key = "ethernet" if requested else overview_key(question)
    if not key or (key.startswith("ethernet ") and key not in OUTLINES):
        return hits
    with connect(path) as db:
        db.execute("BEGIN")
        pool = section_pool(db, key, hits, scope)
        if not pool:
            return hits
        outline = requested or OUTLINES.get(key) or list(discovered(key, pool, topics))
        if len(outline) < 2:
            return hits
        outline = outline[:budget.sections]
        found = matches(key, pool, outline)
        # Retry weak or missing sections with compound, topic-bound FTS queries.
        where, args = filters(*scope)
        extra = {}
        for order, (_, trigger, _) in enumerate(outline):
            if max((m.score for m in found[order]), default=0) >= 10:
                continue
            alternatives = " OR ".join('"' + term + '"' for term in trigger.split("|"))
            expression = f'"{key}" AND body:({alternatives})'
            for row in db.execute(f"""SELECT {HIT_FIELDS} FROM terms JOIN chunks c ON c.id=terms.rowid
                    JOIN documents d ON d.id=c.doc WHERE terms MATCH ? {where}
                    ORDER BY bm25(terms) LIMIT 40""", [expression, *args]):
                if (row["id"] not in pool and not QUIZ.search(row["title"].replace("_", " "))
                        and not features(row["text"])[2]):
                    extra[row["id"]] = normalize_row(row)
        if extra:
            pool.update(extra)
            for order, items in matches(key, extra, outline).items():
                found[order].extend(items)
        # The two ends of a process are often in the same paragraph, outside
        # the definitions that initially ranked highly for the main topic.
        process = []
        if not requested:
            expression = f'"{key}" AND body:(("sending" AND "receiving") OR ("sender" AND "receiver"))'
            for row in db.execute(f"""SELECT {HIT_FIELDS} FROM terms JOIN chunks c ON c.id=terms.rowid
                    JOIN documents d ON d.id=c.doc WHERE terms MATCH ? {where}
                    ORDER BY bm25(terms) LIMIT 12""", [expression, *args]):
                body = row["text"]
                if QUIZ.search(row["title"].replace("_", " ")) or features(body)[2]:
                    continue
                steps = [value for _, _, value in passage_ranges(body)
                         if value.endswith(".") and not BAD.search(value) and len(value) <= 300]
                if (any(key in step and re.search(r"\bsend(?:ing|er)\b", step) for step in steps)
                        and any(re.search(r"\breceiv(?:ing|er)\b", step) for step in steps)):
                    process.append(normalize_row(row))
                    break

    guides, used, counts = {}, [], Counter()
    for order, (name, _, _) in enumerate(outline):
        def priority(m):
            return m.score - .4 * min(3, counts[pool[m.key]["path"]])
        for item in sorted(found[order], key=priority, reverse=True):
            grams = shingles(item.text)
            if any(len(grams & g) > .55 * min(len(g), len(grams)) for g in used):
                continue
            used.append(grams)
            counts[pool[item.key]["path"]] += 1
            guides.setdefault(item.key, []).append((order, name, item.start, item.end))
            break
    if len(used) < 2:
        return hits
    # Stable source numbers: put the direct answer first, then each recovered
    # section, then remaining original matches for finer details.
    selected = {}
    for hit in [pool[next(iter(guides))], *hits[:2], *(pool[n] for n in guides), *process, *hits]:
        if len(selected) == budget.sources:
            break
        selected.setdefault(hit["id"], dict(hit, guide=guides.get(hit["id"], [])))
    # Extra passages must independently match the section they will appear under.
    for order, items in matches(key, selected, outline).items():
        for item in items:
            if item.score >= 6.5:
                selected[item.key].setdefault("related_sections", []).append(
                    (item.start, item.end, item.score, outline[order][0]))
    return list(selected.values())
