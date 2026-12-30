"""Discover initialisms and their long forms directly from the indexed notes."""
from collections import defaultdict
import re

from .database import connect, filters

SHORT = re.compile(r"[A-Z]{2,8}")
PARENTHESES = re.compile(r"\(([^()\n]{2,100})\)")
WORDS = re.compile(r"[^\W\d_]+")
SEPARATOR = re.compile(r"[\s\-–]+")
DOTTED = re.compile(r"(?<!\w)(?:[a-zA-Z]\.){1,7}[a-zA-Z]\.?(?!\w)")
LINKS = {"and", "for", "in", "of", "on", "the", "to"}
LOOKUP = re.compile(r"(?:what (?:does|do) ([a-z]{2,8}) stand for|"
                    r"(?:(?:what is )?(?:the )?(?:full form|expansion) of|expand) ([a-z]{2,8})|"
                    r"([a-z]{2,8}) full form)[.?!]?", re.I)


def undot(text):
    return DOTTED.sub(lambda match: match[0].replace(".", ""), text)


def lookup_term(question):
    match = LOOKUP.fullmatch(undot(question.strip()))
    return match[match.lastindex].upper() if match else ""


def matches(abbr, name):
    words = SEPARATOR.split(name)
    if not 2 <= len(words) <= 10 or not all(WORDS.fullmatch(w) for w in words):
        return False
    return any("".join(w[0] for w in group).upper() == abbr for group in (
        words, [w for w in words if w.lower() not in LINKS]))


def pairs(text):
    """Accept only adjacent, parenthesized pairs with matching initials in either order."""
    for match in PARENTHESES.finditer(text):
        label = match[1].strip()
        prefix = text[max(0, match.start() - 110):match.start()].rstrip(" \t")
        if not prefix:
            continue
        offset = max(0, match.start() - 110)
        if SHORT.fullmatch(label):
            # Match the shortest contiguous suffix. Never reach across a slide or sentence.
            for word in reversed(list(WORDS.finditer(prefix))[-10:]):
                name = prefix[word.start():]
                if "\n" in name:
                    break
                if matches(label, name):
                    yield label, name, [offset + word.start(), match.end()]
                    break
        else:
            short = re.search(r"\b([A-Z]{2,8})$", prefix)
            if short and matches(short[1], label):
                yield short[1], label, [offset + short.start(), match.end()]


def glossary_entries(db, subject, unit, collection, *, term=""):
    """Read only the selected notes in the same transaction as the search."""
    where, args = filters(subject, unit, collection)
    if term:
        where += " AND instr(c.body, ?) > 0"
        args.append(term)
    rows = db.execute("""
        SELECT c.id,d.subject,d.unit,d.collection,d.title,c.location,c.body
        FROM chunks c JOIN documents d ON c.doc=d.id
        WHERE instr(c.body,'(')>0""" + where + " ORDER BY c.id", args)
    distinct = {}
    for row in rows:
        for short, name, span in pairs(row["body"]):
            if term and short != term:
                continue
            key = short, SEPARATOR.sub(" ", name.casefold())
            if key not in distinct:
                distinct[key] = dict(id=row["id"], subject=row["subject"], unit=row["unit"],
                                     collection=row["collection"], title=row["title"], location=row["location"],
                                     short=short, name=name, highlight=span)
    return [distinct[key] for key in sorted(distinct)]


def glossary(path, subject="", unit="", collection=""):
    with connect(path) as db:
        return glossary_entries(db, subject, unit, collection)


def related(index, query, terms):
    """Show all relevant meanings, but expand searches only for unambiguous pairs."""
    tokens = re.findall(r"[^\W_]+", undot(query))
    text = " " + " ".join(tokens).casefold() + " "
    groups = defaultdict(list)
    for item in index:
        groups[item["short"].lower()].append(item)
    links, topics = [], []
    for short, meanings in groups.items():
        for item in meanings:
            name = SEPARATOR.sub(" ", item["name"].casefold())
            long_match = f" {name} " in text
            short_match = short in terms and (short not in {"ask", "am", "man"} or item["short"] in tokens)
            if short_match or long_match:
                links.append(item)
                if len(meanings) == 1:
                    topics.append(short if long_match else name)
    return links[:6], topics[:3]
